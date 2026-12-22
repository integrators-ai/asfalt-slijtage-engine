"""Apply a damage-score model to a reference table; validate if it carries labels.

Usage:
    python scripts/predict_score.py models/score_model_rafeling.joblib \\
        outputs/reference_gemeente.parquet --as-of 2025 \\
        --output outputs/score_predictions_gemeente_rafeling.csv
"""

import argparse
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from shapely import wkt
from sklearn.metrics import mean_absolute_error

from roadwear.cli import parse_horizons
from roadwear.constants import DEFAULT_AS_OF_YEAR, TARGET_CRS
from roadwear.score_model import AGE_COL, SCORE_COL, ScoreModelBundle, predict_scores

MAINTENANCE_YEAR_COL = "wegvakonderdeel_jaar_laatste_onderhoud"


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model", type=Path)
    p.add_argument("reference", type=Path)
    p.add_argument("--as-of", type=int, default=DEFAULT_AS_OF_YEAR)
    p.add_argument("--label-col", default=SCORE_COL,
                   help="label column; use beeldkwaliteit_rank for the native "
                        "5-level CROW ordinal instead of the province-comparable 0-3 map")
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--horizons", default="12,24,60,120",
                   help="comma-separated months ahead to also score, as score_<n>m columns. "
                        "The score model takes age as an input, so a horizon is just a "
                        "re-predict at age+h — no curve extrapolation involved. Empty to skip.")
    p.add_argument("--geojson", type=Path, default=None,
                   help="also write a GeoJSON (EPSG:4326) using the geometry the reference "
                        "table already carries — no BGT re-read needed")
    args = p.parse_args()

    bundle = ScoreModelBundle.load(args.model)
    df = pd.read_parquet(args.reference)
    df = df[df[MAINTENANCE_YEAR_COL].notna() & (df[MAINTENANCE_YEAR_COL] != 0)].copy()
    df[AGE_COL] = (args.as_of - df[MAINTENANCE_YEAR_COL]) * 12

    # A maintenance year after --as-of (planned work recorded early) gives a
    # negative age, which is outside the training domain entirely — the training
    # table drops those rows, so the trees extrapolate and can return a high
    # score for a road that was just resurfaced. Clamp to "brand new" instead.
    future = df[AGE_COL] < 0
    if future.any():
        print(f"WARNING: {future.sum()} segments have a maintenance year after "
              f"{args.as_of} (max {int(df.loc[future, MAINTENANCE_YEAR_COL].max())}); "
              f"clamping their age to 0")
        df.loc[future, AGE_COL] = 0.0

    df["predicted_score"] = predict_scores(bundle, df)
    print(f"Scored {len(df)} segments (damage_kind={bundle.damage_kind}, as_of={args.as_of})")
    print(df["predicted_score"].describe().round(3).to_string())

    label = args.label_col
    if label in df.columns and df[label].notna().any():
        v = df[df[label].notna()]
        print(f"\n== vs label in reference ({label}, n={len(v)}) ==")
        print(v.groupby(label)["predicted_score"].agg(["count", "mean", "median"]).round(3).to_string())
        print(f"MAE      = {mean_absolute_error(v[label], v['predicted_score']):.4f}")
        print(f"Spearman = {spearmanr(v[label], v['predicted_score']).statistic:+.3f}")
        print(f"baseline (age alone) rho = {spearmanr(v[label], v[AGE_COL]).statistic:+.3f}")
        print(f"baseline (train mean) MAE = "
              f"{mean_absolute_error(v[label], np.full(len(v), df['predicted_score'].mean())):.4f}")

    # Horizons: re-score the same segments at age + h months.
    horizons = list(parse_horizons(args.horizons))
    age_now = df[AGE_COL].copy()
    for h in horizons:
        df[AGE_COL] = age_now + h
        df[f"score_{h}m"] = predict_scores(bundle, df)
    df[AGE_COL] = age_now
    if horizons:
        print("\nHorizon means:", {f"score_{h}m": round(df[f"score_{h}m"].mean(), 3) for h in horizons})

    # Carry every reference attribute through, not just the id — the GeoJSON is
    # consumed by map styling that reads these fields, and dropping them silently
    # turns every styled attribute into "undefined" downstream.
    pred_cols = ["predicted_score", *(f"score_{h}m" for h in horizons)]
    cols = [c for c in df.columns if c not in (*pred_cols, "geometry")] + pred_cols
    args.output.parent.mkdir(parents=True, exist_ok=True)
    df[cols].to_csv(args.output, index=False, sep=";")
    print(f"\nWrote -> {args.output}")

    if args.geojson:
        if "geometry" not in df.columns:
            raise ValueError(f"{args.reference} carries no geometry column")
        gdf = gpd.GeoDataFrame(
            df[cols],
            geometry=gpd.GeoSeries(df["geometry"].map(wkt.loads), crs=TARGET_CRS),
            crs=TARGET_CRS,
        )
        args.geojson.parent.mkdir(parents=True, exist_ok=True)
        gdf.to_crs("EPSG:4326").to_file(args.geojson, driver="GeoJSON")
        print(f"Wrote {len(gdf)} features -> {args.geojson}")


if __name__ == "__main__":
    main()
