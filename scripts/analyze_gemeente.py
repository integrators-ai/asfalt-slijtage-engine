"""Analyse gemeente-Utrecht predictions: distributions, external validation, GeoJSON.

Training/evaluation against fitted curves is impossible for this source (no
inspection history), so the only available ground truth is the gemeente's own
CROW beeldkwaliteit letter from the 2025 survey. This script checks whether the
province-trained model ranks segments the same way that letter does.

Usage:
    python scripts/analyze_gemeente.py outputs/reference_gemeente.parquet \\
        outputs/predictions_gemeente_rafeling.csv --label rafeling
"""

import argparse
from pathlib import Path

import geopandas as gpd
import pandas as pd
from scipy.stats import kruskal, spearmanr
from shapely import wkt

from roadwear.constants import BEELDKWALITEIT_RANK, TARGET_CRS
from roadwear.curves import exp_decay_2p

# CROW beeldkwaliteit, best → worst. Higher number = more damage, so it lines up
# with the model's damage score for a rank correlation.
QUALITY_RANK = BEELDKWALITEIT_RANK

ID = "wegvakonderdeel_bgt_guid"


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("reference", type=Path)
    p.add_argument("predictions", type=Path)
    p.add_argument("--label", default="rafeling")
    p.add_argument("--as-of", type=int, default=2025)
    p.add_argument("--outdir", type=Path, default=Path("outputs"))
    args = p.parse_args()

    ref = pd.read_parquet(args.reference)
    pred = pd.read_csv(args.predictions, sep=";")
    df = ref.merge(pred, on=ID, how="inner")
    print(f"{len(df)} segments with predictions (of {len(ref)} in reference)\n")

    months_since = (args.as_of - df["wegvakonderdeel_jaar_laatste_onderhoud"]) * 12
    # Raw curve value at the survey date — the model output before the /20
    # divisor, rounding and clipping that the delivered score applies.
    df["raw_score_now"] = exp_decay_2p(
        months_since.to_numpy(), df["predicted_p1"].to_numpy(), df["predicted_p2"].to_numpy()
    )

    print("== Delivered score distribution (rounded + clipped 1..9) ==")
    horizons = [c for c in df.columns if c.endswith("_year_prediction")]
    print(df[horizons].apply(lambda s: s.value_counts()).fillna(0).astype(int).to_string())
    at_floor = (df[horizons] == 1).all(axis=1).mean()
    print(f"\nAt clip floor across every horizon: {at_floor:.1%}\n")

    print("== Raw curve score (pre-divisor) ==")
    print(df["raw_score_now"].describe().to_string(), "\n")

    print("== vs gemeente CROW beeldkwaliteit (2025 survey) ==")
    v = df[df["beeldkwaliteit"].isin(QUALITY_RANK)].copy()
    v["quality_rank"] = v["beeldkwaliteit"].map(QUALITY_RANK)
    print(f"n with a beeldkwaliteit letter: {len(v)}")
    print(
        v.groupby("beeldkwaliteit")["raw_score_now"]
        .agg(["count", "mean", "median"])
        .reindex([k for k in QUALITY_RANK if k in set(v["beeldkwaliteit"])])
        .to_string()
    )
    rho, pval = spearmanr(v["quality_rank"], v["raw_score_now"])
    rho_m, p_m = spearmanr(v["damage_score"], v["raw_score_now"])
    h, hp = kruskal(*[g["raw_score_now"].to_numpy() for _, g in v.groupby("quality_rank")])
    print(f"\nSpearman rho = {rho:+.3f} (p = {pval:.3g})  [+1 = perfect agreement]")
    print(f"  vs BEELDKWALITEIT_MAP 0-3 score: rho = {rho_m:+.3f} (p = {p_m:.3g})")
    print(f"Kruskal-Wallis H = {h:.1f} (p = {hp:.3g})\n")

    # Age is the dominant input; report it as the baseline the model must beat.
    age_rho, age_p = spearmanr(v["quality_rank"], months_since.loc[v.index])
    print(f"Baseline — age alone vs beeldkwaliteit: rho = {age_rho:+.3f} (p = {age_p:.3g})\n")

    gdf = gpd.GeoDataFrame(
        df.drop(columns=["geometry"]),
        geometry=gpd.GeoSeries(df["geometry"].map(wkt.loads), crs=TARGET_CRS),
        crs=TARGET_CRS,
    )
    out = args.outdir / f"predictions_gemeente_{args.label}.geojson"
    gdf.to_crs("EPSG:4326").to_file(out, driver="GeoJSON")
    print(f"Wrote → {out}")


if __name__ == "__main__":
    main()
