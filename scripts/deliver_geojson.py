"""Write the client-facing GeoJSON in the agreed delivery schema.

Twelve properties per feature, in a fixed order:

    road_nr, road_km_start, road_km_end, wegvakonderdeel_bgt_guid,
    {1,2,5,10}_year_prediction, theoretische_levensduur,
    wegvakonderdeel_jaar_laatste_onderhoud, theoretische_onderhoudsjaar,
    wegvakonderdeel_tijd_laatste_onderhoud

This script is client-agnostic: it reads the reference table and nothing else,
so the three fields only a client can source are carried there by its adapter.

* ``road_nr``      -> the road number, or whatever stands in for it. The
                      gemeente has no road numbers, so its adapter fills the
                      street name and 386 segments come out null; the province
                      fills the real one.
* ``road_km_*``    -> kilometre registration. Populated for the hectometered
                      province network, null for the gemeente.
* ``theoretische_levensduur`` -> the client's DESIGN_LIFE_YEARS table, since
                      the gemeente export's own "theoretisch eindjaar" column
                      is empty (0/3346).

Usage:
    python scripts/deliver_geojson.py \
        models/gemeente-utrecht/score_model_rafeling.joblib \
        outputs/gemeente-utrecht/reference.parquet \
        --client gemeente-utrecht \
        --output outputs/gemeente-utrecht/delivery_rafeling.geojson
"""

import argparse
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
from shapely import wkt

from roadwear.constants import (
    DEFAULT_AS_OF_YEAR,
    DEFAULT_DESIGN_LIFE_YEARS,
    DESIGN_LIFE_YEARS,
    SCORE_SCALE_MAX,
    SCORE_TO_DELIVERY_MAX,
    SCORE_TO_DELIVERY_MIN,
    TARGET_CRS,
)
from roadwear.curves import exp_decay_2p
from roadwear.delivery import (
    DEFAULT_MAX_RATIO,
    calibration_verdict,
    from_delivery_scale,
    observed_mean,
    sha256,
    write_provenance,
)
from roadwear.clients import CLIENTS, load_client
from roadwear.inference import predict_coefficients
from roadwear.schema import DELIVERY_OPTIONAL_COLS, MAINTENANCE_YEAR_COL
from roadwear.score_model import AGE_COL, ID_COL, ScoreModelBundle, predict_scores
from roadwear.training import ModelBundle

# (field prefix, months ahead) for the delivered horizons.
HORIZON_YEARS = (1, 2, 5, 10)

DELIVERY_COLS = [
    "road_nr",
    "road_km_start",
    "road_km_end",
    ID_COL,
    *(f"{y}_year_prediction" for y in HORIZON_YEARS),
    "theoretische_levensduur",
    MAINTENANCE_YEAR_COL,
    "theoretische_onderhoudsjaar",
    "wegvakonderdeel_tijd_laatste_onderhoud",
]


def curve_scores(bundle: ModelBundle, df: pd.DataFrame, months: np.ndarray) -> np.ndarray:
    """Evaluate the fitted exponential at `months`, clipped to the damage scale.

    ``p1 + exp(p2·x)`` is unbounded while the damage score is bounded 0-3, so a
    steep segment extrapolates to millions a few years past its last
    observation (measured: 6.9e6 at x=129 for the steepest gemeente series).
    Clipping here is what makes the horizon fields deliverable — it keeps the
    curve's *ordering* of segments, which is the signal, and discards a
    magnitude the functional form cannot support.

    Note this clips before the 0-3 -> 1-9 remap, NOT the old /20 divisor, which
    floored 90.3% of segments at 1.
    """
    coefs = predict_coefficients(bundle, df[list(bundle.spec.all_cols)])
    raw = exp_decay_2p(months, coefs[:, 0], coefs[:, 1])
    return np.clip(raw, 0.0, SCORE_SCALE_MAX)


def to_delivery_scale(score: np.ndarray) -> np.ndarray:
    """0-3 damage score -> integer 1-9 delivery score.

    Linear and monotone, so it preserves the model's segment ranking exactly.
    See SCORE_TO_DELIVERY_* in constants for why the old /20 formula is not
    reused.
    """
    span = SCORE_TO_DELIVERY_MAX - SCORE_TO_DELIVERY_MIN
    scaled = SCORE_TO_DELIVERY_MIN + score / SCORE_SCALE_MAX * span
    return np.clip(np.round(scaled), SCORE_TO_DELIVERY_MIN, SCORE_TO_DELIVERY_MAX)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model", type=Path)
    p.add_argument("reference", type=Path)
    p.add_argument("--client", choices=sorted(CLIENTS), default=None,
                   help="take the design-life table from this client's adapter; "
                        "without it the shared default table is used")
    p.add_argument("--as-of", type=int, default=DEFAULT_AS_OF_YEAR)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--curve-model", action="store_true",
                   help="the model is a curve bundle (p1/p2 coefficients) from train.py "
                        "rather than a direct score bundle from train_score.py")
    p.add_argument("--native-scale", action="store_true",
                   help="emit the raw 0-3 score in the *_year_prediction fields "
                        "instead of the 1-9 delivery remap")
    p.add_argument("--observed", type=Path,
                   help="inspections parquet to calibrate against (e.g. "
                        "outputs/inspections_gemeente.parquet). Required unless "
                        "--allow-uncalibrated.")
    p.add_argument("--damage-kind",
                   help="which score_<kind> column to calibrate against; taken from "
                        "the bundle when it is a score bundle.")
    p.add_argument("--max-calibration-ratio", type=float, default=DEFAULT_MAX_RATIO,
                   help=f"refuse to write if the predicted mean exceeds the observed "
                        f"mean by more than this (default {DEFAULT_MAX_RATIO}).")
    p.add_argument("--allow-uncalibrated", action="store_true",
                   help="write the artefact even if the calibration check fails or "
                        "cannot run. Recorded in the provenance sidecar.")
    args = p.parse_args()

    design_life = (
        load_client(args.client).DESIGN_LIFE_YEARS if args.client else DESIGN_LIFE_YEARS
    )

    bundle = ModelBundle.load(args.model) if args.curve_model else ScoreModelBundle.load(args.model)

    # A curve bundle trained with keep_flat=False never saw the flat "no damage
    # ever developed" segments — ~59% of the gemeente training rows — and cannot
    # predict that a road stays fine. Applied to a whole network it is the exact
    # defect that produced the October delivery. Research use is fine; shipping
    # it is not.
    if args.curve_model and not getattr(bundle, "keep_flat", False):
        msg = (
            f"{args.model} is a curve bundle trained with keep_flat=False. It only "
            "saw degrading segments, so it systematically over-predicts damage on a "
            "whole-network reference. Retrain with train.py --keep-flat-curves."
        )
        if not args.allow_uncalibrated:
            raise SystemExit(f"REFUSED: {msg}")
        print(f"WARNING: {msg}")
    df = pd.read_parquet(args.reference)
    df = df[df[MAINTENANCE_YEAR_COL].notna() & (df[MAINTENANCE_YEAR_COL] != 0)].copy()

    df[AGE_COL] = (args.as_of - df[MAINTENANCE_YEAR_COL]) * 12
    future = df[AGE_COL] < 0
    if future.any():
        print(f"WARNING: {future.sum()} segments have a maintenance year after "
              f"{args.as_of}; clamping their age to 0")
        df.loc[future, AGE_COL] = 0.0

    # Horizons: the score model takes age as an input, so a forecast is a
    # re-predict at age + h. No curve extrapolation involved.
    age_now = df[AGE_COL].copy()
    for years in HORIZON_YEARS:
        if args.curve_model:
            score = curve_scores(bundle, df, (age_now + years * 12).to_numpy())
        else:
            df[AGE_COL] = age_now + years * 12
            score = predict_scores(bundle, df)
        df[f"{years}_year_prediction"] = (
            score if args.native_scale else to_delivery_scale(score)
        )
    df[AGE_COL] = age_now

    # road_nr and road_km_* are sourced by the client adapter and carried in the
    # reference table. A client whose network has no road numbers or no
    # kilometre registration simply does not populate them, and they come out
    # null — which is why this script reads no raw client file at all.
    for col in DELIVERY_OPTIONAL_COLS:
        if col not in df.columns:
            df[col] = np.nan

    life = df["wegvakonderdeel_verhardingstype"].map(design_life)
    n_fallback = life.isna().sum()
    df["theoretische_levensduur"] = life.fillna(DEFAULT_DESIGN_LIFE_YEARS).astype(float)
    df["theoretische_onderhoudsjaar"] = (
        df[MAINTENANCE_YEAR_COL] + df["theoretische_levensduur"]
    )
    df["wegvakonderdeel_tijd_laatste_onderhoud"] = args.as_of - df[MAINTENANCE_YEAR_COL]

    # --- calibration gate, before anything is written ------------------------
    nearest = df[f"{HORIZON_YEARS[0]}_year_prediction"].to_numpy()
    predicted_03 = float(
        nearest.mean() if args.native_scale else from_delivery_scale(nearest).mean()
    )
    damage_kind = args.damage_kind or getattr(bundle, "damage_kind", None)
    verdict = None
    if args.observed is not None and damage_kind:
        obs_mean, n_obs = observed_mean(args.observed, damage_kind)
        verdict = calibration_verdict(
            predicted_03, obs_mean, n_obs, args.max_calibration_ratio
        )
        print(
            f"Calibration ({damage_kind}, {HORIZON_YEARS[0]}yr): predicted mean "
            f"{verdict['predicted_mean_0_3']} vs observed {verdict['observed_mean_0_3']} "
            f"over {n_obs} inspections -> ratio {verdict['ratio']} "
            f"(max {verdict['max_ratio']})"
        )
        if not verdict["passed"] and not args.allow_uncalibrated:
            raise SystemExit(
                f"REFUSED: predicted damage is {verdict['ratio']}x the observed mean, "
                f"above the {verdict['max_ratio']}x limit. Nothing was written. "
                "Use --allow-uncalibrated to override (it is recorded in the sidecar)."
            )
    elif not args.allow_uncalibrated:
        raise SystemExit(
            "REFUSED: no calibration reference. Pass --observed <inspections.parquet> "
            "(and --damage-kind if the bundle does not carry one), or "
            "--allow-uncalibrated to skip the check."
        )

    gdf = gpd.GeoDataFrame(
        df[DELIVERY_COLS],
        geometry=gpd.GeoSeries(df["geometry"].map(wkt.loads), crs=TARGET_CRS),
        crs=TARGET_CRS,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    gdf.to_crs("EPSG:4326").to_file(args.output, driver="GeoJSON")

    prov = write_provenance(args.output, {
        "client": args.client,
        "model": {
            "path": str(args.model),
            "sha256": sha256(args.model),
            "kind": "curve" if args.curve_model else "score",
            "regressor": type(bundle.regressor).__name__,
            "damage_kind": damage_kind,
            "keep_flat": getattr(bundle, "keep_flat", None) if args.curve_model else None,
        },
        "reference": {"path": str(args.reference), "sha256": sha256(args.reference)},
        "as_of_year": args.as_of,
        "scale": "0-3 native" if args.native_scale else "1-9 delivery",
        "n_features": int(len(gdf)),
        "horizon_mean_0_3": {
            f"{y}yr": round(
                float(
                    df[f"{y}_year_prediction"].to_numpy().mean()
                    if args.native_scale
                    else from_delivery_scale(df[f"{y}_year_prediction"].to_numpy()).mean()
                ), 4)
            for y in HORIZON_YEARS
        },
        "calibration": verdict,
        "allow_uncalibrated": bool(args.allow_uncalibrated),
    })

    print(f"Wrote {len(gdf)} features -> {args.output}")
    print(f"  provenance -> {prov}")
    print(f"  road_nr populated: {df['road_nr'].notna().sum()}/{len(df)}")
    print(f"  levensduur from table: {len(df) - n_fallback}/{len(df)} "
          f"({n_fallback} unmapped verhardingstype -> {DEFAULT_DESIGN_LIFE_YEARS}y default)")
    for years in HORIZON_YEARS:
        col = f"{years}_year_prediction"
        print(f"  {col}: {df[col].value_counts().sort_index().to_dict()}")


if __name__ == "__main__":
    main()
