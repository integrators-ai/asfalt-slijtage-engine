"""Run a multi-task bundle on a reference table → CSV with per-kind forecasts.

Usage:
    python scripts/predict_multitask.py models/forecast_model_multitask.joblib \\
        outputs/reference.parquet --output outputs/predictions_multitask.csv

Output columns per BGT id:
    predicted_p{1,2,3}_<kind>   per-kind regressor outputs
    <kind>_{1,2,5,10}_year_prediction  per-kind scaled+clipped horizon scores
"""

import argparse
from pathlib import Path

import pandas as pd

from roadwear.cli import parse_horizons
from roadwear.constants import (
    DEFAULT_AS_OF_YEAR,
    DEFAULT_CLIP_MAX,
    DEFAULT_CLIP_MIN,
    DEFAULT_HORIZONS_MONTHS,
    DEFAULT_SCORE_DIVISOR,
)
from roadwear.multitask import MultiTaskModelBundle, predict_multitask_forecasts


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model", type=Path, help=".joblib bundle from train_multitask.py")
    p.add_argument("reference", type=Path, help="reference parquet from build_features.py")
    p.add_argument("--output", type=Path, default=Path("outputs/predictions_multitask.csv"))
    p.add_argument("--as-of", type=int, default=DEFAULT_AS_OF_YEAR, dest="as_of")
    p.add_argument("--score-divisor", type=float, default=DEFAULT_SCORE_DIVISOR)
    p.add_argument("--clip-min", type=int, default=DEFAULT_CLIP_MIN)
    p.add_argument("--clip-max", type=int, default=DEFAULT_CLIP_MAX)
    p.add_argument("--horizons", type=parse_horizons, default=DEFAULT_HORIZONS_MONTHS)
    args = p.parse_args()

    bundle = MultiTaskModelBundle.load(args.model)
    reference = pd.read_parquet(args.reference)
    print(f"Bundle damage kinds: {list(bundle.damage_kinds)}  mode={bundle.mode}")

    out = predict_multitask_forecasts(
        bundle,
        reference,
        as_of_year=args.as_of,
        score_divisor=args.score_divisor,
        clip_min=args.clip_min,
        clip_max=args.clip_max,
        horizons_months=tuple(args.horizons),
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(args.output, index=False, sep=";")
    print(f"Wrote {len(out)} predictions → {args.output}")


if __name__ == "__main__":
    main()
