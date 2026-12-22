"""Run inference on a reference table and write a predictions CSV.

Usage:
    python scripts/predict.py models/forecast_model.joblib outputs/reference.parquet \\
        --output outputs/predictions.csv [--as-of 2025 --score-divisor 20 ...]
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
from roadwear.inference import InferenceConfig, predict_forecasts
from roadwear.training import ModelBundle


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model", type=Path, help=".joblib bundle from train.py")
    p.add_argument("reference", type=Path, help="reference parquet from build_features.py")
    p.add_argument("--output", type=Path, default=Path("outputs/predictions.csv"))
    p.add_argument("--as-of", type=int, default=DEFAULT_AS_OF_YEAR, dest="as_of")
    p.add_argument("--score-divisor", type=float, default=DEFAULT_SCORE_DIVISOR)
    p.add_argument("--clip-min", type=int, default=DEFAULT_CLIP_MIN)
    p.add_argument("--clip-max", type=int, default=DEFAULT_CLIP_MAX)
    p.add_argument(
        "--horizons",
        type=parse_horizons,
        default=DEFAULT_HORIZONS_MONTHS,
        help="comma-separated horizon list in months (default: 12,24,60,120)",
    )
    args = p.parse_args()

    bundle = ModelBundle.load(args.model)
    reference = pd.read_parquet(args.reference)

    cfg = InferenceConfig(
        as_of_year=args.as_of,
        score_divisor=args.score_divisor,
        clip_min=args.clip_min,
        clip_max=args.clip_max,
        horizons_months=tuple(args.horizons),
    )

    out = predict_forecasts(bundle, reference, cfg=cfg)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(args.output, index=False, sep=";")
    print(f"Wrote {len(out)} predictions → {args.output}")


if __name__ == "__main__":
    main()
