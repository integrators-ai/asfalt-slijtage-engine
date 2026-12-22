"""Evaluate a trained forecast model by comparing predicted vs fitted curves.

For each segment, the predicted curve (from the model's coefficient regression)
is compared to the scipy-fitted curve (the regression target) at fixed forecast
horizons relative to the segment's last inspection.

Usage (held-out test set, matching what train.py used):
    python scripts/evaluate.py models/forecast_model.joblib outputs/features.parquet

Use ``--split all`` to evaluate on the full features parquet, or ``--split test``
(default) to reproduce the train/test split that fit_model used.
"""

import argparse
import json
from pathlib import Path

import pandas as pd

from roadwear.cli import parse_horizons
from roadwear.constants import DEFAULT_DAMAGE_THRESHOLD, DEFAULT_HORIZONS_MONTHS
from roadwear.evaluation import (
    EvalConfig,
    aggregate_by_horizon,
    evaluate_at_horizons,
    reproduce_test_split,
)
from roadwear.training import ModelBundle, filter_inliers


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model", type=Path, help=".joblib bundle from train.py")
    p.add_argument(
        "features",
        type=Path,
        help="features parquet (must contain x_values and p1/p2[/p3])",
    )
    p.add_argument("--split", choices=("test", "all"), default="test")
    p.add_argument("--test-size", type=float, default=0.2)
    p.add_argument("--random-state", type=int, default=42)
    p.add_argument("--damage-threshold", type=float, default=DEFAULT_DAMAGE_THRESHOLD)
    p.add_argument(
        "--tolerance",
        type=float,
        default=0.33,
        help="|predicted_curve - fitted_curve| below this counts as accurate.",
    )
    p.add_argument(
        "--horizons",
        type=parse_horizons,
        default=DEFAULT_HORIZONS_MONTHS,
        help=(
            "Comma-separated horizon offsets in months, added to each segment's "
            "last inspection x. Default: 12,24,60,120 (1y/2y/5y/10y)."
        ),
    )
    p.add_argument("--output", type=Path, default=None, help="optional metrics JSON path")
    p.add_argument(
        "--keep-flat-curves",
        action=argparse.BooleanOptionalAction,
        default=None,
        help=(
            "Keep the flat modal-fit segments (no damage ever developed) in the "
            "eval set. Defaults to whatever the bundle was trained with; overriding "
            "it changes the inlier set, so with --split test the reproduced split "
            "no longer matches the training split (test rows may have been trained on)."
        ),
    )
    args = p.parse_args()

    bundle = ModelBundle.load(args.model)
    # Bundles saved before keep_flat existed unpickle without the attribute.
    bundle_keep_flat = getattr(bundle, "keep_flat", False)
    keep_flat = bundle_keep_flat if args.keep_flat_curves is None else args.keep_flat_curves
    if keep_flat != bundle_keep_flat and args.split == "test":
        print(
            f"WARNING: --keep-flat-curves={keep_flat} differs from the bundle's "
            f"training setting ({bundle_keep_flat}); the reproduced 'test' split is "
            "not the held-out split this model was trained against."
        )

    df = pd.read_parquet(args.features)
    inliers = filter_inliers(df, keep_flat=keep_flat)

    if args.split == "test":
        sample = reproduce_test_split(
            inliers, test_size=args.test_size, random_state=args.random_state
        )
    else:
        sample = inliers

    cfg = EvalConfig(
        damage_threshold=args.damage_threshold,
        tolerance=args.tolerance,
        horizons_months=tuple(args.horizons),
    )

    per_horizon = evaluate_at_horizons(bundle, sample, cfg=cfg)
    horizon = aggregate_by_horizon(per_horizon, cfg=cfg)

    print(
        f"Evaluated {sample.shape[0]} segments × {len(args.horizons)} horizons "
        f"({args.split} split, threshold={args.damage_threshold}, tolerance={args.tolerance}, "
        f"flat curves {'kept' if keep_flat else 'dropped'})"
    )
    print(horizon.to_string(index=False, float_format=lambda v: f"{v:.4f}"))

    if args.output is not None:
        payload = {
            "n_segments": int(sample.shape[0]),
            "damage_threshold": float(args.damage_threshold),
            "tolerance": float(args.tolerance),
            "keep_flat_curves": bool(keep_flat),
            "per_horizon": horizon.to_dict(orient="records"),
        }
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(payload, indent=2))
        print(f"Wrote metrics → {args.output}")


if __name__ == "__main__":
    main()
