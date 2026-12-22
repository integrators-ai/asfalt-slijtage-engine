"""Evaluate a trained multi-task forecast model, per damage kind.

For each segment, the predicted curve (from the multi-output coefficient
regression) is compared to the scipy-fitted curve (the regression target) at
fixed forecast horizons relative to the segment's last inspection. Metrics are
reported separately for every damage kind in the bundle.

Usage (held-out test set, matching what train_multitask.py used):
    python scripts/evaluate_multitask.py \\
        models/forecast_model_multitask.joblib \\
        outputs/features_multitask.parquet

Use ``--split all`` to evaluate on the full features parquet, or ``--split
test`` (default) to reproduce the train/test split that fit_multitask_model
used. The split is reproduced after the same inlier filter, so it must match
the kinds/mode the bundle was trained on.
"""

import argparse
import json
from pathlib import Path

import pandas as pd

from roadwear.cli import parse_horizons
from roadwear.constants import DEFAULT_DAMAGE_THRESHOLD, DEFAULT_HORIZONS_MONTHS
from roadwear.evaluation import (
    EvalConfig,
    aggregate_multitask_by_horizon,
    evaluate_multitask_at_horizons,
    reproduce_test_split,
)
from roadwear.multitask import MultiTaskModelBundle, filter_multitask_inliers


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model", type=Path, help=".joblib bundle from train_multitask.py")
    p.add_argument(
        "features",
        type=Path,
        help="multitask features parquet (must contain x_values and p1/p2[/p3]_<kind>)",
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
    args = p.parse_args()

    bundle = MultiTaskModelBundle.load(args.model)
    df = pd.read_parquet(args.features)
    print(f"Bundle damage kinds: {list(bundle.damage_kinds)}  mode={bundle.mode}")

    inliers = filter_multitask_inliers(df, damage_kinds=bundle.damage_kinds)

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

    per_horizon = evaluate_multitask_at_horizons(bundle, sample, cfg=cfg)
    horizon = aggregate_multitask_by_horizon(per_horizon, cfg=cfg)

    print(
        f"Evaluated {sample.shape[0]} segments × {len(args.horizons)} horizons "
        f"× {len(bundle.damage_kinds)} kinds "
        f"({args.split} split, threshold={args.damage_threshold}, tolerance={args.tolerance})"
    )
    print(horizon.to_string(index=False, float_format=lambda v: f"{v:.4f}"))

    if args.output is not None:
        payload = {
            "n_segments": int(sample.shape[0]),
            "damage_kinds": list(bundle.damage_kinds),
            "mode": bundle.mode,
            "damage_threshold": float(args.damage_threshold),
            "tolerance": float(args.tolerance),
            "per_horizon": horizon.to_dict(orient="records"),
        }
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(payload, indent=2))
        print(f"Wrote metrics → {args.output}")


if __name__ == "__main__":
    main()
