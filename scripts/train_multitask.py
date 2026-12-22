"""Fit a multi-task RF predicting (p1, p2[, p3]) for D damage kinds at once.

Usage:
    python scripts/train_multitask.py outputs/features_multitask.parquet \\
        --damage-kinds rafeling,scheurvorming \\
        --output models/forecast_model_multitask.joblib

The kinds must match (or be a subset of) those in the features parquet; the
script reads the column suffixes to figure out what's available. Pass
``--reference outputs/reference.parquet`` to widen the encoder's categorical
vocabulary, same as for the single-task scripts.

Pass ``--models all`` (or a comma-separated subset like
``random_forest,gradient_boosting``) to fit several regressors on the same
held-out split, print a leaderboard, and save whichever scores the lowest
summed MSE. A single name just trains and saves that model.
"""

import argparse
from pathlib import Path

import pandas as pd

from roadwear.cli import encoder_universe, run_sweep, save_sweep_bundles
from roadwear.models import DEFAULT_MODEL, MODEL_NAMES, resolve_model_names
from roadwear.multitask import filter_multitask_inliers, fit_multitask_model


def _parse_kinds(value: str) -> tuple[str, ...]:
    # Not checked against DAMAGE_KIND_COLS: the targets are whatever p1_<kind>
    # columns the features parquet holds, which includes the CROW dimensions
    # ernst/omvang from build_curves_gemeente.py. filter_multitask_inliers
    # reports the missing columns if a name is wrong.
    kinds = tuple(k.strip() for k in value.split(",") if k.strip())
    if len(kinds) < 2:
        raise argparse.ArgumentTypeError("--damage-kinds needs at least 2 kinds")
    return kinds


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("features", type=Path, help="multitask features parquet")
    p.add_argument(
        "--damage-kinds",
        type=_parse_kinds,
        required=True,
        help="comma-separated kinds (first is primary; outlier filter uses it)",
    )
    p.add_argument(
        "--reference",
        type=Path,
        default=None,
        help="Optional reference parquet — widens the encoder's categorical vocabulary.",
    )
    p.add_argument("--output", type=Path, default=Path("models/forecast_model_multitask.joblib"))
    p.add_argument("--n-estimators", type=int, default=100)
    p.add_argument("--random-state", type=int, default=42)
    p.add_argument(
        "--models",
        type=resolve_model_names,
        default=[DEFAULT_MODEL],
        help=(
            "Regressor(s) to fit on the same split. One name trains+saves it; "
            "several (comma-separated) or 'all' compares them and saves the best. "
            f"Choices: {', '.join(MODEL_NAMES)}, all. Default: {DEFAULT_MODEL}."
        ),
    )
    p.add_argument(
        "--save-all",
        action="store_true",
        help=(
            "Also save every fitted model (not just the best) next to --output as "
            "<stem>_<model><suffix>, so each can be run through "
            "scripts/evaluate_multitask.py."
        ),
    )
    args = p.parse_args()

    df = pd.read_parquet(args.features)
    inliers = filter_multitask_inliers(df, damage_kinds=args.damage_kinds)
    print(
        f"{len(inliers)} inlier rows (of {len(df)}) after mode+percentile filter "
        f"on primary kind {args.damage_kinds[0]!r}."
    )

    universe = encoder_universe(
        df, pd.read_parquet(args.reference) if args.reference is not None else None
    )

    results = run_sweep(
        args.models,
        lambda name: fit_multitask_model(
            inliers,
            damage_kinds=args.damage_kinds,
            n_estimators=args.n_estimators,
            random_state=args.random_state,
            model=name,
            feature_universe=universe,
        ),
    )
    best_mse, best_name, _, best_metrics = results[0]
    if len(results) > 1:
        print(f"\nBest: {best_name} (MSE {best_mse:.4f}).")
    print(f"Per-target MSE ({best_name}):")
    for name, val in best_metrics["per_target_mse"].items():
        print(f"  {name}: {val:.5f}")

    save_sweep_bundles(results, args.output, args.save_all)


if __name__ == "__main__":
    main()
