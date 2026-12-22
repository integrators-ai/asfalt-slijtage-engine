"""Fit the scaler/encoder/regressor bundle from a features parquet.

Usage:
    python scripts/train.py outputs/features.parquet --output models/forecast_model.joblib

Pass ``--reference outputs/reference.parquet`` so the encoder vocabulary covers
categorical levels that appear in the inference table but never in inliers;
without it, those rows silently get all-zero one-hots and predictions collapse
toward the training mean.

Pass ``--models all`` (or a comma-separated subset like
``random_forest,gradient_boosting``) to fit several regressors on the same
held-out split, print a leaderboard, and save whichever scores the lowest MSE.
A single name just trains and saves that model.
"""

import argparse
from pathlib import Path

import pandas as pd

from roadwear.cli import encoder_universe, run_sweep, save_sweep_bundles
from roadwear.models import DEFAULT_MODEL, MODEL_NAMES, resolve_model_names
from roadwear.training import filter_inliers, fit_model


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("features", type=Path, help="curve features parquet from build_curves_province.py")
    p.add_argument(
        "--reference",
        type=Path,
        default=None,
        help="Optional reference parquet — its categorical levels are added to the encoder vocabulary.",
    )
    p.add_argument("--output", type=Path, default=Path("models/forecast_model.joblib"))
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
            "<stem>_<model><suffix>, so each can be run through scripts/evaluate.py."
        ),
    )
    p.add_argument(
        "--keep-flat-curves",
        action="store_true",
        help=(
            "Keep the flat modal-fit segments (p1≈-1, p2≈0 — roads where no damage "
            "ever developed, ~64%% of all rows) instead of dropping them. The setting "
            "is stored on the bundle so evaluate.py reproduces the same split."
        ),
    )
    args = p.parse_args()

    df = pd.read_parquet(args.features)
    inliers = filter_inliers(df, keep_flat=args.keep_flat_curves)
    flat_note = "kept" if args.keep_flat_curves else "dropped"
    print(
        f"{len(inliers)} inlier rows (of {len(df)}) after mode+percentile filter "
        f"(flat curves {flat_note})."
    )

    universe = encoder_universe(
        df, pd.read_parquet(args.reference) if args.reference is not None else None
    )

    results = run_sweep(
        args.models,
        lambda name: fit_model(
            inliers,
            n_estimators=args.n_estimators,
            random_state=args.random_state,
            model=name,
            feature_universe=universe,
            keep_flat=args.keep_flat_curves,
        ),
    )
    best_mse, best_name = results[0][0], results[0][1]
    if len(results) > 1:
        print(f"\nBest: {best_name} (MSE {best_mse:.4f}).")

    save_sweep_bundles(results, args.output, args.save_all)


if __name__ == "__main__":
    main()
