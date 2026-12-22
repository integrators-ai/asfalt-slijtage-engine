"""Train the direct damage-score regressor (features + age -> score 0-3).

Unlike train.py this needs no curve fit, so it also works on sources with a
single inspection per segment. Training data is an existing timeseries features
parquet, exploded back into one row per inspection.

Usage:
    python scripts/train_score.py outputs/features_multitask_raf_sch.parquet \\
        --damage-kind rafeling --output models/score_model_rafeling.joblib
"""

import argparse
import json
from pathlib import Path

import pandas as pd

from roadwear.models import DEFAULT_MODEL, resolve_model_names
from roadwear.score_model import (
    AGE_COL, SCORE_COL, explode_timeseries, fit_score_model, oof_predictions,
)

MAINTENANCE_YEAR_COL = "wegvakonderdeel_jaar_laatste_onderhoud"


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("features", type=Path,
                   help="timeseries features parquet, or a reference parquet with --from-reference")
    p.add_argument("--damage-kind", default="rafeling")
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--models", default=DEFAULT_MODEL, help="registry name(s), or 'all'")
    p.add_argument("--n-estimators", type=int, default=100)
    p.add_argument("--metrics", type=Path, default=None)
    p.add_argument("--from-observations", action="store_true",
                   help="input is already one row per inspection with 'age_months' and the "
                        "label column present (scripts/build_inspections_gemeente.py)")
    p.add_argument("--from-reference", action="store_true",
                   help="input is an already-per-observation reference table carrying a "
                        "'damage_score' column (e.g. the gemeente export); derive age from "
                        "the maintenance year instead of exploding a timeseries")
    p.add_argument("--oof", type=Path, default=None,
                   help="also write out-of-fold predictions for every training row — the "
                        "honest per-segment deliverable (scoring the training table with the "
                        "fitted model is in-sample)")
    p.add_argument("--label-col", default=SCORE_COL,
                   help="label column; use beeldkwaliteit_rank for the native "
                        "5-level CROW ordinal instead of the province-comparable 0-3 map")
    p.add_argument("--as-of", type=int, default=2025,
                   help="survey year, used with --from-reference to compute age")
    p.add_argument("--select-by", choices=("mae", "spearman"), default="mae",
                   help="which held-out metric picks the winner. MAE rewards predicting "
                        "near-zero on the heavily zero-skewed kinds (scheurvorming is 87%% "
                        "zeros); use spearman when the output is a maintenance ranking.")
    p.add_argument("--no-categoricals", action="store_true",
                   help="drop the IMBOR code columns — required for applying the model to a "
                        "network with a different attribute vocabulary (see make_score_spec)")
    p.add_argument("--keep-anchor", action="store_true",
                   help="keep the synthetic zero-damage row at the maintenance date")
    args = p.parse_args()

    df = pd.read_parquet(args.features)
    if args.from_observations:
        obs = df[df[AGE_COL].notna() & df[args.label_col].notna()].copy()
        obs[SCORE_COL] = obs[args.label_col].astype(float)
        print(f"{len(obs)} inspections across {obs['wegvakonderdeel_bgt_guid'].nunique()} segments")
    elif args.from_reference:
        obs = df[df[MAINTENANCE_YEAR_COL].notna() & (df[MAINTENANCE_YEAR_COL] != 0)].copy()
        obs = obs[obs[args.label_col].notna()]
        obs[SCORE_COL] = obs[args.label_col].astype(float)
        obs[AGE_COL] = (args.as_of - obs[MAINTENANCE_YEAR_COL]) * 12
        print(f"{len(obs)} labelled segments from reference table (as_of={args.as_of})")
    else:
        obs = explode_timeseries(df, args.damage_kind, drop_anchor=not args.keep_anchor)
        print(f"{len(df)} segment-series -> {len(obs)} inspections "
              f"across {obs['wegvakonderdeel_bgt_guid'].nunique()} segments")
    print("score distribution:", obs[SCORE_COL].value_counts(normalize=True).sort_index().round(3).to_dict())

    leaderboard = []
    best = None
    for name in resolve_model_names(args.models):
        bundle, metrics = fit_score_model(
            obs, args.damage_kind, model=name, n_estimators=args.n_estimators,
            use_categoricals=not args.no_categoricals,
        )
        leaderboard.append(metrics)
        print(f"  {name:22s} MAE {metrics['mae']:.4f} | rho {metrics['spearman']:+.3f} "
              f"| acc {metrics['accuracy_rounded']:.3f} "
              f"(age-only MAE {metrics['baseline_age_mae']:.4f}, rho {metrics['baseline_age_spearman']:+.3f})")
        better = (
            metrics["mae"] < best[1]["mae"] if args.select_by == "mae"
            else metrics["spearman"] > best[1]["spearman"]
        ) if best is not None else True
        if better:
            best = (bundle, metrics)

    bundle, metrics = best
    args.output.parent.mkdir(parents=True, exist_ok=True)
    bundle.save(args.output)
    print(f"\nBest: {metrics['model']} -> {args.output}")
    print(json.dumps(metrics, indent=2))

    if args.oof:
        oof = oof_predictions(
            obs, bundle.spec, model=metrics["model"], n_estimators=args.n_estimators
        )
        cols = [c for c in ("wegvakonderdeel_bgt_guid", AGE_COL, SCORE_COL, "beeldkwaliteit")
                if c in obs.columns]
        out = obs[cols].copy()
        # SCORE_COL is a working copy of --label-col; name it after the real label
        # so a 0-4 CROW ordinal is not filed under the 0-3 "damage_score" header.
        out = out.rename(columns={SCORE_COL: args.label_col})
        out["predicted_score_oof"] = oof
        args.oof.parent.mkdir(parents=True, exist_ok=True)
        out.to_csv(args.oof, index=False, sep=";")
        from scipy.stats import spearmanr
        from sklearn.metrics import mean_absolute_error
        print(f"\nOut-of-fold over all {len(out)} rows: "
              f"rho {spearmanr(out[args.label_col], oof).statistic:+.3f} | "
              f"MAE {mean_absolute_error(out[args.label_col], oof):.4f}  -> {args.oof}")

    if args.metrics:
        args.metrics.parent.mkdir(parents=True, exist_ok=True)
        args.metrics.write_text(json.dumps({"best": metrics, "leaderboard": leaderboard}, indent=2))
        print(f"Metrics -> {args.metrics}")


if __name__ == "__main__":
    main()
