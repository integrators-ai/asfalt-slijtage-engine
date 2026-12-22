"""Curve-based evaluation metrics for the forecast model.

Compares the model's predicted curve against the scipy-fitted curve (the
regression target stored in the ``p1``/``p2``/``p3`` columns) at fixed
forecast horizons relative to each segment's last inspection. Earlier
versions of this module compared the predicted curve to individual
measurements; that conflated curve-fit error with model error.
"""

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.metrics import precision_score, recall_score

from roadwear.constants import (
    DEFAULT_DAMAGE_THRESHOLD,
    DEFAULT_HORIZONS_MONTHS,
    SCORE_SCALE_MAX,
)
from roadwear.curves import exp_decay_2p
from roadwear.features import build_feature_matrix
from roadwear.multitask import MultiTaskModelBundle, predict_multitask_coefficients
from roadwear.training import ModelBundle


@dataclass
class EvalConfig:
    damage_threshold: float = DEFAULT_DAMAGE_THRESHOLD
    tolerance: float = 0.33
    horizons_months: tuple[int, ...] = DEFAULT_HORIZONS_MONTHS


def _curve_at(coefs: np.ndarray, x: np.ndarray) -> np.ndarray:
    """Evaluate the fitted exponential at ``x``, clipped to the damage scale.

    ``p1 + exp(p2*x)`` is unbounded while the damage score is bounded 0-3, so a
    steep segment extrapolates to six figures a few years past its last
    observation — which is how a 0-3 target produced ``"mae": 48105`` at the
    1-year horizon. The curve cannot mean that, so the magnitude is discarded
    and the ordering, which is the signal, is kept. Same treatment the delivery
    path already applies in ``deliver_geojson.curve_scores``.

    Clipping cannot move a value across ``cfg.damage_threshold`` as long as the
    threshold lies inside [0, SCORE_SCALE_MAX], which it does by construction
    (it is a damage score). Recall and precision are therefore unchanged; only
    the error magnitudes are.
    """
    raw = exp_decay_2p(x, coefs[:, 0], coefs[:, 1])
    return np.clip(raw, 0.0, SCORE_SCALE_MAX)


def evaluate_at_horizons(
    bundle: ModelBundle,
    df: pd.DataFrame,
    cfg: EvalConfig = EvalConfig(),
) -> pd.DataFrame:
    """For each segment, evaluate the fitted and predicted curves at each horizon.

    Horizons are added to the segment's last observed x-value, so each row
    represents a forecast lookahead from the most recent inspection.

    Columns: ``segment_idx``, ``horizon_months``, ``x_months``, ``y_fitted``,
    ``y_predicted``, ``abs_err``, ``damaged_fitted``, ``damaged_predicted``.
    """
    coef_cols = ["p1", "p2"]
    required = {"x_values", *coef_cols}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(
            f"evaluate_at_horizons missing columns {sorted(missing)}. "
            "Pass the training features parquet with fitted coefficients."
        )

    X = build_feature_matrix(df, bundle.scaler, bundle.encoder, bundle.spec)
    predicted_coefs = bundle.regressor.predict(X)
    fitted_coefs = df[coef_cols].to_numpy()

    last_x = df["x_values"].apply(lambda xs: float(np.asarray(xs)[-1])).to_numpy()
    horizons = np.asarray(list(cfg.horizons_months), dtype=float)

    n_seg, n_h = len(df), len(horizons)
    seg_idx = np.repeat(np.arange(n_seg), n_h)
    h_idx = np.tile(np.arange(n_h), n_seg)
    eval_x = (last_x[:, None] + horizons[None, :]).reshape(-1)

    y_fitted = _curve_at(fitted_coefs[seg_idx], eval_x)
    y_predicted = _curve_at(predicted_coefs[seg_idx], eval_x)

    return pd.DataFrame(
        {
            "segment_idx": seg_idx,
            "horizon_months": horizons[h_idx].astype(int),
            "x_months": eval_x,
            "y_fitted": y_fitted,
            "y_predicted": y_predicted,
            "abs_err": np.abs(y_predicted - y_fitted),
            "damaged_fitted": y_fitted >= cfg.damage_threshold,
            "damaged_predicted": y_predicted >= cfg.damage_threshold,
        }
    )


def aggregate_by_horizon(
    per_horizon: pd.DataFrame,
    cfg: EvalConfig = EvalConfig(),
) -> pd.DataFrame:
    """Aggregate per-(segment, horizon) rows into one row per horizon.

    Returns ``horizon_months``, ``n``, ``mae``, ``accuracy``, ``precision``,
    ``recall``, ``mean_fitted_damaged``, ``mean_predicted_damaged``.

    "Damaged" is determined by ``damage_threshold`` applied to the *fitted*
    curve (treated as ground truth) and to the predicted curve.
    """
    if per_horizon.empty:
        return pd.DataFrame()

    rows = []
    for horizon, sub in per_horizon.groupby("horizon_months", sort=True):
        fitted_dmg = sub["damaged_fitted"].to_numpy()
        pred_dmg = sub["damaged_predicted"].to_numpy()
        rows.append(
            {
                "horizon_months": int(horizon),
                "n": int(len(sub)),
                "mae": float(sub["abs_err"].mean()),
                "accuracy": float((sub["abs_err"] < cfg.tolerance).mean()),
                "precision": float(precision_score(fitted_dmg, pred_dmg, zero_division=0)),
                "recall": float(recall_score(fitted_dmg, pred_dmg, zero_division=0)),
                "mean_fitted_damaged": float(fitted_dmg.mean()),
                "mean_predicted_damaged": float(pred_dmg.mean()),
            }
        )
    return pd.DataFrame(rows)


def reproduce_test_split(
    df_inliers: pd.DataFrame,
    test_size: float = 0.2,
    random_state: int = 42,
) -> pd.DataFrame:
    """Re-derive the held-out test split that `fit_model` used.

    `train_test_split` is deterministic given the same input length, test_size
    and random_state, so the test rows are recoverable without persisting
    indices alongside the bundle.
    """
    from sklearn.model_selection import train_test_split

    idx = np.arange(len(df_inliers))
    _, test_idx = train_test_split(idx, test_size=test_size, random_state=random_state)
    return df_inliers.iloc[test_idx].reset_index(drop=True)


def evaluate_multitask_at_horizons(
    bundle: MultiTaskModelBundle,
    df: pd.DataFrame,
    cfg: EvalConfig = EvalConfig(),
) -> pd.DataFrame:
    """Per-kind analogue of `evaluate_at_horizons` for a multi-task bundle.

    For each segment and horizon, the predicted curve (from the multi-output
    regressor) is compared to the scipy-fitted curve for every damage kind in
    the bundle. Horizons are added to the segment's shared last observed
    x-value, so each row is a forecast lookahead from the most recent
    inspection.

    Columns: ``kind``, ``segment_idx``, ``horizon_months``, ``x_months``,
    ``y_fitted``, ``y_predicted``, ``abs_err``, ``damaged_fitted``,
    ``damaged_predicted``.
    """
    coef_names = ["p1", "p2"]
    fitted_cols = [f"{c}_{k}" for k in bundle.damage_kinds for c in coef_names]
    required = {"x_values", *fitted_cols}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(
            f"evaluate_multitask_at_horizons missing columns {sorted(missing)}. "
            "Pass the multitask features parquet with fitted coefficients."
        )

    predicted_coefs = predict_multitask_coefficients(bundle, df[list(bundle.spec.all_cols)])

    last_x = df["x_values"].apply(lambda xs: float(np.asarray(xs)[-1])).to_numpy()
    horizons = np.asarray(list(cfg.horizons_months), dtype=float)

    n_seg, n_h = len(df), len(horizons)
    seg_idx = np.repeat(np.arange(n_seg), n_h)
    h_idx = np.tile(np.arange(n_h), n_seg)
    eval_x = (last_x[:, None] + horizons[None, :]).reshape(-1)

    frames = []
    for kind in bundle.damage_kinds:
        fitted_coefs = df[[f"{c}_{kind}" for c in coef_names]].to_numpy()
        pred_coefs = predicted_coefs[kind]

        y_fitted = _curve_at(fitted_coefs[seg_idx], eval_x)
        y_predicted = _curve_at(pred_coefs[seg_idx], eval_x)

        frames.append(
            pd.DataFrame(
                {
                    "kind": kind,
                    "segment_idx": seg_idx,
                    "horizon_months": horizons[h_idx].astype(int),
                    "x_months": eval_x,
                    "y_fitted": y_fitted,
                    "y_predicted": y_predicted,
                    "abs_err": np.abs(y_predicted - y_fitted),
                    "damaged_fitted": y_fitted >= cfg.damage_threshold,
                    "damaged_predicted": y_predicted >= cfg.damage_threshold,
                }
            )
        )
    return pd.concat(frames, ignore_index=True)


def aggregate_multitask_by_horizon(
    per_horizon: pd.DataFrame,
    cfg: EvalConfig = EvalConfig(),
) -> pd.DataFrame:
    """Aggregate per-(kind, segment, horizon) rows into one row per (kind, horizon).

    Same metrics as `aggregate_by_horizon`, with a leading ``kind`` column.
    """
    if per_horizon.empty:
        return pd.DataFrame()

    frames = []
    for kind, sub in per_horizon.groupby("kind", sort=True):
        agg = aggregate_by_horizon(sub, cfg=cfg)
        agg.insert(0, "kind", kind)
        frames.append(agg)
    return pd.concat(frames, ignore_index=True)
