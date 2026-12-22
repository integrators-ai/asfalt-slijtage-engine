"""Multi-task variant: one RF predicting (p1, p2) for D damage kinds at once.

Targets are ``p1_<kind>, p2_<kind>[, p3_<kind>]`` stacked into a single
multi-output regressor. sklearn's RandomForestRegressor splits on summed MSE
across all outputs, which is fair here because every damage kind shares the
same 0–3 severity scale and so the (p1, p2) targets are on comparable ranges.

NaN handling for the inspection table is done upstream in
``create_multitask_timeseries_datasets``: rows where the *primary* kind is NaN
are dropped; other kinds' NaNs are imputed as 0.
"""

from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import joblib
import numpy as np
import pandas as pd
from sklearn.base import RegressorMixin
from sklearn.metrics import mean_squared_error
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from roadwear.constants import (
    DEFAULT_AS_OF_YEAR,
    DEFAULT_CLIP_MAX,
    DEFAULT_CLIP_MIN,
    DEFAULT_HORIZONS_MONTHS,
    DEFAULT_SCORE_DIVISOR,
)
from roadwear.curves import CURVE_MODE, exp_decay_2p, require_2p
from roadwear.features import (
    FeatureSpec,
    build_feature_matrix,
    detect_intensity_cols,
    fit_scaler_encoder,
    make_feature_spec,
)
from roadwear.models import DEFAULT_MODEL, build_regressor


def _coef_cols(damage_kinds: Sequence[str]) -> list[str]:
    out: list[str] = []
    for k in damage_kinds:
        out.extend([f"p1_{k}", f"p2_{k}"])
    return out


@dataclass
class MultiTaskModelBundle:
    scaler: StandardScaler
    encoder: OneHotEncoder | None
    regressor: RegressorMixin
    spec: FeatureSpec
    damage_kinds: tuple[str, ...]
    # Provenance of the curve form; see ModelBundle.mode in training.py.
    mode: str = CURVE_MODE

    @property
    def n_params(self) -> int:
        return 2

    @property
    def coef_cols(self) -> list[str]:
        return _coef_cols(self.damage_kinds)

    def save(self, path: str | Path) -> None:
        joblib.dump(self, Path(path))

    @classmethod
    def load(cls, path: str | Path) -> "MultiTaskModelBundle":
        bundle = joblib.load(Path(path))
        require_2p(bundle.mode)
        return bundle


def _percentile_mask(series: pd.Series, threshold_pct: float = 4.0) -> pd.Series:
    lo = np.percentile(series, threshold_pct)
    hi = np.percentile(series, 100.0 - threshold_pct)
    return (series > lo) & (series < hi)


def _mode_mask(series: pd.Series, eps: float = 1e-3) -> pd.Series:
    return (series - series.mode()[0]).abs() > eps


def filter_multitask_inliers(
    df: pd.DataFrame,
    damage_kinds: Sequence[str],
    primary_kind: str | None = None,
) -> pd.DataFrame:
    """Drop rows with NaN coefficients; outlier-filter using only the primary kind.

    Filtering on the primary keeps segments where secondary damage kinds are
    flat-near-zero (the typical case for dwarsonvlakheid/oneffenheden/
    randschade) — those should still be modeled, not discarded.
    """
    primary_kind = primary_kind or damage_kinds[0]
    if primary_kind not in damage_kinds:
        raise ValueError(f"primary_kind={primary_kind!r} not in damage_kinds={list(damage_kinds)}")

    cols = _coef_cols(damage_kinds)
    missing = [c for c in cols if c not in df.columns]
    if missing:
        raise ValueError(
            f"Features parquet missing {missing} for damage_kinds={list(damage_kinds)}. "
            "Rebuild via build_features_multitask.py."
        )
    df = df.dropna(subset=cols).copy()

    primary_cols = [f"p1_{primary_kind}", f"p2_{primary_kind}"]

    mask = pd.Series(True, index=df.index)
    for col in primary_cols:
        mask &= _mode_mask(df[col])
    for col in primary_cols:
        mask &= _percentile_mask(df[col])
    return df[mask].reset_index(drop=True)


def fit_multitask_model(
    df_inliers: pd.DataFrame,
    damage_kinds: Sequence[str],
    spec: FeatureSpec | None = None,
    test_size: float = 0.2,
    random_state: int = 42,
    n_estimators: int = 100,
    model: str = DEFAULT_MODEL,
    feature_universe: pd.DataFrame | None = None,
) -> tuple[MultiTaskModelBundle, dict]:
    """Fit a multi-output regressor on (p1, p2) stacked across damage_kinds.

    ``model`` selects the regressor by ``roadwear.models`` registry name
    (default ``random_forest``); ``n_estimators`` applies to the ensemble
    models and is ignored by the rest.

    Returns the bundle plus a metrics dict containing summed ``mse``, ``r2``,
    and ``per_target_mse`` so per-kind quality is visible.
    """
    spec = spec or make_feature_spec(detect_intensity_cols(df_inliers))
    target_cols = _coef_cols(damage_kinds)
    # Output-column group per damage kind: (p1, p2) live in consecutive
    # columns, so kind i owns columns [i*n_params, (i+1)*n_params). Only the
    # multitask_mlp consumes this (one branch per group); other models ignore it.
    n_params = 2
    task_cols = [list(range(i * n_params, (i + 1) * n_params)) for i in range(len(damage_kinds))]

    features_df = df_inliers[list(spec.all_cols)].copy()
    features_df[list(spec.categorical)] = features_df[list(spec.categorical)].astype(str)
    y = df_inliers[target_cols].to_numpy()

    if feature_universe is None:
        universe_df = features_df
    else:
        universe_df = feature_universe[list(spec.all_cols)].copy()
        universe_df[list(spec.categorical)] = universe_df[list(spec.categorical)].astype(str)

    scaler, encoder = fit_scaler_encoder(universe_df, spec)

    train_df, test_df, y_train, y_test = train_test_split(
        features_df, y, test_size=test_size, random_state=random_state
    )
    X_train = build_feature_matrix(train_df, scaler, encoder, spec)
    X_test = build_feature_matrix(test_df, scaler, encoder, spec)

    regressor = build_regressor(
        model, random_state=random_state, n_estimators=n_estimators, task_cols=task_cols
    )
    regressor.fit(X_train, y_train)

    y_pred = regressor.predict(X_test)
    per_target = ((y_pred - y_test) ** 2).mean(axis=0).tolist()
    metrics = {
        "model": model,
        "mse": float(mean_squared_error(y_test, y_pred)),
        "r2": float(regressor.score(X_test, y_test)),
        "per_target_mse": dict(zip(target_cols, per_target)),
    }
    return (
        MultiTaskModelBundle(
            scaler=scaler,
            encoder=encoder,
            regressor=regressor,
            spec=spec,
            damage_kinds=tuple(damage_kinds),
            mode=CURVE_MODE,
        ),
        metrics,
    )


def predict_multitask_coefficients(
    bundle: MultiTaskModelBundle, features_df: pd.DataFrame
) -> dict[str, np.ndarray]:
    """Returns {kind: (N, n_params)} — one coefficient block per damage kind."""
    X = build_feature_matrix(features_df, bundle.scaler, bundle.encoder, bundle.spec)
    raw = bundle.regressor.predict(X)
    p = bundle.n_params
    return {k: raw[:, i * p : (i + 1) * p] for i, k in enumerate(bundle.damage_kinds)}


def _horizon_score(
    coefs: np.ndarray,
    months_since: np.ndarray,
    horizon: int,
    score_divisor: float,
    clip_min: int,
    clip_max: int,
) -> np.ndarray:
    x = months_since + horizon
    raw = exp_decay_2p(x, coefs[:, 0], coefs[:, 1])
    scaled = np.round(raw / score_divisor)
    return np.clip(scaled, clip_min, clip_max)


def predict_multitask_forecasts(
    bundle: MultiTaskModelBundle,
    reference_df: pd.DataFrame,
    as_of_year: int = DEFAULT_AS_OF_YEAR,
    score_divisor: float = DEFAULT_SCORE_DIVISOR,
    clip_min: int = DEFAULT_CLIP_MIN,
    clip_max: int = DEFAULT_CLIP_MAX,
    horizons_months: Sequence[int] = DEFAULT_HORIZONS_MONTHS,
    id_col: str = "wegvakonderdeel_bgt_guid",
    maintenance_year_col: str = "wegvakonderdeel_jaar_laatste_onderhoud",
) -> pd.DataFrame:
    """Per-segment forecast row with ``<kind>_<years>_year_prediction`` columns."""
    df = reference_df.copy()
    df = df.drop_duplicates(subset=[id_col])
    df = df[df[id_col].notna()]
    df = df[df[maintenance_year_col].notna()]
    df = df[df[maintenance_year_col] != 0]
    df = df.reset_index(drop=True)

    coefs_per_kind = predict_multitask_coefficients(bundle, df[list(bundle.spec.all_cols)])
    months_since = (as_of_year - df[maintenance_year_col].to_numpy()) * 12

    out = pd.DataFrame({id_col: df[id_col].to_numpy()})
    for kind, coefs in coefs_per_kind.items():
        for j, name in enumerate(("p1", "p2")[: coefs.shape[1]]):
            out[f"predicted_{name}_{kind}"] = coefs[:, j]
        for h in horizons_months:
            years = h // 12
            out[f"{kind}_{years}_year_prediction"] = _horizon_score(
                coefs, months_since, h, score_divisor, clip_min, clip_max
            )
    return out


__all__ = [
    "MultiTaskModelBundle",
    "filter_multitask_inliers",
    "fit_multitask_model",
    "predict_multitask_coefficients",
    "predict_multitask_forecasts",
]
