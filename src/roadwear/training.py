"""Fit the curve-coefficient regressor + the scaler/encoder it depends on."""

from dataclasses import dataclass
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.base import RegressorMixin
from sklearn.metrics import mean_squared_error
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from roadwear.curves import CURVE_MODE, require_2p
from roadwear.features import (
    FeatureSpec,
    build_feature_matrix,
    detect_intensity_cols,
    fit_scaler_encoder,
    make_feature_spec,
)
from roadwear.models import DEFAULT_MODEL, build_regressor


@dataclass
class ModelBundle:
    scaler: StandardScaler
    encoder: OneHotEncoder | None
    regressor: RegressorMixin
    spec: FeatureSpec
    # Provenance of the curve form. Only "2p" is supported; the field is kept
    # so bundles pickled before the 3p variant was removed still unpickle and
    # fail loudly in load() rather than silently.
    mode: str = CURVE_MODE
    # Whether filter_inliers(keep_flat=...) kept the flat modal-fit rows when
    # this bundle was trained. Evaluation must rebuild the inlier set with the
    # same setting, or reproduce_test_split returns a different (contaminated)
    # split. Bundles saved before this field existed unpickle without it —
    # read it via `getattr(bundle, "keep_flat", False)`.
    keep_flat: bool = False

    def save(self, path: str | Path) -> None:
        joblib.dump(self, Path(path))

    @classmethod
    def load(cls, path: str | Path) -> "ModelBundle":
        bundle = joblib.load(Path(path))
        require_2p(bundle.mode)
        return bundle


def _percentile_mask(series: pd.Series, threshold_pct: float = 4.0) -> pd.Series:
    lo = np.percentile(series, threshold_pct)
    hi = np.percentile(series, 100.0 - threshold_pct)
    return (series > lo) & (series < hi)


def _mode_mask(series: pd.Series, eps: float = 1e-3) -> pd.Series:
    return (series - series.mode()[0]).abs() > eps


def filter_inliers(
    df: pd.DataFrame,
    keep_flat: bool = False,
) -> pd.DataFrame:
    """Drop rows whose coefficients are at the modal value or in the outer percentile tails.

    The modal coefficients (p1 ≈ -1, p2 ≈ 0) are the flat "no damage ever
    developed" fits — roughly two thirds of all segments. ``keep_flat=True``
    restores those rows so the model also trains/evaluates on non-degrading
    segments; the percentile trim still applies to the non-flat rows only
    (the flat rows sit exactly on the lower p2 percentile, so trimming them
    would re-drop what the flag is meant to keep).

    Builds every sub-mask against the unfiltered `df` so the masks share an
    index, then ANDs them. The original implementation re-derived percentile
    masks against an already-filtered slice, which silently misaligned via
    pandas index-alignment.
    """
    cols = ["p1", "p2"]
    missing = [c for c in cols if c not in df.columns]
    if missing:
        raise ValueError(
            f"Features parquet is missing {missing}. "
            "Rebuild with: build_features.py --with-timeseries"
        )
    df = df.dropna(subset=cols).copy()

    not_modal = pd.Series(True, index=df.index)
    for col in cols:
        not_modal &= _mode_mask(df[col])
    trimmed = pd.Series(True, index=df.index)
    for col in cols:
        trimmed &= _percentile_mask(df[col])

    mask = not_modal & trimmed
    if keep_flat:
        mask |= ~not_modal
    return df[mask].reset_index(drop=True)


def fit_model(
    df_inliers: pd.DataFrame,
    spec: FeatureSpec | None = None,
    test_size: float = 0.2,
    random_state: int = 42,
    n_estimators: int = 100,
    model: str = DEFAULT_MODEL,
    feature_universe: pd.DataFrame | None = None,
    keep_flat: bool = False,
) -> tuple[ModelBundle, dict]:
    """Fit scaler + encoder + regressor on inlier coefficients.

    ``model`` selects the regressor by ``roadwear.models`` registry name
    (default ``random_forest``); ``n_estimators`` applies to the ensemble
    models and is ignored by the rest.

    ``feature_universe`` is the dataframe used to fit the scaler and encoder
    (i.e. the vocabulary of categorical levels and the value range for
    numerical scaling). Defaults to ``df_inliers``; pass a wider frame — the
    full features parquet, or ``pd.concat([features, reference])`` — so that
    categorical levels seen only outside the inlier set still get a column.
    Otherwise rows in the reference table whose categories the encoder never
    saw are silently coerced to all-zero one-hots, biasing predictions toward
    the training mean.

    ``keep_flat`` is provenance only — it records which ``filter_inliers``
    setting produced ``df_inliers`` so evaluation can rebuild the same set.

    Returns the bundle and a `{mse, r2}` metrics dict computed on a held-out split.
    """
    spec = spec or make_feature_spec(detect_intensity_cols(df_inliers))
    target_cols = ["p1", "p2"]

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

    regressor = build_regressor(model, random_state=random_state, n_estimators=n_estimators)
    regressor.fit(X_train, y_train)

    metrics = {
        "model": model,
        "mse": float(mean_squared_error(y_test, regressor.predict(X_test))),
        "r2": float(regressor.score(X_test, y_test)),
    }
    return ModelBundle(scaler, encoder, regressor, spec, CURVE_MODE, keep_flat), metrics
