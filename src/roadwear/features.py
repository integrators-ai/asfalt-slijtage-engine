"""Feature spec + scaler/encoder helpers used by both training and inference."""

from dataclasses import dataclass
from typing import Iterable

import numpy as np
import pandas as pd
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from roadwear.layers.intensity import FILERADAR_INTENSITY_COLS, LEGACY_INTENSITY_COLS


BASE_NUMERICAL_COLS: tuple[str, ...] = (
    "bgt_complexity",
    "ahn_min",
    "ahn_max",
    "ahn_diff",
)

CATEGORICAL_COLS: tuple[str, ...] = (
    "wegvakonderdeel_gebruiksfunctie",
    "wegvakonderdeel_verhardingssoort",
    "wegvakonderdeel_grondsoort",
    "wegvakonderdeel_verhardingstype",
)

_KNOWN_INTENSITY_COLS = set(LEGACY_INTENSITY_COLS) | set(FILERADAR_INTENSITY_COLS)


@dataclass(frozen=True)
class FeatureSpec:
    numerical: tuple[str, ...]
    categorical: tuple[str, ...] = CATEGORICAL_COLS

    @property
    def all_cols(self) -> tuple[str, ...]:
        return self.numerical + self.categorical


def make_feature_spec(intensity_cols: Iterable[str]) -> FeatureSpec:
    """Build a spec from the base numerics + whichever intensity columns are in use."""
    return FeatureSpec(numerical=BASE_NUMERICAL_COLS + tuple(intensity_cols))


def detect_intensity_cols(df: pd.DataFrame) -> tuple[str, ...]:
    """Pick out the intensity columns present in ``df`` (legacy or fileradar).

    Raises if both sets are present (a likely sign of cross-source contamination)
    or if neither is.
    """
    present = tuple(c for c in df.columns if c in _KNOWN_INTENSITY_COLS)
    has_legacy = any(c in LEGACY_INTENSITY_COLS for c in present)
    has_fileradar = any(c in FILERADAR_INTENSITY_COLS for c in present)
    if has_legacy and has_fileradar:
        raise ValueError(
            "Both legacy and fileradar intensity columns are present — "
            "two sources have been merged into one dataframe."
        )
    if not present:
        raise ValueError(
            "No intensity columns found. Expected one of: "
            f"{sorted(_KNOWN_INTENSITY_COLS)}"
        )
    return present


def fit_scaler_encoder(
    df: pd.DataFrame, spec: FeatureSpec
) -> tuple[StandardScaler, OneHotEncoder | None]:
    """Fit a scaler over ``spec.numerical`` and (optionally) a one-hot encoder over
    ``spec.categorical``. Returns ``encoder=None`` when the spec has no categorical
    columns — `OneHotEncoder` rejects 0-feature input.
    """
    scaler = StandardScaler().fit(df[list(spec.numerical)].to_numpy())
    if not spec.categorical:
        return scaler, None
    cat = df[list(spec.categorical)].astype(str).to_numpy()
    encoder = OneHotEncoder(drop="first", handle_unknown="ignore", sparse_output=False).fit(cat)
    return scaler, encoder


def build_feature_matrix(
    df: pd.DataFrame,
    scaler: StandardScaler,
    encoder: OneHotEncoder | None,
    spec: FeatureSpec,
) -> np.ndarray:
    """Apply a fitted scaler+encoder to `df`. Rows in row-order of `df`."""
    num = scaler.transform(df[list(spec.numerical)].to_numpy())
    if encoder is None:
        return num
    cat = encoder.transform(df[list(spec.categorical)].astype(str).to_numpy())
    return np.hstack([num, cat])
