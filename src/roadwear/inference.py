"""Predict per-segment damage forecasts at configurable horizons."""

from dataclasses import dataclass
from typing import Sequence

import numpy as np
import pandas as pd

from roadwear.constants import (
    DEFAULT_AS_OF_YEAR,
    DEFAULT_CLIP_MAX,
    DEFAULT_CLIP_MIN,
    DEFAULT_HORIZONS_MONTHS,
    DEFAULT_SCORE_DIVISOR,
)
from roadwear.curves import exp_decay_2p
from roadwear.features import build_feature_matrix
from roadwear.training import ModelBundle


@dataclass(frozen=True)
class InferenceConfig:
    as_of_year: int = DEFAULT_AS_OF_YEAR
    score_divisor: float = DEFAULT_SCORE_DIVISOR
    clip_min: int = DEFAULT_CLIP_MIN
    clip_max: int = DEFAULT_CLIP_MAX
    horizons_months: Sequence[int] = DEFAULT_HORIZONS_MONTHS


def predict_coefficients(bundle: ModelBundle, features_df: pd.DataFrame) -> np.ndarray:
    """Run the regressor on every row of `features_df`. Returns shape (N, 2|3)."""
    X = build_feature_matrix(features_df, bundle.scaler, bundle.encoder, bundle.spec)
    return bundle.regressor.predict(X)


def horizon_score(
    coefs: np.ndarray,
    months_since_maintenance: np.ndarray,
    horizon_months: int,
    cfg: InferenceConfig,
) -> np.ndarray:
    """Evaluate the curve at (months_since_maintenance + horizon), rescale, round, clip.

    The curve's ``x=0`` is the maintenance date itself, matching the convention
    used in ``create_timeseries_datasets``.
    """
    x = months_since_maintenance + horizon_months
    raw = exp_decay_2p(x, coefs[:, 0], coefs[:, 1])
    scaled = np.round(raw / cfg.score_divisor)
    return np.clip(scaled, cfg.clip_min, cfg.clip_max)


def predict_forecasts(
    bundle: ModelBundle,
    reference_df: pd.DataFrame,
    cfg: InferenceConfig = InferenceConfig(),
    id_col: str = "wegvakonderdeel_bgt_guid",
    maintenance_year_col: str = "wegvakonderdeel_jaar_laatste_onderhoud",
) -> pd.DataFrame:
    """For every road in `reference_df`, produce a row of {id, predicted_p*, *_year_prediction}."""
    df = reference_df.copy()
    df = df.drop_duplicates(subset=[id_col])
    df = df[df[id_col].notna()]
    df = df[df[maintenance_year_col].notna()]
    df = df[df[maintenance_year_col] != 0]
    df = df.reset_index(drop=True)

    coefs = predict_coefficients(bundle, df[list(bundle.spec.all_cols)])
    months_since = (cfg.as_of_year - df[maintenance_year_col].to_numpy()) * 12

    out = pd.DataFrame({id_col: df[id_col].to_numpy()})
    for j, name in enumerate(("p1", "p2", "p3")[: coefs.shape[1]]):
        out[f"predicted_{name}"] = coefs[:, j]
    for h_months in cfg.horizons_months:
        years = h_months // 12
        out[f"{years}_year_prediction"] = horizon_score(
            coefs, months_since, h_months, cfg
        )

    return out
