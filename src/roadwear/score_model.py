"""Direct damage-score regressor: segment features + road age -> damage score 0-3.

The curve pipeline (``training.py``) regresses onto exponential-decay
coefficients fitted per segment, which needs an inspection *history*. This
module skips the curve entirely and regresses the observed score at a single
point in time, with the road's age as an input feature. That makes it trainable
on any source with one inspection per segment — notably the Gemeente Utrecht
export, which has exactly one 2025 survey and therefore cannot be curve-fitted.

Training data comes from exploding an existing timeseries features parquet back
into one row per inspection: ``x_values``/``y_values_<kind>`` are already
(age_months, score) pairs, so no re-read of the 8 GB BGT GML is needed.
"""

from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import joblib
import numpy as np
import pandas as pd
from sklearn.base import RegressorMixin
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import GroupKFold, GroupShuffleSplit, cross_val_predict
from sklearn.multioutput import MultiOutputRegressor
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from roadwear.features import (
    CATEGORICAL_COLS,
    FeatureSpec,
    build_feature_matrix,
    detect_intensity_cols,
    fit_scaler_encoder,
    make_feature_spec,
)
from roadwear.models import DEFAULT_MODEL, build_regressor

# Re-exported from the contract so existing `from roadwear.score_model import
# AGE_COL` imports keep working. roadwear.schema is the one definition.
from roadwear.schema import AGE_COL, ID_COL, SCORE_COL  # noqa: F401

# Lower clip for predictions. The upper clip is NOT a constant: the province
# omvang scale runs 0-3 but the native CROW ordinal runs 0-4, so it is taken
# from the training label's observed maximum and stored on the bundle. Hardcoding
# 3.0 silently truncated every prediction for the worst CROW level.
SCORE_MIN = 0.0


@dataclass
class ScoreModelBundle:
    scaler: StandardScaler
    encoder: OneHotEncoder | None
    regressor: RegressorMixin
    spec: FeatureSpec
    damage_kind: str
    clip_max: float = 3.0

    def save(self, path: str | Path) -> None:
        joblib.dump(self, Path(path))

    @classmethod
    def load(cls, path: str | Path) -> "ScoreModelBundle":
        return joblib.load(Path(path))


def make_score_spec(
    intensity_cols: Sequence[str], use_categoricals: bool = True
) -> FeatureSpec:
    """Curve-model feature spec plus road age as a numeric input.

    ``use_categoricals=False`` drops the IMBOR code columns. Use it whenever the
    model will be applied to a network that does not speak the training
    network's attribute vocabulary (e.g. a province-trained model applied to
    gemeente data). Measured on a held-out province split, rafeling:

        full model, unseen province segments        rho +0.678
        same model, categoricals blanked at test    rho +0.285   <- transfer case
        retrained without categoricals              rho +0.614

    Keeping the columns and letting OneHotEncoder(handle_unknown="ignore") zero
    them is far worse than never having them: the trees route through splits the
    foreign rows cannot satisfy and land in the wrong leaves. Dropping them up
    front costs ~0.06 rho and removes the failure mode.
    """
    base = make_feature_spec(intensity_cols)
    return FeatureSpec(
        numerical=base.numerical + (AGE_COL,),
        categorical=CATEGORICAL_COLS if use_categoricals else (),
    )


def explode_timeseries(
    df: pd.DataFrame,
    damage_kind: str,
    drop_anchor: bool = True,
) -> pd.DataFrame:
    """One row per inspection: (age_months, damage_score) + the segment's features.

    ``x_values``/``y_values_<kind>`` hold the per-segment series. Element 0 is
    the synthetic "zero damage at the maintenance date" anchor that
    ``create_timeseries_datasets`` prepends — it is a modelling assumption, not
    an observation, so ``drop_anchor`` removes it by default. Keeping it would
    make a third of the training rows an identical constant.

    Accepts both the single-task (``y_values``) and multitask
    (``y_values_<kind>``) column layouts.
    """
    y_col = f"y_values_{damage_kind}"
    if y_col not in df.columns:
        if "y_values" not in df.columns:
            raise ValueError(
                f"Neither {y_col!r} nor 'y_values' in the features parquet. "
                f"Available: {sorted(c for c in df.columns if c.startswith('y_values'))}"
            )
        y_col = "y_values"

    keep = [c for c in df.columns if not c.startswith(("x_values", "y_values"))]
    out = df[keep].copy()
    out[AGE_COL] = df["x_values"].map(lambda v: np.asarray(v, dtype=float))
    out[SCORE_COL] = df[y_col].map(lambda v: np.asarray(v, dtype=float))

    if drop_anchor:
        out[AGE_COL] = out[AGE_COL].map(lambda a: a[1:])
        out[SCORE_COL] = out[SCORE_COL].map(lambda a: a[1:])

    out = out.explode([AGE_COL, SCORE_COL], ignore_index=True)
    out = out.dropna(subset=[AGE_COL, SCORE_COL])
    out[AGE_COL] = out[AGE_COL].astype(float)
    out[SCORE_COL] = out[SCORE_COL].astype(float)
    return out


def _build_single_output(name: str, random_state: int, n_estimators: int) -> RegressorMixin:
    """Registry estimator, unwrapped from MultiOutputRegressor.

    The registry wraps the boosting models for the curve pipeline's (p1, p2)
    multi-output target. This model has a single output, which
    MultiOutputRegressor rejects, so the inner estimator is used directly.
    """
    est = build_regressor(name, random_state=random_state, n_estimators=n_estimators)
    return est.estimator if isinstance(est, MultiOutputRegressor) else est


def _prepare(df: pd.DataFrame, spec: FeatureSpec) -> pd.DataFrame:
    out = df[list(spec.all_cols)].copy()
    out[list(spec.categorical)] = out[list(spec.categorical)].astype(str)
    return out


def fit_score_model(
    df: pd.DataFrame,
    damage_kind: str,
    spec: FeatureSpec | None = None,
    test_size: float = 0.2,
    random_state: int = 42,
    n_estimators: int = 100,
    model: str = DEFAULT_MODEL,
    use_categoricals: bool = True,
) -> tuple[ScoreModelBundle, dict]:
    """Fit features+age -> score, held out by *segment* so no guid spans the split.

    A plain row-wise split would leak: the same segment contributes several
    inspections, and a tree can memorise a segment from its train rows and
    recall it at test time. Grouping by ``ID_COL`` measures generalisation to
    unseen roads, which is what the gemeente application needs.
    """
    spec = spec or make_score_spec(detect_intensity_cols(df), use_categoricals)
    X_df = _prepare(df, spec)
    y = df[SCORE_COL].to_numpy()
    groups = df[ID_COL].to_numpy()

    splitter = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=random_state)
    train_idx, test_idx = next(splitter.split(X_df, y, groups))

    scaler, encoder = fit_scaler_encoder(X_df, spec)
    X_train = build_feature_matrix(X_df.iloc[train_idx], scaler, encoder, spec)
    X_test = build_feature_matrix(X_df.iloc[test_idx], scaler, encoder, spec)

    regressor = _build_single_output(model, random_state, n_estimators)
    regressor.fit(X_train, y[train_idx])
    clip_max = float(np.nanmax(y))
    pred = np.clip(regressor.predict(X_test), SCORE_MIN, clip_max)

    # Age alone, same split — the baseline any extra feature has to beat.
    age_only = _build_single_output(model, random_state, n_estimators)
    age = X_df[[AGE_COL]].to_numpy()
    age_only.fit(age[train_idx], y[train_idx])
    age_pred = np.clip(age_only.predict(age[test_idx]), SCORE_MIN, clip_max)

    from scipy.stats import spearmanr

    metrics = {
        "model": model,
        "damage_kind": damage_kind,
        "n_train": int(len(train_idx)),
        "n_test": int(len(test_idx)),
        "n_segments_test": int(len(np.unique(groups[test_idx]))),
        "mae": float(mean_absolute_error(y[test_idx], pred)),
        "spearman": float(spearmanr(y[test_idx], pred).statistic),
        "clip_max": clip_max,
        "accuracy_rounded": float((np.round(pred) == y[test_idx]).mean()),
        "baseline_age_mae": float(mean_absolute_error(y[test_idx], age_pred)),
        "baseline_age_spearman": float(spearmanr(y[test_idx], age_pred).statistic),
        "baseline_mean_mae": float(
            mean_absolute_error(y[test_idx], np.full(len(test_idx), y[train_idx].mean()))
        ),
    }
    return ScoreModelBundle(scaler, encoder, regressor, spec, damage_kind, clip_max), metrics


def oof_predictions(
    df: pd.DataFrame,
    spec: FeatureSpec,
    model: str = DEFAULT_MODEL,
    n_splits: int = 5,
    random_state: int = 42,
    n_estimators: int = 100,
) -> np.ndarray:
    """Out-of-fold predictions: every row scored by a model that never saw it.

    Scoring the training table with the fitted model gives in-sample numbers
    (rho +0.79 on gemeente, against +0.34 held out) — useless as a performance
    claim and misleading as a per-segment deliverable. GroupKFold on the segment
    id keeps all of a segment's inspections in the same fold.
    """
    X_df = _prepare(df, spec)
    scaler, encoder = fit_scaler_encoder(X_df, spec)
    X = build_feature_matrix(X_df, scaler, encoder, spec)
    estimator = _build_single_output(model, random_state, n_estimators)
    pred = cross_val_predict(
        estimator, X, df[SCORE_COL].to_numpy(),
        groups=df[ID_COL].to_numpy(), cv=GroupKFold(n_splits=n_splits),
    )
    return np.clip(pred, SCORE_MIN, float(np.nanmax(df[SCORE_COL].to_numpy())))


def predict_scores(bundle: ScoreModelBundle, df: pd.DataFrame) -> np.ndarray:
    """Predict the damage score for every row of ``df`` (needs AGE_COL present)."""
    X = build_feature_matrix(_prepare(df, bundle.spec), bundle.scaler, bundle.encoder, bundle.spec)
    return np.clip(bundle.regressor.predict(X), SCORE_MIN, bundle.clip_max)
