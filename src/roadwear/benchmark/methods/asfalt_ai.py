"""AsfaltAI, as the method under test: the curve model.

    macro factors  ->  random forest  ->  (p1, p2) per wegvak  ->  p1 + exp(p2*x)

This is the method the evaluation is about, and it is a different object from
the score model that currently ships. The distinction decides whether half the
briefing's output exists at all:

* The **score model** regresses the 0-3 damage score directly. It is bounded by
  its own training labels, and a tree ensemble cannot extrapolate past the ages
  it was trained on — measured, its output is byte-identical at age+100 and
  age+200 and tops out below the planning threshold for ~95% of segments. A
  planjaar read off it is undefined, at any horizon.
* The **curve model** regresses the two exponential coefficients. ``exp(p2*x)``
  grows without bound, so a wegvak with p2 > 0 crosses any threshold at a
  finite age by construction. There is no saturation to run into.

Two things this does that the production path does not:

* **It re-fits per fold.** A model that had seen a tested wegvak's later
  inspections would be scored on its own training data. Folds are grouped by
  road in ``panel``, so neighbouring wegvakken cannot leak either.
* **It curve-fits inside the fold.** The training table is built here, from the
  training folds' inspection histories, rather than read from a pre-built
  parquet — a parquet built over the whole record would carry the tested
  segments' later inspections into training through the fitted coefficients.

**Two methods come out of this module**, differing only in whether the curve
is re-anchored on the measured inspection at t0:

    AI0  p1, p2 straight from the forest        — what a wegvak with no
                                                  inspection would be given
    AI   p2 from the forest, p1 pinned so the   — the briefing's method
         curve passes through the t0 score

They are registered separately and scored on the same pairs, so the gap
between their rows is the measured value of one inspection point. It is the
same switch B1/B2 turn on the CROW side.

``keep_flat=True`` is not optional. Without it ``filter_inliers`` drops the
flat "no damage ever developed" fits — about two thirds of segments — and the
model, fit only on degrading roads, over-predicts damage across a whole
network. That is precisely the defect that produced the October 2026 delivery.
"""

import numpy as np
import pandas as pd

from roadwear.benchmark.methods import (
    MAX_PLAN_YEARS,
    PlanYear,
    plan_threshold,
    register,
)
from roadwear.benchmark.pairs import SEGMENT_COL, WEGTYPE_GROUP_COL
from roadwear.benchmark.panel import T0_AGE_YEARS, T0_DATE, T0_SCORE
from roadwear.constants import SCORE_SCALE_MAX
from roadwear.curves import exp_decay_3p, solve_shift
from roadwear.features import detect_intensity_cols
from roadwear.inference import predict_coefficients
from roadwear.schema import (
    ASSET_CATEGORICAL_COLS,
    INSPECTION_DATE_COL,
    MACRO_NUMERIC_COLS,
    MAINTENANCE_YEAR_COL,
    score_col,
)
from roadwear.timeseries import create_exponents_datasets, create_timeseries_datasets
from roadwear.training import fit_model

MONTHS_PER_YEAR = 12.0

# The 0-3 score is already numeric in the contract tables, so the severity
# mapping create_timeseries_datasets expects is the identity.
IDENTITY_SCORE_MAP = {float(v): v for v in range(int(SCORE_SCALE_MAX) + 1)}

P_LO, P_HI = 10, 90


class AsfaltAI:
    """One forest, two methods: with and without the t0 re-anchoring.

    ``calibrated`` is the only difference, and it is the same switch B1/B2
    turn: B1 is the population curve, B2 is that curve re-anchored on the one
    inspection the panel allows. AI0/AI are the forest's answer to the same
    question, so the two pairs are read side by side.
    """

    supports_scores = True
    available = True

    def __init__(
        self,
        code: str = "AI",
        name: str = "AI — AsfaltAI, gekalibreerd op t0",
        *,
        calibrated: bool = True,
        damage_kind: str = "rafeling",
        model: str = "random_forest",
        reanchor_splits: bool = True,
        split_on_drop: bool = True,
    ):
        self.code = code
        self.name = name
        self.calibrated = calibrated
        self.damage_kind = damage_kind
        self.model = model
        # The largest single effect measured on the gemeente source: without it
        # a post-maintenance sub-series is anchored 47-57 years before its first
        # reading, flattening the fit toward p2 = 0.
        self.reanchor_splits = reanchor_splits
        # A score drop is read as resurfacing and cuts the history in two. Read
        # instead as schouw noise it is a disagreement between inspectors, and
        # cutting on it fits two curves to one surface. Off, the history stays
        # whole and reanchor_splits has nothing to act on.
        self.split_on_drop = split_on_drop
        self._bundle = None

    # --- training ------------------------------------------------------------

    def _aux_cols(self, inspections: pd.DataFrame) -> dict[str, type]:
        intensity = detect_intensity_cols(inspections)
        return {
            **{c: float for c in MACRO_NUMERIC_COLS},
            **{c: float for c in intensity},
            **{c: str for c in ASSET_CATEGORICAL_COLS},
        }

    def fit(self, panel, train_segments: pd.DataFrame) -> None:
        """Curve-fit the training folds, then regress the coefficients."""
        label = score_col(self.damage_kind)
        insp = panel.inspections[
            panel.inspections[SEGMENT_COL].isin(train_segments[SEGMENT_COL])
        ].copy()

        series = create_timeseries_datasets(
            insp,
            col_of_interest=label,
            map_dict=IDENTITY_SCORE_MAP,
            date_col=INSPECTION_DATE_COL,
            maintenance_year_col=MAINTENANCE_YEAR_COL,
            aux_cols=self._aux_cols(insp),
            reanchor_splits=self.reanchor_splits,
            split_on_drop=self.split_on_drop,
        )
        fitted = create_exponents_datasets(series)
        fitted = fitted.dropna(subset=["p1", "p2"])
        if fitted.empty:
            raise ValueError("no curve fits in this fold — check the inspection history")

        self._bundle, _ = fit_model(
            fitted,
            model=self.model,
            # Widen the encoder vocabulary to the whole panel, so a categorical
            # level that happens to occur only in the held-out fold does not
            # become an all-zero one-hot and collapse toward the training mean.
            feature_universe=pd.concat(
                [fitted, panel.segments], ignore_index=True
            ),
            keep_flat=True,
        )

    # --- the forecast curve --------------------------------------------------

    def _curve(self, segments: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """The (p1, p2, p3) this variant forecasts with.

        The forest predicts p1 and p2 and nothing else; p3 is solved here, from
        the measured inspection, and is the only thing calibration moves.

        ``calibrated`` (AI): p3 shifts the curve along the AGE axis until it
        passes through the t0 observation — the surface's clock is reset, its
        shape is not. Shifting p1 instead, as this method did before, changes
        where the curve bottoms out, which is a claim about the surface rather
        than about its age, and drove p1 to -17 on old segments.

        Uncalibrated (AI0): p3 = 0, so the curve is exactly the forest's own
        two coefficients. That is what a wegvak with no inspection gets, and
        the gap between the two rows is what one measurement is worth.
        """
        if self._bundle is None:
            raise RuntimeError("AsfaltAI.fit must run before use")
        coefs = predict_coefficients(self._bundle, segments[list(self._bundle.spec.all_cols)])
        p1, p2 = coefs[:, 0], coefs[:, 1]
        if not self.calibrated:
            return p1, p2, np.zeros_like(p1)
        return p1, p2, self._shift(segments, p1, p2)

    @staticmethod
    def _shift(segments: pd.DataFrame, p1: np.ndarray, p2: np.ndarray) -> np.ndarray:
        """p3 that puts the curve through the anchoring inspection."""
        x0 = segments[T0_AGE_YEARS].to_numpy(dtype=float) * MONTHS_PER_YEAR
        return solve_shift(p1, p2, segments[T0_SCORE].to_numpy(dtype=float), x0)

    def scores(self, segments: pd.DataFrame, ages_years: np.ndarray) -> np.ndarray:
        p1, p2, p3 = self._curve(segments)
        x = np.asarray(ages_years, dtype=float) * MONTHS_PER_YEAR
        # The exponential is unbounded and the damage scale is not. Clipping
        # keeps the curve's ORDERING of segments, which is the signal, and
        # discards a magnitude the functional form cannot support.
        return np.clip(exp_decay_3p(x, p1, p2, p3), 0.0, SCORE_SCALE_MAX)

    # --- planjaar, solved rather than scanned --------------------------------

    @staticmethod
    def _crossing_years(
        p1: np.ndarray, p2: np.ndarray, p3: np.ndarray, threshold: np.ndarray
    ) -> np.ndarray:
        """Age in years at which p1 + exp(p2*(x + p3)) reaches ``threshold``.

        Analytic: x = ln(T - p1) / p2 - p3. No scan, so there is no horizon beyond
        which the answer silently becomes "never" — the only "never" cases are
        the real ones:

        * ``p2 <= 0``: the curve decays toward p1 and never rises to meet T.
        * ``T <= p1``: already at or over the threshold at the anchor.
        * the crossing lies past ``MAX_PLAN_YEARS``.
        """
        with np.errstate(divide="ignore", invalid="ignore"):
            months = np.log(threshold - p1) / p2 - p3
        years = months / MONTHS_PER_YEAR
        years = np.where(np.isfinite(years), years, np.nan)
        already = threshold <= p1
        years = np.where(already, 0.0, years)
        years = np.where((p2 <= 0) & ~already, np.nan, years)
        return np.where(years > MAX_PLAN_YEARS, np.nan, years)

    def planyear(self, segments: pd.DataFrame) -> PlanYear:
        p1, p2, p3 = self._curve(segments)
        thresholds = np.array(
            [plan_threshold(g) for g in segments[WEGTYPE_GROUP_COL]], dtype=float
        )
        t0_year = segments[T0_DATE].dt.year.to_numpy()
        age0 = segments[T0_AGE_YEARS].to_numpy(dtype=float)

        at_age = self._crossing_years(p1, p2, p3, thresholds)
        remaining = at_age - age0
        year = t0_year + np.maximum(remaining, 0.0)

        lo, hi = self._interval(segments, p1, thresholds, age0, t0_year)

        return PlanYear(year=year, lo=lo, hi=hi, no_end=np.isnan(at_age))

    def _interval(
        self,
        segments: pd.DataFrame,
        p1: np.ndarray,
        thresholds: np.ndarray,
        age0: np.ndarray,
        t0_year: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        """P10-P90 of the planjaar, from the forest's own spread over p2.

        Each tree votes a different p2, so each implies a different crossing
        age. This is the model's internal disagreement, not a calibrated
        predictive interval — the coverage metric is what decides whether it is
        worth anything.

        Trees whose curve never crosses stay NaN rather than being dropped:
        dropping them would make a wegvak most trees consider healthy look
        confidently due, which is the wrong direction to be wrong in.
        """
        bundle = self._bundle
        estimators = getattr(bundle.regressor, "estimators_", None)
        n = len(segments)
        if not estimators:
            return np.full(n, np.nan), np.full(n, np.nan)

        from roadwear.features import build_feature_matrix

        X = build_feature_matrix(
            segments[list(bundle.spec.all_cols)], bundle.scaler, bundle.encoder, bundle.spec
        )
        # Each tree votes its own p2, and p3 is solved FROM p2, so the shift is
        # recomputed per tree: reusing the point estimate's p3 would hold the
        # curve through t0 for one rate and let it miss for all the others.
        per_tree = np.vstack([est.predict(X)[:, 1] for est in estimators])
        crossings = np.vstack([
            self._crossing_years(
                p1,
                p2_row,
                self._shift(segments, p1, p2_row) if self.calibrated else np.zeros_like(p1),
                thresholds,
            )
            for p2_row in per_tree
        ])

        usable = ~np.isnan(crossings).all(axis=0)
        lo = np.full(n, np.nan)
        hi = np.full(n, np.nan)
        if usable.any():
            lo[usable] = np.nanpercentile(crossings[:, usable], P_LO, axis=0)
            hi[usable] = np.nanpercentile(crossings[:, usable], P_HI, axis=0)
        return (
            t0_year + np.maximum(lo - age0, 0.0),
            t0_year + np.maximum(hi - age0, 0.0),
        )


AI = register(AsfaltAI())
AI0 = register(
    AsfaltAI(
        "AI0",
        "AI0 — AsfaltAI, ongekalibreerd (curve uit het model)",
        calibrated=False,
    )
)

__all__ = ["AI", "AI0", "AsfaltAI"]
