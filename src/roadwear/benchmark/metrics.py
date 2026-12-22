"""The nine benchmark metrics, plus the B3 interval metrics and the uncertainty.

Every function here is pure arithmetic over the pair frame defined in
``pairs.py``. Nothing loads data, fits a model or knows which client it is
looking at — a metric that needed more than the pair frame would be a metric a
reviewer could not re-derive from ``pairs.parquet``.

Two things in here are easy to get silently wrong, and both would change a
published number rather than crash:

* **Censoring.** A wegvak that never reached the threshold inside the test
  period is not a wegvak with a late event; it is a wegvak with an unknown
  event. Dropping those rows biases every ranking metric towards methods that
  predict early. ``c_index`` and the interval metrics treat them as
  right-censored, which costs a few lines and is the difference between a
  defensible c-index and a flattering one.
* **Weighting.** Reliability metrics (trefkans, R2, MAE) answer "how often is
  the method right", so every toetsinspectie counts once. Area and budget
  metrics (delta planjaar) answer "how many m2 does this move", so they are
  m2-weighted. Reporting one as the other inflates or deflates the figure by
  whatever the area distribution happens to be. Functions that can be read
  both ways take ``weights`` and are called twice by ``aggregate.py``.

Reading decisions this module had to make, because the pair frame does not
state them outright:

* ``hit_time_years`` is an age on the curve's own axis, so it is compared
  against ``horizon_years`` (= test_year - t0_year), not against a calendar
  year.
* The pair frame carries no observed event-time column. The truth used by the
  ranking and interval metrics is read off the toetsinspecties instead: the
  earliest horizon at which ``censored`` is False, and otherwise the latest
  horizon the wegvak survived, flagged as censored.
* The pair frame carries no score-band columns, only ``planyear_lo/hi``. The
  80% interval metrics are therefore evaluated on the planjaar axis.
"""

from dataclasses import dataclass
from typing import Callable, NamedTuple

import numpy as np
import pandas as pd
from scipy import stats

from roadwear.benchmark.pairs import (
    AREA_COL,
    CENSORED_COL,
    DEKLAAGTYPE_COL,
    DEKLAAG_GROUP_COL,
    HIT_TIME_COL,
    HIT_TOLERANCE_YEARS,
    HORIZON_COL,
    INTERVAL_SCORE_ALPHA,
    NO_END_COL,
    OBSERVED_CLASS_COL,
    OBSERVED_SCORE_COL,
    PLANYEAR_COL,
    PLANYEAR_HI_COL,
    PLANYEAR_LO_COL,
    PREDICTED_SCORE_COL,
    ROAD_COL,
    SEGMENT_COL,
    T0_YEAR_COL,
    TEST_YEAR_COL,
    WEGTYPE_GROUP_COL,
    ZERO_SCORE_CEILING,
    bucket_for,
)
from roadwear.schema import (
    AGE_COL,
    ID_COL,
    INSPECTION_YEAR_COL,
    MAINTENANCE_YEAR_COL,
    score_col,
)

# Age classes for the within-mixture R2. Two years is the briefing's grain:
# narrower and most (deklaagtype, age) cells fall under any sane min_n.
AGE_CLASS_WIDTH_YEARS = 2.0

# The AI interval is published as an 80% band (P10..P90), so coverage is only
# interpretable next to the distance from 0.80 — 0.95 is as wrong as 0.65.
COVERAGE_TARGET = 0.80

# A ">5 jaar" answer from the CROW matrix has no upper bound, so its width is
# undefined. Scoring it as zero-width would make the vaguest possible answer
# the sharpest one, so it is charged the width of the widest finite bucket.
OPEN_INTERVAL_WIDTH_YEARS = 5.0

# The B3 matrix buckets, built from the pair frame's horizon buckets so the
# two cannot drift apart. "1" and "2" are one planning class in the matrix.
_PLAN_CLASS_BY_BUCKET = {"1": "1-2", "2": "1-2", "3-5": "3-5", ">5": ">5"}
PLAN_CLASSES: tuple[str, ...] = ("1-2", "3-5", ">5")

# The CROW cell: everything the matrix keys on. A matrix method returns one
# answer per cell, which is why c_index_within_cell pins it at 0.5.
CROW_CELL_COLS: tuple[str, ...] = (
    DEKLAAG_GROUP_COL,
    WEGTYPE_GROUP_COL,
    OBSERVED_CLASS_COL,
)


# --- small shared helpers ----------------------------------------------------


def _weights(df: pd.DataFrame, weights: np.ndarray | None) -> np.ndarray:
    """Positional weights for ``df``'s rows; ones when unweighted."""
    if weights is None:
        return np.ones(len(df), dtype=float)
    w = np.asarray(weights, dtype=float)
    if len(w) != len(df):
        raise ValueError(
            f"weights has {len(w)} entries for {len(df)} rows. Weights are "
            "positional on the frame as passed, not index-aligned."
        )
    return w


def _wmean(values: np.ndarray, weights: np.ndarray) -> float:
    total = float(np.sum(weights))
    if total <= 0 or len(values) == 0:
        return float("nan")
    return float(np.sum(values * weights) / total)


def _weighted_quantile(values: np.ndarray, weights: np.ndarray, q: float) -> float:
    """Weighted quantile, by linear interpolation of the midpoint CDF.

    numpy has no weighted percentile and ``np.percentile`` on a repeated array
    would mean materialising m2 as counts, which is both wrong for fractional
    areas and large.
    """
    v = np.asarray(values, dtype=float)
    w = np.asarray(weights, dtype=float)
    if len(v) == 0 or np.sum(w) <= 0:
        return float("nan")
    order = np.argsort(v)
    v, w = v[order], w[order]
    cdf = (np.cumsum(w) - 0.5 * w) / np.sum(w)
    return float(np.interp(q, cdf, v))


def _score_mask(df: pd.DataFrame) -> np.ndarray:
    """Rows the score metrics may use.

    A method with no score curve (B3) has a null ``predicted_score``. Those
    rows are excluded rather than counted as misses: B3 is not wrong about the
    score, it declines to answer, and scoring a non-answer as a miss would make
    trefkans a measure of which methods emit curves.
    """
    return (
        df[PREDICTED_SCORE_COL].notna() & df[OBSERVED_SCORE_COL].notna()
    ).to_numpy()


# --- 1-5: score-level reliability --------------------------------------------


def hit_flags(df: pd.DataFrame) -> pd.Series:
    """Per-row hit/miss as 1.0/0.0, NaN where the method has no score curve.

    The briefing's definition: take the observed score s at test date d, find
    t* where the curve reaches s, and call it a hit when |t* - d| is inside the
    tolerance. Both are on the curve's age axis, so d is ``horizon_years``.

    The zero-score branch is a different test, not a special tolerance. There
    is no t* for "the curve reached 0" — every curve starts there — so upstream
    sets ``hit_time_years`` to NaN and puts the curve value at d into
    ``predicted_score``; a hit is then the curve still being below the ceiling.
    """
    mask = _score_mask(df)
    observed = df[OBSERVED_SCORE_COL].to_numpy(dtype=float)
    predicted = df[PREDICTED_SCORE_COL].to_numpy(dtype=float)
    # NaN t* (the curve never reaches s) compares False, i.e. a miss, which is
    # the intended reading for a non-zero observed score.
    error = np.abs(
        df[HIT_TIME_COL].to_numpy(dtype=float) - df[HORIZON_COL].to_numpy(dtype=float)
    )
    hit = np.where(
        observed == 0,
        predicted < ZERO_SCORE_CEILING,
        error < HIT_TOLERANCE_YEARS,
    )
    return pd.Series(np.where(mask, hit.astype(float), np.nan), index=df.index)


def trefkans(df: pd.DataFrame, weights: np.ndarray | None = None) -> float:
    """Share of toetsinspecties the method hits. Read next to ``noise_floor``."""
    mask = _score_mask(df)
    flags = hit_flags(df).to_numpy(dtype=float)[mask]
    return _wmean(flags, _weights(df, weights)[mask])


def r_squared(df: pd.DataFrame, weights: np.ndarray | None = None) -> float:
    """1 - SSE/SST on predicted vs observed score, SST around the subset mean."""
    mask = _score_mask(df)
    observed = df[OBSERVED_SCORE_COL].to_numpy(dtype=float)[mask]
    predicted = df[PREDICTED_SCORE_COL].to_numpy(dtype=float)[mask]
    w = _weights(df, weights)[mask]
    if len(observed) == 0 or np.sum(w) <= 0:
        return float("nan")

    baseline = np.full_like(observed, _wmean(observed, w))
    return _r2_against(observed, predicted, baseline, w)


def _r2_against(
    observed: np.ndarray,
    predicted: np.ndarray,
    baseline: np.ndarray,
    weights: np.ndarray,
) -> float:
    sse = float(np.sum(weights * (observed - predicted) ** 2))
    sst = float(np.sum(weights * (observed - baseline) ** 2))
    if sst <= 0:
        # Nothing to explain: every observation equals the baseline.
        return float("nan")
    return 1.0 - sse / sst


def age_class(age_years: np.ndarray, width: float = AGE_CLASS_WIDTH_YEARS) -> np.ndarray:
    """Index of the age class an age falls in. NaN ages stay NaN."""
    age = np.asarray(age_years, dtype=float)
    return np.floor(age / width)


def r_squared_within_mixture(
    df: pd.DataFrame,
    age_years: np.ndarray,
    weights: np.ndarray | None = None,
    width: float = AGE_CLASS_WIDTH_YEARS,
) -> float:
    """R2 against the mean observed score per (deklaagtype, age class).

    This is the metric that decides whether AsfaltAI is worth anything. The
    plain R2 rewards a method for knowing that old zoab is worse than young
    zoab, which is exactly what the mixture-and-age baseline already knows.
    Here that knowledge is removed from the baseline, so only the spread
    *within* a mixture and age class is left to explain.

    B1 scores ~0 here by construction: it hands every wegvak of the same
    mixture and age the same curve, so its prediction is constant within each
    cell and it cannot beat the cell mean except by luck in where the constant
    sits. A positive number here is the per-wegvak signal, and nothing else.

    ``age_years`` is supplied by the caller, positionally aligned with ``df``.
    The pair frame has no age column — ``test_year - t0_year`` is the length of
    the prediction horizon, not the age of the surface, because t0 need not be
    the last maintenance year.
    """
    mask = _score_mask(df)
    sub = df.loc[mask]
    observed = sub[OBSERVED_SCORE_COL].to_numpy(dtype=float)
    predicted = sub[PREDICTED_SCORE_COL].to_numpy(dtype=float)
    w = _weights(df, weights)[mask]
    if len(observed) == 0 or np.sum(w) <= 0:
        return float("nan")

    cell = pd.MultiIndex.from_arrays([
        sub[DEKLAAGTYPE_COL].to_numpy(),
        age_class(np.asarray(age_years, dtype=float)[mask], width),
    ])
    frame = pd.DataFrame({"y": observed, "w": w}, index=cell)
    totals = frame.groupby(level=[0, 1])[["w"]].sum()
    sums = frame.assign(yw=frame["y"] * frame["w"]).groupby(level=[0, 1])[["yw"]].sum()
    cell_mean = (sums["yw"] / totals["w"]).reindex(cell).to_numpy(dtype=float)

    return _r2_against(observed, predicted, cell_mean, w)


def mae_score(df: pd.DataFrame, weights: np.ndarray | None = None) -> float:
    """Mean absolute error on the 0-3 score."""
    mask = _score_mask(df)
    observed = df[OBSERVED_SCORE_COL].to_numpy(dtype=float)[mask]
    predicted = df[PREDICTED_SCORE_COL].to_numpy(dtype=float)[mask]
    return _wmean(np.abs(observed - predicted), _weights(df, weights)[mask])


def correct_class(df: pd.DataFrame) -> float:
    """Share where the rounded predicted score equals the observed score.

    Rounds half away from zero rather than with ``np.round``, whose banker's
    rounding would send a predicted 0.5 to 0 and a predicted 1.5 to 2 — an
    asymmetry nobody intends on a four-point scale.
    """
    mask = _score_mask(df)
    observed = df[OBSERVED_SCORE_COL].to_numpy(dtype=float)[mask]
    predicted = df[PREDICTED_SCORE_COL].to_numpy(dtype=float)[mask]
    if len(observed) == 0:
        return float("nan")
    return float(np.mean(np.floor(predicted + 0.5) == observed))


# --- the per-wegvak reduction the ranking metrics need -----------------------


def per_segment(df: pd.DataFrame, age_years: np.ndarray | None = None) -> pd.DataFrame:
    """One row per wegvak: the censored truth, and the method's single answer.

    The truth has to be read off the toetsinspecties because the pair frame
    has no event-time column. ``censored`` False on a row means an exceedance
    was observed at that toetsinspectie, so the event time is the earliest such
    horizon; when every toetsinspectie is censored the wegvak is right-censored
    at the latest horizon it survived.

    The method's answer is taken from the row with the largest horizon — the
    prediction made with the most of the test period in view. For a wegvak with
    one toetsinspectie, which is the normal case, this is just that row.

    Returns an index of wegvak ids plus ``event_time``, ``event``, ``due_in``
    (predicted years from t0 until work is needed; inf for "geen einde") and,
    when ``age_years`` is given, ``age_years`` from the same chosen row.
    """
    d = df.reset_index(drop=True)
    seg = d[SEGMENT_COL]
    censored = d[CENSORED_COL].astype(bool)
    horizon = d[HORIZON_COL].astype(float)

    latest = horizon.groupby(seg).idxmax()
    out = d.loc[latest.to_numpy()].set_index(latest.index)
    out.index.name = SEGMENT_COL

    first_event = horizon[~censored].groupby(seg[~censored]).min()
    last_seen = horizon.groupby(seg).max()
    out["event_time"] = first_event.reindex(out.index).fillna(
        last_seen.reindex(out.index)
    )
    out["event"] = out.index.isin(first_event.index)

    # A null planjaar means "geen einde" per pairs.py, same as the explicit
    # flag; both become +inf so they sort last and tie with each other.
    due = (out[PLANYEAR_COL] - out[T0_YEAR_COL]).astype(float)
    out["due_in"] = due.where(~out[NO_END_COL].astype(bool)).fillna(np.inf)

    if age_years is not None:
        out["age_years"] = np.asarray(age_years, dtype=float)[latest.to_numpy()]
    return out


def _concordance(
    event_time: np.ndarray, event: np.ndarray, due_in: np.ndarray
) -> tuple[float, float]:
    """Concordant and comparable pair counts (Harrell's C numerator/denominator).

    A pair is comparable only when its ordering is knowable: the earlier of the
    two times must be an observed event. If it is a censoring time, the other
    wegvak may have failed before or after it and the pair says nothing. Ties
    in the prediction count half, which is what pins a constant predictor at
    exactly 0.5.
    """
    t = np.asarray(event_time, dtype=float)
    e = np.asarray(event, dtype=bool)
    p = np.asarray(due_in, dtype=float)

    concordant = 0.0
    comparable = 0.0
    # O(n^2) by design: n is wegvakken in one breakdown cell, and an exact
    # count is worth more here than speed.
    for i in np.flatnonzero(e):
        later = t > t[i]
        n_later = int(np.count_nonzero(later))
        if not n_later:
            continue
        comparable += n_later
        other = p[later]
        concordant += float(np.count_nonzero(other > p[i]))
        concordant += 0.5 * float(np.count_nonzero(other == p[i]))
    return concordant, comparable


def c_index(df: pd.DataFrame) -> float:
    """Share of comparable wegvak pairs the method orders correctly."""
    seg = per_segment(df)
    concordant, comparable = _concordance(
        seg["event_time"].to_numpy(), seg["event"].to_numpy(), seg["due_in"].to_numpy()
    )
    return concordant / comparable if comparable else float("nan")


def top_decile_hit_rate(df: pd.DataFrame, fraction: float = 0.10) -> float:
    """Of the wegvakken a method ranks soonest-due, the share that truly are.

    The true ranking puts an observed event ahead of a censoring at the same
    time: a wegvak that failed at year 4 is more urgent than one merely still
    standing at year 4.
    """
    seg = per_segment(df)
    n = len(seg)
    if n == 0:
        return float("nan")
    k = max(1, int(round(fraction * n)))

    truth = np.lexsort((~seg["event"].to_numpy(bool), seg["event_time"].to_numpy(float)))
    predicted = np.argsort(seg["due_in"].to_numpy(float), kind="stable")
    overlap = len(set(truth[:k].tolist()) & set(predicted[:k].tolist()))
    return overlap / k


# --- 8-13: the interval metrics, on the planjaar axis ------------------------


@dataclass(frozen=True)
class IntervalCoverage:
    """Coverage of the published 80% band, with the only number that reads it."""

    coverage: float
    gap_to_target: float
    n: int


def _interval_covered(
    df: pd.DataFrame, lo_col: str, hi_col: str
) -> tuple[np.ndarray, np.ndarray]:
    """(covered, usable) per row, treating the truth as interval-censored.

    What the toetsinspectie establishes is one of two things. Not censored: the
    threshold was reached by ``test_year``, so the true moment is that year.
    Censored: it had not been reached, so the true moment lies somewhere after
    it. Coverage is then overlap between that truth and [lo, hi], with a null
    ``hi`` read as unbounded — the CROW matrix's ">5 jaar" answer, which is
    correct exactly when no exceedance has been seen.
    """
    lo = df[lo_col].to_numpy(dtype=float)
    hi = np.where(df[hi_col].isna().to_numpy(), np.inf, df[hi_col].to_numpy(dtype=float))
    test = df[TEST_YEAR_COL].to_numpy(dtype=float)
    censored = df[CENSORED_COL].to_numpy(dtype=bool)

    covered = np.where(censored, hi > test, (lo <= test) & (test <= hi))
    return covered, df[lo_col].notna().to_numpy()


def interval_coverage(
    df: pd.DataFrame,
    lo_col: str = PLANYEAR_LO_COL,
    hi_col: str = PLANYEAR_HI_COL,
) -> IntervalCoverage | None:
    """Coverage of the method's 80% interval. None when it publishes none.

    Evaluated on the planjaar axis: the pair frame carries no predicted-score
    band, only ``planyear_lo/hi``, so "the observed score falls inside the
    interval" is read as "the observed moment of need falls inside it".
    """
    covered, usable = _interval_covered(df, lo_col, hi_col)
    n = int(np.count_nonzero(usable))
    if n == 0:
        return None
    coverage = float(np.mean(covered[usable]))
    return IntervalCoverage(coverage, coverage - COVERAGE_TARGET, n)


def coverage_interval(
    df: pd.DataFrame,
    lo_col: str = PLANYEAR_LO_COL,
    hi_col: str = PLANYEAR_HI_COL,
) -> float:
    """Share of wegvakken whose true moment overlaps the predicted interval."""
    covered, usable = _interval_covered(df, lo_col, hi_col)
    if not np.any(usable):
        return float("nan")
    return float(np.mean(covered[usable]))


def sharpness(
    df: pd.DataFrame,
    lo_col: str = PLANYEAR_LO_COL,
    hi_col: str = PLANYEAR_HI_COL,
) -> float:
    """Mean interval width in years. ">5" rows have no width and are excluded."""
    width = (df[hi_col] - df[lo_col]).to_numpy(dtype=float)
    finite = np.isfinite(width)
    if not np.any(finite):
        return float("nan")
    return float(np.mean(width[finite]))


def interval_score(
    df: pd.DataFrame,
    lo_col: str = PLANYEAR_LO_COL,
    hi_col: str = PLANYEAR_HI_COL,
    alpha: float = INTERVAL_SCORE_ALPHA,
    open_width_years: float = OPEN_INTERVAL_WIDTH_YEARS,
) -> float:
    """Width plus a miss penalty, in years. Lower is better.

    The one judgement call: an unbounded ">5 jaar" interval is charged
    ``open_width_years`` rather than zero or infinity. Zero would make the
    vaguest answer the sharpest; infinity would make the metric unreportable
    for any method that ever says ">5".

    For a censored wegvak the penalty uses ``test_year - hi``, which is a lower
    bound on the real distance, since the true moment is only known to be later
    than the toetsinspectie. The metric is therefore mildly optimistic for
    methods that close their interval too early, and that is stated rather than
    corrected with an invented event date.
    """
    lo = df[lo_col].to_numpy(dtype=float)
    hi_raw = df[hi_col].to_numpy(dtype=float)
    hi = np.where(np.isnan(hi_raw), np.inf, hi_raw)
    width = np.where(np.isnan(hi_raw), open_width_years, hi_raw - lo)

    test = df[TEST_YEAR_COL].to_numpy(dtype=float)
    censored = df[CENSORED_COL].to_numpy(dtype=bool)
    below = np.where(censored, 0.0, np.maximum(0.0, lo - test))
    above = np.where(np.isinf(hi), 0.0, np.maximum(0.0, test - hi))

    score = width + (2.0 / alpha) * (below + above)
    usable = df[lo_col].notna().to_numpy()
    if not np.any(usable):
        return float("nan")
    return float(np.mean(score[usable]))


def _plan_class(years_ahead: np.ndarray) -> np.ndarray:
    years = np.asarray(years_ahead, dtype=float)
    return np.array(
        [np.nan if np.isnan(y) else _PLAN_CLASS_BY_BUCKET[bucket_for(y)] for y in years],
        dtype=object,
    )


def plan_class(df: pd.DataFrame, lo_col: str = PLANYEAR_LO_COL) -> float:
    """Share of wegvakken put in the right 1-2 / 3-5 / >5 planning bucket.

    The predicted bucket comes from the interval's lower bound, which is what
    an asset manager plans against. The true bucket is only determined for a
    wegvak that failed inside the test period, or for one that survived past
    the ">5" edge — a wegvak censored at year 2 could still be a "1-2" or a
    "3-5", so it is excluded rather than guessed at.
    """
    seg = per_segment(df)
    predicted = _plan_class((seg[lo_col] - seg[T0_YEAR_COL]).to_numpy(dtype=float))
    truth = _plan_class(seg["event_time"].to_numpy(dtype=float))

    determined = seg["event"].to_numpy(bool) | (truth == ">5")
    determined &= seg[lo_col].notna().to_numpy()
    if not np.any(determined):
        return float("nan")
    return float(np.mean(predicted[determined] == truth[determined]))


def c_index_within_cell(
    df: pd.DataFrame,
    age_years: np.ndarray,
    cell_cols: tuple[str, ...] = CROW_CELL_COLS,
    width: float = AGE_CLASS_WIDTH_YEARS,
) -> float:
    """Rank concordance inside each CROW cell, pooled over cells.

    This is the core measure of what AsfaltAI adds. A matrix method answers one
    cell with one number, so inside a cell every pair is a tie and the metric
    is exactly 0.5 — it cannot tell two wegvakken apart that CROW already
    considers identical. Anything above 0.5 is per-wegvak signal that no
    lookup table can produce.

    Pooled over cells rather than averaged across them, so a cell with three
    comparable pairs does not weigh as much as one with three hundred.
    """
    seg = per_segment(df, age_years)
    keys = [seg[c].to_numpy() for c in cell_cols]
    keys.append(age_class(seg["age_years"].to_numpy(dtype=float), width))

    concordant = 0.0
    comparable = 0.0
    for _, cell in seg.groupby(list(keys), dropna=False, sort=False):
        c, n = _concordance(
            cell["event_time"].to_numpy(),
            cell["event"].to_numpy(),
            cell["due_in"].to_numpy(),
        )
        concordant += c
        comparable += n
    return concordant / comparable if comparable else float("nan")


# --- 9: the planjaar delta, the number the client budgets against ------------


@dataclass(frozen=True)
class PlanyearDelta:
    """planjaar(AI) - planjaar(reference), m2-weighted, in years."""

    mean_delta: float
    mean_abs_delta: float
    p10: float
    median: float
    p90: float
    n: int
    n_no_end: int


def delta_planyear(
    df_ai: pd.DataFrame,
    df_ref: pd.DataFrame,
    weights: np.ndarray | None = None,
) -> PlanyearDelta:
    """Per-wegvak shift in planjaar, every figure m2-weighted.

    ``weights`` is per wegvak, in the order wegvak ids sort. Passing None takes
    the area straight off the pair frame, which is what every caller wants;
    the parameter exists so a budget run can weigh by cost instead of area.

    Wegvakken where the reference never reaches the threshold are reported in
    ``n_no_end`` and left out of every average: their delta is not a large
    number, it is an undefined one, and letting it fall back to some horizon
    would quietly set the headline figure with a modelling convention.
    """
    ai = per_segment(df_ai)
    ref = per_segment(df_ref)
    common = ai.index.intersection(ref.index).sort_values()
    ai, ref = ai.loc[common], ref.loc[common]

    no_end = ~np.isfinite(ref["due_in"].to_numpy(dtype=float))
    usable = ~no_end & np.isfinite(ai["due_in"].to_numpy(dtype=float))

    w = _weights(ai, weights) if weights is not None else ai[AREA_COL].to_numpy(float)
    delta = (ai[PLANYEAR_COL] - ref[PLANYEAR_COL]).to_numpy(dtype=float)[usable]
    w = w[usable]

    return PlanyearDelta(
        mean_delta=_wmean(delta, w),
        mean_abs_delta=_wmean(np.abs(delta), w),
        p10=_weighted_quantile(delta, w, 0.10),
        median=_weighted_quantile(delta, w, 0.50),
        p90=_weighted_quantile(delta, w, 0.90),
        n=int(np.count_nonzero(usable)),
        n_no_end=int(np.count_nonzero(no_end)),
    )


# --- 11-12: uncertainty and paired tests -------------------------------------


class BootstrapCI(NamedTuple):
    point: float
    lo: float
    hi: float
    n_resamples: int


def bootstrap_ci(
    df: pd.DataFrame,
    metric_fn: Callable[[pd.DataFrame], float],
    group_col: str = ROAD_COL,
    n: int = 1000,
    alpha: float = 0.05,
    seed: int = 20251209,
) -> BootstrapCI:
    """Percentile CI, resampling whole roads rather than rows.

    Neighbouring wegvakken on one road share a construction year, a mix batch
    and a traffic load, so their errors are correlated. Resampling rows would
    treat each as independent evidence and return an interval perhaps half as
    wide as the truth — the classic way to publish a significant difference
    that is not there.
    """
    groups = [g for _, g in df.groupby(group_col, sort=True)]
    rng = np.random.default_rng(seed)
    values = []
    for _ in range(n):
        picks = rng.integers(0, len(groups), len(groups))
        # A road drawn twice must become two independent roads, or the
        # per-wegvak reductions would merge its copies back into one and the
        # resample would be smaller than the original.
        blocks = []
        for replicate, i in enumerate(picks):
            block = groups[i].copy()
            block[SEGMENT_COL] = block[SEGMENT_COL].astype(str) + f"#{replicate}"
            blocks.append(block)
        values.append(metric_fn(pd.concat(blocks, ignore_index=True)))

    finite = np.asarray(values, dtype=float)
    finite = finite[np.isfinite(finite)]
    if len(finite) == 0:
        return BootstrapCI(metric_fn(df), float("nan"), float("nan"), n)
    lo, hi = np.percentile(finite, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return BootstrapCI(metric_fn(df), float(lo), float(hi), n)


@dataclass(frozen=True)
class PairedTest:
    statistic: float
    p_value: float
    n: int


def _aligned(df_a: pd.DataFrame, df_b: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """The two methods' rows on the pairs they share, in the same order."""
    key = [SEGMENT_COL, TEST_YEAR_COL]
    a = df_a.set_index(key).sort_index()
    b = df_b.set_index(key).sort_index()
    common = a.index.intersection(b.index)
    return a.loc[common], b.loc[common]


def paired_wilcoxon(df_a: pd.DataFrame, df_b: pd.DataFrame) -> PairedTest:
    """Wilcoxon signed-rank on the two methods' absolute score errors.

    Paired because both methods are scored on the same toetsinspecties, which
    removes the inspection's own difficulty from the comparison; signed-rank
    rather than a t-test because the error distribution is a spike at zero with
    a long tail, nowhere near normal.
    """
    a, b = _aligned(df_a, df_b)
    usable = _score_mask(a) & _score_mask(b)
    err_a = np.abs(
        a[OBSERVED_SCORE_COL].to_numpy(float) - a[PREDICTED_SCORE_COL].to_numpy(float)
    )[usable]
    err_b = np.abs(
        b[OBSERVED_SCORE_COL].to_numpy(float) - b[PREDICTED_SCORE_COL].to_numpy(float)
    )[usable]

    n = int(len(err_a))
    if n == 0 or np.all(err_a == err_b):
        # scipy refuses an all-zero difference vector; the honest answer is
        # that the two methods are indistinguishable here.
        return PairedTest(0.0, 1.0, n)
    result = stats.wilcoxon(err_a, err_b)
    return PairedTest(float(result.statistic), float(result.pvalue), n)


def paired_mcnemar(df_a: pd.DataFrame, df_b: pd.DataFrame) -> PairedTest:
    """Exact McNemar on the two methods' hits.

    Only the discordant pairs carry information — toetsinspecties both methods
    hit, or both miss, say nothing about which is better — so the p-value is a
    binomial test on them. Exact rather than the chi-square approximation
    because a thin breakdown cell can leave very few discordant pairs.
    """
    a, b = _aligned(df_a, df_b)
    hits_a = hit_flags(a).to_numpy(dtype=float)
    hits_b = hit_flags(b).to_numpy(dtype=float)
    usable = ~np.isnan(hits_a) & ~np.isnan(hits_b)
    ha, hb = hits_a[usable] == 1.0, hits_b[usable] == 1.0

    only_a = int(np.count_nonzero(ha & ~hb))
    only_b = int(np.count_nonzero(~ha & hb))
    n = int(np.count_nonzero(usable))
    if only_a + only_b == 0:
        return PairedTest(0.0, 1.0, n)
    statistic = (only_a - only_b) ** 2 / (only_a + only_b)
    p = stats.binomtest(only_a, only_a + only_b, 0.5).pvalue
    return PairedTest(float(statistic), float(p), n)


# --- 13: the ceiling no method can beat --------------------------------------


def noise_floor(inspections: pd.DataFrame, damage_kind: str) -> float:
    """Share of consecutive inspection pairs where the score drops unexplained.

    The one function here that does not take the pair frame, because the fact
    it measures is not in it: the pair frame holds one toetsinspectie per row
    and the noise floor lives in the *transitions* between inspections of the
    same wegvak, which the pair frame does not carry.

    Damage does not repair itself. A drop with no maintenance in between is
    therefore the schouw disagreeing with itself, and it bounds what any
    forecast can achieve — a trefkans close to this is a method at the ceiling
    of the data, not a method that could be better. Report the two together.
    """
    col = score_col(damage_kind)
    d = inspections.sort_values([ID_COL, INSPECTION_YEAR_COL])
    grouped = d.groupby(ID_COL, sort=False)

    previous_score = grouped[col].shift(1)
    previous_year = grouped[INSPECTION_YEAR_COL].shift(1)
    previous_age = grouped[AGE_COL].shift(1)

    # Two independent signs of maintenance between the inspections: the
    # surface age reset, or the recorded maintenance year falling in the gap.
    maintenance = d[MAINTENANCE_YEAR_COL]
    renewed = (d[AGE_COL] < previous_age) | (
        (maintenance > previous_year) & (maintenance <= d[INSPECTION_YEAR_COL])
    )

    usable = previous_score.notna() & d[col].notna() & ~renewed.fillna(False)
    n = int(usable.sum())
    if n == 0:
        return float("nan")
    return float(((d[col] < previous_score) & usable).sum() / n)


__all__ = [
    "AGE_CLASS_WIDTH_YEARS",
    "COVERAGE_TARGET",
    "CROW_CELL_COLS",
    "OPEN_INTERVAL_WIDTH_YEARS",
    "PLAN_CLASSES",
    "BootstrapCI",
    "IntervalCoverage",
    "PairedTest",
    "PlanyearDelta",
    "age_class",
    "bootstrap_ci",
    "c_index",
    "c_index_within_cell",
    "correct_class",
    "coverage_interval",
    "delta_planyear",
    "hit_flags",
    "interval_coverage",
    "interval_score",
    "mae_score",
    "noise_floor",
    "paired_mcnemar",
    "paired_wilcoxon",
    "per_segment",
    "plan_class",
    "r_squared",
    "r_squared_within_mixture",
    "sharpness",
    "top_decile_hit_rate",
    "trefkans",
]
