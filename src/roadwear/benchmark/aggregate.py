"""Rolling the per-wegvak numbers up, without averaging the answer away.

The briefing's rule is one sentence: "Eerst per wegvak vergelijken, daarna pas
optellen." It sounds like a detail about the order of operations. It is the
whole result.

AsfaltAI and the CROW models are built from the same population statistics, so
their *average* curve per deklaagtype is close to identical by construction.
Everything AsfaltAI adds is the spread within a mixture: which zoab wegvak of
this age is the one that goes first. Average the curves per mixture and then
compare, and that spread is gone before the comparison starts — the two
methods come out indistinguishable, and the report says there is nothing to
buy. Compare per wegvak and average the *errors*, and the spread is what is
being measured.

``averaging_trap_check`` makes that failure mode a reported number rather than
a footnote: it computes the comparison the wrong way round on purpose, next to
the right one. A small averaged delta beside a large per-wegvak delta is not a
contradiction, it is the finding.

Second rule, from the same briefing: a breakdown cell thin enough that its
number is noise must render as "te weinig data", never as a number. A reader
cannot un-see a 0.82 trefkans on eleven wegvakken.
"""

from dataclasses import dataclass
from typing import Callable

import numpy as np
import pandas as pd

from roadwear.benchmark.metrics import (
    c_index,
    correct_class,
    interval_coverage,
    mae_score,
    r_squared,
    top_decile_hit_rate,
    trefkans,
)
from roadwear.benchmark.pairs import (
    AREA_COL,
    DEKLAAGTYPE_COL,
    METHOD_COL,
    SEGMENT_COL,
    SOURCE_COL,
    WEGTYPE_GROUP_COL,
)

# Below this many wegvakken a cell is suppressed. 30 is the briefing's figure
# and is a reporting convention, not a power calculation — the bootstrap CI is
# what says whether a cell above the line is actually informative.
MIN_CELL_SEGMENTS = 30

DEFAULT_BREAKDOWN: tuple[str, ...] = (DEKLAAGTYPE_COL, SOURCE_COL, WEGTYPE_GROUP_COL)

# Curve-sample column names. The pair frame has no vocabulary for a sampled
# curve — it holds one prediction per toetsinspectie, not a curve — so
# averaging_trap_check names them here and takes them as arguments.
CURVE_AGE_COL = "age_years"
CURVE_SCORE_COL = "score"

# When the averaged curves agree inside this many years while the per-wegvak
# deltas differ by more than the spread threshold, the trap is present.
# Reporting thresholds, chosen to be legible in a planning conversation: a year
# is inside the noise of a planjaar, two years moves a budget.
TRAP_AGREEMENT_YEARS = 1.0
TRAP_SPREAD_YEARS = 2.0

# Metrics that answer "how often is the method right". Every toetsinspectie
# counts once unweighted; the m2-weighted variant answers the same question per
# square metre of network, and the briefing asks for both.
RELIABILITY_METRICS = {
    "trefkans": trefkans,
    "r_squared": r_squared,
    "mae_score": mae_score,
}

# Metrics with no defensible weighted reading: a rank concordance over wegvak
# pairs is a count of pairs, and weighting it by area would be weighting a
# comparison by one of its two sides.
RANKING_METRICS = {
    "correct_class": correct_class,
    "c_index": c_index,
    "top_decile_hit_rate": top_decile_hit_rate,
}


def area_weights(df: pd.DataFrame) -> np.ndarray:
    """m2 per row, for the area and budget figures."""
    return df[AREA_COL].to_numpy(dtype=float)


def _coverage(df: pd.DataFrame) -> float:
    result = interval_coverage(df)
    return float("nan") if result is None else result.coverage


def metric_table() -> dict[str, Callable[[pd.DataFrame], float]]:
    """Every metric ``aggregate_metrics`` reports, as name -> f(cell) -> float.

    The ``_m2`` suffix is the only encoding of weighting in the output, so a
    reader of the tidy frame cannot confuse the two variants of one metric.
    Metrics that need an age array are not here: the pair frame does not carry
    age, so the caller computes those directly.
    """
    table: dict[str, Callable[[pd.DataFrame], float]] = {}
    for name, fn in RELIABILITY_METRICS.items():
        table[name] = fn
        table[f"{name}_m2"] = lambda d, fn=fn: fn(d, weights=area_weights(d))
    table.update(RANKING_METRICS)
    table["interval_coverage"] = _coverage
    return table


def aggregate_metrics(
    pairs: pd.DataFrame,
    by: tuple[str, ...] = DEFAULT_BREAKDOWN,
    min_n: int = MIN_CELL_SEGMENTS,
) -> pd.DataFrame:
    """One row per (breakdown cell, method, metric), with value, n, suppressed.

    ``n`` counts wegvakken, not pair rows: a cell of ten wegvakken inspected
    four times each is still ten wegvakken of evidence, and counting its 40
    rows would let it past any threshold.

    A suppressed cell keeps its row and its ``n``. Dropping it would hide that
    the breakdown was attempted, and a reader would read the gap as "this
    combination does not occur" rather than "too thin to publish".
    """
    metrics = metric_table()
    rows = []
    for keys, cell in pairs.groupby([*by, METHOD_COL], dropna=False, sort=True):
        *cell_keys, method = keys
        n = int(cell[SEGMENT_COL].nunique())
        suppressed = n < min_n
        for name, fn in metrics.items():
            rows.append({
                **dict(zip(by, cell_keys)),
                METHOD_COL: method,
                "metric": name,
                "value": float("nan") if suppressed else fn(cell),
                "n": n,
                "suppressed": suppressed,
            })
    return pd.DataFrame(
        rows, columns=[*by, METHOD_COL, "metric", "value", "n", "suppressed"]
    )


@dataclass(frozen=True)
class AveragingTrap:
    """The same comparison done both ways round."""

    delta_averaged: float
    mean_abs_delta: float
    trap_present: bool
    n_segments: int
    per_deklaagtype: dict[str, float]

    def summary(self) -> str:
        verdict = (
            "trap present: the methods agree on the average curve and disagree "
            "per wegvak"
            if self.trap_present
            else "no trap: averaged and per-wegvak deltas tell the same story"
        )
        return (
            f"averaged planjaar delta: {self.delta_averaged:+.2f} jaar | "
            f"mean |delta| per wegvak: {self.mean_abs_delta:.2f} jaar | "
            f"{self.n_segments} wegvakken\n  {verdict}"
        )


def planyear_of_curve(
    ages: np.ndarray, scores: np.ndarray, threshold: float
) -> float | None:
    """First age at which a sampled curve reaches ``threshold``. None if never.

    Linear between samples, so a yearly sampling does not round every planjaar
    to a whole year — the deltas this feeds are themselves fractions of a year.
    """
    ages = np.asarray(ages, dtype=float)
    scores = np.asarray(scores, dtype=float)
    order = np.argsort(ages)
    ages, scores = ages[order], scores[order]

    reached = np.flatnonzero(scores >= threshold)
    if len(reached) == 0:
        return None
    i = int(reached[0])
    if i == 0:
        return float(ages[0])
    y0, y1 = scores[i - 1], scores[i]
    if y1 == y0:
        return float(ages[i])
    return float(ages[i - 1] + (threshold - y0) * (ages[i] - ages[i - 1]) / (y1 - y0))


def _weighted_curve(
    curves: pd.DataFrame, weights: pd.Series, age_col: str, score_col: str
) -> pd.DataFrame:
    """m2-weighted mean score per age — the curve nobody should plan against."""
    w = curves[SEGMENT_COL].map(weights).to_numpy(dtype=float)
    frame = curves.assign(_w=w, _sw=curves[score_col].to_numpy(dtype=float) * w)
    grouped = frame.groupby(age_col)[["_w", "_sw"]].sum()
    return pd.DataFrame({
        age_col: grouped.index.to_numpy(dtype=float),
        score_col: (grouped["_sw"] / grouped["_w"]).to_numpy(dtype=float),
    })


def averaging_trap_check(
    pairs: pd.DataFrame,
    ai_curves_by_age: pd.DataFrame,
    crow_curves_by_age: pd.DataFrame,
    threshold: float,
    ai_method: str,
    reference_method: str,
    age_col: str = CURVE_AGE_COL,
    score_col: str = CURVE_SCORE_COL,
    agreement_years: float = TRAP_AGREEMENT_YEARS,
    spread_years: float = TRAP_SPREAD_YEARS,
) -> AveragingTrap:
    """Compare averaged-then-compared against compared-then-averaged.

    ``ai_curves_by_age`` is one row per (wegvak, age) with a score;
    ``crow_curves_by_age`` is one row per (deklaagtype, age) — the CROW
    population curve, which has no per-wegvak version by definition. Areas come
    from the pair frame, so the two sides are weighted identically.

    ``delta_averaged`` is the m2-weighted mean over deklaagtypen of
    planjaar(average AI curve) - planjaar(CROW curve), i.e. what the report
    would say if curves were averaged first. ``mean_abs_delta`` is the honest
    figure: the mean absolute per-wegvak difference in planjaar.
    """
    from roadwear.benchmark.metrics import delta_planyear

    areas = pairs.drop_duplicates(SEGMENT_COL).set_index(SEGMENT_COL)[AREA_COL]
    deklaagtype = (
        pairs.drop_duplicates(SEGMENT_COL).set_index(SEGMENT_COL)[DEKLAAGTYPE_COL]
    )

    per_type: dict[str, float] = {}
    type_area: dict[str, float] = {}
    for name, block in ai_curves_by_age.groupby(
        ai_curves_by_age[SEGMENT_COL].map(deklaagtype)
    ):
        crow = crow_curves_by_age[crow_curves_by_age[DEKLAAGTYPE_COL] == name]
        if crow.empty:
            continue
        averaged = _weighted_curve(block, areas, age_col, score_col)
        ai_year = planyear_of_curve(averaged[age_col], averaged[score_col], threshold)
        crow_year = planyear_of_curve(crow[age_col], crow[score_col], threshold)
        if ai_year is None or crow_year is None:
            # Neither curve reaching the threshold is a property of the CROW
            # constants for some types (dab); it is not a delta of zero.
            continue
        per_type[str(name)] = ai_year - crow_year
        type_area[str(name)] = float(areas[deklaagtype == name].sum())

    if per_type:
        values = np.array([per_type[k] for k in per_type], dtype=float)
        w = np.array([type_area[k] for k in per_type], dtype=float)
        delta_averaged = float(np.sum(values * w) / np.sum(w))
    else:
        delta_averaged = float("nan")

    per_wegvak = delta_planyear(
        pairs[pairs[METHOD_COL] == ai_method],
        pairs[pairs[METHOD_COL] == reference_method],
    )

    trap = bool(
        np.isfinite(delta_averaged)
        and abs(delta_averaged) < agreement_years
        and per_wegvak.mean_abs_delta > spread_years
    )
    return AveragingTrap(
        delta_averaged=delta_averaged,
        mean_abs_delta=per_wegvak.mean_abs_delta,
        trap_present=trap,
        n_segments=per_wegvak.n,
        per_deklaagtype=per_type,
    )


__all__ = [
    "CURVE_AGE_COL",
    "CURVE_SCORE_COL",
    "DEFAULT_BREAKDOWN",
    "MIN_CELL_SEGMENTS",
    "RANKING_METRICS",
    "RELIABILITY_METRICS",
    "TRAP_AGREEMENT_YEARS",
    "TRAP_SPREAD_YEARS",
    "AveragingTrap",
    "aggregate_metrics",
    "area_weights",
    "averaging_trap_check",
    "metric_table",
    "planyear_of_curve",
]
