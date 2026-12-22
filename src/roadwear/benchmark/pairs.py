"""The pair frame: the one artefact every benchmark number is derived from.

One row per (wegvak, toetsinspectie, method). Built once by ``panel.py`` +
the method registry, written to ``outputs/benchmark/<run>/pairs.parquet``, and
never recomputed — ``metrics.py`` and ``aggregate.py`` read this and nothing
else.

Why it is a frame and not a pile of per-method arrays:

* **The briefing's fairness rule.** Every method must be scored on exactly the
  same (wegvak, toetsinspectie) pairs. If each method produced its own
  evaluation set, a method that silently dropped hard segments would look
  better. Here a pair either exists for every available method or for none.
* **The aggregation rule.** "Eerst per wegvak vergelijken, daarna pas
  optellen." Errors live at this grain. Anything that aggregates must start
  from these rows, so the per-wegvak spread cannot be averaged away early.
* **Auditability.** One parquet, hashed into the run's provenance, is what a
  reviewer re-reads to check a published number.

A method that cannot produce a score curve (B3) still gets its rows, with
``predicted_score`` and ``hit_time_years`` null and only the planjaar interval
filled. Metrics skip nulls rather than branching on the method code.
"""

from dataclasses import dataclass, field

import pandas as pd

# --- identity ----------------------------------------------------------------
SEGMENT_COL = "wegvakonderdeel_bgt_guid"
SOURCE_COL = "bron"
METHOD_COL = "method"

# --- stratification: every breakdown in the report is one of these ------------
DEKLAAGTYPE_COL = "deklaagtype"        # zoab | dab | sma | emu | ob | <benaderd ref>
DEKLAAG_GROUP_COL = "deklaag_groep"    # exact | benaderd | uitgesloten
WEGTYPE_GROUP_COL = "wegtypegroep"     # "1-2" | "3-7"
ROAD_COL = "road_nr"                   # CV grouping key; neighbouring wegvakken share it
FOLD_COL = "fold"

# --- weighting ---------------------------------------------------------------
AREA_COL = "area_m2"

# --- the test pair -----------------------------------------------------------
T0_YEAR_COL = "t0_year"
TEST_YEAR_COL = "test_year"
# The test inspection's full date. It, not the year, identifies the pair: a
# wegvak can be inspected twice in one calendar year (measured: 6026 gemeente
# toetsinspecties collapse to 5365 distinct (segment, year) keys), so keying on
# the year silently merges those and weakens the fairness check it backs.
TEST_DATE_COL = "test_date"
HORIZON_COL = "horizon_years"          # test_year - t0_year, fractional
HORIZON_BUCKET_COL = "horizon_bucket"  # "1" | "2" | "3-5" | ">5"; headline is "3-5"
# Age of the surface at t0, in years. Carried because the two metrics that
# measure what a method adds *beyond* mixture and age — R2-within-mixture and
# the within-cell C-index — bucket on it, and it is not derivable from the
# frame: t0_year is when the prediction starts, not when the road was laid.
AGE_AT_T0_COL = "age_years_at_t0"

# --- truth -------------------------------------------------------------------
OBSERVED_SCORE_COL = "observed_score"  # 0-3, via the AsfaltAI mapping
OBSERVED_CLASS_COL = "observed_class"  # raw CROW-146 code: G, L1..L3, M1..M3, E1..E3

# --- prediction --------------------------------------------------------------
PREDICTED_SCORE_COL = "predicted_score"   # null when the method has no score curve
HIT_TIME_COL = "hit_time_years"           # t* where the curve reaches observed_score
PLANYEAR_COL = "planyear"                 # point estimate; null = "geen einde"
PLANYEAR_LO_COL = "planyear_lo"           # interval lower bound (B3's a, AI's P10)
PLANYEAR_HI_COL = "planyear_hi"           # interval upper bound (B3's b, AI's P90)
NO_END_COL = "no_end"                     # the curve never reaches the threshold
CENSORED_COL = "censored"                 # right-censored: no exceedance observed

REQUIRED_COLS: tuple[str, ...] = (
    SEGMENT_COL,
    SOURCE_COL,
    METHOD_COL,
    DEKLAAGTYPE_COL,
    DEKLAAG_GROUP_COL,
    WEGTYPE_GROUP_COL,
    ROAD_COL,
    FOLD_COL,
    AREA_COL,
    T0_YEAR_COL,
    TEST_YEAR_COL,
    TEST_DATE_COL,
    AGE_AT_T0_COL,
    HORIZON_COL,
    HORIZON_BUCKET_COL,
    OBSERVED_SCORE_COL,
    OBSERVED_CLASS_COL,
    PREDICTED_SCORE_COL,
    HIT_TIME_COL,
    PLANYEAR_COL,
    PLANYEAR_LO_COL,
    PLANYEAR_HI_COL,
    NO_END_COL,
    CENSORED_COL,
)

# Horizon buckets, per the briefing. "3-5" is the headline figure.
HORIZON_BUCKETS: tuple[tuple[str, float, float], ...] = (
    ("1", 0.0, 1.5),
    ("2", 1.5, 2.5),
    ("3-5", 2.5, 5.5),
    (">5", 5.5, float("inf")),
)
HEADLINE_BUCKET = "3-5"

# Trefkans tolerance and the zero-score rule (briefing, "Trefkans precies").
HIT_TOLERANCE_YEARS = 0.25
ZERO_SCORE_CEILING = 0.5

# Interval score alpha (briefing, B3 analysemethode).
INTERVAL_SCORE_ALPHA = 0.2

# The score at which work is due. planyear, no_end and censored all key on it,
# so it lives beside them rather than being passed around separately and
# drifting. Both wegtype guidelines collapse to 2.0 on the omvang-only 0-3
# scale — see methods/__init__.PLAN_THRESHOLD for why.
MAINTENANCE_THRESHOLD_SCORE = 2.0

# Reporting convention: a breakdown cell thinner than this shows "te weinig
# data" rather than a number.
MIN_CELL_SEGMENTS = 30


class PairFrameError(ValueError):
    """The pair frame does not satisfy its contract."""


@dataclass(frozen=True)
class PairFrameReport:
    n_rows: int
    methods: tuple[str, ...]
    sources: tuple[str, ...]
    n_segments: int
    n_test_inspections: int
    missing_scores: dict[str, int] = field(default_factory=dict)

    def summary(self) -> str:
        lines = [
            f"pairs: {self.n_rows} rows | {self.n_segments} wegvakken | "
            f"{self.n_test_inspections} toetsinspecties",
            f"  methods: {', '.join(self.methods)}",
            f"  sources: {', '.join(self.sources)}",
        ]
        for method, n in sorted(self.missing_scores.items()):
            lines.append(f"  {method}: {n} rows without a score curve")
        return "\n".join(lines)


def bucket_for(horizon_years: float) -> str:
    for name, lo, hi in HORIZON_BUCKETS:
        if lo <= horizon_years < hi:
            return name
    return HORIZON_BUCKETS[-1][0]


def validate_pairs(df: pd.DataFrame) -> PairFrameReport:
    """Check the pair frame. Raises ``PairFrameError``.

    The fairness invariant is the one worth enforcing: every method present
    must cover the same set of (wegvak, toetsinspectie) pairs. A method that
    quietly evaluated a subset would be comparing itself on easier ground.
    """
    missing = [c for c in REQUIRED_COLS if c not in df.columns]
    if missing:
        raise PairFrameError(f"pair frame is missing column(s): {', '.join(missing)}")

    key = [SEGMENT_COL, TEST_DATE_COL]
    per_method = df.groupby(METHOD_COL)[key].apply(
        lambda g: frozenset(map(tuple, g.to_numpy()))
    )
    if per_method.nunique() > 1:
        sizes = {m: len(s) for m, s in per_method.items()}
        raise PairFrameError(
            "methods do not cover identical (wegvak, toetsinspectie) pairs: "
            f"{sizes}. Every method must be scored on the same pairs — see "
            "'Eerlijke vergelijking' in the briefing."
        )

    return PairFrameReport(
        n_rows=len(df),
        methods=tuple(sorted(df[METHOD_COL].unique())),
        sources=tuple(sorted(df[SOURCE_COL].unique())),
        n_segments=int(df[SEGMENT_COL].nunique()),
        n_test_inspections=int(df.drop_duplicates(key).shape[0]),
        missing_scores={
            m: int(g[PREDICTED_SCORE_COL].isna().sum())
            for m, g in df.groupby(METHOD_COL)
            if g[PREDICTED_SCORE_COL].isna().any()
        },
    )


__all__ = [
    "AREA_COL",
    "CENSORED_COL",
    "DEKLAAGTYPE_COL",
    "DEKLAAG_GROUP_COL",
    "FOLD_COL",
    "HEADLINE_BUCKET",
    "HIT_TIME_COL",
    "HIT_TOLERANCE_YEARS",
    "HORIZON_BUCKETS",
    "HORIZON_BUCKET_COL",
    "HORIZON_COL",
    "INTERVAL_SCORE_ALPHA",
    "METHOD_COL",
    "NO_END_COL",
    "OBSERVED_CLASS_COL",
    "OBSERVED_SCORE_COL",
    "PLANYEAR_COL",
    "PLANYEAR_HI_COL",
    "PLANYEAR_LO_COL",
    "PREDICTED_SCORE_COL",
    "REQUIRED_COLS",
    "ROAD_COL",
    "SEGMENT_COL",
    "AGE_AT_T0_COL",
    "MAINTENANCE_THRESHOLD_SCORE",
    "MIN_CELL_SEGMENTS",
    "SOURCE_COL",
    "T0_YEAR_COL",
    "TEST_DATE_COL",
    "TEST_YEAR_COL",
    "WEGTYPE_GROUP_COL",
    "ZERO_SCORE_CEILING",
    "PairFrameError",
    "PairFrameReport",
    "bucket_for",
    "validate_pairs",
]
