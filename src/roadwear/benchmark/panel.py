"""The evaluation panel: which wegvakken are in scope, and on what they are tested.

Built once, from the contract tables, and handed to every method. That is the
point — the briefing's fairness rule is that all methods are scored on exactly
the same (wegvak, toetsinspectie) pairs. If each method chose its own scope, a
method that quietly skipped the hard segments would look better than it is.

    reference + inspections  ->  Panel { segments, history, tests, excluded }
                                           |         |        |
                                           |         |        toetsing: inspections after t0
                                           |         input: the inspection at t0
                                           one row per wegvak in scope

``t0`` is the date of each wegvak's **first** inspection, so it differs per
wegvak. Only that one inspection is input; everything after it is truth.

**Known consequence, worth stating before anyone reads a result.** With
t0 = first inspection there is exactly one input observation. B2's per-wegvak
lambda is therefore calibrated on a single point, and AsfaltAI's re-anchoring
"on the last inspection <= t0" is re-anchoring on t0 itself. The comparison is
fair — every method gets the same single observation — but it is a weaker test
of B2 than the briefing's description of it as "the strongest CROW variant"
implies, and on the gemeente it discards up to ten later inspections per
segment. Raised with the briefing's author; not a defect in this code.
"""

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from roadwear.benchmark import mapping
from roadwear.benchmark.pairs import (
    AREA_COL,
    DEKLAAGTYPE_COL,
    DEKLAAG_GROUP_COL,
    FOLD_COL,
    ROAD_COL,
    SEGMENT_COL,
    SOURCE_COL,
    WEGTYPE_GROUP_COL,
    bucket_for,
)
from roadwear.schema import (
    INSPECTION_DATE_COL,
    MAINTENANCE_SOURCE_COL,
    MAINTENANCE_YEAR_COL,
    class_col,
    score_col,
)

# Maintenance-year provenances trusted enough to anchor an age axis on. The
# briefing: "Gebruik alleen wegvakken waarvan het jaartal een betrouwbare
# herkomst heeft". The gemeente's imputed_mean is a filled-in guess and is
# deliberately NOT here — those segments are excluded and counted.
RELIABLE_YEAR_SOURCES = ("construction", "maintenance")

# A score falling from >= this back to 0 with no recorded maintenance is read
# as unrecorded resurfacing: testing stops there, because the surface being
# described is no longer the one the method was given at t0.
RESURFACING_DROP_FROM = 1.0

# MEASURED, and the single biggest threat to this panel's validity.
#
# On the gemeente rafeling record (14 938 consecutive inspection pairs):
#   15.6% of pairs show the score DROP at all   <- the briefing's "ruisvloer"
#   13.7% drop from >=1 straight back to 0      <- what the rule below fires on
#
# Those are nearly the same population. The briefing uses the drop signal twice,
# for two incompatible purposes: as evidence of unrecorded resurfacing (selection
# rule 4) and as the noise floor of the schouw itself. If most drops are noise,
# this rule truncates ~14% of transitions and keeps the segments whose scores
# never recovered — i.e. it selects for monotonically degrading roads. That is
# the same selection defect that produced the October 2026 delivery, where a
# model fit only on degrading segments put 2 258 of 3 341 wegvakken at the worst
# score.
#
# So it is a flag, defaulting to the briefing's rule, and the number of
# truncations is recorded on the Panel. Run it both ways before publishing.
#
# The second half of the briefing's rule 4 — "a new year at laatste onderhoud" —
# CANNOT fire here: the contract joins one maintenance year per segment onto
# every inspection, so it is constant by construction (measured: 0 segments of
# 2 784 have a moving year). Detecting it needs per-inspection maintenance
# history, which no source currently gives us.
TREAT_ZERO_DROP_AS_RESURFACING = True

# Restrict the panel to wegvakken where decay was actually observed — at least
# one inspection-to-inspection step where the score RISES.
#
# DANGEROUS FOR ANYTHING BUT RESEARCH, and the danger is measured. This is the
# selection that produced the October 2026 delivery: a model fit only on
# degrading segments, applied to a network where 68% of inspections are zero
# damage, put 2 258 of 3 341 wegvakken at the worst score and ranked the
# network at Spearman -0.10..-0.19 against the correctly-fitted model — in
# nearly opposite order.
#
# It changes the question being asked. On the full panel the question is "can
# this method forecast the network?"; here it is "given that a road did decay,
# does this method describe the decay?". The second is a fair research question
# and the metrics are not comparable across the two.
#
# Off by default. Every artefact built with it on is labelled decay_only in its
# provenance so it cannot be mistaken for a network-wide result.
REQUIRE_DECAY_DEFAULT = False

DEFAULT_N_FOLDS = 5

T0_DATE = "t0_date"
T0_CLASS = "t0_class"
T0_SCORE = "t0_score"
T0_AGE_YEARS = "t0_age_years"

EXCLUSION_REASONS = (
    "deklaagtype uitgesloten",
    "maintenance year unreliable",
    "fewer than 2 inspections",
    "no decay observed",
    "no inspection after t0",
    "area unknown",
    "no damage observation at t0",
)


@dataclass(frozen=True)
class Panel:
    """One source, one damage kind, ready for every method."""

    source: str
    damage_kind: str
    segments: pd.DataFrame        # one row per wegvak in scope
    inspections: pd.DataFrame     # every in-scope inspection, t0 and after
    tests: pd.DataFrame           # one row per (wegvak, toetsinspectie)
    excluded: pd.DataFrame        # one row per dropped wegvak, with the reason
    n_folds: int = DEFAULT_N_FOLDS
    n_truncated: int = 0          # wegvakken whose history was cut by rule 4
    treat_zero_drop_as_resurfacing: bool = TREAT_ZERO_DROP_AS_RESURFACING
    require_decay: bool = REQUIRE_DECAY_DEFAULT

    @property
    def fold_map(self) -> pd.Series:
        """segment id -> fold, for a narrower panel to inherit."""
        return self.segments.set_index(SEGMENT_COL)[FOLD_COL]

    def summary(self) -> str:
        lines = [
            f"{self.source} / {self.damage_kind}: "
            f"{len(self.segments)} wegvakken in scope, "
            f"{len(self.tests)} toetsinspecties, "
            f"{self.segments[AREA_COL].sum():,.0f} m²",
        ]
        if len(self.tests):
            per_bucket = self.tests["horizon_bucket"].value_counts()
            lines.append(
                "  horizons: "
                + ", ".join(f"{b}={per_bucket.get(b, 0)}" for b in ("1", "2", "3-5", ">5"))
            )
        if self.require_decay:
            lines.append(
                "  DECAY-ONLY PANEL: wegvakken without an observed score rise "
                "are excluded. Research only — this is the October 2026 "
                "selection, and results are not comparable with a full panel."
            )
        if self.treat_zero_drop_as_resurfacing:
            lines.append(
                f"  rule 4 truncated {self.n_truncated} wegvakken on a score drop "
                "to zero (re-run with treat_zero_drop_as_resurfacing=False to see "
                "how much of that is schouw noise)"
            )
        if len(self.excluded):
            counts = self.excluded["reason"].value_counts()
            lines.append(f"  excluded {len(self.excluded)} wegvakken:")
            for reason, n in counts.items():
                m2 = self.excluded.loc[self.excluded["reason"] == reason, AREA_COL].sum()
                lines.append(f"    {reason}: {n} ({m2:,.0f} m²)")
        return "\n".join(lines)


def _truncate_at_resurfacing(
    insp: pd.DataFrame, score: str, treat_zero_drop: bool
) -> tuple[pd.DataFrame, int]:
    """Cut each wegvak's history at the first sign of resurfacing.

    Two signals, per the briefing: the recorded maintenance year moves, or the
    score falls from damaged back to zero with nothing recorded. Both mean the
    surface the method was asked about has been replaced, so everything from
    that inspection onward is testing a different road.

    Vectorised rather than a groupby-apply: the per-group frame was only ever
    read for three columns, and apply over ~3 000 groups is the slowest step
    in the panel build.
    """
    insp = insp.sort_values([SEGMENT_COL, INSPECTION_DATE_COL])
    by_segment = insp.groupby(SEGMENT_COL, sort=False)

    stop = insp[MAINTENANCE_YEAR_COL].ne(by_segment[MAINTENANCE_YEAR_COL].transform("first"))
    if treat_zero_drop:
        previous = by_segment[score].shift()
        stop = stop | ((previous >= RESURFACING_DROP_FROM) & (insp[score] == 0))

    # Everything from the first stop onward goes, so keep rows with no stop
    # at or before them.
    after_stop = stop.groupby(insp[SEGMENT_COL], sort=False).cumsum() > 0
    kept = insp.loc[~after_stop]
    n_truncated = int(after_stop.groupby(insp[SEGMENT_COL], sort=False).any().sum())
    return kept, n_truncated


def _assign_folds(segments: pd.DataFrame, n_folds: int, seed: int) -> pd.Series:
    """Fold per wegvak, grouped on the road.

    Neighbouring wegvakken of one road share construction, traffic and
    resurfacing history. Splitting them across folds leaks the answer, so the
    road is the unit that moves between folds, not the wegvak. Roads are
    assigned largest-first to the currently smallest fold, which keeps folds
    even when a few roads carry hundreds of wegvakken.
    """
    road = segments[ROAD_COL].fillna("__unknown__")
    sizes = road.value_counts()
    rng = np.random.default_rng(seed)
    order = sizes.sample(frac=1.0, random_state=int(rng.integers(1 << 31))).sort_values(
        ascending=False, kind="stable"
    )

    loads = np.zeros(n_folds, dtype=int)
    fold_of: dict[str, int] = {}
    for name, size in order.items():
        f = int(np.argmin(loads))
        fold_of[name] = f
        loads[f] += int(size)
    return road.map(fold_of).astype(int)


def build_panel(
    reference: pd.DataFrame,
    inspections: pd.DataFrame,
    source: str,
    damage_kind: str = "rafeling",
    n_folds: int = DEFAULT_N_FOLDS,
    seed: int = 0,
    treat_zero_drop_as_resurfacing: bool = TREAT_ZERO_DROP_AS_RESURFACING,
    require_decay: bool = REQUIRE_DECAY_DEFAULT,
    fold_map: pd.Series | None = None,
) -> Panel:
    """Apply the briefing's five selection rules and derive the test pairs.

    ``fold_map`` (segment id -> fold) makes a narrower panel inherit a wider
    one's folds instead of assigning its own. That is what keeps a
    train-wide / test-narrow comparison honest: if each panel assigned folds
    independently, a segment tested in fold k could sit in the training folds
    of the panel the model was fitted on, and the model would be scored on a
    road it had already seen.
    """
    score, klass = score_col(damage_kind), class_col(damage_kind)
    annotated = mapping.annotate(reference)
    excluded: list[pd.DataFrame] = []

    def drop(frame: pd.DataFrame, mask: pd.Series, reason: str) -> pd.DataFrame:
        if mask.any():
            out = frame.loc[mask, [SEGMENT_COL, AREA_COL]].copy()
            out["reason"] = reason
            excluded.append(out)
        return frame.loc[~mask]

    # Rule 1: the deklaagtype must be comparable with CROW at all.
    seg = drop(
        annotated,
        annotated[DEKLAAG_GROUP_COL].eq("uitgesloten"),
        "deklaagtype uitgesloten",
    )
    # Rule 2: the age axis must rest on a real year, not an imputed one.
    seg = drop(
        seg,
        ~seg[MAINTENANCE_SOURCE_COL].isin(RELIABLE_YEAR_SOURCES),
        "maintenance year unreliable",
    )
    # Rule 5: m² drives every weighted figure.
    seg = drop(seg, seg[AREA_COL].isna() | (seg[AREA_COL] <= 0), "area unknown")

    insp = inspections[inspections[SEGMENT_COL].isin(seg[SEGMENT_COL])].copy()
    insp = insp.dropna(subset=[INSPECTION_DATE_COL, score])
    insp = insp.sort_values([SEGMENT_COL, INSPECTION_DATE_COL])

    # Rules 3 and 4: at least two inspections, and stop at resurfacing.
    counts = insp.groupby(SEGMENT_COL)[score].size()
    seg = drop(seg, seg[SEGMENT_COL].map(counts).fillna(0).lt(2), "fewer than 2 inspections")
    insp = insp[insp[SEGMENT_COL].isin(seg[SEGMENT_COL])]
    insp, n_truncated = _truncate_at_resurfacing(
        insp, score, treat_zero_drop_as_resurfacing
    )

    if require_decay:
        # Decay = the score rises at least once across the retained history.
        # Judged AFTER rule-4 truncation, so it reads the history the methods
        # are actually scored on rather than one that includes a resurfacing.
        rises = insp.groupby(SEGMENT_COL)[score].diff() > 0
        decayed = set(insp.loc[rises, SEGMENT_COL])
        seg = drop(seg, ~seg[SEGMENT_COL].isin(decayed), "no decay observed")
        insp = insp[insp[SEGMENT_COL].isin(seg[SEGMENT_COL])]

    first = insp.groupby(SEGMENT_COL).head(1).set_index(SEGMENT_COL)
    seg = seg.set_index(SEGMENT_COL)
    seg[T0_DATE] = first[INSPECTION_DATE_COL]
    seg[T0_SCORE] = first[score]
    seg[T0_CLASS] = first[klass] if klass in first.columns else None
    seg = seg.reset_index()

    seg = drop(seg, seg[T0_DATE].isna(), "no damage observation at t0")

    # Everything strictly after t0 is truth.
    tests = insp.merge(seg[[SEGMENT_COL, T0_DATE]], on=SEGMENT_COL, how="inner")
    tests = tests[tests[INSPECTION_DATE_COL] > tests[T0_DATE]].copy()
    survivors = set(tests[SEGMENT_COL])
    seg = drop(seg, ~seg[SEGMENT_COL].isin(survivors), "no inspection after t0")

    tests = tests[tests[SEGMENT_COL].isin(seg[SEGMENT_COL])].copy()
    tests["horizon_years"] = (
        tests[INSPECTION_DATE_COL] - tests[T0_DATE]
    ).dt.days / 365.25
    tests["horizon_bucket"] = tests["horizon_years"].map(bucket_for)

    seg[T0_AGE_YEARS] = seg[T0_DATE].dt.year - seg[MAINTENANCE_YEAR_COL]
    seg[SOURCE_COL] = source
    if fold_map is None:
        seg[FOLD_COL] = _assign_folds(seg, n_folds, seed).to_numpy()
    else:
        inherited = seg[SEGMENT_COL].map(fold_map)
        if inherited.isna().any():
            raise ValueError(
                f"{int(inherited.isna().sum())} wegvakken are absent from the "
                "inherited fold map. The map must come from a panel that is a "
                "superset of this one."
            )
        seg[FOLD_COL] = inherited.astype(int).to_numpy()

    audit = (
        pd.concat(excluded, ignore_index=True)
        if excluded
        else pd.DataFrame(columns=[SEGMENT_COL, AREA_COL, "reason"])
    )
    return Panel(
        source=source,
        damage_kind=damage_kind,
        segments=seg.reset_index(drop=True),
        inspections=insp[insp[SEGMENT_COL].isin(seg[SEGMENT_COL])].reset_index(drop=True),
        tests=tests.reset_index(drop=True),
        excluded=audit,
        n_folds=n_folds,
        n_truncated=n_truncated,
        treat_zero_drop_as_resurfacing=treat_zero_drop_as_resurfacing,
        require_decay=require_decay,
    )


def scope_table(panel: Panel) -> pd.DataFrame:
    """The overview the briefing requires **before** any analysis is reported.

    n wegvakken and m² per group and CROW type, so it is immediately visible
    what share of the network CROW cannot be compared against exactly.
    """
    seg = panel.segments
    out = (
        seg.groupby([DEKLAAG_GROUP_COL, DEKLAAGTYPE_COL, WEGTYPE_GROUP_COL], dropna=False)
        .agg(n_wegvakken=(SEGMENT_COL, "size"), m2=(AREA_COL, "sum"))
        .reset_index()
    )
    out.insert(0, SOURCE_COL, panel.source)
    total = out["m2"].sum()
    out["m2_share"] = (out["m2"] / total).round(4) if total else 0.0
    return out.sort_values("m2", ascending=False).reset_index(drop=True)


__all__ = [
    "DEFAULT_N_FOLDS",
    "EXCLUSION_REASONS",
    "RELIABLE_YEAR_SOURCES",
    "REQUIRE_DECAY_DEFAULT",
    "T0_AGE_YEARS",
    "T0_CLASS",
    "T0_DATE",
    "T0_SCORE",
    "Panel",
    "build_panel",
    "scope_table",
]
