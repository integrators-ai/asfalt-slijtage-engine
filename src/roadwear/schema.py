"""The contract between a client adapter and everything downstream.

    [national layers]  ->  [client adapter]  ->  [reference + inspections]  ->  [training, inference]
      generic              client-specific        ^^^^^^ this module ^^^^^^       generic

Two tables are the whole interface. Nothing downstream of them — ``features``,
``score_model``, ``training``, ``multitask``, ``delivery`` — knows which client
it is looking at, and nothing upstream of them is reusable across clients.

**reference** — one row per wegvak, inference-shaped. Carries the macro factors
(the model's inputs), the asset attributes in IMBOR codes, the maintenance year
the age axis is measured from, and the geometry as WKT.

**inspections** — one row per segment-inspection, training-shaped. The
reference columns joined onto an inspection history, plus the age of the
surface at the time of *that* inspection and the observed score per damage
kind. A client with no inspection history has a reference table only, and is
inference-only until it gets one.

Adding a client means writing an adapter that produces these two tables. It
does not mean touching anything in this package other than ``clients/``.
"""

from dataclasses import dataclass, field
from typing import Iterable

import pandas as pd

# --- the column vocabulary ---------------------------------------------------
#
# Single home for the names that used to be re-declared in score_model.py and
# in five separate scripts. Change one here, not six there.

ID_COL = "wegvakonderdeel_bgt_guid"
GEOMETRY_COL = "geometry"
AGE_COL = "age_months"
SCORE_COL = "damage_score"
MAINTENANCE_YEAR_COL = "wegvakonderdeel_jaar_laatste_onderhoud"
MAINTENANCE_SOURCE_COL = "maintenance_year_source"
INSPECTION_YEAR_COL = "inspection_year"
# The full inspection date, not just its year. The benchmark's trefkans is
# "within 3 months of the inspection date"; at year granularity the truth is
# already +/- 6 months, which swamps a 0.25-year tolerance and would make the
# headline metric meaningless. Both sources carry the date.
INSPECTION_DATE_COL = "inspection_date"

# Macro factors: the continuous inputs the model is keyed on. These come from
# the national layers, so every client gets them the same way and they must be
# fully populated — a NaN here reaches StandardScaler and then either crashes
# the forest or is silently swallowed by HistGradientBoosting.
#
# ``tree_density`` is built but is NOT in features.BASE_NUMERICAL_COLS, so it
# does not currently reach any model. It stays in the contract because the
# expensive part (the buffered sjoin) is already paid during the build and
# dropping the column would make the two existing reference tables invalid.
MACRO_NUMERIC_COLS: tuple[str, ...] = (
    "bgt_complexity",
    "ahn_min",
    "ahn_max",
    "ahn_diff",
    "tree_density",
)

# Surface area of the wegvak, from the BGT polygon. Not a model input — it is
# the weight behind every m²-weighted figure in the benchmark and every budget
# number, so a wrong or missing area silently mis-weights published totals.
# Measured on both clients: 100% polygons, no zero areas (province median
# 354 m², gemeente median 379 m²), so it is derivable without a new join.
AREA_COL = "area_m2"

# Asset attributes, as IMBOR codes. Every client adapter is responsible for
# mapping its own vocabulary onto these; that mapping is the real per-client
# onboarding cost and it does not shrink. NaN is allowed and meaningful — the
# OneHotEncoder is fitted with handle_unknown="ignore".
ASSET_CATEGORICAL_COLS: tuple[str, ...] = (
    "wegvakonderdeel_gebruiksfunctie",
    "wegvakonderdeel_verhardingssoort",
    "wegvakonderdeel_grondsoort",
    "wegvakonderdeel_verhardingstype",
)

# Delivery-schema fields that only the adapter can source, because they live in
# the client's own asset export. Optional: absent means the delivered GeoJSON
# carries null there. Keeping them in the reference table is what lets
# deliver_geojson.py run without reading any raw client file.
DELIVERY_OPTIONAL_COLS: tuple[str, ...] = (
    "road_nr",
    "road_km_start",
    "road_km_end",
)

REFERENCE_REQUIRED_COLS: tuple[str, ...] = (
    ID_COL,
    GEOMETRY_COL,
    MAINTENANCE_YEAR_COL,
    MAINTENANCE_SOURCE_COL,
    AREA_COL,
    *MACRO_NUMERIC_COLS,
    *ASSET_CATEGORICAL_COLS,
)

INSPECTION_EXTRA_COLS: tuple[str, ...] = (
    AGE_COL,
    INSPECTION_YEAR_COL,
    INSPECTION_DATE_COL,
)


def score_col(damage_kind: str) -> str:
    """Column holding the observed 0-3 score for one damage kind."""
    return f"score_{damage_kind}"


def class_col(damage_kind: str) -> str:
    """Column holding the raw CROW-146 class for one damage kind.

    The 0-3 score keeps only the omvang half of the observation, which is
    enough to train on but throws away what the CROW comparison needs: the
    restlevensduur matrix is looked up on the raw class, and calibrating the
    parametric CROW model needs the class to recover the per-severity shares.
    Both sources carry it (gemeente ``"L2"``, province ``"L, Enige omvang"``),
    so this is kept rather than re-derived — re-deriving costs a full rebuild.
    """
    return f"class_{damage_kind}"


# --- validation --------------------------------------------------------------


class SchemaError(ValueError):
    """A table does not satisfy the contract. Raised at build time, on purpose."""


@dataclass(frozen=True)
class TableReport:
    """What a validated table looks like. Recorded in the build provenance."""

    table: str
    n_rows: int
    intensity_cols: tuple[str, ...]
    damage_kinds: tuple[str, ...] = ()
    null_counts: dict[str, int] = field(default_factory=dict)
    missing_class_kinds: tuple[str, ...] = ()

    def summary(self) -> str:
        lines = [
            f"{self.table}: {self.n_rows} rows, "
            f"intensity={'/'.join(self.intensity_cols)}"
        ]
        if self.damage_kinds:
            lines.append(f"  damage kinds: {', '.join(self.damage_kinds)}")
        if self.missing_class_kinds:
            lines.append(
                "  no raw CROW class for: "
                f"{', '.join(self.missing_class_kinds)} (CROW comparison unavailable)"
            )
        for col, n in sorted(self.null_counts.items(), key=lambda kv: -kv[1]):
            pct = 100 * n / self.n_rows if self.n_rows else 0
            lines.append(f"  null {col}: {n} ({pct:.1f}%)")
        return "\n".join(lines)


def _require_columns(df: pd.DataFrame, required: Iterable[str], table: str) -> None:
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise SchemaError(
            f"{table} table is missing required column(s): {', '.join(missing)}.\n"
            "The client adapter must produce them — see roadwear/schema.py."
        )


def _require_populated(df: pd.DataFrame, cols: Iterable[str], table: str) -> None:
    """Macro factors must be complete; a NaN here is a broken join, not a gap."""
    empty = {c: int(df[c].isna().sum()) for c in cols if df[c].isna().any()}
    if empty:
        detail = ", ".join(f"{c} ({n})" for c, n in empty.items())
        raise SchemaError(
            f"{table} table has nulls in macro factor(s): {detail}.\n"
            "These are model inputs and must be fully populated. A null here "
            "means a national-layer join missed those segments — fix the join "
            "or exclude the segments in the adapter, do not pass them through."
        )


def validate_reference(df: pd.DataFrame) -> TableReport:
    """Check a reference table against the contract. Raises ``SchemaError``.

    Structural faults raise. Data-quality facts (null categoricals, missing
    maintenance years) are reported, not raised — they are legitimate and
    handled downstream.
    """
    from roadwear.features import detect_intensity_cols  # avoids a cycle at import

    _require_columns(df, REFERENCE_REQUIRED_COLS, "reference")
    intensity_cols = detect_intensity_cols(df)
    _require_populated(df, (*MACRO_NUMERIC_COLS, AREA_COL, *intensity_cols), "reference")

    # A zero area is a degenerate geometry, not a small road. Left through it
    # drops the segment out of every m²-weighted total without trace.
    non_positive = int((df[AREA_COL] <= 0).sum())
    if non_positive:
        raise SchemaError(
            f"reference table has {non_positive} segments with {AREA_COL} <= 0. "
            "Area comes from the BGT polygon; a non-positive value means the "
            "geometry is a line or is empty, and the segment would silently "
            "carry no weight in any m²-weighted figure."
        )

    dupes = int(df[ID_COL].duplicated().sum())
    if dupes:
        raise SchemaError(
            f"reference table has {dupes} duplicate {ID_COL} values. "
            "It must be one row per wegvak — downstream code groups on this id "
            "to keep a segment out of both sides of a train/test split."
        )

    reported = (MAINTENANCE_YEAR_COL, *ASSET_CATEGORICAL_COLS, *DELIVERY_OPTIONAL_COLS)
    return TableReport(
        table="reference",
        n_rows=len(df),
        intensity_cols=intensity_cols,
        null_counts={
            c: int(df[c].isna().sum())
            for c in reported
            if c in df.columns and df[c].isna().any()
        },
    )


def validate_inspections(df: pd.DataFrame) -> TableReport:
    """Check an inspections table. Raises ``SchemaError``.

    Needs at least one ``score_<kind>`` column — a table with none is not a
    training table.
    """
    from roadwear.features import detect_intensity_cols

    required = [c for c in REFERENCE_REQUIRED_COLS if c != GEOMETRY_COL]
    _require_columns(df, (*required, *INSPECTION_EXTRA_COLS), "inspections")
    intensity_cols = detect_intensity_cols(df)
    _require_populated(df, (*MACRO_NUMERIC_COLS, *intensity_cols), "inspections")

    kinds = tuple(
        sorted(c[len("score_") :] for c in df.columns if c.startswith("score_"))
    )
    # class_<kind> is what the CROW comparison looks up on; its absence is not
    # fatal for training, so it is reported rather than refused.
    missing_classes = [k for k in kinds if class_col(k) not in df.columns]
    if not kinds:
        raise SchemaError(
            "inspections table carries no score_<kind> column, so there is "
            "nothing to train on. The adapter must map the client's inspection "
            "codes onto at least one damage kind."
        )

    negative = int((df[AGE_COL] < 0).sum())
    if negative:
        raise SchemaError(
            f"inspections table has {negative} rows with a negative {AGE_COL}: "
            "the inspection predates the last maintenance, so it describes a "
            "surface that no longer exists. Drop them in the adapter."
        )

    reported = (
        *ASSET_CATEGORICAL_COLS,
        *(score_col(k) for k in kinds),
        *(class_col(k) for k in kinds if class_col(k) in df.columns),
    )
    return TableReport(
        table="inspections",
        n_rows=len(df),
        intensity_cols=intensity_cols,
        damage_kinds=kinds,
        missing_class_kinds=tuple(missing_classes),
        null_counts={
            c: int(df[c].isna().sum())
            for c in reported
            if c in df.columns and df[c].isna().any()
        },
    )


__all__ = [
    "AGE_COL",
    "ASSET_CATEGORICAL_COLS",
    "DELIVERY_OPTIONAL_COLS",
    "GEOMETRY_COL",
    "ID_COL",
    "INSPECTION_DATE_COL",
    "INSPECTION_YEAR_COL",
    "MACRO_NUMERIC_COLS",
    "MAINTENANCE_SOURCE_COL",
    "MAINTENANCE_YEAR_COL",
    "AREA_COL",
    "REFERENCE_REQUIRED_COLS",
    "SCORE_COL",
    "SchemaError",
    "TableReport",
    "class_col",
    "score_col",
    "validate_inspections",
    "validate_reference",
]
