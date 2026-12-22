"""Provincie Utrecht adapter.

``Rapport_globale_inspecties.xls`` is one row per wegvakonderdeel-inspection,
27 506 rows over roughly 10 000 segments, carrying the per-damage-type severity
strings the whole 0-3 scale is defined on. It has no geometry, so this adapter
matches its rows onto the shared BGT set — the slow part of any province build.

Unlike the gemeente, the province network is hectometered and its segments have
road numbers, so all three delivery fields (``road_nr``, ``road_km_start``,
``road_km_end``) come out of this export directly.
"""

from pathlib import Path
from typing import Literal

import geopandas as gpd
import numpy as np
import pandas as pd

from roadwear.constants import (
    DAMAGE_KIND_COLS,
    DAMAGE_MAPS,
    SEVERITY_TO_ERNST,
    SEVERITY_TO_OMVANG,
    DESIGN_LIFE_YEARS as _DEFAULT_DESIGN_LIFE_YEARS,
)
from roadwear.layers import attach_macro_factors, bgt_paths
from roadwear.layers._util import load_damage_data
from roadwear.layers.bgt import load_bgt_data, match_damage_to_bgt
from roadwear.schema import (
    AGE_COL,
    AREA_COL,
    DELIVERY_OPTIONAL_COLS,
    GEOMETRY_COL,
    ID_COL,
    INSPECTION_DATE_COL,
    INSPECTION_YEAR_COL,
    MAINTENANCE_SOURCE_COL,
    MAINTENANCE_YEAR_COL,
    REFERENCE_REQUIRED_COLS,
    SCORE_COL,
    class_col,
    score_col,
)

SLUG = "provincie-utrecht"
NAME = "Provincie Utrecht"

RAW = {
    "inspections": "Rapport_globale_inspecties.xls",
    "gbor": "240226 Excel Textuur Scheuren PU 2026.xlsx",
}

# Both are available here. They produce mutually exclusive column sets and a
# model trained on one cannot be applied to a reference built from the other —
# detect_intensity_cols raises rather than let them mix.
INTENSITY_SOURCES = ("fileradar", "legacy")

DESIGN_LIFE_YEARS = _DEFAULT_DESIGN_LIFE_YEARS

DATE_COL = "datum_inspectie"
ROAD_NR_COL = "weg"
KM_START_COL = "wegvakonderdeel_begin_kilometer_km"
KM_END_COL = "wegvakonderdeel_eind_kilometer_km"

# Cycle paths carry neither the traffic load nor the construction the model is
# keyed on, and were dropped before joining by every caller of this source.
EXCLUDED_ONDERDEELTYPE = ("Fietspad",)

# 0 is this export's "no year recorded" sentinel, not year zero. Normalised to
# NaN here so the contract carries one spelling of missing; the `!= 0` guards
# downstream are harmless against NaN.
UNKNOWN_YEAR_SENTINEL = 0

# What the curve research track needs on top of the contract columns. Kept here
# because the aux-column list is a property of this source's vocabulary.
TIMESERIES_AUX_COLS: dict[str, type] = {
    "bgt_source": str,
    "bgt_complexity": float,
    "wegvakonderdeel_gebruiksfunctie": str,
    "wegvakonderdeel_verhardingstype": str,
    "wegvakonderdeel_verhardingssoort": str,
    "wegvakonderdeel_grondsoort": float,
    MAINTENANCE_YEAR_COL: float,
    "ahn_min": float,
    "ahn_max": float,
    "ahn_diff": float,
    "tree_density": float,
    GEOMETRY_COL: str,
}


def severity_to_crow_class(severity: object) -> str | None:
    """Province severity string -> the canonical CROW-146 class.

    The province spells the pair out ("L, Enige omvang") where the gemeente
    glues it together ("L2"). Both halves are already mapped in constants —
    ernst by ``SEVERITY_TO_ERNST``, omvang by ``SEVERITY_TO_OMVANG`` — so this
    recomposes rather than parsing the string a third time.

    "Geen schade" and the empty "-  (geen omschrijving)" both collapse to G,
    which is what they mean; an unrecognised spelling returns None rather than
    guessing, so it surfaces as a null in the build report.
    """
    if severity not in SEVERITY_TO_ERNST or severity not in SEVERITY_TO_OMVANG:
        return None
    ernst = SEVERITY_TO_ERNST[severity]
    omvang = SEVERITY_TO_OMVANG[severity]
    if ernst == 0 or omvang == 0:
        return "G"
    return f"{('L', 'M', 'E')[ernst - 1]}{omvang}"


def load_segments(
    client_dir: Path,
    shared_dir: Path,
    intensity_source: str = "fileradar",
    intensity_method: Literal["auto", "sjoin", "interp"] = "auto",
) -> tuple[gpd.GeoDataFrame, tuple[str, ...]]:
    """Raw inspections + BGT + national layers -> one row per segment-inspection.

    This is the expensive call: it reads the 8 GB BGT set and every AHN raster.
    ``build_tables`` derives both contract tables from one invocation, and the
    curve research track uses the frame directly because it needs the full
    inspection history per segment, not the flattened score.
    """
    if intensity_source not in INTENSITY_SOURCES:
        raise ValueError(
            f"{NAME} accepts intensity source(s) {INTENSITY_SOURCES}, "
            f"not {intensity_source!r}."
        )
    dmg = load_damage_data(client_dir / RAW["inspections"])
    dmg = dmg[~dmg["wegvakonderdeel_onderdeeltype"].isin(EXCLUDED_ONDERDEELTYPE)]
    print(f"Loaded {len(dmg)} province inspections")

    bgt = load_bgt_data(bgt_paths(shared_dir))
    matched = match_damage_to_bgt(dmg, bgt)
    # Area comes straight off the BGT polygon these rows were matched onto.
    # Measured: all Polygon, no zero areas, median 354 m² — but max 152 627 m²,
    # so a handful of very large wegdelen dominate anything m²-weighted.
    matched[AREA_COL] = matched.geometry.area
    print(f"  matched to BGT: {len(matched)} rows")

    return attach_macro_factors(matched, shared_dir, intensity_source, intensity_method)


def _normalise_maintenance_year(df: pd.DataFrame) -> pd.DataFrame:
    year = df[MAINTENANCE_YEAR_COL].replace(UNKNOWN_YEAR_SENTINEL, np.nan)
    df[MAINTENANCE_YEAR_COL] = year
    df[MAINTENANCE_SOURCE_COL] = np.where(year.notna(), "maintenance", None)
    return df


def _to_reference(
    matched: gpd.GeoDataFrame, intensity_cols: tuple[str, ...]
) -> pd.DataFrame:
    """One row per segment — the most recent inspection of each.

    The source is one row per segment-*inspection*, so collapsing is not
    optional: a reference table with six rows for one wegvak produces six
    predictions for it and puts the same segment on both sides of any split
    that is not grouped by id.
    """
    df = matched.copy()
    df[DATE_COL] = pd.to_datetime(df[DATE_COL], dayfirst=True, errors="coerce")
    df = df.sort_values(DATE_COL)

    before = len(df)
    df = df.drop_duplicates(subset=[ID_COL], keep="last")
    print(f"  reference: {before} segment-inspections -> {len(df)} segments")

    df = _normalise_maintenance_year(df)
    df["road_nr"] = df[ROAD_NR_COL]
    df["road_km_start"] = pd.to_numeric(df[KM_START_COL], errors="coerce")
    df["road_km_end"] = pd.to_numeric(df[KM_END_COL], errors="coerce")

    cols = [
        *(c for c in REFERENCE_REQUIRED_COLS if c != GEOMETRY_COL),
        *intensity_cols,
        *DELIVERY_OPTIONAL_COLS,
        GEOMETRY_COL,
    ]
    out = df[list(dict.fromkeys(cols))].copy()
    out[GEOMETRY_COL] = out[GEOMETRY_COL].to_wkt()
    return out


def _to_inspections(
    matched: gpd.GeoDataFrame, intensity_cols: tuple[str, ...]
) -> pd.DataFrame:
    """One row per segment-inspection, with the severity strings scored.

    Same shape as the gemeente's, so the score model, the leaderboard and the
    calibration gate work on this client unchanged.
    """
    df = matched.copy()
    df[DATE_COL] = pd.to_datetime(df[DATE_COL], dayfirst=True, errors="coerce")
    df = df.dropna(subset=[DATE_COL])
    df[INSPECTION_YEAR_COL] = df[DATE_COL].dt.year
    df[INSPECTION_DATE_COL] = df[DATE_COL]

    df = _normalise_maintenance_year(df)
    df = df[df[MAINTENANCE_YEAR_COL].notna()]

    for kind, col in DAMAGE_KIND_COLS.items():
        if col in df.columns:
            df[score_col(kind)] = df[col].map(DAMAGE_MAPS[kind])
            df[class_col(kind)] = df[col].map(severity_to_crow_class)

    df[AGE_COL] = (df[INSPECTION_YEAR_COL] - df[MAINTENANCE_YEAR_COL]) * 12
    before = len(df)
    df = df[df[AGE_COL] >= 0]
    print(
        f"  inspections: dropped {before - len(df)} predating the last maintenance "
        "(they describe a surface that no longer exists)"
    )

    df[SCORE_COL] = df[score_col("rafeling")]  # default label; --label-col picks another

    kinds = [k for k in DAMAGE_KIND_COLS if score_col(k) in df.columns]
    cols = [
        *(c for c in REFERENCE_REQUIRED_COLS if c != GEOMETRY_COL),
        *intensity_cols,
        AGE_COL,
        INSPECTION_DATE_COL,
    INSPECTION_YEAR_COL,
        SCORE_COL,
        *(score_col(k) for k in kinds),
        *(class_col(k) for k in kinds),
    ]
    return df[list(dict.fromkeys(cols))].copy()


def build_tables(
    client_dir: Path, shared_dir: Path, intensity_source: str = "fileradar"
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """The adapter entry point: raw export -> (reference, inspections)."""
    matched, intensity_cols = load_segments(client_dir, shared_dir, intensity_source)
    return (
        _to_reference(matched, intensity_cols),
        _to_inspections(matched, intensity_cols),
    )
