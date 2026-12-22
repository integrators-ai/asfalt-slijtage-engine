"""Gemeente Utrecht adapter.

Two raw files. ``export hoofdinfra wegdelen.xlsx`` is the asset list: one row
per wegdeel, carrying its own BGT geometry as WKT and one aggregate CROW
beeldkwaliteit letter. ``Inspectiedata wegdelen.xlsx`` is the real per-damage-
type inspection history (22k inspections, 2011-2025, up to 11 per segment) in
CROW ernst+omvang codes, which is what makes this client trainable rather than
inference-only.

The export carries its own geometry, so this adapter never touches the 8 GB BGT
set — the segment WKT goes straight into the reference table.
"""

from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
from shapely import wkt

from roadwear.constants import (
    BEELDKWALITEIT_MAP,
    BEELDKWALITEIT_RANK,
    DESIGN_LIFE_YEARS as _DEFAULT_DESIGN_LIFE_YEARS,
    TARGET_CRS,
)
from roadwear.layers import attach_macro_factors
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

# The CROW-146 vocabulary: G plus three extent levels per severity.
CROW_CLASSES = frozenset(
    ["G"] + [f"{e}{o}" for e in ("L", "M", "E") for o in (1, 2, 3)]
)

SLUG = "gemeente-utrecht"
NAME = "Gemeente Utrecht"

RAW = {
    "assets": "export hoofdinfra wegdelen.xlsx",
    "inspections": "Inspectiedata wegdelen.xlsx",
}

# Fileradar only. The legacy intensity file is province-coverage and would join
# almost nothing inside the city; accepting it would produce a quietly empty
# feature column rather than an error.
INTENSITY_SOURCES = ("fileradar",)

DESIGN_LIFE_YEARS = _DEFAULT_DESIGN_LIFE_YEARS

ASSET_SHEET = "Wegen"
STREET_COL = "openbare ruimtenaam"

# Gemeente vocabulary -> province IMBOR codes, matched on the province's own
# code->description table (the `.1` columns of Rapport_globale_inspecties).
# Only unambiguous matches are mapped; the rest stay NaN and the model's
# OneHotEncoder(handle_unknown="ignore") zeroes them out.
GEBRUIKSFUNCTIE_MAP = {
    "Gebiedsontsluitingsweg": "2GO",
    "Regionale stroomweg": "2SW",
    "Erftoegangsweg": "2ET",
    "Solitair fietspad": "7FP",
}

VERHARDINGSTYPE_MAP = {
    "Dichte deklaag": "AD",
    "ZOAB en open deklagen": "AZ",
    "Oppervlakbehandeling asfalt": "AO",
    "Oppervlakbehandeling beton": "AO",
    "Straatbaksteen": "EG",
    "Betonstraatsteen": "EB",
    "Ongewapend beton": "CO",
    "Gewapend beton": "CO",
}

VERHARDINGSSOORT_MAP = {
    "Asfaltbeton": "AD006",                      # "Asfalt beton"
    "Asfaltbeton dunne laag": "AD016",           # "Dicht asfaltbeton"
    "Emulsie-asfaltbeton": "AD020",              # "Emulsie asfaltbeton"
    "Dunne geluidsreducerende deklaag": "AZ001", # "Geluidsreducerend asfalt"
    "Combinatie deklaag": "AD026",               # "Combinatiedeklaag"
    "Gebakken steen": "EG001",                   # "Gebakken klinkers"
    "Betonsteen": "EB001",                       # "Betonstraatstenen"
    # ponytail: "Steenmastiekasfalt" (871 rows) spans AD008/009/010/014/015 in
    # the province codelist with no way to pick one; left unmapped on purpose.
}

UNKNOWN_YEAR_SENTINEL = 1900

# Latest resurfacing wins; patching ("lappen") and conserving are weaker
# evidence than a new deklaag but are the only signal on most segments.
MAINTENANCE_YEAR_COLS = (
    "Jaar deklaag_GU",
    "Jaar herstraten_GU",
    "Jaar lappen_GU",
    "Jaar vernieuwen_GU",
    "Jaar conserveren_GU",
)

# Inspection sheet column -> damage kind used everywhere downstream.
DAMAGE_COLS = {
    "rafeling": "Rafeling",
    "scheurvorming": "Scheurvorming",
    "dwarsonvlakheid": "Dwarsonvlakheid",
    "oneffenheden": "Oneffenheden",
    "randschade": "Randschade",
}

# The one-per-segment survey verdict. It belongs to the reference table, and
# must be dropped before the inspection join or it reads as that historical
# inspection's own label.
SURVEY_COLS = (SCORE_COL, "beeldkwaliteit", "beeldkwaliteit_rank", "inspectiedatum")

# Client extras carried through the reference table. Not part of the contract;
# downstream ignores them, research scripts use them.
EXTRA_COLS = ("bgt_nummer", *SURVEY_COLS)

INSPECTION_YEAR_RANGE = (2011, 2025)


def _load_assets(path: Path) -> gpd.GeoDataFrame:
    """The asset export, with its vocabulary mapped onto the contract's."""
    df = pd.read_excel(path, sheet_name=ASSET_SHEET)
    geom = gpd.GeoSeries(df["rds coordinaten"].map(wkt.loads), crs=TARGET_CRS)
    gdf = gpd.GeoDataFrame(df, geometry=geom, crs=TARGET_CRS)
    gdf["bgt_complexity"] = gdf.geometry.length
    # The export's geometry is the BGT polygon (its `identificatie` IS the BGT
    # guid), so area needs no extra join. Measured: 3127 Polygon + 219
    # MultiPolygon, no zero areas, 1.71 km² total.
    gdf[AREA_COL] = gdf.geometry.area

    gdf[ID_COL] = gdf["identificatie"]
    gdf["bgt_nummer"] = gdf["bgt nummer"]
    gdf["wegvakonderdeel_gebruiksfunctie"] = gdf["wegcategorie duurzaam veilig"].map(
        GEBRUIKSFUNCTIE_MAP
    )
    gdf["wegvakonderdeel_verhardingstype"] = gdf["type"].map(VERHARDINGSTYPE_MAP)
    gdf["wegvakonderdeel_verhardingssoort"] = gdf["type gedetailleerd"].map(
        VERHARDINGSSOORT_MAP
    )
    # Not present anywhere in the gemeente export; "nan" is a category the
    # province-trained encoder already knows.
    gdf["wegvakonderdeel_grondsoort"] = np.nan

    maint = gdf[list(MAINTENANCE_YEAR_COLS)].max(axis=1)
    source = pd.Series("maintenance", index=gdf.index).where(
        maint.notna(), "construction"
    )
    # 1900 is an unknown-value sentinel, not a date: it appears only in
    # "jaar van aanleg" and every real maintenance column bottoms out at 1950.
    # Left as-is those 14 segments enter the model as 125-year-old roads and
    # anchor the far end of the age axis on a value nobody measured.
    aanleg = gdf["jaar van aanleg"]
    maint = maint.fillna(aanleg)
    # Impute only where the sentinel was, with the mean over the segments that
    # carry a real year. Segments with no year at all stay NaN and are dropped
    # downstream, as before — absent is not the same as placeholder.
    sentinel = maint == UNKNOWN_YEAR_SENTINEL
    maint = maint.mask(sentinel)
    maint = maint.mask(sentinel, round(maint.mean()))
    source = source.where(~sentinel, "imputed_mean")
    gdf[MAINTENANCE_YEAR_COL] = maint
    gdf[MAINTENANCE_SOURCE_COL] = source.where(maint.notna(), None)

    gdf["beeldkwaliteit"] = gdf["Recente beeldkwaliteit_GU"]
    # Weak label only — see BEELDKWALITEIT_MAP for the measured ceiling.
    gdf[SCORE_COL] = gdf["beeldkwaliteit"].map(BEELDKWALITEIT_MAP)
    # Native 5-level ordinal — the label to train a gemeente-only model on.
    gdf["beeldkwaliteit_rank"] = gdf["beeldkwaliteit"].map(BEELDKWALITEIT_RANK)
    gdf["inspectiedatum"] = gdf["Laatste inspectiedatum_GU"]

    # Delivery-schema fields only this export can source. Carrying them here is
    # what lets deliver_geojson.py run without reopening the raw file.
    gdf["road_nr"] = gdf[STREET_COL]
    # A municipal network is not hectometered; no kilometre registration exists.
    gdf["road_km_start"] = np.nan
    gdf["road_km_end"] = np.nan
    return gdf


def normalise_crow_class(code: object) -> str | None:
    """The export's damage code -> a canonical CROW-146 class.

    The gemeente writes ernst and omvang glued together already, so this only
    strips whitespace, upper-cases and rejects anything outside the vocabulary
    rather than letting an unexpected spelling through to a matrix lookup that
    would miss silently.
    """
    if not isinstance(code, str):
        return None
    code = code.strip().upper()
    if code in ("G", ""):
        return "G" if code else None
    return code if code in CROW_CLASSES else None


def severity_to_score(code: object) -> float:
    """CROW ``<ernst><omvang>`` code -> the province's 0-3 omvang score.

    ``G`` is no damage; otherwise the trailing digit is the omvang level
    (1 geringe / 2 enige / 3 grote) and the leading letter is the ernst
    (L/M/E), which the province's _SEVERITY_TO_SCORE also ignores. So
    L1/M1/E1 -> 1 etc., identical to the province scale.
    """
    if not isinstance(code, str):
        return float("nan")
    code = code.strip()
    if code in ("G", ""):
        return 0.0
    return float(code[-1]) if code[-1] in "123" else float("nan")


def _load_reference(
    client_dir: Path, shared_dir: Path, intensity_source: str
) -> pd.DataFrame:
    """Asset export + national layers -> one row per wegdeel."""
    if intensity_source not in INTENSITY_SOURCES:
        raise ValueError(
            f"{NAME} accepts intensity source(s) {INTENSITY_SOURCES}, not "
            f"{intensity_source!r}: the legacy file is province-coverage and "
            "would join almost nothing inside the city."
        )
    gdf = _load_assets(client_dir / RAW["assets"])
    print(f"Loaded {len(gdf)} gemeente wegdelen")

    gdf, intensity_cols = attach_macro_factors(gdf, shared_dir, intensity_source)

    cols = [
        *(c for c in REFERENCE_REQUIRED_COLS if c != GEOMETRY_COL),
        *intensity_cols,
        *DELIVERY_OPTIONAL_COLS,
        *EXTRA_COLS,
        GEOMETRY_COL,
    ]
    out = gdf[list(dict.fromkeys(cols))].copy()
    out["geometry"] = out["geometry"].to_wkt()
    return out


def _load_inspections(client_dir: Path, reference: pd.DataFrame) -> pd.DataFrame:
    """Inspection history joined onto the reference features.

    One row per inspection: segment features + the age of the surface at the
    time of *that* inspection -> the observed score per damage kind.
    """
    insp = pd.read_excel(client_dir / RAW["inspections"])
    insp = insp.drop_duplicates(["GUID", "Inspectiedatum"])
    # Inspectiedatum is a YYYYMMDD *integer*, not a date. Handed to to_datetime
    # as-is it is read as nanoseconds since the epoch and every inspection lands
    # in January 1970 — which still yields the right year via the string slice
    # below, so the error is invisible until something subtracts two dates.
    insp[INSPECTION_DATE_COL] = pd.to_datetime(
        insp["Inspectiedatum"].astype(str).str[:8], format="%Y%m%d", errors="coerce"
    )
    insp[INSPECTION_YEAR_COL] = insp["Inspectiedatum"].astype(str).str[:4].astype(int)
    # One 2005 row and one typo'd "4544" sit outside any plausible survey window.
    lo, hi = INSPECTION_YEAR_RANGE
    insp = insp[insp[INSPECTION_YEAR_COL].between(lo, hi)]
    for kind, col in DAMAGE_COLS.items():
        insp[score_col(kind)] = insp[col].map(severity_to_score)
        # The gemeente already writes the CROW-146 code glued together ("L2"),
        # so the raw class needs only normalising, not reconstructing.
        insp[class_col(kind)] = insp[col].map(normalise_crow_class)

    # Geometry is not needed per inspection, the survey verdict would read as
    # this inspection's label, and the delivery fields are delivery-only.
    drop = (GEOMETRY_COL, *SURVEY_COLS, *DELIVERY_OPTIONAL_COLS)
    ref = reference.drop(columns=[c for c in drop if c in reference.columns])
    print(
        f"{len(insp)} inspections over {insp['GUID'].nunique()} segments; "
        f"{len(ref)} segments in reference"
    )

    df = insp.merge(ref, left_on="GUID", right_on=ID_COL, how="inner")
    print(f"joined: {len(df)} rows over {df[ID_COL].nunique()} segments")

    df[AGE_COL] = (df[INSPECTION_YEAR_COL] - df[MAINTENANCE_YEAR_COL]) * 12
    before = len(df)
    df = df[df[AGE_COL] >= 0]
    print(
        f"dropped {before - len(df)} inspections predating the last maintenance "
        "(they describe a surface that no longer exists)"
    )

    df["beeldkwaliteit"] = df["Beeldkwaliteit KOR"]
    df[SCORE_COL] = df[score_col("rafeling")]  # default label; --label-col picks another

    keep = [c for c in ref.columns] + [
        AGE_COL, INSPECTION_YEAR_COL, INSPECTION_DATE_COL, "beeldkwaliteit", SCORE_COL,
        *(score_col(k) for k in DAMAGE_COLS),
        *(class_col(k) for k in DAMAGE_COLS),
    ]
    return df[list(dict.fromkeys(keep))].copy()


def build_tables(
    client_dir: Path, shared_dir: Path, intensity_source: str = "fileradar"
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """The adapter entry point: raw export -> (reference, inspections)."""
    reference = _load_reference(client_dir, shared_dir, intensity_source)
    inspections = _load_inspections(client_dir, reference)
    return reference, inspections
