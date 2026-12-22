"""Damage-scale maps and inference defaults."""

_SEVERITY_TO_SCORE: dict[str, int] = {
    "G, Geen schade": 0,
    "L, Geringe omvang": 1,
    "E, Geringe omvang": 1,
    "M, Geringe omvang": 1,
    "L, Enige omvang": 2,
    "E, Enige omvang": 2,
    "M, Enige omvang": 2,
    "L, Grote omvang": 3,
    "E, Grote omvang": 3,
    "M, Grote omvang": 3,
    "-  (geen omschrijving)": 0,
}

rafeling_map = dict(_SEVERITY_TO_SCORE)
scheurvorming_map = dict(_SEVERITY_TO_SCORE)
dwarsonvlakheid_map = dict(_SEVERITY_TO_SCORE)
oneffenheden_map = dict(_SEVERITY_TO_SCORE)
randschade_map = dict(_SEVERITY_TO_SCORE)

DAMAGE_MAPS: dict[str, dict] = {
    "rafeling": rafeling_map,
    "scheurvorming": scheurvorming_map,
    "dwarsonvlakheid": dwarsonvlakheid_map,
    "oneffenheden": oneffenheden_map,
    "randschade": randschade_map,
}

DAMAGE_KIND_COLS: dict[str, str] = {
    "rafeling": "a-rafeling.1",
    "scheurvorming": "a-scheurvorming.1",
    "dwarsonvlakheid": "a-dwarsonvlakheid.1",
    "oneffenheden": "a-oneffenheden.1",
    "randschade": "a-randschade.1",
}

DEFAULT_AS_OF_YEAR = 2025
DEFAULT_SCORE_DIVISOR = 20.0
DEFAULT_DAMAGE_THRESHOLD = 1.66
DEFAULT_CLIP_MIN = 1
DEFAULT_CLIP_MAX = 9
DEFAULT_HORIZONS_MONTHS = (12, 24, 60, 120)

TARGET_CRS = "EPSG:28992"


# --- Gemeente Utrecht CROW beeldkwaliteit -> province 0-3 damage score ---------
#
# The gemeente export carries one aggregate CROW beeldkwaliteit letter per
# wegdeel instead of the province's per-damage-type severity strings. Both
# scales are ordinals over the *extent* of visible damage, which is also what
# _SEVERITY_TO_SCORE keys on (the "omvang" half of the severity string drives
# the score; the G/L/M/E "ernst" half is ignored), so the levels line up:
#
#   A+ zeer goed / A goed -> "Geen schade"      -> 0
#   B  voldoende          -> "Geringe omvang"   -> 1
#   C  matig              -> "Enige omvang"     -> 2
#   D  onvoldoende        -> "Grote omvang"     -> 3
#
# Known ceiling, measured on province data where both an aggregate verdict
# (wegvakonderdeel_resultaat_inspectie) and the per-type scores exist for the
# same inspection: rho = 0.48 (rafeling) / 0.46 (scheurvorming), and the
# aggregate is non-monotone at its worst level. An aggregate->per-type mapping
# therefore cannot beat rho ~= 0.47 even within one organisation on one scale;
# across organisations expect less. Treat the result as a weak label, not as
# equivalent to a real per-type inspection.
#
# ponytail: a quantile-matched alternative (align the gemeente letter shares to
# the province score shares) was computed and rejected — it comes out
# damage-type dependent (D -> 2 for rafeling but D -> 1 for scheurvorming) and
# it assumes the two networks have the same true damage distribution, which is
# the thing you would want to measure rather than bake in.
# Measured, after the fact: the 4-level collapse is defensible against the
# province's PER-TYPE score distributions (gemeente 83.6% at 0, vs province
# 77.6% rafeling / 88.0% scheurvorming) but optimistic against the province's
# worst-of-all-types aggregate (57.3% at 0) — and the gemeente letter IS an
# aggregate, so that is arguably the fairer comparison. Shifting the mapping up
# a level to compensate (A -> 1) over-corrects badly: it puts only 4.7% at 0.
# Whether the remaining gap is mapping bias or the city's main-road network
# genuinely being in better condition than rural province roads cannot be
# settled from these two files.
#
# It matters less than it looks. Spearman is invariant to monotone relabelling,
# so on a gemeente-trained model every candidate encoding scores the same
# (rho +0.29..+0.35) and the resulting segment rankings agree at rho +0.88..+0.98.
# Use this map only when province-comparable UNITS are needed (e.g. reusing
# DEFAULT_DAMAGE_THRESHOLD). For a gemeente-native model prefer
# BEELDKWALITEIT_RANK, which collapses nothing.
BEELDKWALITEIT_MAP: dict[str, int] = {
    "A+": 0,
    "A": 0,
    "B": 1,
    "C": 2,
    "D": 3,
}

# The raw CROW ordinal, best -> worst, with nothing collapsed. A+ is genuinely
# separable from A in the data (median age 12y vs 17y, intensity 3500 vs 5783),
# so merging them discards real signal for no gain once province comparability
# is off the table.
BEELDKWALITEIT_RANK: dict[str, int] = {
    "A+": 0,
    "A": 1,
    "B": 2,
    "C": 3,
    "D": 4,
}


# --- Delivery format (the *_year_prediction GeoJSON handed to the client) ------
#
# Theoretical design life in years, keyed on the IMBOR verhardingstype code that
# build_features_gemeente.py maps onto. Drives theoretische_onderhoudsjaar =
# jaar_laatste_onderhoud + levensduur. The gemeente export's own
# "theoretisch eindjaar" column is empty (0/3346), so this table is the only
# source for it. Edit here if the asset manager's figures differ.
DESIGN_LIFE_YEARS: dict[str, int] = {
    "AD": 15,   # dichte deklaag
    "AZ": 11,   # ZOAB en open deklagen
    "AO": 7,    # oppervlakbehandeling
    "EB": 30,   # betonstraatsteen
    "EG": 30,   # straatbaksteen
    "CO": 40,   # beton
}
DEFAULT_DESIGN_LIFE_YEARS = 15

# The delivered *_year_prediction fields are integers on a 1-9 scale, while the
# score model outputs a 0-3 damage score. This is a presentation remap only.
#
# NOT the old curve pipeline's formula. That was clip(round(raw / 20), 1, 9),
# which assumed `raw` was an exponential curve value that could run to the
# hundreds. Applied to a bounded 0-3 score it returns 1 for every segment --
# measured: all 3341. The linear map below spans the full 1-9 range instead.
SCORE_TO_DELIVERY_MIN = 1
SCORE_TO_DELIVERY_MAX = 9
SCORE_SCALE_MAX = 3.0


# --- CROW 146/147 <ernst><omvang> codes --------------------------------------
#
# Every damage observation carries two independent ordinals, not one:
#   ernst  = how bad the damage is   -- L licht / M matig / E ernstig
#   omvang = how much of the segment it covers -- 1 geringe / 2 enige / 3 grote
# "G" (geen schade) is zero on both. The gemeente writes them glued together
# ("L2"); the province spells the same pair out ("L, Enige omvang").
#
# The rest of the pipeline historically kept only the omvang digit (see
# _SEVERITY_TO_SCORE). These two maps keep both, so a model can emit a curve
# per dimension instead of one curve for the extent alone.
CROW_ERNST_MAP: dict[str, int] = {"G": 0} | {
    f"{e}{o}": rank for rank, e in enumerate(("L", "M", "E"), 1) for o in (1, 2, 3)
}
CROW_OMVANG_MAP: dict[str, int] = {"G": 0} | {
    f"{e}{o}": o for e in ("L", "M", "E") for o in (1, 2, 3)
}

# Province spelling of the same two dimensions, keyed like _SEVERITY_TO_SCORE.
SEVERITY_TO_ERNST: dict[str, int] = {
    k: {"G": 0, "L": 1, "M": 2, "E": 3}[k[0]] for k in _SEVERITY_TO_SCORE if k[0] in "GLME"
} | {"-  (geen omschrijving)": 0}
SEVERITY_TO_OMVANG: dict[str, int] = dict(_SEVERITY_TO_SCORE)

CROW_DIMENSION_MAPS: dict[str, dict[str, int]] = {
    "ernst": CROW_ERNST_MAP,
    "omvang": CROW_OMVANG_MAP,
}
