"""Contract vocabulary -> CROW deklaagtype and wegtypegroep.

These mappings are **shared, not per-client** — which is the payoff of the
adapter layer. The briefing proposes a separate wegtype table per source,
because each source spells its road categories differently. By the time a row
reaches here its adapter has already normalised that spelling to IMBOR, so one
table covers every client and a new client inherits it for free.

Every row carries a ``status``. ``PROPOSED`` rows are this module's reading of
the briefing and **must be confirmed by the wegbeheerder before any result is
published** — the briefing requires it, and a silently wrong deklaagtype moves
a wegvak between CROW parameter sets without any error appearing.
``frequency_table`` produces the confirmation sheet.
"""

from dataclasses import dataclass
from typing import Literal

import pandas as pd

from roadwear.schema import AREA_COL, ID_COL

Status = Literal["confirmed", "proposed"]
Group = Literal["exact", "benaderd", "uitgesloten"]

EXACT_TYPES: tuple[str, ...] = ("zoab", "dab", "sma", "emu", "ob")

# Wegtype groups, by maintenance guideline for rafeling.
HIGHER_ORDER = "1-2"   # CROW wegtype 1-2 -> guideline 30% matig or 5% ernstig
LOWER_ORDER = "3-7"    # CROW wegtype 3-7 -> guideline 50% matig or 5% ernstig


@dataclass(frozen=True)
class Deklaag:
    """How one source code resolves into the CROW comparison."""

    group: Group
    crow_type: str | None       # the CROW parameter set, or the reference type
    status: Status
    note: str = ""

    @property
    def is_reference(self) -> bool:
        """True when the CROW parameters are borrowed, not this type's own."""
        return self.group == "benaderd"


# --- verhardingssoort: the specific code, resolved first ---------------------
#
# Descriptions are the province codelist's own, carried over from the adapter's
# VERHARDINGSSOORT_MAP so the two cannot drift apart unnoticed.
BY_VERHARDINGSSOORT: dict[str, Deklaag] = {
    "AD006": Deklaag("exact", "dab", "proposed", "Asfalt beton"),
    "AD016": Deklaag("exact", "dab", "proposed", "Dicht asfaltbeton"),
    "AD020": Deklaag("exact", "emu", "proposed", "Emulsie asfaltbeton"),
    "AD026": Deklaag("benaderd", "zoab", "proposed",
                     "Combinatiedeklaag: open asfalt filled with cement mortar"),
    "AZ001": Deklaag("benaderd", "sma", "proposed",
                     "Dunne geluidsreducerende deklaag"),
    "EB001": Deklaag("uitgesloten", None, "proposed", "Betonstraatstenen"),
    "EG001": Deklaag("uitgesloten", None, "proposed", "Gebakken klinkers"),
    # Steenmastiekasfalt spans AD008/009/010/014/015 in the province codelist.
    # The gemeente adapter deliberately leaves its "Steenmastiekasfalt" rows
    # unmapped because there is no way to pick one, so sma resolves here only
    # for province rows that carry a specific code.
    "AD008": Deklaag("exact", "sma", "proposed", "Steenmastiekasfalt"),
    "AD009": Deklaag("exact", "sma", "proposed", "Steenmastiekasfalt"),
    "AD010": Deklaag("exact", "sma", "proposed", "Steenmastiekasfalt"),
    "AD014": Deklaag("exact", "sma", "proposed", "Steenmastiekasfalt"),
    "AD015": Deklaag("exact", "sma", "proposed", "Steenmastiekasfalt"),
}

# --- verhardingstype: the coarse code, the fallback -------------------------
BY_VERHARDINGSTYPE: dict[str, Deklaag] = {
    "AD": Deklaag("exact", "dab", "confirmed", "asfalt dicht (bevestigd)"),
    "AZ": Deklaag("exact", "zoab", "proposed",
                  "always t_k = 3; check the share of non-zoab in this group"),
    # KNOWN COLLISION, must be resolved with the wegbeheerder before publishing.
    # The briefing reads a bare "AO" as open asphalt that is not zoab, and gives
    # "Oppervlaktebehandeling asfalt" its own exact type (ob). But the gemeente
    # adapter maps BOTH "Oppervlakbehandeling asfalt" and "Oppervlakbehandeling
    # beton" onto AO, so for gemeente rows this code means a surface dressing,
    # not open asphalt. Resolved here the briefing's way, which is the
    # conservative reading (benaderd, reported separately), but it is wrong for
    # some gemeente rows either way.
    "AO": Deklaag("benaderd", "zoab", "proposed",
                  "COLLISION: open asphalt vs oppervlakbehandeling — confirm"),
    "O1": Deklaag("exact", "ob", "proposed", "probably single surface dressing"),
    "CO": Deklaag("uitgesloten", None, "proposed", "probably unreinforced concrete"),
    "EB": Deklaag("uitgesloten", None, "proposed", "probably concrete elements"),
    "EG": Deklaag("uitgesloten", None, "proposed", "probably baked elements"),
    "ET": Deklaag("uitgesloten", None, "proposed", "probably tile elements"),
}

UNKNOWN = Deklaag("uitgesloten", None, "confirmed", "unknown or empty")

# --- B3: the Wegbeheer 2019 matrix groups -----------------------------------
#
# emu has no matrix of its own and does not belong to any other group, so B3 is
# "n.v.t." for emulsieasfaltbeton and those wegvakken are reported separately.
B3_DEKLAAGGROEP: dict[str, str | None] = {
    "zoab": "geluidsreducerend",
    "sma": "dicht",
    "dab": "dicht",
    "ob": "oppervlakbehandeling",
    "emu": None,
}

# --- wegtype: IMBOR gebruiksfunctie -> guideline group ----------------------
#
# One table for every client, because adapters already normalise to IMBOR.
# Unknown resolves to the lower order (the laxer guideline, M3) and is marked,
# so the report can show the sensitivity of treating it as higher order.
BY_GEBRUIKSFUNCTIE: dict[str, str] = {
    "2SW": HIGHER_ORDER,   # stroomweg
    "2GO": HIGHER_ORDER,   # gebiedsontsluitingsweg
    "2ET": LOWER_ORDER,    # erftoegangsweg / woonstraat
    "7FP": LOWER_ORDER,    # fietspad
}
UNKNOWN_WEGTYPE = LOWER_ORDER


def resolve_deklaag(verhardingssoort: object, verhardingstype: object) -> Deklaag:
    """Most specific code wins; fall back to the coarse one; else unknown."""
    if isinstance(verhardingssoort, str) and verhardingssoort in BY_VERHARDINGSSOORT:
        return BY_VERHARDINGSSOORT[verhardingssoort]
    if isinstance(verhardingstype, str) and verhardingstype in BY_VERHARDINGSTYPE:
        return BY_VERHARDINGSTYPE[verhardingstype]
    return UNKNOWN


def resolve_wegtype(gebruiksfunctie: object) -> tuple[str, bool]:
    """Returns ``(group, was_unknown)``; unknown is marked, not hidden."""
    if isinstance(gebruiksfunctie, str) and gebruiksfunctie in BY_GEBRUIKSFUNCTIE:
        return BY_GEBRUIKSFUNCTIE[gebruiksfunctie], False
    return UNKNOWN_WEGTYPE, True


def annotate(reference: pd.DataFrame) -> pd.DataFrame:
    """Add deklaagtype, deklaag_groep, wegtypegroep and their status flags."""
    resolved = [
        resolve_deklaag(s, t)
        for s, t in zip(
            reference["wegvakonderdeel_verhardingssoort"],
            reference["wegvakonderdeel_verhardingstype"],
        )
    ]
    wegtypes = [resolve_wegtype(g) for g in reference["wegvakonderdeel_gebruiksfunctie"]]

    out = reference.copy()
    out["deklaagtype"] = [d.crow_type for d in resolved]
    out["deklaag_groep"] = [d.group for d in resolved]
    out["deklaag_status"] = [d.status for d in resolved]
    out["b3_deklaaggroep"] = [
        B3_DEKLAAGGROEP.get(d.crow_type) if d.crow_type else None for d in resolved
    ]
    out["wegtypegroep"] = [w for w, _ in wegtypes]
    out["wegtype_unknown"] = [u for _, u in wegtypes]
    return out


def frequency_table(reference: pd.DataFrame, source: str) -> pd.DataFrame:
    """The confirmation sheet the briefing requires before any analysis.

    One row per source code actually present, with how many wegvakken and how
    many m² ride on it. This is what goes to the wegbeheerder: the cost of a
    wrong mapping is visible in m², so the rows worth arguing about are obvious.
    """
    annotated = annotate(reference)
    grouped = (
        annotated.groupby(
            [
                "wegvakonderdeel_verhardingstype",
                "wegvakonderdeel_verhardingssoort",
                "deklaag_groep",
                "deklaagtype",
                "deklaag_status",
            ],
            dropna=False,
        )
        .agg(n_wegvakken=(ID_COL, "size"), m2=(AREA_COL, "sum"))
        .reset_index()
    )
    grouped.insert(0, "bron", source)
    return grouped.sort_values("m2", ascending=False).reset_index(drop=True)


__all__ = [
    "B3_DEKLAAGGROEP",
    "BY_GEBRUIKSFUNCTIE",
    "BY_VERHARDINGSSOORT",
    "BY_VERHARDINGSTYPE",
    "EXACT_TYPES",
    "HIGHER_ORDER",
    "LOWER_ORDER",
    "Deklaag",
    "annotate",
    "frequency_table",
    "resolve_deklaag",
    "resolve_wegtype",
]
