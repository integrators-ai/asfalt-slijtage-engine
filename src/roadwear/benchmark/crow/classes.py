"""CROW-146 global inspection codes <-> surface shares, both directions.

A global inspection does not report a distribution. It reports one code: the
worst severity present on the wegvak, plus how much of it there is. Comparing
that against a model -- or against AsfaltAI -- means pushing both onto the
same scale, which is what these two functions do.

The conversion is lossy in both directions and the table below is the whole
of it. Each code maps to a *range* of surface splits, so ``class_to_shares``
takes a bound: "middle" for a point estimate, "lower"/"upper" to carry the
code's own uncertainty through a comparison.
"""

from typing import Mapping, Sequence

from roadwear.benchmark.crow.model import SEVERITIES

# Share of the ernstig class above which it is treated as present at all.
# Global inspection notes a sliver of ernstig that a model will rarely put
# exactly at zero, so the comparison needs a detection threshold; 1% is the
# default and 0.5% / 2% are the sensitivity arms.
DEFAULT_ERNSTIG_THRESHOLD = 0.01

# Extent bands, as the lower edge of each omvang step. Identical for licht
# and matig (gering / enig / groot at 5% / 30% / 50%); ernstig is graded
# finer at the bottom because any ernstig at all is already a finding.
_EXTENT_EDGES = (0.05, 0.30, 0.50)
_EXTENT_EDGES_ERNSTIG = (0.0, 0.05, 0.30)

_MATIG_MIN = 0.05
_LICHT_MIN = 0.05


def _ernstig_row(pct: float) -> tuple[float, float, float]:
    """(licht, matig, ernstig) for an E code at ``pct`` ernstig.

    For the E codes the inspection says nothing about the surface that is not
    ernstig -- the code is "worst severity present", and the rest is simply
    unreported. Splitting the remainder half licht, half matig is the
    briefing's convention. It implies geen = 0, which is pessimistic, and is
    the single largest source of disagreement when an E-coded wegvak is
    compared against a model's distribution.
    """
    rest = 100.0 - pct
    return (rest / 2.0, rest / 2.0, pct)


# (licht, matig, ernstig) in percent of surface, per code and per bound.
# G's upper bound is strictly below 5% licht and E1's lower bound strictly
# above 0% ernstig; both are stored as the closed value, because an open
# bound has no number.
_TABLE: dict[str, dict[str, tuple[float, float, float]]] = {
    "G": {"lower": (0.0, 0.0, 0.0), "upper": (5.0, 0.0, 0.0), "middle": (0.0, 0.0, 0.0)},
    "L1": {"lower": (5.0, 0.0, 0.0), "upper": (30.0, 0.0, 0.0), "middle": (17.5, 0.0, 0.0)},
    "L2": {"lower": (30.0, 0.0, 0.0), "upper": (50.0, 0.0, 0.0), "middle": (40.0, 0.0, 0.0)},
    "L3": {"lower": (50.0, 0.0, 0.0), "upper": (75.0, 0.0, 0.0), "middle": (62.5, 0.0, 0.0)},
    "M1": {"lower": (35.0, 5.0, 0.0), "upper": (10.0, 30.0, 0.0), "middle": (22.5, 17.5, 0.0)},
    "M2": {"lower": (10.0, 30.0, 0.0), "upper": (0.0, 50.0, 0.0), "middle": (5.0, 40.0, 0.0)},
    "M3": {"lower": (0.0, 50.0, 0.0), "upper": (0.0, 75.0, 0.0), "middle": (0.0, 62.5, 0.0)},
    "E1": {"lower": _ernstig_row(0.0), "upper": _ernstig_row(5.0), "middle": _ernstig_row(2.5)},
    "E2": {"lower": _ernstig_row(5.0), "upper": _ernstig_row(30.0), "middle": _ernstig_row(17.5)},
    "E3": {"lower": _ernstig_row(30.0), "upper": _ernstig_row(75.0), "middle": _ernstig_row(40.0)},
}

CODES: tuple[str, ...] = tuple(_TABLE)


def class_to_shares(code: str, bound: str = "middle") -> dict[str, float]:
    """Surface shares for one CROW-146 code, as fractions summing to 1."""
    licht, matig, ernstig = _TABLE[code][bound]
    geen = 100.0 - licht - matig - ernstig
    return dict(zip(SEVERITIES, (geen / 100.0, licht / 100.0, matig / 100.0, ernstig / 100.0)))


def _extent(share: float, edges: tuple[float, float, float]) -> int:
    """Omvang step 1-3 for a share, given that severity's band edges."""
    return 1 + sum(share >= edge for edge in edges[1:])


def shares_to_class(
    shares: Mapping[str, float] | Sequence[float],
    ernstig_threshold: float = DEFAULT_ERNSTIG_THRESHOLD,
) -> str:
    """The CROW-146 code a distribution of surface shares would be inspected as.

    The decisive severity is the worst one that clears its own presence
    threshold; its share then picks the omvang step. Everything below the
    decisive severity is discarded, which is exactly the information a global
    inspection throws away.
    """
    if not isinstance(shares, Mapping):
        shares = dict(zip(SEVERITIES, shares))

    if shares["ernstig"] >= ernstig_threshold:
        return f"E{_extent(shares['ernstig'], _EXTENT_EDGES_ERNSTIG)}"
    if shares["matig"] >= _MATIG_MIN:
        return f"M{_extent(shares['matig'], _EXTENT_EDGES)}"
    if shares["licht"] >= _LICHT_MIN:
        return f"L{_extent(shares['licht'], _EXTENT_EDGES)}"
    return "G"


__all__ = [
    "CODES",
    "DEFAULT_ERNSTIG_THRESHOLD",
    "class_to_shares",
    "shares_to_class",
]
