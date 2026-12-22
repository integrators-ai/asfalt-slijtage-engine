"""B0 — the theoretical design life, the number a beheerder already has.

B0 is what a wegbeheerder gets for free from the asset register: a surface
type has a design life in years, so the planjaar is the construction year plus
that life. No inspection is used at all, which is both its weakness and the
reason it is in the comparison — it is the answer that costs nothing.

**The score curve is a convention, not a model.** B0 in practice yields only a
planning year; it has no opinion about how damaged a surface is halfway
through its life. To put it on the same R² scale as the others the briefing
draws the simplest line that respects the one thing B0 does claim: the surface
is new (score 0) at construction and exactly at the maintenance threshold at
the end of its design life. Everything between is linear interpolation. Read a
B0 score as "fraction of design life consumed, rescaled", not as a prediction
of what an inspector would write down.
"""

from dataclasses import dataclass

import numpy as np
import pandas as pd

from roadwear.benchmark.methods import PlanYear, plan_thresholds, register
from roadwear.constants import (
    DEFAULT_DESIGN_LIFE_YEARS,
    DESIGN_LIFE_YEARS,
    SCORE_SCALE_MAX,
)
from roadwear.schema import MAINTENANCE_YEAR_COL

VERHARDINGSTYPE_COL = "wegvakonderdeel_verhardingstype"


def _design_life(segments: pd.DataFrame) -> np.ndarray:
    """Theoretical design life in years, per wegvak.

    Keyed on the IMBOR verhardingstype, which is the coarse code every adapter
    fills. A type with no entry falls back to the 15-year default rather than
    dropping the wegvak, so B0 answers for every row in the panel and the
    fairness invariant in ``pairs.validate_pairs`` holds.
    """
    return (
        segments[VERHARDINGSTYPE_COL]
        .map(DESIGN_LIFE_YEARS)
        .fillna(DEFAULT_DESIGN_LIFE_YEARS)
        .to_numpy(dtype=float)
    )


@dataclass
class DesignLife:
    """B0: a straight line from 0 at construction to the threshold at end of life."""

    threshold_offset: float = 0.0   # the briefing's threshold sensitivity band
    code: str = "B0"
    name: str = "B0 — theoretische levensduur"
    supports_scores: bool = True
    available: bool = True

    def fit(self, panel, train_segments: pd.DataFrame) -> None:
        """Nothing to learn: the design-life table is a constant of the asset register."""

    def scores(self, segments: pd.DataFrame, ages_years: np.ndarray) -> np.ndarray | None:
        age = np.asarray(ages_years, dtype=float)
        life = _design_life(segments)
        # Past the design life the line keeps rising; clipping at the top of
        # the 0-3 scale stops a 40-year-old road from predicting a score of 7,
        # which is not a number an inspector can write down.
        threshold = plan_thresholds(segments, self.threshold_offset)
        return np.clip(threshold * age / life, 0.0, SCORE_SCALE_MAX)

    def planyear(self, segments: pd.DataFrame) -> PlanYear:
        """Construction year plus design life. Always an answer, never ``no_end``.

        Note this is anchored on the construction year, not on t0: B0 never
        looks at an inspection, so a wegvak already past its design life gets a
        planjaar in the past. That is the honest reading of the method and the
        source of most of its error.
        """
        year = (
            segments[MAINTENANCE_YEAR_COL].to_numpy(dtype=float) + _design_life(segments)
        )
        return PlanYear(year=year, no_end=np.zeros(len(segments), dtype=bool))


B0 = register(DesignLife())

__all__ = ["B0", "DesignLife"]
