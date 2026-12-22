"""BN — carry the last schouw forward, one class worse. The floor to beat.

The briefing describes two naive variants: hold the last score flat, or draw a
straight line through the last two inspections. **Only the flat variant is
implemented**, because the panel's t0 is each wegvak's FIRST inspection, so
every method gets exactly one input observation and there is no "last two" to
draw a line through. Implementing the trend variant would mean reading an
inspection the other methods are not allowed to see, which breaks the
briefing's fairness rule. See ``panel.py``.

BN is in the comparison precisely because it is embarrassingly strong. A
global schouw score barely moves from one year to the next, so "nothing
changed" is close to right at a one- or two-year horizon. Any method that does
not beat BN at the headline 3-5 year horizon is not earning its complexity.

The carried-forward score is offset by one damage class (``SCORE_OFFSET``).
Carrying it forward unchanged made BN a trefkans artefact rather than a
baseline: the metric's zero-score branch scores a hit whenever the curve sits
below 0.5, and on a record that is two-thirds zeros an unchanged t0 score
collects that branch for free, so BN's trefkans measured the share of zeros
and nothing else. One class worse removes the free hits and leaves BN's
trefkans a statement about the method. It costs BN the zero rows and does not
give it crossing times in return: a flat line reaches the observed score at
t* = 0 or never, so non-zero rows remain structural misses. Read BN's trefkans
as a floor, not as a timing claim — c-index and delta planjaar are where BN is
actually dangerous.
"""

from dataclasses import dataclass

import numpy as np
import pandas as pd

from roadwear.benchmark.methods import PlanYear, plan_threshold, plan_thresholds, register
from roadwear.benchmark.pairs import WEGTYPE_GROUP_COL
from roadwear.benchmark.panel import T0_DATE, T0_SCORE
from roadwear.constants import SCORE_SCALE_MAX

# One damage class worse than the last schouw. See the module docstring: this
# is what keeps trefkans a statement about BN instead of about the zero share.
SCORE_OFFSET = 1.0




def _t0_year(segments: pd.DataFrame) -> np.ndarray:
    """Calendar year of t0, as a float with NaN where the date is missing."""
    return segments[T0_DATE].dt.year.to_numpy(dtype=float)


@dataclass
class Naive:
    """BN: the predicted score is the t0 score plus one class, at every horizon."""

    threshold_offset: float = 0.0   # the briefing's threshold sensitivity band
    score_offset: float = SCORE_OFFSET
    code: str = "BN"
    name: str = "BN — naief, laatste schouw +1 klasse doorgetrokken"
    supports_scores: bool = True
    available: bool = True

    def fit(self, panel, train_segments: pd.DataFrame) -> None:
        """Nothing to learn: BN carries no state beyond its threshold."""

    def scores(self, segments: pd.DataFrame, ages_years: np.ndarray) -> np.ndarray | None:
        # ages_years is deliberately unused — that is the whole method.
        return self._curve(segments)

    def _curve(self, segments: pd.DataFrame) -> np.ndarray:
        """The flat line, offset and clipped to the damage scale.

        scores() and planyear() both read it, so BN cannot predict a score it
        would not plan on.
        """
        score = segments[T0_SCORE].to_numpy(dtype=float) + self.score_offset
        return np.clip(score, 0.0, SCORE_SCALE_MAX)

    def planyear(self, segments: pd.DataFrame) -> PlanYear:
        """"Now" if the flat line is already over the threshold, else never.

        A flat line crosses a threshold at most once, and only if it starts on
        the far side of it. So BN has exactly two answers: "t0" and "never".
        The offset moves the line, not the shape — a wegvak one class below the
        guideline now plans at t0 instead of never — and a method that answers
        only "now" or "never" is still useless for planning however well it
        scores on R². ``no_end`` carries that rather than a 9999 sentinel.
        """
        over = self._curve(segments) >= plan_thresholds(segments, self.threshold_offset)
        return PlanYear(
            year=np.where(over, _t0_year(segments), np.nan),
            no_end=~over,
        )


BN = register(Naive())

__all__ = ["BN", "Naive", "SCORE_OFFSET", "plan_thresholds"]
