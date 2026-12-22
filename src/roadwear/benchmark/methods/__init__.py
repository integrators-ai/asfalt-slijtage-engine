"""The six methods, behind one interface.

Everything downstream — the runner, the metrics, the report — iterates this
registry and never special-cases a code. The two awkward methods are handled
by capability flags rather than by branches scattered through the pipeline:

* **B3 has no score curve.** The restlevensduur matrix returns an interval in
  years and nothing else, so there is no R² and no trefkans for it.
  ``supports_scores = False``; its pair rows carry a null ``predicted_score``
  and the score metrics skip nulls.
* **B3's tables are licensed.** CROW holds the copyright on Wegbeheer 2019, so
  the matrices live in a gitignored config that is not in this repo. Without
  it ``available`` is False, every B3 column reports "n.v.t.", and the run
  continues. No other module knows B3 is missing.

A method is asked two questions, both against the panel's segments:

    scores(segments, ages_years)  -> the 0-3 damage score at those ages
    planyear(segments)            -> the year the guideline is reached

``scores`` returning None means "cannot answer", which is different from
answering badly, and is why B3 scores no R².
"""

from dataclasses import dataclass
from typing import Protocol, runtime_checkable

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class PlanYear:
    """When a method says the wegvak reaches the maintenance guideline.

    ``year`` is the point estimate the plan is built on. For an interval
    method it is the LOWER bound, because that is how a beheersysteem reads
    the matrix — the earliest year the road might need work is the year it is
    scheduled. ``lo``/``hi`` carry the interval where one exists.

    ``no_end`` is not a missing value: it is the model's answer that the
    guideline is never reached. Expected for dab under CROW, where Q = 1.52
    lies below k1 = 1.96. Those wegvakken are reported separately and kept out
    of every average, per the briefing.
    """

    year: np.ndarray            # float, NaN where no_end
    lo: np.ndarray | None = None
    hi: np.ndarray | None = None
    no_end: np.ndarray | None = None


@runtime_checkable
class Method(Protocol):
    code: str
    name: str
    supports_scores: bool
    available: bool

    def fit(self, panel, train_segments: pd.DataFrame) -> None:
        """Learn whatever this method learns from the training folds.

        A no-op for BN, B0, B1 and B3 — they carry no fitted state. B2 fits
        per wegvak at predict time, not here. Used by the starred variants
        (B1*/B2*), which estimate lambda_bar and s2_lambda per deklaagtype on
        the training folds only, and by AI.
        """

    def scores(self, segments: pd.DataFrame, ages_years: np.ndarray) -> np.ndarray | None:
        """The predicted 0-3 damage score for each row at its given age."""

    def planyear(self, segments: pd.DataFrame) -> PlanYear:
        """The year each wegvak reaches the maintenance guideline."""


REGISTRY: dict[str, Method] = {}


def register(method: Method) -> Method:
    REGISTRY[method.code] = method
    return method


def available_methods() -> dict[str, Method]:
    """Only the methods that can actually answer in this environment."""
    return {code: m for code, m in REGISTRY.items() if m.available}


__all__ = [
    "REGISTRY",
    "Method",
    "PlanYear",
    "MAX_PLAN_YEARS",
    "available_methods",
    "plan_threshold",
    "plan_thresholds",
    "register",
]


# --- the planning threshold --------------------------------------------------
#
# The briefing derives it from the CROW maintenance guideline, expressed on the
# AsfaltAI 0-3 score (Mappings §5):
#
#   higher order (wegtype 1-2): lowest score of M2 and E2
#   lower order  (wegtype 3-7): lowest score of M3 and E2
#
# MEASURED CONSEQUENCE, and it matters for how the report is read. The 0-3
# score is the *omvang* digit alone — CROW_OMVANG_MAP maps M2 and E2 both to 2,
# and M3 to 3. So the higher-order threshold is min(2, 2) = 2 and the
# lower-order threshold is min(3, 2) = 2. **They are identical.**
#
# The score scale cannot see the difference between the two guidelines, because
# the difference lives in the ernst half it discards. Combined with the fact
# that the matig arm of the guideline is unreachable for every deklaagtype but
# sma, this means the wegtype split — a primary breakdown dimension in the
# briefing — is very nearly vacuous for rafeling. The split is still carried
# through the whole pipeline so the report can show that it makes no
# difference, rather than quietly omitting it.
PLAN_THRESHOLD: dict[str, float] = {"1-2": 2.0, "3-7": 2.0}

# Beyond this horizon the honest answer is "geen einde" rather than a number.
# Past every deklaagtype's design life, so a crossing further out cannot inform
# a maintenance plan.
#
# NOT cosmetic. B2 fits lambda per wegvak from the single t0 observation, and a
# wegvak observed as G (no damage) drives that MLE to its 1e-4 floor — measured,
# B2's median planjaar came out at year 35 366. A number like that is not a late
# planjaar, it is the model saying it has no information; it belongs in no_end,
# where it stays out of every average, rather than dragging a mean planjaar into
# the next geological era.
MAX_PLAN_YEARS = 60.0

# The briefing's sensitivity band around the threshold.
THRESHOLD_SENSITIVITY = (-0.5, 0.5)

# The AsfaltAI curve flattens at 3.0, which makes a planjaar read off a
# threshold of exactly 3.0 unstable. The briefing caps it at 2.9.
MAX_STABLE_THRESHOLD = 2.9


def plan_threshold(wegtypegroep: str, offset: float = 0.0) -> float:
    """Threshold for one wegtype group, clipped where the curve goes flat."""
    return min(PLAN_THRESHOLD[wegtypegroep] + offset, MAX_STABLE_THRESHOLD)


def plan_thresholds(segments: pd.DataFrame, offset: float = 0.0) -> np.ndarray:
    """The planning threshold per row. Looked up rather than assumed constant.

    Both groups currently resolve to 2.0 on the omvang-only 0-3 scale — see
    PLAN_THRESHOLD above for why that is a property of the scale, not a
    shortcut taken here. Kept per row so the split starts working on its own
    the day the score carries ernst as well.
    """
    from roadwear.benchmark.pairs import WEGTYPE_GROUP_COL

    return np.array(
        [plan_threshold(g, offset) for g in segments[WEGTYPE_GROUP_COL]], dtype=float
    )
