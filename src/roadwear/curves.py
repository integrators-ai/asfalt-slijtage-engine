"""Exponential-decay curve form used as the regression target."""

import numpy as np
from scipy.optimize import curve_fit

# The form the REGRESSION targets: two coefficients per segment. An older
# 3-parameter variant (p1 + exp(p3*(x - p2))) was plumbed through the whole
# pipeline, was never the default, produced one artefact in May and was
# removed rather than carried. CURVE_MODE still guards bundles pickled then.
#
# ``exp_decay_3p`` below is NOT that variant coming back. Nothing regresses
# onto three coefficients: p3 is solved at inference from a measured
# inspection, so the model's output is unchanged and every bundle stays 2p.
CURVE_MODE = "2p"

# Below this the curve is flat in x and no shift can move it through a point.
_DEGENERATE_RATE = 1e-12
# A target at or under the curve's floor is unreachable; the shift puts the
# curve as low as it goes instead of returning NaN, which would drop the row
# out of the metrics and score the method on fewer pairs than the others.
_FLOOR_EPSILON = 1e-6


def exp_decay_2p(x, p1, p2):
    return p1 + np.exp(p2 * x)


def exp_decay_3p(x, p1, p2, p3):
    """``exp_decay_2p`` shifted along the age axis by ``p3`` months.

    ``p3 = 0`` is exactly ``exp_decay_2p``. Because

        p1 + exp(p2 * (x + p3)) == p1 + exp(p2 * p3) * exp(p2 * x)

    a shift in time is a scale on the exponential term: the rate p2 and the
    floor p1 are untouched, so the curve keeps its shape and its ordering of
    segments. That is what makes p3 the honest knob for calibration — moving
    p1 instead changes where the curve bottoms out, which is a claim about the
    surface rather than about when its clock started.
    """
    return p1 + np.exp(p2 * (x + p3))


def solve_shift(p1, p2, target, x0):
    """The ``p3`` that makes the curve pass through ``(x0, target)``.

    From ``target = p1 + exp(p2 * (x0 + p3))``::

        p3 = ln(target - p1) / p2 - x0

    Two cases have no solution and are handled rather than propagated as NaN,
    because a NaN score silently removes that row from every metric:

    * ``p2`` ~ 0 — the curve is flat in x, so no shift moves it. p3 = 0.
    * ``target <= p1`` — the observation sits at or below the curve's floor.
      The shift pushes the exponential term to nearly nothing, which puts the
      curve as close to the observation as its form allows.
    """
    p1 = np.asarray(p1, dtype=float)
    p2 = np.asarray(p2, dtype=float)
    target = np.asarray(target, dtype=float)
    x0 = np.asarray(x0, dtype=float)
    gap = np.maximum(target - p1, _FLOOR_EPSILON)
    flat = np.abs(p2) < _DEGENERATE_RATE
    with np.errstate(divide="ignore", invalid="ignore"):
        p3 = np.log(gap) / np.where(flat, 1.0, p2) - x0
    return np.where(flat, 0.0, p3)


def require_2p(mode: str) -> None:
    """Guard a bundle's stored ``mode`` before its coefficients are used.

    ``mode`` survives on bundles pickled when the 3-parameter variant existed.
    Those carry three coefficients per kind, so reading them as (p1, p2) would
    silently forecast the wrong curve — hence a hard failure.
    """
    if mode != CURVE_MODE:
        raise ValueError(
            f"Bundle was trained with mode={mode!r}, but only {CURVE_MODE!r} is "
            "supported. Retrain with train.py / train_multitask.py."
        )


def fit_curve(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Fit `exp_decay_2p` to (x, y). Returns NaN-filled array on failure."""
    try:
        popt, _ = curve_fit(exp_decay_2p, x, y, p0=[0, 0])
        return popt
    except RuntimeError:
        return np.full(2, np.nan)
