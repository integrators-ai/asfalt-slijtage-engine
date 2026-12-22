"""Self-check for the damage-scale clip in evaluation._curve_at.

The exponential is unbounded, the damage score is not. Clipping has to bound
the reported error without moving any segment across the damage threshold.
"""

import numpy as np

from roadwear.constants import SCORE_SCALE_MAX
from roadwear.evaluation import _curve_at


def test_runaway_curve_is_bounded_by_the_damage_scale():
    # p2 = 0.1 over 129 months is the shape that produced mae=48105 in
    # curve_metrics_gemeente_dims_rafeling.json.
    coefs = np.array([[0.0, 0.1]])
    raw = 0.0 + np.exp(0.1 * 129)
    assert raw > 1e5, "test premise: the unclipped curve runs away"

    y = _curve_at(np.repeat(coefs, 1, axis=0), np.array([129.0]))
    assert y[0] == SCORE_SCALE_MAX


def test_negative_curve_is_floored_at_zero():
    # p1 = -1, p2 very negative -> the flat "no damage ever developed" fit.
    y = _curve_at(np.array([[-1.0, -5.0]]), np.array([60.0]))
    assert y[0] == 0.0


def test_clipping_never_moves_a_segment_across_the_threshold():
    threshold = 1.66
    rng = np.random.default_rng(0)
    coefs = np.column_stack([rng.uniform(-2, 2, 500), rng.uniform(-0.5, 0.2, 500)])
    x = rng.uniform(0, 200, 500)

    raw = coefs[:, 0] + np.exp(coefs[:, 1] * x)
    clipped = _curve_at(coefs, x)

    assert np.array_equal(raw >= threshold, clipped >= threshold)
    assert clipped.max() <= SCORE_SCALE_MAX
    assert clipped.min() >= 0.0


def test_a_legacy_3p_bundle_is_rejected_rather_than_read_as_2p():
    """A 3p bundle holds three coefficients per kind; reading (p1, p2) off it
    would forecast a different curve without saying so."""
    import pytest

    from roadwear.curves import require_2p

    require_2p("2p")  # the supported form passes
    with pytest.raises(ValueError, match="mode='3p'"):
        require_2p("3p")
