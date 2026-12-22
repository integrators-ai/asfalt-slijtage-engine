"""The curve-to-dashboard path: clipping, calibration, and the plotting grid.

These guard the three things ``forecast.py`` does that are easy to drop and
wrong to drop. Each one, dropped, produces a plausible-looking forecast rather
than a crash — which is the whole reason they are tested rather than trusted.

The calibration checks go through ``curves.solve_shift`` on purpose: it is the
same function ``benchmark/methods/asfalt_ai.py`` calls, so the curve the
dashboard draws is the curve the benchmark scored.
"""

import numpy as np
import pandas as pd
import pytest

from roadwear.constants import SCORE_SCALE_MAX
from roadwear.curves import exp_decay_3p, solve_shift
from roadwear.forecast import (
    WINDOW_FUTURE_YEARS,
    WINDOW_PAST_YEARS,
    _grid,
    forecast,
    score_at,
)
from roadwear.schema import ID_COL, INSPECTION_DATE_COL, MAINTENANCE_YEAR_COL


# --- clipping ---------------------------------------------------------------


def test_score_is_clipped_to_the_damage_scale():
    """p1 + exp(p2*x) is unbounded; the damage score is not.

    Unclipped, a steep segment reaches six figures a few years past its last
    reading and MAE measures the overflow instead of the model.
    """
    steep = np.array([[0.0, 0.1]])
    zero = np.zeros(1)
    raw = float(np.exp(0.1 * 200))
    assert raw > 1e8
    assert score_at(steep, zero, np.array([200.0]))[0] == SCORE_SCALE_MAX
    # Inside the scale it is the closed form, not a rounding of it.
    gentle = np.array([[-1.0, 0.004]])
    got = score_at(gentle, zero, np.array([120.0]))[0]
    assert got == pytest.approx(-1.0 + np.exp(0.004 * 120))


def test_score_floor_is_zero():
    """A curve whose floor sits below 0 still reports no damage, not negative."""
    assert score_at(np.array([[-5.0, 0.001]]), np.zeros(1), np.array([0.0]))[0] == 0.0


def test_p3_slides_the_curve_without_changing_its_shape():
    """p3 = 0 is the uncalibrated curve; a shift is a scale on the exponential.

    That is what makes p3 the honest calibration knob: the rate p2 and the
    floor p1 are untouched, so the curve keeps its ordering of segments.
    Moving p1 instead would be a claim about the surface, not about its clock.
    """
    coefs = np.array([[-1.0, 0.01]])
    x = np.array([100.0])
    assert score_at(coefs, np.zeros(1), x)[0] == pytest.approx(
        -1.0 + np.exp(0.01 * 100)
    )
    # Sliding by +60 months reads the curve 60 months further along.
    assert score_at(coefs, np.array([60.0]), x)[0] == pytest.approx(
        score_at(coefs, np.zeros(1), np.array([160.0]))[0]
    )


# --- calibration: the shift onto a measured inspection ----------------------


def test_the_shift_puts_the_curve_through_the_reading():
    """The whole point: the forecast must not contradict the segment's own survey."""
    p1, p2 = np.array([-1.0]), np.array([0.01])
    x0, target = np.array([300.0]), np.array([0.5])
    p3 = solve_shift(p1, p2, target, x0)
    assert exp_decay_3p(x0, p1, p2, p3)[0] == pytest.approx(0.5)
    # Negative: the surface behaves younger than its recorded age, which is the
    # common case this exists to fix (measured median -4.3 yr on the gemeente).
    assert p3[0] < 0


def test_the_shift_is_the_inverse_taken_on_the_unclipped_curve():
    """Why it is not solved off the sampled points.

    The clipped curve is flat at 0 and at 3, so inverting a sample in either
    flat region gives an interval rather than a point, and the endpoint choice
    silently decides whether a segment reads as new or as already ageing.
    """
    p1, p2 = np.array([-1.0]), np.array([0.01])
    # A target above the clip would be unreachable on the sampled curve.
    x0, target = np.array([10.0]), np.array([2.9])
    p3 = solve_shift(p1, p2, target, x0)
    assert exp_decay_3p(x0, p1, p2, p3)[0] == pytest.approx(2.9)


def test_a_flat_curve_cannot_be_shifted_and_says_so():
    """p2 ~ 0 is flat in x, so no shift moves it. p3 = 0, not NaN.

    NaN would be worse than wrong here: it silently removes the row from every
    metric and from the forecast, scoring the method on fewer segments than the
    others.
    """
    p3 = solve_shift(np.array([0.5]), np.array([0.0]), np.array([2.0]), np.array([100.0]))
    assert p3[0] == 0.0
    assert np.isfinite(p3).all()


def test_a_reading_below_the_curve_floor_gets_as_close_as_the_form_allows():
    """``target <= p1`` has no exact solution, and is answered rather than dropped."""
    p1, p2 = np.array([1.0]), np.array([0.01])   # floor is p1 + 1 = 2.0
    p3 = solve_shift(p1, p2, np.array([0.5]), np.array([100.0]))
    assert np.isfinite(p3).all()
    got = exp_decay_3p(np.array([100.0]), p1, p2, p3)[0]
    assert got == pytest.approx(1.0, abs=1e-5)   # down on its floor, not NaN


# --- the plotting grid ------------------------------------------------------


def test_grid_covers_the_window_the_oldest_reading_and_the_oldest_segment():
    """Three things must fall inside it, and two hardcoded guesses missed.

    The window reaches 10 years before the youngest segment's age, and the
    oldest segment is ~1023 months along; a segment whose own points fall off
    its own grid renders with observations outside its curve.
    """
    age = np.array([0.0, 1023.0])
    earliest = 0.0
    grid = _grid(age, earliest)
    assert grid[0] <= earliest
    assert grid[0] <= age.min() - WINDOW_PAST_YEARS * 12
    assert grid[-1] >= age.max() + WINDOW_FUTURE_YEARS * 12


# --- end to end over the contract tables ------------------------------------


class _Spec:
    numerical = ("ahn_diff",)
    categorical = ()
    all_cols = ("ahn_diff",)


class _FakeBundle:
    """The smallest thing `forecast` will accept: a fixed pair of coefficients.

    A real ModelBundle needs a fitted scaler, encoder and regressor; none of
    that is what this file is testing, and faking it keeps the check on the
    arithmetic around the model rather than on sklearn.
    """

    mode = "2p"
    keep_flat = True
    spec = _Spec()

    class regressor:  # noqa: N801 - only `type(...).__name__` is read
        pass

    def __init__(self, coefs):
        self._coefs = coefs


@pytest.fixture(autouse=True)
def _stub_predict(monkeypatch):
    import roadwear.forecast as F

    monkeypatch.setattr(
        F, "predict_coefficients", lambda bundle, feats: bundle._coefs
    )


def _tables():
    reference = pd.DataFrame({
        ID_COL: ["A", "B"],
        MAINTENANCE_YEAR_COL: [2000.0, 2010.0],
        "ahn_diff": [0.5, 0.5],
    })
    inspections = pd.DataFrame({
        ID_COL: ["A", "A", "A"],
        INSPECTION_DATE_COL: pd.to_datetime(["2015-06-15", "2020-06-15", "2024-06-15"]),
        "score_rafeling": [0.0, 0.5, 1.0],
    })
    return reference, inspections


def test_forecast_emits_one_row_per_wegvak_with_a_whole_curve():
    reference, inspections = _tables()
    bundle = _FakeBundle(np.array([[-1.0, 0.01], [-1.0, 0.004]]))
    out, meta = forecast(bundle, reference, inspections, "rafeling", 2025)

    assert list(out["segment_id"]) == ["A", "B"]
    assert meta["n_segments"] == 2
    # A has a usable run and is calibrated on it; B has no inspections at all.
    assert meta["n_with_series"] == 1
    assert meta["n_calibrated"] == 1
    assert out.loc[0, "curve_form"] == "exp_decay_3p"

    import json

    points = json.loads(out.loc[0, "points"])
    assert len(points) > 1
    assert all(0.0 <= s <= SCORE_SCALE_MAX for _, s in points)
    # Horizons come off the closed form, so they are monotone in the horizon.
    scores = [out.loc[0, f"score_{h}"] for h in ("now", "1y", "2y", "5y", "10y")]
    assert scores == sorted(scores)


def test_forecast_observations_lie_on_the_drawn_curve():
    """Readings keep their true months: the calibration is inside the curve.

    An earlier version moved the anchor instead and had to shift every reading
    by the same offset to keep them on the axis, which pushed some of them to
    negative ages. With p3 in the curve they plot where they were measured.
    """
    import json

    reference, inspections = _tables()
    bundle = _FakeBundle(np.array([[-1.0, 0.01], [-1.0, 0.004]]))
    out, _ = forecast(bundle, reference, inspections, "rafeling", 2025)

    params = json.loads(out.loc[0, "curve_params"])
    coefs = np.array([[params["p1"], params["p2"]]])
    p3 = np.array([params["p3"]])

    obs = json.loads(out.loc[0, "observations"])
    assert len(obs) == 3
    assert all(m >= 0 for m, _ in obs)
    month, score = obs[-1]
    # The newest reading is the one the shift pinned, so the curve meets it.
    assert score_at(coefs, p3, np.array([month]))[0] == pytest.approx(score, abs=1e-4)


def test_the_anchor_is_a_date_and_does_not_move_for_calibration():
    """The anchor is a fact about the surface; p3 is the model's calibration.

    Conflating them is what put 45 province segments at an anchor in 2053 off
    a 2025 survey, back when calibration moved the date.
    """
    import json

    reference, inspections = _tables()
    bundle = _FakeBundle(np.array([[-1.0, 0.01], [-1.0, 0.004]]))
    out, _ = forecast(bundle, reference, inspections, "rafeling", 2025)

    a = json.loads(out.loc[0, "curve_params"])
    b = json.loads(out.loc[1, "curve_params"])
    assert a["anchor"] == "2000-01-01" and a["anchor_source"] == "recorded"
    assert a["p3"] != 0.0                      # calibrated
    assert b["anchor"] == "2010-01-01"
    assert b["p3"] == 0.0                      # no readings, so nothing to pin


def test_forecast_without_inspections_anchors_on_the_recorded_year():
    reference, _ = _tables()
    bundle = _FakeBundle(np.array([[-1.0, 0.01], [-1.0, 0.004]]))
    out, meta = forecast(bundle, reference, None, "rafeling", 2025)

    assert meta["n_with_series"] == 0
    assert meta["n_calibrated"] == 0
    # 2025 - 2000 = 25 years of age, measured in months.
    assert out.loc[0, "age_months"] == pytest.approx(25 * 12, abs=12)


def test_forecast_refuses_a_damage_kind_the_table_does_not_carry():
    reference, inspections = _tables()
    bundle = _FakeBundle(np.array([[-1.0, 0.01], [-1.0, 0.004]]))
    with pytest.raises(ValueError, match="score_spoorvorming"):
        forecast(bundle, reference, inspections, "spoorvorming", 2025)
