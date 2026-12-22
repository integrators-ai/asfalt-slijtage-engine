"""AI and AI0: one forest, two anchorings.

The pair is the whole point — AI0 is what the production path would deliver
for a wegvak with no inspection, AI is that same curve pinned onto the one
measured point the panel allows, and the benchmark's job is to price the
difference. These tests hold the two properties that make the comparison mean
anything: the shift really does pass through t0, and the shape it was given
survives it.

Runs on the synthetic fixture, so it needs no client data. One fit is shared
across the file — fitting the forest is the slow part, and both variants read
the same bundle by construction.
"""

import numpy as np
import pandas as pd
import pytest

from roadwear.benchmark import panel as panel_mod
from roadwear.benchmark.methods import REGISTRY
from roadwear.benchmark.methods.asfalt_ai import AI, AI0, AsfaltAI
from roadwear.benchmark.panel import T0_AGE_YEARS, T0_SCORE
from fixtures import make_tables


@pytest.fixture(scope="module")
def fitted():
    reference, inspections = make_tables(n=300, per_segment=5, seed=3)
    panel = panel_mod.build_panel(reference, inspections, source="synthetic")
    calibrated = AsfaltAI()
    raw = AsfaltAI("AI0", "uncalibrated", calibrated=False)
    for m in (calibrated, raw):
        m.fit(panel, panel.segments)
    return panel, calibrated, raw


def test_both_variants_are_registered():
    assert REGISTRY["AI"] is AI and AI.calibrated
    assert REGISTRY["AI0"] is AI0 and not AI0.calibrated


def test_calibrated_curve_passes_through_the_t0_observation(fitted):
    panel, calibrated, _ = fitted
    seg = panel.segments
    at_t0 = calibrated.scores(seg, seg[T0_AGE_YEARS].to_numpy(dtype=float))
    # The shift is exact; only the 0-3 clip can move it, and then only for a
    # t0 score outside the scale, which the contract does not allow.
    assert np.allclose(at_t0, seg[T0_SCORE].to_numpy(dtype=float))


def test_uncalibrated_curve_does_not(fitted):
    panel, _, raw = fitted
    seg = panel.segments
    at_t0 = raw.scores(seg, seg[T0_AGE_YEARS].to_numpy(dtype=float))
    assert not np.allclose(at_t0, seg[T0_SCORE].to_numpy(dtype=float))


def test_the_two_share_the_shape_and_differ_only_in_the_shift(fitted):
    """p1 and p2 are the forest's; calibration moves p3 and nothing else."""
    panel, calibrated, raw = fitted
    p1_cal, p2_cal, p3_cal = calibrated._curve(panel.segments)
    p1_raw, p2_raw, p3_raw = raw._curve(panel.segments)
    assert np.allclose(p1_cal, p1_raw)
    assert np.allclose(p2_cal, p2_raw)
    assert np.allclose(p3_raw, 0.0)
    assert not np.allclose(p3_cal, 0.0)


def test_the_shift_is_a_translation_along_the_age_axis(fitted):
    """The calibrated curve IS the raw curve, read p3 months later."""
    panel, calibrated, raw = fitted
    seg = panel.segments
    _, _, p3 = calibrated._curve(seg)
    ages = seg[T0_AGE_YEARS].to_numpy(dtype=float) + 3.0
    shifted = raw.scores(seg, ages + p3 / 12.0)
    assert np.allclose(calibrated.scores(seg, ages), shifted)


def test_no_segment_loses_its_score_to_a_nan(fitted):
    """A NaN score would drop that row out of every metric, unscored."""
    panel, calibrated, _ = fitted
    seg = panel.segments
    assert np.isfinite(calibrated.scores(seg, seg[T0_AGE_YEARS].to_numpy(float) + 5)).all()


# --- the drop rule, both ways ------------------------------------------------


def test_split_on_drop_cuts_the_history_and_off_keeps_it_whole():
    """A drop is either resurfacing or schouw noise; the switch picks a reading."""
    from roadwear.timeseries import _split_time_series

    series = pd.DataFrame(
        {
            "d": pd.to_datetime(
                ["2015-01-01", "2016-01-01", "2017-01-01", "2018-01-01", "2019-01-01"]
            ),
            "v": [0.0, 1.0, 2.0, 1.0, 2.0],
        }
    )
    cut = _split_time_series(series, "d", "v", min_diff_days=7)
    whole = _split_time_series(series, "d", "v", min_diff_days=7, split_on_drop=False)
    assert [len(s) for s in cut] == [3, 2]
    assert [len(s) for s in whole] == [5]


def test_ai_passes_the_switch_down_to_the_fit():
    assert AsfaltAI().split_on_drop is True
    assert AsfaltAI(split_on_drop=False).split_on_drop is False
