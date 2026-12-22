"""``timeseries.split`` / ``split_all``: the inference-side view of a history.

``test_reanchor.py`` covers the date arithmetic behind a sub-series. This
covers the object built on top of it — which run a segment is on *today*, and
where today sits on it. Getting this wrong does not crash: it evaluates the
curve at an age that belongs to a surface that no longer exists.
"""

import pandas as pd
import pytest

from roadwear.timeseries import split, split_all


def _history(pairs):
    """[(date, score), ...] -> the frame `split` takes."""
    return pd.DataFrame({
        "inspected_on": pd.to_datetime([d for d, _ in pairs]),
        "score": [s for _, s in pairs],
    })


def test_a_drop_cuts_the_history_and_reanchors_the_later_run():
    """A drop means the surface was renewed, whether the register says so or not."""
    history = _history([
        ("2008-01-01", 1.0), ("2012-01-01", 2.0),
        ("2018-01-01", 0.0), ("2022-01-01", 1.0),
    ])
    runs = split(history, 2005, reanchor=True)
    assert len(runs) == 2
    assert runs[0].anchor == pd.Timestamp("2005-01-01")
    assert runs[0].anchor_source == "recorded"
    # The renewal lies somewhere in the 2012-2018 gap; the midpoint is the
    # least-wrong point in the only interval it can be in.
    assert runs[1].anchor == pd.Timestamp("2015-01-01")
    assert runs[1].anchor_source == "inferred_midpoint"


def test_without_reanchor_every_run_keeps_the_recorded_date():
    """It must match how the bundle was trained, so it is a flag, not a default."""
    history = _history([
        ("2008-01-01", 1.0), ("2012-01-01", 2.0),
        ("2018-01-01", 0.0), ("2022-01-01", 1.0),
    ])
    runs = split(history, 2005, reanchor=False)
    assert len(runs) == 2
    assert all(r.anchor == pd.Timestamp("2005-01-01") for r in runs)
    assert all(r.anchor_source == "recorded" for r in runs)


def test_a_resurvey_days_apart_is_not_a_renewal():
    """Readings closer than a week are dropped before the drop test runs."""
    history = _history([
        ("2015-01-01", 2.0), ("2015-01-03", 0.0),
        ("2019-01-01", 2.0), ("2023-01-01", 3.0),
    ])
    runs = split(history, 2010, reanchor=True)
    # The 0.0 two days later would be a drop, and a drop means resurfacing.
    # Dropped first, so the remaining history is one monotone run.
    assert len(runs) == 1
    assert runs[0].scores[1:] == [2.0, 2.0, 3.0]
    assert runs[0].anchor_source == "recorded"


def test_a_run_of_one_reading_is_discarded():
    """One point fits no curve and dates no age."""
    history = _history([("2015-01-01", 2.0), ("2019-01-01", 0.0)])
    assert split(history, 2010, reanchor=True) == []


def test_a_reading_before_its_own_anchor_is_dropped():
    """It describes a surface the recorded maintenance year says does not exist yet."""
    history = _history([("2008-01-01", 1.0), ("2009-01-01", 2.0)])
    assert split(history, 2015, reanchor=True) == []


def test_no_maintenance_year_means_no_run():
    """x = 0 is the maintenance date; without one there is no axis to measure on."""
    history = _history([("2015-01-01", 1.0), ("2019-01-01", 2.0)])
    assert split(history, None) == []
    assert split(history, 0) == []
    assert split(history, float("nan")) == []


def test_the_anchor_is_an_assumption_and_observations_exclude_it():
    history = _history([("2015-01-01", 1.0), ("2019-01-01", 2.0)])
    run = split(history, 2010, reanchor=True)[0]
    assert run.months[0] == 0.0 and run.scores[0] == 0.0
    assert run.observations == [[run.months[1], 1.0], [run.months[2], 2.0]]
    assert len(run.observations) == 2


def test_split_all_keeps_the_current_run_only():
    """Today's age is measured from today's surface, not the first one."""
    insp = pd.DataFrame({
        "segment_id": ["A"] * 4 + ["B"] * 2,
        "inspected_on": pd.to_datetime([
            "2008-01-01", "2012-01-01", "2018-01-01", "2022-01-01",
            "2015-01-01", "2019-01-01",
        ]),
        "score": [1.0, 2.0, 0.0, 1.0, 1.0, 2.0],
    })
    years = pd.Series({"A": 2005.0, "B": 2010.0})
    runs = split_all(insp, years, reanchor=True)

    assert set(runs) == {"A", "B"}
    assert runs["A"].index == 1
    assert runs["A"].anchor == pd.Timestamp("2015-01-01")
    assert runs["B"].index == 0


def test_split_all_omits_a_segment_with_no_usable_run():
    """Absent, not a null entry — the caller falls back to the recorded year."""
    insp = pd.DataFrame({
        "segment_id": ["A", "B", "B"],
        "inspected_on": pd.to_datetime(["2015-01-01", "2015-01-01", "2019-01-01"]),
        "score": [1.0, 1.0, 2.0],
    })
    runs = split_all(insp, pd.Series({"A": 2010.0, "B": 2010.0}), reanchor=True)
    assert set(runs) == {"B"}  # A has one reading, so no run


def test_split_all_tolerates_a_segment_with_no_maintenance_year():
    insp = pd.DataFrame({
        "segment_id": ["A", "A"],
        "inspected_on": pd.to_datetime(["2015-01-01", "2019-01-01"]),
        "score": [1.0, 2.0],
    })
    assert split_all(insp, pd.Series(dtype=float), reanchor=True) == {}


@pytest.mark.parametrize("reanchor", [True, False])
def test_months_are_measured_from_the_runs_own_anchor(reanchor):
    history = _history([("2015-01-01", 1.0), ("2020-01-01", 2.0)])
    run = split(history, 2010, reanchor=reanchor)[0]
    # 2015-01-01 is 5 years after the 2010 anchor, in whole 30-day months.
    assert run.months[1] == pytest.approx(
        (pd.Timestamp("2015-01-01") - pd.Timestamp("2010-01-01")).days // 30
    )
