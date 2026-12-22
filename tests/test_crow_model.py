"""Acceptance contract for the CROW 2002 rafeling benchmark.

The six rows in ``ACCEPTANCE`` are worked examples from the briefing: an age,
an observed damage split, and the remaining life that falls out. They are the
reason this module exists -- if they stop reproducing, the port is wrong, not
the table.

The briefing's zoab/ob percentile table is deliberately NOT tested: it is
known not to reproduce from these constants.
"""

import numpy as np
import pytest

from roadwear.benchmark.crow import (
    CODES,
    PARAMS,
    class_to_shares,
    estimate_lambda,
    median,
    population_lambda,
    remaining_life,
    shares,
    shares_to_class,
)

# zoab, built before 1991 (t_k = 1), wegtype group 1-2.
# (age, licht%, matig%, ernstig%, expected remaining life in years)
ACCEPTANCE = [
    (5, 30, 0, 0, 2.3),
    (5, 20, 10, 0, 1.8),
    (8, 30, 0, 0, 4.0),
    (8, 20, 10, 0, 3.1),
    (10, 30, 0, 0, 5.2),
    (10, 20, 10, 0, 3.9),
]


def _observation(licht: float, matig: float, ernstig: float) -> np.ndarray:
    """One inspection row as shares, with geen taking the remainder."""
    return np.array([[100 - licht - matig - ernstig, licht, matig, ernstig]]) / 100.0


@pytest.mark.parametrize("age,licht,matig,ernstig,expected", ACCEPTANCE)
def test_acceptance_remaining_life(age, licht, matig, ernstig, expected):
    p = PARAMS["zoab"]
    lam = estimate_lambda(p, [age], _observation(licht, matig, ernstig), construction_year=1985)
    got = remaining_life(p, lam, age, "1-2", construction_year=1985)
    assert got == pytest.approx(expected, abs=0.2)


def test_zoab_is_ended_by_the_ernstig_arm_not_the_matig_arm():
    """All six acceptance rows end at 5% ernstig; 30% matig is unreachable.

    zoab's k3 - k2 = 0.54 caps its matig share at 21.3%, so the matig arm of
    the guideline can never bind and both wegtype groups give the same life.
    """
    p = PARAMS["zoab"]
    peak_matig = max(shares(p, m)[2] for m in np.linspace(0, 12, 2001))
    assert peak_matig < 0.30

    lam = estimate_lambda(p, [5], _observation(30, 0, 0), construction_year=1985)
    end = 5 + remaining_life(p, lam, 5, "1-2", construction_year=1985)
    assert shares(p, median(p, lam, end, construction_year=1985))[3] == pytest.approx(0.05, abs=1e-3)
    assert remaining_life(p, lam, 5, "3-7", construction_year=1985) == pytest.approx(
        remaining_life(p, lam, 5, "1-2", construction_year=1985)
    )


def test_emu_at_the_population_mean_lasts_about_eight_years():
    p = PARAMS["emu"]
    assert remaining_life(p, p.lambda_bar, 0.0, "1-2") == pytest.approx(8.0, abs=0.5)


@pytest.mark.parametrize("group", ["1-2", "3-7"])
@pytest.mark.parametrize("age", [0, 5, 10, 25, 100])
def test_dab_never_reaches_the_guideline(age, group):
    """Q = 1.52 lies below k1 = 1.96, so dab's median never leaves geen.

    The long run is 67% geen / 31% licht / 1.3% matig, which clears neither
    arm of either guideline. None, not inf and not a sentinel year.
    """
    p = PARAMS["dab"]
    assert remaining_life(p, p.lambda_bar, age, group) is None


def test_dab_long_run_split():
    p = PARAMS["dab"]
    long_run = shares(p, median(p, p.lambda_bar, 500.0))
    assert long_run[0] == pytest.approx(0.670, abs=0.01)
    assert long_run[1] == pytest.approx(0.314, abs=0.01)
    assert long_run[2] == pytest.approx(0.013, abs=0.01)


@pytest.mark.parametrize("name", sorted(PARAMS))
def test_shares_partition_the_surface(name):
    p = PARAMS[name]
    got = shares(p, np.linspace(-2.0, 15.0, 341))
    assert np.allclose(got.sum(axis=1), 1.0)
    assert (got >= 0.0).all()


@pytest.mark.parametrize("code", CODES)
def test_class_shares_sum_to_one(code):
    for bound in ("lower", "middle", "upper"):
        total = sum(class_to_shares(code, bound).values())
        assert total == pytest.approx(1.0)


@pytest.mark.parametrize("code", CODES)
def test_code_round_trips_through_shares(code):
    """Every code survives code -> shares -> code at its middle bound.

    Only the middle bound round-trips by construction. The lower and upper
    bounds are the open edges of each band, so they land in the neighbouring
    code on purpose -- e.g. G's upper bound (5% licht) reads back as L1, and
    E1's lower bound (0% ernstig, remainder split 50/50) reads back as M3.
    """
    assert shares_to_class(class_to_shares(code)) == code


def test_ernstig_detection_threshold_is_a_knob():
    """A 1.5% ernstig sliver is a finding at 1% and at 0.5%, but not at 2%."""
    sliver = {"geen": 0.90, "licht": 0.06, "matig": 0.025, "ernstig": 0.015}
    assert shares_to_class(sliver, ernstig_threshold=0.005) == "E1"
    assert shares_to_class(sliver) == "E1"
    assert shares_to_class(sliver, ernstig_threshold=0.02) == "L1"


def test_population_lambda_is_the_gamma_median_not_the_mean():
    """The Gamma is right-skewed, so its median is always below lambda_bar.

    How far below is set by the reported variance, and the spread across
    types is enormous: emu lands at 0.453 against a mean of 0.454, ob at
    0.00008 against 0.312. Returning the mean here would be invisible for emu
    and catastrophic for ob.
    """
    for p in PARAMS.values():
        assert population_lambda(p) < p.lambda_bar
    assert population_lambda(PARAMS["emu"]) == pytest.approx(0.453, abs=0.002)
    assert population_lambda(PARAMS["ob"]) == pytest.approx(8e-5, rel=0.1)


def test_estimate_lambda_handles_an_all_geen_history():
    """No damage anywhere pins lambda at the bottom of the search range."""
    p = PARAMS["zoab"]
    obs = np.tile(_observation(0, 0, 0), (3, 1))
    assert estimate_lambda(p, [4, 8, 12], obs, construction_year=1985) == pytest.approx(1e-4)


def test_estimate_lambda_uses_the_whole_history():
    """Two inspections of a worsening wegvak land between their single fits."""
    p = PARAMS["zoab"]
    obs = np.vstack([_observation(20, 0, 0), _observation(30, 10, 0)])
    both = estimate_lambda(p, [5, 10], obs, construction_year=1985)
    early = estimate_lambda(p, [5], obs[:1], construction_year=1985)
    late = estimate_lambda(p, [10], obs[1:], construction_year=1985)
    assert min(early, late) < both < max(early, late)


def test_sma_is_linear_and_always_ends():
    """The one type with no limit value, so no age is out of reach."""
    p = PARAMS["sma"]
    assert p.Q is None
    assert median(p, 0.234, 14.0) == pytest.approx(0.234 * 10.0)
    assert remaining_life(p, 0.234, 0.0, "1-2") is not None


def test_zoab_t_k_switches_at_1991():
    p = PARAMS["zoab"]
    assert (p.t_k_for(1990), p.t_k_for(1991), p.t_k_for(None)) == (1.0, 3.0, 3.0)
    assert PARAMS["ob"].t_k_for(1980) == PARAMS["ob"].t_k_for(2010) == 5.0
