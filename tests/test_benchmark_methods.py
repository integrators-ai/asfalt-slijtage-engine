"""The five non-AI methods, against a synthetic panel.

Every test runs on ``tests/fixtures.make_tables`` + ``panel.build_panel``, so
the whole file is runnable without a byte of client data. Where a test needs a
specific pair of wegvakken (same type, same age, different class) it edits rows
of the real panel rather than inventing a frame, so the column contract stays
the one the methods actually meet in production.

The B3 fixture table is **synthetic**: invented numbers in the documented
shape. CROW holds the copyright on the real Wegbeheer 2019 matrices and none
of their values appear here or anywhere in this repo.
"""

import json

import numpy as np
import pandas as pd
import pytest

from roadwear.benchmark import panel as panel_mod
from roadwear.benchmark.methods import REGISTRY, Method, PlanYear, plan_threshold
from roadwear.benchmark.methods.crow_curve import B1, B2, B1_STAR, B2_STAR
from roadwear.benchmark.methods.crow_matrix import (
    B3,
    B3ConfigError,
    RestlevensduurMatrix,
    age_key,
    validate_tables,
)
from roadwear.benchmark.methods.design_life import B0, DesignLife, _design_life
from roadwear.benchmark.methods.naive import BN, SCORE_OFFSET
from roadwear.benchmark.pairs import (
    DEKLAAGTYPE_COL,
    DEKLAAG_GROUP_COL,
    WEGTYPE_GROUP_COL,
)
from roadwear.benchmark.panel import T0_AGE_YEARS, T0_CLASS, T0_SCORE
from roadwear.constants import SCORE_SCALE_MAX
from roadwear.schema import MAINTENANCE_YEAR_COL
from fixtures import make_tables


@pytest.fixture(scope="module")
def built_panel():
    reference, inspections = make_tables(n=300, per_segment=5, seed=3)
    return panel_mod.build_panel(reference, inspections, source="synthetic")


@pytest.fixture(scope="module")
def segments(built_panel):
    return built_panel.segments


def _twins(segments: pd.DataFrame, deklaagtype: str, classes: tuple[str, str]):
    """Two real panel rows forced to the same type and age, differing only in class.

    Taken from the panel so every other column is whatever the pipeline
    produces; only the three fields under test are overwritten.
    """
    rows = segments[segments[DEKLAAGTYPE_COL] == deklaagtype].head(2).copy()
    assert len(rows) == 2, f"fixture has no two {deklaagtype} wegvakken"
    rows[T0_AGE_YEARS] = 10.0
    rows[MAINTENANCE_YEAR_COL] = 2005.0
    rows[WEGTYPE_GROUP_COL] = "3-7"
    rows[T0_CLASS] = list(classes)
    rows[T0_SCORE] = [1.0, 3.0]
    return rows.reset_index(drop=True)


# --- the interface -----------------------------------------------------------


# Importing a method module is what registers it, so this file imports all
# five and asserts a superset — the AI method registers from its own module and
# must not make this test order-dependent.
NON_AI_CODES = ("B0", "B1", "B1*", "B2", "B2*", "B3", "BN")


def test_registry_holds_every_non_ai_method():
    assert set(NON_AI_CODES) <= set(REGISTRY)


@pytest.mark.parametrize("code", NON_AI_CODES)
def test_method_satisfies_the_protocol(code, built_panel, segments):
    method = REGISTRY[code]
    assert isinstance(method, Method)
    assert method.code == code

    method.fit(built_panel, segments)
    ages = segments[T0_AGE_YEARS].to_numpy(dtype=float) + 3.0

    scored = method.scores(segments, ages)
    if method.supports_scores:
        assert scored is not None and len(scored) == len(segments)
    else:
        assert scored is None

    plan = method.planyear(segments)
    assert isinstance(plan, PlanYear)
    assert len(plan.year) == len(segments)
    assert plan.no_end is None or len(plan.no_end) == len(segments)


# --- BN ----------------------------------------------------------------------


def test_bn_is_flat_across_horizons(segments):
    base = segments[T0_AGE_YEARS].to_numpy(dtype=float)
    near = BN.scores(segments, base + 1.0)
    far = BN.scores(segments, base + 12.0)
    np.testing.assert_array_equal(near, far)
    expected = np.clip(
        segments[T0_SCORE].to_numpy(dtype=float) + SCORE_OFFSET, 0.0, SCORE_SCALE_MAX
    )
    np.testing.assert_array_equal(near, expected)


def test_bn_carries_the_schouw_forward_one_class_without_leaving_the_scale(segments):
    # The offset is what keeps trefkans off the zero-score branch: an observed
    # zero is a hit only while the curve stays under 0.5.
    scores = BN.scores(segments, segments[T0_AGE_YEARS].to_numpy(dtype=float))
    assert (scores >= SCORE_OFFSET).all()
    assert scores.max() <= SCORE_SCALE_MAX


def test_bn_plans_now_only_when_already_over_the_threshold(segments):
    plan = BN.planyear(segments)
    threshold = np.array(
        [plan_threshold(g) for g in segments[WEGTYPE_GROUP_COL]], dtype=float
    )
    curve = np.clip(
        segments[T0_SCORE].to_numpy(dtype=float) + SCORE_OFFSET, 0.0, SCORE_SCALE_MAX
    )
    over = curve >= threshold
    np.testing.assert_array_equal(plan.no_end, ~over)
    assert np.isnan(plan.year[~over]).all()
    np.testing.assert_array_equal(
        plan.year[over], segments.loc[over, panel_mod.T0_DATE].dt.year.to_numpy()
    )


# --- B0 ----------------------------------------------------------------------


def test_b0_reaches_exactly_the_threshold_at_end_of_design_life(segments):
    life = _design_life(segments)
    at_end = B0.scores(segments, life)
    expected = np.array(
        [plan_threshold(g) for g in segments[WEGTYPE_GROUP_COL]], dtype=float
    )
    np.testing.assert_allclose(at_end, expected)
    # ... and exactly 0 at construction, the other end of the same line.
    np.testing.assert_allclose(B0.scores(segments, np.zeros(len(segments))), 0.0)


def test_b0_planyear_is_construction_plus_design_life(segments):
    plan = B0.planyear(segments)
    expected = segments[MAINTENANCE_YEAR_COL].to_numpy(dtype=float) + _design_life(segments)
    np.testing.assert_allclose(plan.year, expected)
    assert not plan.no_end.any()


def test_b0_design_life_falls_back_rather_than_dropping_a_row(segments):
    unknown = segments.head(3).copy()
    unknown["wegvakonderdeel_verhardingstype"] = "ZZ"
    assert np.isfinite(DesignLife().scores(unknown, np.full(3, 5.0))).all()


# --- B1: blind by construction -----------------------------------------------


def test_b1_gives_two_same_type_same_age_wegvakken_the_identical_score(segments):
    twins = _twins(segments, "dab", ("G", "M3"))
    scored = B1.scores(twins, np.full(len(twins), 10.0))
    assert scored[0] == pytest.approx(scored[1])


def test_b1_still_moves_with_age(segments):
    twins = _twins(segments, "dab", ("G", "M3"))
    young = B1.scores(twins, np.full(len(twins), 1.0))
    old = B1.scores(twins, np.full(len(twins), 30.0))
    assert old[0] > young[0]


# --- B2: the t0 observation is the only thing that can separate them ----------


def test_b2_separates_wegvakken_that_b1_cannot(segments):
    twins = _twins(segments, "dab", ("G", "M3"))
    scored = B2.scores(twins, np.full(len(twins), 10.0))
    assert scored[0] != pytest.approx(scored[1])
    assert scored[0] < scored[1]


def test_b2_bound_is_exposed_for_the_bandwidth_run(segments):
    from roadwear.benchmark.methods.crow_curve import CrowCurve

    twins = _twins(segments, "dab", ("L1", "L1"))
    ages = np.full(len(twins), 10.0)
    lower = CrowCurve("B2", "lower", calibrated=True, bound="lower").scores(twins, ages)
    upper = CrowCurve("B2", "upper", calibrated=True, bound="upper").scores(twins, ages)
    assert lower[0] < upper[0]


# --- dab has no end of life, and that must survive the whole pipeline ---------


@pytest.mark.parametrize("method", [B1, B2], ids=["B1", "B2"])
def test_dab_never_reaches_the_guideline(method, segments):
    dab = segments[segments[DEKLAAGTYPE_COL] == "dab"]
    assert len(dab) > 0, "fixture has no dab wegvakken"
    plan = method.planyear(dab)
    assert plan.no_end.all()
    # NaN, not a sentinel: a large number would be averaged in silently.
    assert np.isnan(plan.year).all()
    assert not np.isinf(plan.year).any()


# --- the starred group stays separate ----------------------------------------


def test_starred_methods_report_starred_codes():
    assert B1_STAR.code == "B1*"
    assert B2_STAR.code == "B2*"
    assert REGISTRY["B1*"] is B1_STAR
    assert REGISTRY["B2*"] is B2_STAR


def test_exact_and_starred_answer_disjoint_rows(built_panel, segments):
    benaderd = segments[DEKLAAG_GROUP_COL].eq("benaderd").to_numpy()
    assert benaderd.any() and (~benaderd).any(), "fixture needs both groups"

    ages = segments[T0_AGE_YEARS].to_numpy(dtype=float)
    for exact, starred in ((B1, B1_STAR), (B2, B2_STAR)):
        starred.fit(built_panel, segments)
        exact_scores = exact.scores(segments, ages)
        starred_scores = starred.scores(segments, ages)
        # Neither method ever answers on the other's rows, so no aggregation
        # can pool a benaderd result into an exact one by accident.
        assert np.isnan(exact_scores[benaderd]).all()
        assert np.isnan(starred_scores[~benaderd]).all()
        assert np.isfinite(starred_scores[benaderd]).any()


def test_b1_star_fits_its_lambda_spread_on_the_training_folds(built_panel, segments):
    train = segments[segments["fold"] != 0]
    B1_STAR.fit(built_panel, train)
    assert B1_STAR._fitted, "B1* fitted nothing on the benaderd group"
    for key, params in B1_STAR._fitted.items():
        reference = params.name.rstrip("*")
        assert reference == key
        assert params.lambda_bar > 0 and params.s2_lambda > 0


# --- B3, with no licensed config present -------------------------------------


def test_b3_imports_and_registers_without_its_tables(tmp_path):
    method = RestlevensduurMatrix(config_path=tmp_path / "absent.json")
    assert method.available is False
    assert method.supports_scores is False
    assert method.tables == {}


def test_b3_scores_is_none(segments):
    assert B3.scores(segments, segments[T0_AGE_YEARS].to_numpy(dtype=float)) is None


def test_b3_without_tables_answers_nothing_and_crashes_nothing(segments):
    method = RestlevensduurMatrix(config_path="does/not/exist.json")
    plan = method.planyear(segments)
    assert np.isnan(plan.year).all()
    assert not plan.no_end.any()


# --- B3 lookup, driven by a SYNTHETIC table ----------------------------------
#
# Every number below is invented for this test. The real Wegbeheer 2019 values
# are licensed and are not reproduced in this repo.

SYNTHETIC_TABLES: dict = {
    "dicht": {
        "3-7": {
            "G": {"le3": [11, 13], "7": [8, 10], "ge20": [1, 2]},
            "L1": {"le3": ">5", "7": [4, 6], "ge20": [0, 1]},
            # M1 and every E code are deliberately absent: in a real table a
            # class disappears once the guideline is reached.
        }
    },
    "geluidsreducerend": {"1-2": {"G": {"le3": [6, 8], "ge20": [0, 1]}}},
}


@pytest.fixture
def synthetic_b3(tmp_path):
    path = tmp_path / "synthetic_wegbeheer.json"
    path.write_text(json.dumps(SYNTHETIC_TABLES), encoding="utf-8")
    return RestlevensduurMatrix(config_path=path)


def test_b3_loads_a_well_shaped_config(synthetic_b3):
    assert synthetic_b3.available is True


@pytest.mark.parametrize(
    ("age", "expected"),
    [
        (0.0, "le3"), (3.0, "le3"), (2.4, "le3"),   # clipped at the bottom
        (7.0, "7"), (6.6, "7"),                      # rounded to the nearest year
        (20.0, "ge20"), (45.0, "ge20"),              # clipped at the top
        (float("nan"), None),
    ],
)
def test_b3_age_is_clipped_at_both_ends(age, expected):
    assert age_key(age) == expected


def test_b3_lookup_reads_the_interval(synthetic_b3):
    assert synthetic_b3.lookup("dicht", "3-7", "G", 7.0) == (8.0, 10.0)
    assert synthetic_b3.lookup("dicht", "3-7", "G", 1.0) == (11.0, 13.0)
    assert synthetic_b3.lookup("dicht", "3-7", "G", 40.0) == (1.0, 2.0)


def test_b3_open_interval_has_no_upper_bound(synthetic_b3):
    lo, hi = synthetic_b3.lookup("dicht", "3-7", "L1", 2.0)
    assert lo == 5.0
    assert np.isnan(hi)


def test_b3_absent_class_means_the_guideline_is_already_reached(synthetic_b3):
    assert synthetic_b3.lookup("dicht", "3-7", "E3", 7.0) == (0.0, 0.0)


def test_b3_returns_nothing_for_an_unmapped_group_or_cell(synthetic_b3):
    assert synthetic_b3.lookup(None, "3-7", "G", 7.0) is None          # emu: n.v.t.
    assert synthetic_b3.lookup("dicht", "1-2", "G", 7.0) is None       # wegtype absent
    assert synthetic_b3.lookup("dicht", "3-7", "G", 12.0) is None      # age cell absent
    assert synthetic_b3.lookup("oppervlakbehandeling", "3-7", "G", 7.0) is None


def test_b3_planyear_uses_the_lower_bound(segments, synthetic_b3):
    rows = segments[segments[DEKLAAGTYPE_COL] == "dab"].head(2).copy()
    rows[WEGTYPE_GROUP_COL] = "3-7"
    rows[T0_CLASS] = "G"
    rows[T0_AGE_YEARS] = 7.0
    plan = synthetic_b3.planyear(rows)
    t0_year = rows[panel_mod.T0_DATE].dt.year.to_numpy(dtype=float)
    np.testing.assert_allclose(plan.year, t0_year + 8.0)
    np.testing.assert_allclose(plan.lo, t0_year + 8.0)
    np.testing.assert_allclose(plan.hi, t0_year + 10.0)
    assert not plan.no_end.any()


def test_b3_planyear_is_nvt_for_emu(segments, synthetic_b3):
    rows = segments.head(2).copy()
    rows[DEKLAAGTYPE_COL] = "emu"
    assert np.isnan(synthetic_b3.planyear(rows).year).all()


# --- B3 config schema --------------------------------------------------------


@pytest.mark.parametrize(
    "broken",
    [
        {},
        {"onbekend": {"3-7": {"G": {"le3": [1, 2]}}}},
        {"dicht": {"9-9": {"G": {"le3": [1, 2]}}}},
        {"dicht": {"3-7": {"X9": {"le3": [1, 2]}}}},
        {"dicht": {"3-7": {"G": {"3": [1, 2]}}}},        # must be "le3"
        {"dicht": {"3-7": {"G": {"20": [1, 2]}}}},       # must be "ge20"
        {"dicht": {"3-7": {"G": {"le3": [3, 1]}}}},      # inverted
        {"dicht": {"3-7": {"G": {"le3": ">9"}}}},        # only ">5" is open
        {"dicht": {"3-7": {"G": {"le3": [1]}}}},
        {"dicht": "nope"},
    ],
)
def test_b3_schema_rejects_a_malformed_table(broken):
    with pytest.raises(B3ConfigError):
        validate_tables(broken)


def test_b3_schema_accepts_the_synthetic_table():
    validate_tables(SYNTHETIC_TABLES)


def test_b3_raises_on_a_present_but_broken_config(tmp_path):
    """Loudly, on purpose: a silent n.v.t. would hide a transcription typo."""
    path = tmp_path / "broken.json"
    path.write_text(json.dumps({"dicht": {"3-7": {"G": {"le3": [9, 1]}}}}), encoding="utf-8")
    with pytest.raises(B3ConfigError):
        RestlevensduurMatrix(config_path=path)
