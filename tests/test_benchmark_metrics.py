"""Self-check for the benchmark metrics and the aggregation rules.

The synthetic pair frame below is built so every published claim about these
metrics is checkable by hand: a perfect method must score 1.0, a method that
predicts the global mean must score 0.0, and a method that is constant inside a
CROW cell must score exactly 0.5 on the within-cell concordance. That last one
is not a nice-to-have — it is the arithmetic behind the sentence "a matrix
cannot tell two wegvakken in the same cell apart", which is the benchmark's
whole argument for AsfaltAI. If it ever stops being exactly 0.5, the argument
is wrong somewhere.
"""

import numpy as np
import pandas as pd
import pytest

from roadwear.benchmark import aggregate as agg
from roadwear.benchmark import metrics as m
from roadwear.benchmark.pairs import (
    AREA_COL,
    CENSORED_COL,
    DEKLAAGTYPE_COL,
    DEKLAAG_GROUP_COL,
    FOLD_COL,
    HIT_TIME_COL,
    HORIZON_BUCKET_COL,
    HORIZON_COL,
    METHOD_COL,
    NO_END_COL,
    OBSERVED_CLASS_COL,
    OBSERVED_SCORE_COL,
    PLANYEAR_COL,
    PLANYEAR_HI_COL,
    PLANYEAR_LO_COL,
    PREDICTED_SCORE_COL,
    ROAD_COL,
    SEGMENT_COL,
    SOURCE_COL,
    AGE_AT_T0_COL,
    T0_YEAR_COL,
    TEST_DATE_COL,
    TEST_YEAR_COL,
    WEGTYPE_GROUP_COL,
    bucket_for,
    validate_pairs,
)

T0_YEAR = 2015
CLASS_BY_SCORE = {0: "G", 1: "L1", 2: "L2", 3: "M3"}

# Four breakdown cells, each one CROW cell as well: deklaagtype x wegtypegroep,
# with one observed score and one age class per cell. Two cells share a
# deklaagtype and an age class but differ in observed score, which is what
# gives r_squared_within_mixture a non-zero SST to work against.
CELLS = (
    # deklaagtype, wegtypegroep, age_years, observed_score
    ("zoab", "1-2", 3.0, 1),
    ("zoab", "3-7", 3.0, 3),
    ("dab", "1-2", 7.0, 0),
    ("dab", "3-7", 7.0, 2),
)
GLOBAL_MEAN_SCORE = 1.5          # mean of (1, 3, 0, 2)
MIXTURE_CELL_MEANS = {"zoab": 2.0, "dab": 1.0}


def _base(per_cell: int) -> pd.DataFrame:
    """One row per wegvak: identity, stratification and truth, no predictions."""
    rows = []
    for cell, (deklaagtype, wegtype, age, score) in enumerate(CELLS):
        for j in range(per_cell):
            i = cell * per_cell + j
            # Horizon and censoring vary inside a cell on purpose. On real data
            # a censored wegvak tends to be a low-score one; here they are
            # decoupled so each CROW cell contains comparable pairs for the
            # ranking metrics while its observed class stays constant.
            horizon = float(1 + j % 5)
            rows.append({
                SEGMENT_COL: f"SYN.{i:04d}",
                SOURCE_COL: "prov",
                DEKLAAGTYPE_COL: deklaagtype,
                DEKLAAG_GROUP_COL: "exact",
                WEGTYPE_GROUP_COL: wegtype,
                ROAD_COL: f"N{i // 4:03d}",
                FOLD_COL: i % 5,
                AREA_COL: 100.0,
                T0_YEAR_COL: float(T0_YEAR),
                TEST_YEAR_COL: T0_YEAR + horizon,
                # the pair key is the full date: two inspections can share a year
                TEST_DATE_COL: pd.Timestamp(f"{T0_YEAR}-06-15")
                + pd.Timedelta(days=round(horizon * 365.25)),
                AGE_AT_T0_COL: float(age),
                HORIZON_COL: horizon,
                HORIZON_BUCKET_COL: bucket_for(horizon),
                OBSERVED_SCORE_COL: float(score),
                OBSERVED_CLASS_COL: CLASS_BY_SCORE[score],
                CENSORED_COL: (j % 5) >= 3,
                "age_years": age,
            })
    return pd.DataFrame(rows)


def _perfect(base: pd.DataFrame) -> pd.DataFrame:
    """Right about everything: the score, the hit time and the planjaar."""
    observed = base[OBSERVED_SCORE_COL]
    planyear = base[T0_YEAR_COL] + base[HORIZON_COL]
    return base.assign(**{
        PREDICTED_SCORE_COL: observed,
        # No t* for an observed zero: pairs.py puts the curve value at d in
        # predicted_score instead, and trefkans tests that against the ceiling.
        HIT_TIME_COL: base[HORIZON_COL].where(observed > 0),
        PLANYEAR_COL: planyear,
        PLANYEAR_LO_COL: planyear - 1.0,
        PLANYEAR_HI_COL: planyear + 1.0,
        NO_END_COL: False,
    })


def _constant(base: pd.DataFrame, score: float, due_in: float = 3.0) -> pd.DataFrame:
    """One answer for the whole network, or for a whole cell."""
    planyear = base[T0_YEAR_COL] + due_in
    return base.assign(**{
        PREDICTED_SCORE_COL: score,
        HIT_TIME_COL: np.nan,
        PLANYEAR_COL: planyear,
        PLANYEAR_LO_COL: planyear - 1.0,
        PLANYEAR_HI_COL: planyear + 1.0,
        NO_END_COL: False,
    })


def _mixture_constant(base: pd.DataFrame) -> pd.DataFrame:
    """B1: the mean of its (deklaagtype, age class), nothing per wegvak."""
    return _constant(base, 0.0).assign(**{
        PREDICTED_SCORE_COL: base[DEKLAAGTYPE_COL].map(MIXTURE_CELL_MEANS),
    })


def _no_curve(base: pd.DataFrame) -> pd.DataFrame:
    """B3: a planjaar interval and no score curve at all."""
    return _constant(base, 0.0).assign(**{
        PREDICTED_SCORE_COL: np.nan,
        PLANYEAR_LO_COL: base[T0_YEAR_COL] + 3.0,
        PLANYEAR_HI_COL: base[T0_YEAR_COL] + 5.0,
    })


def _late_reference(base: pd.DataFrame) -> pd.DataFrame:
    """A reference method a year late, with a "geen einde" tail."""
    never = (base[HORIZON_COL] == 5.0)
    planyear = (base[T0_YEAR_COL] + base[HORIZON_COL] + 1.0).where(~never)
    return _constant(base, 1.0).assign(**{
        PLANYEAR_COL: planyear,
        NO_END_COL: never,
    })


METHOD_BUILDERS = {
    "perfect": _perfect,
    "global_mean": lambda b: _constant(b, GLOBAL_MEAN_SCORE),
    "mixture_constant": _mixture_constant,
    "cell_constant": lambda b: _constant(b, 1.0),
    "no_curve": _no_curve,
    "late_reference": _late_reference,
}


def make_pairs(
    methods: tuple[str, ...] = ("perfect", "global_mean"), per_cell: int = 5
) -> pd.DataFrame:
    """A pair frame satisfying ``validate_pairs``: 4 cells x ``per_cell`` wegvakken."""
    base = _base(per_cell)
    blocks = [METHOD_BUILDERS[name](base).assign(**{METHOD_COL: name}) for name in methods]
    return pd.concat(blocks, ignore_index=True)


def one(pairs: pd.DataFrame, method: str) -> pd.DataFrame:
    return pairs[pairs[METHOD_COL] == method].reset_index(drop=True)


def ages(df: pd.DataFrame) -> np.ndarray:
    """The age array the caller has to supply; the pair frame carries none."""
    return df["age_years"].to_numpy(dtype=float)


# --- the fixture itself ------------------------------------------------------


def test_the_fixture_is_a_valid_pair_frame():
    report = validate_pairs(make_pairs(tuple(METHOD_BUILDERS)))
    assert report.n_segments == 20
    assert report.n_test_inspections == 20
    assert report.missing_scores == {"no_curve": 20}


# --- 1-5: score-level reliability --------------------------------------------


def test_a_perfect_method_hits_everything_and_explains_everything():
    perfect = one(make_pairs(), "perfect")
    assert m.trefkans(perfect) == 1.0
    assert m.r_squared(perfect) == pytest.approx(1.0)
    assert m.mae_score(perfect) == pytest.approx(0.0)
    assert m.correct_class(perfect) == 1.0


def test_an_observed_zero_is_a_hit_on_the_ceiling_not_on_the_hit_time():
    pairs = one(make_pairs(), "perfect")
    zeros = pairs[pairs[OBSERVED_SCORE_COL] == 0]
    assert zeros[HIT_TIME_COL].isna().all(), "the fixture must exercise the zero branch"
    assert m.trefkans(zeros) == 1.0

    # Same rows, same (absent) hit time, but the curve is above the ceiling.
    above = zeros.assign(**{PREDICTED_SCORE_COL: 0.9})
    assert m.trefkans(above) == 0.0


def test_predicting_the_global_mean_explains_nothing():
    mean_method = one(make_pairs(), "global_mean")
    assert m.r_squared(mean_method) == pytest.approx(0.0, abs=1e-12)
    assert m.trefkans(mean_method) == 0.0


def test_a_method_without_a_score_curve_is_skipped_not_scored_as_wrong():
    pairs = make_pairs(("perfect", "no_curve"))
    b3 = one(pairs, "no_curve")
    assert np.isnan(m.trefkans(b3)), "B3 declines to answer; it does not miss"
    assert np.isnan(m.r_squared(b3))


def test_within_mixture_r2_is_zero_for_a_method_constant_within_a_cell():
    b1 = one(make_pairs(("perfect", "mixture_constant")), "mixture_constant")
    assert m.r_squared_within_mixture(b1, ages(b1)) == pytest.approx(0.0, abs=1e-12)
    # It still looks informative on the plain R2, which is the point.
    assert m.r_squared(b1) > 0.0


def test_within_mixture_r2_rewards_only_per_wegvak_signal():
    pairs = make_pairs(("perfect", "cell_constant"))
    perfect = one(pairs, "perfect")
    assert m.r_squared_within_mixture(perfect, ages(perfect)) == pytest.approx(1.0)

    # Any other constant is worse than the cell mean, never better.
    constant = one(pairs, "cell_constant")
    assert m.r_squared_within_mixture(constant, ages(constant)) < 0.0


# --- 6-7: ranking ------------------------------------------------------------


def test_c_index_is_perfect_for_an_oracle_and_a_coin_flip_for_a_constant():
    pairs = make_pairs(("perfect", "cell_constant"))
    assert m.c_index(one(pairs, "perfect")) == pytest.approx(1.0)
    assert m.c_index(one(pairs, "cell_constant")) == pytest.approx(0.5)


def test_c_index_only_counts_pairs_whose_order_is_knowable():
    pairs = one(make_pairs(), "perfect")
    # Censor everything: no event is observed, so no pair is comparable and
    # the honest answer is "unknown", not 1.0 on silently dropped rows.
    all_censored = pairs.assign(**{CENSORED_COL: True})
    assert np.isnan(m.c_index(all_censored))


def test_c_index_within_cell_is_exactly_one_half_for_a_matrix_method():
    # The sentence this test defends: a lookup table gives every wegvak in a
    # cell the same answer, so inside a cell it is a coin flip by construction.
    matrix = one(make_pairs(("perfect", "cell_constant")), "cell_constant")
    assert m.c_index_within_cell(matrix, ages(matrix)) == 0.5

    oracle = one(make_pairs(("perfect", "cell_constant")), "perfect")
    assert m.c_index_within_cell(oracle, ages(oracle)) > 0.5


def test_top_decile_hit_rate_finds_the_oracle_and_not_the_constant():
    pairs = make_pairs(("perfect", "cell_constant"))
    assert m.top_decile_hit_rate(one(pairs, "perfect")) == 1.0
    assert m.top_decile_hit_rate(one(pairs, "cell_constant")) < 1.0


# --- 8-13: intervals, planjaar, uncertainty ----------------------------------


def test_interval_coverage_reports_the_gap_to_the_eighty_percent_target():
    perfect = one(make_pairs(), "perfect")
    result = m.interval_coverage(perfect)
    assert result.coverage == pytest.approx(1.0)
    assert result.gap_to_target == pytest.approx(0.20)
    assert result.n == 20


def test_interval_coverage_is_none_when_the_method_publishes_no_interval():
    pairs = one(make_pairs(), "perfect").assign(**{
        PLANYEAR_LO_COL: np.nan, PLANYEAR_HI_COL: np.nan
    })
    assert m.interval_coverage(pairs) is None


def test_an_open_ended_interval_is_right_when_nothing_has_happened_yet():
    pairs = one(make_pairs(), "perfect").assign(**{PLANYEAR_HI_COL: np.nan})
    covered, _ = m._interval_covered(pairs, PLANYEAR_LO_COL, PLANYEAR_HI_COL)
    censored = pairs[CENSORED_COL].to_numpy(bool)
    assert covered[censored].all(), "'>5 jaar' is correct while nothing has failed"


def test_sharpness_ignores_open_ended_intervals():
    pairs = one(make_pairs(), "perfect")
    assert m.sharpness(pairs) == pytest.approx(2.0)

    half_open = pairs.copy()
    half_open.loc[half_open.index[:10], PLANYEAR_HI_COL] = np.nan
    assert m.sharpness(half_open) == pytest.approx(2.0)


def test_interval_score_charges_a_miss_and_prefers_the_tighter_interval():
    pairs = one(make_pairs(), "perfect")
    tight = pairs.assign(**{
        PLANYEAR_LO_COL: pairs[PLANYEAR_COL] - 0.5,
        PLANYEAR_HI_COL: pairs[PLANYEAR_COL] + 0.5,
    })
    assert m.interval_score(tight) < m.interval_score(pairs)

    missed = pairs.assign(**{
        PLANYEAR_LO_COL: pairs[PLANYEAR_COL] + 10.0,
        PLANYEAR_HI_COL: pairs[PLANYEAR_COL] + 12.0,
    })
    assert m.interval_score(missed) > m.interval_score(pairs)


def test_plan_class_reads_the_lower_bound_of_the_interval():
    pairs = one(make_pairs(), "perfect")
    # The fixture's lower bound sits a year below the (correct) planjaar, which
    # is enough to drop a wegvak out of its bucket — so a method can be right
    # about the year and still wrong about the plan class.
    on_the_bound = pairs.assign(**{PLANYEAR_LO_COL: pairs[PLANYEAR_COL]})
    assert m.plan_class(on_the_bound) == pytest.approx(1.0)
    assert m.plan_class(pairs) < 1.0


def test_plan_class_skips_wegvakken_whose_true_bucket_is_unknown():
    pairs = one(make_pairs(), "perfect")
    # A wegvak censored at year 1 could still be "1-2" or "3-5": undetermined,
    # so it must not be scored either way.
    early = pairs[(pairs[HORIZON_COL] == 1.0)].assign(**{CENSORED_COL: True})
    assert np.isnan(m.plan_class(early))


def test_delta_planyear_excludes_no_end_but_still_counts_it():
    pairs = make_pairs(("perfect", "late_reference"))
    delta = m.delta_planyear(one(pairs, "perfect"), one(pairs, "late_reference"))

    assert delta.n_no_end == 4, "one wegvak per cell never reaches the threshold"
    assert delta.n == 16
    assert delta.mean_delta == pytest.approx(-1.0)
    assert delta.mean_abs_delta == pytest.approx(1.0)
    assert (delta.p10, delta.median, delta.p90) == pytest.approx((-1.0, -1.0, -1.0))


def test_noise_floor_counts_unexplained_drops_only():
    from roadwear.schema import (
        AGE_COL,
        ID_COL,
        INSPECTION_YEAR_COL,
        MAINTENANCE_YEAR_COL,
        score_col,
    )

    inspections = pd.DataFrame({
        ID_COL: ["A", "A", "B", "B", "C", "C"],
        INSPECTION_YEAR_COL: [2018, 2021, 2018, 2021, 2018, 2021],
        AGE_COL: [60, 96, 60, 12, 60, 96],
        MAINTENANCE_YEAR_COL: [2013.0, 2013.0, 2013.0, 2020.0, 2013.0, 2013.0],
        score_col("rafeling"): [2.0, 1.0, 2.0, 0.0, 1.0, 2.0],
    })
    # A drops with no maintenance (noise), B drops because it was resurfaced,
    # C rises. Two usable transitions, one of them a drop.
    assert m.noise_floor(inspections, "rafeling") == pytest.approx(0.5)


def test_paired_tests_find_no_difference_between_a_method_and_itself():
    perfect = one(make_pairs(), "perfect")
    assert m.paired_wilcoxon(perfect, perfect).p_value == 1.0
    assert m.paired_mcnemar(perfect, perfect).p_value == 1.0


def test_paired_mcnemar_separates_a_perfect_method_from_a_blind_one():
    pairs = make_pairs(("perfect", "global_mean"))
    test = m.paired_mcnemar(one(pairs, "perfect"), one(pairs, "global_mean"))
    assert test.n == 20
    assert test.p_value < 0.01, "20 hits against 0 is not a coin flip"


def test_bootstrap_brackets_the_point_estimate_and_repeats_exactly():
    pairs = one(make_pairs(("perfect", "global_mean"), per_cell=10), "global_mean")
    first = m.bootstrap_ci(pairs, m.mae_score, n=50, seed=1)
    second = m.bootstrap_ci(pairs, m.mae_score, n=50, seed=1)

    assert first == second, "a fixed seed must give a reproducible interval"
    assert first.lo < first.point < first.hi
    assert m.bootstrap_ci(pairs, m.mae_score, n=50, seed=2) != first


def test_bootstrap_resamples_roads_rather_than_rows():
    # Error that is constant along a road and differs between roads: exactly
    # the correlation road-level resampling exists for. Treating each wegvak as
    # independent evidence here would report an interval far tighter than the
    # five roads of evidence actually support.
    pairs = one(make_pairs(per_cell=5), "perfect").copy()
    bad = pairs[ROAD_COL].isin(pairs[ROAD_COL].unique()[:2])
    pairs.loc[bad, PREDICTED_SCORE_COL] = pairs.loc[bad, OBSERVED_SCORE_COL] + 2.0

    by_road = m.bootstrap_ci(pairs, m.mae_score, n=300, seed=3)
    by_wegvak = m.bootstrap_ci(pairs, m.mae_score, group_col=SEGMENT_COL, n=300, seed=3)

    assert by_road.point == by_wegvak.point == pytest.approx(0.8)
    assert by_road.lo < by_road.point < by_road.hi
    assert (by_road.hi - by_road.lo) > 1.5 * (by_wegvak.hi - by_wegvak.lo)


# --- weighting ---------------------------------------------------------------


def test_m2_weighting_follows_the_outlier():
    pairs = one(make_pairs(), "global_mean")
    unweighted = m.mae_score(pairs)
    assert unweighted == pytest.approx(1.0)

    # SYN.0000 is in the cell the global mean is nearly right about (|1 - 1.5|),
    # so making it most of the network must pull the weighted MAE down.
    weighted = pairs.copy()
    weighted.loc[weighted[SEGMENT_COL] == "SYN.0000", AREA_COL] = 1e5
    assert m.mae_score(weighted, agg.area_weights(weighted)) < 0.6

    # And the opposite outlier pulls it up.
    worst = pairs.copy()
    worst.loc[worst[SEGMENT_COL] == "SYN.0005", AREA_COL] = 1e5
    assert m.mae_score(worst, agg.area_weights(worst)) > 1.4


# --- aggregation -------------------------------------------------------------


def test_aggregate_reports_both_weighted_and_unweighted_reliability():
    table = agg.aggregate_metrics(make_pairs(per_cell=30), min_n=30)
    names = set(table["metric"])
    for metric in agg.RELIABILITY_METRICS:
        assert metric in names and f"{metric}_m2" in names
    assert "c_index_m2" not in names, "a rank concordance has no weighted reading"


def test_a_thin_cell_is_suppressed_rather_than_published():
    thin = agg.aggregate_metrics(make_pairs(per_cell=29), min_n=30)
    assert thin["suppressed"].all()
    assert thin["value"].isna().all(), "te weinig data must never render as a number"
    assert (thin["n"] == 29).all(), "the count itself is still reported"

    fat = agg.aggregate_metrics(make_pairs(per_cell=30), min_n=30)
    assert not fat["suppressed"].any()
    assert fat.loc[
        (fat[METHOD_COL] == "perfect") & (fat["metric"] == "trefkans"), "value"
    ].eq(1.0).all()


def test_aggregate_counts_wegvakken_not_rows():
    pairs = make_pairs(per_cell=5)
    # Same wegvakken, inspected twice: still five wegvakken of evidence.
    twice = pd.concat([pairs, pairs.assign(**{
        TEST_YEAR_COL: pairs[TEST_YEAR_COL] + 1,
        TEST_DATE_COL: pairs[TEST_DATE_COL] + pd.Timedelta(days=365),
        HORIZON_COL: pairs[HORIZON_COL] + 1,
    })], ignore_index=True)
    table = agg.aggregate_metrics(twice, min_n=30)
    assert (table["n"] == 5).all()


def test_the_averaging_trap_is_reported_as_a_number():
    pairs = make_pairs(("perfect", "late_reference"))
    threshold = 1.5
    ages_axis = np.arange(0.0, 21.0)

    # Per-wegvak AI curves that straddle the CROW population curve: half reach
    # the threshold early, half late, and their m2-weighted average lands
    # almost exactly on it. This is the real configuration in miniature.
    segments = pairs[SEGMENT_COL].unique()
    ai_rows = []
    for k, segment in enumerate(segments):
        slope = 0.10 if k % 2 else 0.30
        ai_rows.append(pd.DataFrame({
            SEGMENT_COL: segment,
            agg.CURVE_AGE_COL: ages_axis,
            agg.CURVE_SCORE_COL: slope * ages_axis,
        }))
    ai_curves = pd.concat(ai_rows, ignore_index=True)

    crow_curves = pd.concat([
        pd.DataFrame({
            DEKLAAGTYPE_COL: deklaagtype,
            agg.CURVE_AGE_COL: ages_axis,
            agg.CURVE_SCORE_COL: 0.20 * ages_axis,
        })
        for deklaagtype in ("zoab", "dab")
    ], ignore_index=True)

    trap = agg.averaging_trap_check(
        pairs, ai_curves, crow_curves, threshold, "perfect", "late_reference"
    )
    assert abs(trap.delta_averaged) < agg.TRAP_AGREEMENT_YEARS
    assert set(trap.per_deklaagtype) == {"zoab", "dab"}
    assert "jaar" in trap.summary()


def test_planyear_of_a_curve_interpolates_and_admits_never():
    ages_axis = np.arange(0.0, 11.0)
    assert agg.planyear_of_curve(ages_axis, 0.5 * ages_axis, 1.25) == pytest.approx(2.5)
    assert agg.planyear_of_curve(ages_axis, 0.0 * ages_axis, 1.25) is None
