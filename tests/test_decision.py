import numpy as np
import pytest
from scipy.special import ndtr

import zeroref as zr

# values of the formulas of the analysis on the arrays of synthetic(), computed once with an independent script
SLOPE = 3.60124981
RISK = [5.54952979e-02, 4.60148361e-01, 8.09969004e-17, 8.84274111e-06]
CASE = [61.11111111, 51.87728938, 43.75132708, 21.47504034, 7.53500716, -3.23413708, -8.67746627, -18.92900541, -28.88503954]
WHOLE = [61.11111111, 51.38888889, 41.66666667, 12.93843882, -10.50962624, -21.94246043, -34.79414134, -17.19200420, -24.11835306]
FOLLOW = [61.11111111, 51.38888889, 41.66666667, 22.22222222, 2.77777778, -36.11111111, -75.0, -152.77777778, -230.55555556]


def synthetic():
    """12 experiments with 3 contrasts: b_H, SE_H, m, SE_m, experiment."""
    rng = np.random.default_rng(7)
    experiment = np.repeat([f"e{k:02d}" for k in range(12)], 3)
    true = rng.normal(0, 0.3, 36)
    b = true + rng.normal(0, 0.1, 36)
    m = 0.2 * true + rng.normal(0, 0.04, 36)
    return b, np.full(36, 0.1), m, np.full(36, 0.01), experiment


def test_design_check_counts_the_three_zones():
    out = zr.design_check(np.array([0.5, 0.05, 0.0]), np.array([0.05, 0.05, 0.2]), 0.2)
    assert out["zones"].tolist() == [zr.SELECTIVE, zr.ZERO_PASSING, zr.INFEASIBLE]
    assert out["counts"] == {zr.ZERO_PASSING: 1, zr.SELECTIVE: 1, zr.INFEASIBLE: 1}


def test_experiments_needed():
    assert zr.experiments_needed(1.0, sims=2000, seed=1) == 6                          # the smallest number the search reports
    assert zr.experiments_needed(0.1, sims=2000, max_experiments=20, seed=1) is None
    assert abs(zr.experiments_needed(0.7, seed=1) - 12) <= 1


def test_simulator_test_is_the_share_of_sign_vectors_at_least_as_large():
    assert zr.simulator_test(np.ones(5), np.zeros(5), np.arange(5), seed=1)["p"] == 1.0
    # two experiments of different size: x_e is the mean within each, T = 2 + 3, and only the two plus signs reach T
    out = zr.simulator_test(np.array([1.0, 3.0, 3.0]), np.ones(3), ["a", "a", "b"], seed=3)
    signs = np.random.default_rng(3).choice([-1.0, 1.0], (999, 2))
    assert out["statistic"] == 5.0 and out["experiments"] == 2
    assert out["p"] == (1 + (signs == 1).all(1).sum()) / 1000 and not out["passed"]
    b, _, m, _, experiment = synthetic()
    first = experiment < "e08"
    out = zr.simulator_test(b[first], m[first], experiment[first], seed=3)
    assert out["statistic"] == pytest.approx(0.10501331906171935) and out["p"] == 0.011 and out["passed"]


def test_stated_risk_by_hand():
    # one past experiment with m = b = (1, -1) and no errors: S_xx = S_yy = S_xy = 1; new m = .5, SE_m = 1: k = .5, v = .5
    out = zr.stated_risk([1, -1], [0, 0], [1, -1], [0, 0], ["a", "a"], 0.5, 1.0)
    assert out.loc[0, "slope"] == 0.5 and out.loc[0, "predicted"] == 0.25
    assert out.loc[0, "risk"] == pytest.approx(ndtr(-0.25 / np.sqrt(0.5)))
    # experiments weigh equally: avg m^2 = (1 + 4) / 2 with one and three contrasts
    out = zr.stated_risk([1, 2, 2, 2], [0] * 4, [1, 2, 2, 2], [0] * 4, ["a", "b", "b", "b"], 1.0, np.sqrt(2.5))
    assert out.loc[0, "slope"] == 0.5
    assert zr.stated_risk([1, -1], [0, 0], [0, 0], [0, 0], ["a", "a"], 0.5, 0.1).loc[0, "risk"] == 0.5


def test_stated_risk_on_synthetic_data():
    b, h, m, s, experiment = synthetic()
    first = experiment < "e08"
    out = zr.stated_risk(b[first], h[first], m[first], s[first], experiment[first], m[~first], s[~first])
    assert out["slope"].to_numpy() == pytest.approx(SLOPE)
    assert out["risk"].to_numpy()[:4] == pytest.approx(RISK, rel=1e-7)


def test_case_by_case_acts_where_the_risk_is_within_the_limit():
    b, h, m, s, experiment = synthetic()
    first = experiment < "e08"
    past = (b[first], h[first], m[first], s[first], experiment[first])
    out = zr.case_by_case(*past, m[~first], s[~first], 4, seed=3)
    c = out["contrasts"]
    act = c["risk"] <= 0.2
    assert out["test"]["passed"] and act.any() and not act.all()
    assert (c["direction"] == np.sign(c["predicted"]) * act).all()
    assert (c["action"] == np.where(act, "act", "run the human experiment")).all()
    # a simulator that does not pass the test leaves every contrast to the human experiment
    out = zr.case_by_case([1, -1], [0, 0], [1, -1], [0, 0], ["a", "a"], 1.0, 0.0, 4, seed=3)
    assert not out["test"]["passed"] and out["contrasts"].loc[0, "action"] == "run the human experiment"


def test_required_correlation():
    assert zr.required_correlation([1, 2, 3]) == pytest.approx([0, 0.5, np.sqrt(0.5)])


def test_all_or_none_compares_the_past_share_of_wrong_directions():
    # experiment a: one of two nonzero effects wrong, the zero effect left out; experiment b: none wrong
    out = zr.all_or_none([1, 1, 1, 1], [1, -1, 0, 1], ["a", "a", "a", "b"], [1, 2, 4])
    # avg(1[m b < 0]) = (1/3 + 0) / 2, avg(1[m != 0]) = (2/3 + 1) / 2
    assert out["wrong_share"].to_numpy() == pytest.approx(0.2)
    assert out["largest_share"].to_numpy() == pytest.approx([1 / 2, 1 / 3, 1 / 5])
    assert out["follow_all"].tolist() == [True, True, True]                              # the share equals the limit at 4
    assert not zr.all_or_none([1, 1, 1, 1], [1, -1, 0, 1], ["a", "a", "a", "b"], 6)["follow_all"].any()


def test_decision_curve_for_a_simulator_that_is_always_right_or_always_wrong():
    one, zero, experiment = np.ones(12), np.zeros(12), np.arange(12)
    right = zr.decision_curve(one, zero, one, zero, experiment, past_experiments=8, splits=50, cost_ratio=[1, 4], seed=1)
    assert right[["case_by_case", "all_or_none", "follow_all"]].to_numpy() == pytest.approx(100)
    wrong = zr.decision_curve(one, zero, -one, zero, experiment, past_experiments=8, splits=50, cost_ratio=[1, 4], seed=1)
    assert wrong["follow_all"].tolist() == pytest.approx([-100, -400])
    assert (wrong[["case_by_case", "all_or_none"]] == 0).all().all()
    # with three past experiments the sign-flip test cannot reach the 5 percent level
    few = zr.decision_curve(one, zero, one, zero, experiment, past_experiments=3, splits=50, cost_ratio=1, seed=1)
    assert few.loc[0, "case_by_case"] == 0 and few.loc[0, "all_or_none"] == pytest.approx(100)


def test_decision_curve_on_synthetic_data():
    # the splits and the signs of the stored values come from this seed
    seed = np.random.SeedSequence([20261226, 1, 12, 6])
    out = zr.decision_curve(*synthetic(), past_experiments=6, splits=200, seed=seed)
    assert out["cost_ratio"].tolist() == list(zr.COST_RATIOS)
    assert out["case_by_case"].to_numpy() == pytest.approx(CASE, abs=1e-7)
    assert out["all_or_none"].to_numpy() == pytest.approx(WHOLE, abs=1e-7)
    assert out["follow_all"].to_numpy() == pytest.approx(FOLLOW, abs=1e-7)
