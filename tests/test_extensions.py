import math
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy.stats import norm, t

import zeroref as zr
from zeroref.cli import main

IND, JOINT = "independent", "joint"
DATA = Path(__file__).parents[1] / "examples" / "data"
ARCHIVE = pd.read_csv(DATA / "archive_hypothesized.csv")
REAL, CONTROL = pd.read_csv(DATA / "arms_real.csv"), pd.read_csv(DATA / "arms_control.csv")
MODELS = ["qwen3.8-27b", "gemma-4-31b-it", "olmo-3-7b-instruct"]
TWO = pd.DataFrame({"contrast_id": ["a", "b", "c"], "b_H": [0.30, 0.0, -0.30], "SE_H": [0.04, 0.05, 0.04],
                    "m": [0.28, 0.10, 0.20], "SE_m": [0.02, 0.02, 0.02], "direction": [1, 1, -1], "cluster": ["x", "x", "y"]})


def save(df, path):
    df.to_csv(path, index=False)
    return str(path)


# ------------------------------------------------------------------------------- published counts

@pytest.mark.parametrize("model, expected", list(zip(MODELS, [(4, 5, 6, 21), (4, 5, 5, 17), (4, 5, 6, 20)])))
def test_bounds_of_the_control_arm(model, expected):
    g = zr.group_bounds(CONTROL[CONTROL.model == model], 0.20, IND, "study")
    assert (g["independent"], g["shared_uniform"], g["any_within_group"], g["any_dependence"]) == expected
    assert g["groups"] == 51


def test_archive_counts():
    s = zr.summarize(ARCHIVE, 0.20, IND)
    assert (s["simulation_passes"], s["shared"]) == (58, 42)
    assert zr.summarize(ARCHIVE, 0.20, IND, z=1.645)["simulation_passes"] == 58


@pytest.mark.parametrize("model, A, D, pA, pD", list(zip(MODELS, (0.774, 0.716, 0.164), (0.048, 0.086, -0.002), (0.011, 0.009, 0.194), (0.024, 0.002, 0.754))))
def test_matched_control_statistics(model, A, D, pA, pD):
    s = zr.sham(REAL[REAL.model == model], CONTROL[CONTROL.model == model], n_boot=200, seed=1)["statistics"]
    assert s["estimate"].round(3).tolist() == [A, D]
    assert s["p"].to_numpy() == pytest.approx([pA, pD], abs=0.004)


# ------------------------------------------------------------------------------- bounds

def test_bounds_by_hand():
    # two contrasts at .04: shared uniform gives Pr(X = 2) = .04; any dependence bounds Pr(X >= 1) by .08
    assert zr.upper_bounds([0.04, 0.04], ["g", "g"]) == {"independent": 1, "shared_uniform": 0, "any_within_group": 1, "any_dependence": 1}


def test_bounds_without_eligible_contrasts():
    assert set(zr.upper_bounds([], []).values()) == {0}
    assert set(zr.upper_bounds([0.0, 0.0], [1, 2]).values()) == {0}
    passing = pd.DataFrame({"b_H": [0.01], "SE_H": [0.01], "SE_m": [0.01], "study": ["a"]})
    g = zr.group_bounds(passing, 0.2, IND, "study")
    assert g["expected"] == 0 and g["any_dependence"] == 0


def test_bounds_order_and_single_groups():
    p = np.random.default_rng(0).uniform(0, 0.3, 30)
    b = zr.upper_bounds(p, np.arange(30) // 5)
    assert b["independent"] <= b["any_within_group"] <= b["any_dependence"]
    alone = zr.upper_bounds(p, np.arange(30))
    assert alone["shared_uniform"] == alone["independent"]


def test_conservative_bound_holds_for_clustered_passes():
    """Contrasts of a cluster share a normal factor; the conservative counts are exceeded at most 5 percent of the time."""
    rng = np.random.default_rng(3)
    p, group = np.full(40, 0.1), np.arange(40) // 8
    u = np.sqrt(0.8) * rng.standard_normal((20_000, 5))[:, group] + np.sqrt(0.2) * rng.standard_normal((20_000, 40))
    x = (norm.cdf(u) < p).sum(1)
    b = zr.upper_bounds(p, group)
    assert np.mean(x > b["any_within_group"]) <= 0.05 and np.mean(x > b["any_dependence"]) <= 0.05
    assert np.mean(x > b["independent"]) > 0.05


def test_group_labels_are_required():
    with pytest.raises(ValueError):
        zr.group_bounds(TWO.assign(cluster=["x", None, "y"]), 0.2, IND, "cluster")


# ------------------------------------------------------------------------------- degrees of freedom

def test_quantiles_with_degrees_of_freedom():
    assert float(zr.critical(zr.critical_value(0.95), 10)) == pytest.approx(t.ppf(0.975, 10))
    assert float(zr.critical(1.645, np.inf)) == 1.645
    assert float(zr.threshold(0.1, 0.05, z=zr.Z_EXACT, dof=9)) == pytest.approx(0.1 + t.ppf(0.95, 9) * 0.05)
    assert float(zr.difference_dof(0.1, IND, 0.1, (10, 10))) == pytest.approx(20)
    assert float(zr.difference_dof(0.1, IND, 0.0, (10, 7))) == pytest.approx(10)
    assert float(zr.difference_dof(0.0, IND, 0.0, 5)) == np.inf
    assert float(zr.simulation_threshold(0.1, 0.05, 0.2, JOINT, SE_E=0.04, z=zr.Z_EXACT, dof=(30, 8))) == pytest.approx(0.1 + t.ppf(0.95, 8) * 0.04)


def test_infinite_degrees_of_freedom_reproduce_the_normal_tables():
    for z in (1.645, zr.critical_value(0.95)):
        pd.testing.assert_frame_equal(zr.contrast_table(ARCHIVE, 0.2, IND, z, dof=np.inf), zr.contrast_table(ARCHIVE, 0.2, IND, z))


def test_count_reference_is_student_t():
    b, se, s, d = 0.17, 0.06, 0.05, 0.2
    w = d - float(zr.half_width(se, s, dof=(np.inf, 6)))
    assert float(zr.nonresponsive_pass_probability(b, se, s, d, IND, dof=(np.inf, 6))) == pytest.approx(t.cdf((b + w) / s, 6) - t.cdf((b - w) / s, 6))


def test_coverage_with_estimated_variances():
    small, joint = zr.dof_coverage((9, 9), 0.5, seed=2), zr.dof_coverage((50, 5), design=JOINT, seed=2)
    assert small["t"] == pytest.approx(0.90, abs=0.01) and small["normal"] < 0.885
    assert joint["t"] == pytest.approx(0.90, abs=0.005) and joint["normal"] < 0.86
    assert zr.dof_coverage(np.inf, seed=2)["t"] == pytest.approx(0.90, abs=0.005)


# ------------------------------------------------------------------------------- direction

def test_direction_words():
    args = [0.3, 0.0, 0.3, 0.3, np.nan], [0.1, 0.1, np.nan, 0.1, 0.1], [0.02, 0.02, 0.02, 0.0, 0.02]
    for source in zr.DIRECTIONS:
        assert zr.direction_test(*args, source, IND).tolist() == ["supported", "undetermined", "unresolved", "unresolved", "unresolved"]
    assert zr.direction_test([-1, 1], 0.1, 0.02, "prespecified", JOINT).tolist() == ["not supported", "supported"]
    with pytest.raises(ValueError):
        zr.direction_test(0.3, 0.1, 0.02, "observed", JOINT)
    with pytest.raises(ValueError):
        zr.direction_test(0.3, 0.1, 0.02, "other", IND)
    assert np.isnan(zr.own_direction(0.0, 0.1, 0.02, IND))


def test_error_rates_of_the_observed_direction():
    assert [round(100 * zr.observed_direction_error(r), 1) for r in (0, 0.9)] == [5.0, 10.0]
    z2 = zr.critical_value(0.95)
    assert [round(100 * zr.observed_direction_error(r, z2), 1) for r in (0, 0.9)] == [2.5, 5.0]
    e = np.random.default_rng(1).multivariate_normal([0, 0], [[1, 0.9], [0.9, 1]], 200_000)
    assert np.mean(zr.same_sign_test(e[:, 0], e[:, 1], 1.0) == "supported") == pytest.approx(0.05, abs=0.003)
    side = np.where(np.arange(200_000) % 2, 1, -1)
    assert np.mean(zr.direction_test(side, e[:, 1], 1.0, "prespecified", JOINT) == "supported") == pytest.approx(0.05, abs=0.003)


def test_direction_source_is_in_the_table():
    observed, fixed = (zr.contrast_table(TWO, 0.2, IND, direction=d) for d in ("observed", "prespecified"))
    assert observed["direction_test"].tolist() == ["supported", "undetermined", "not supported"]
    assert fixed["direction_test"].tolist() == ["supported", "supported", "not supported"]
    assert set(observed["direction_source"]) == {"observed"} and "own_direction" not in fixed


# ------------------------------------------------------------------------------- margins and delta_05

def test_delta_05_is_not_a_number_without_a_human_effect():
    assert np.isnan(zr.delta_05(0.0, 0.05, 0.05, IND)).all()
    assert zr.delta_05_status([0.0], 0.05, 0.05, 0.2, IND).tolist() == ["undefined"]


def test_delta_05_domain():
    assert zr.delta_05_status([0.3, 0.3, 0.01, 0.0, 0.3], 0.04, [0.02, 0.02, 0.02, 0.02, 0.0], [0.2, 0.35, 0.2, 0.05, 0.2], IND).tolist() == \
        ["applies", "margin above delta_05", "zero reference passes", "undefined", "undefined"]
    z, b, se, s = zr.critical_value(0.95), 0.3, 0.04, 0.4
    assert float(zr.delta_05(b, se, s, IND, z)) > float(zr.threshold(b, se, z))  # with a large SE_m, above the 90 percent level
    assert float(zr.p0(b, se, s, float(zr.delta_05(b, se, s, IND, z)), IND, z)) == 0
    low = zr.critical_value(0.80)
    assert float(zr.delta_05(b, se, s, IND, low)) < float(zr.threshold(b, se, low))
    for level in (0.80, 0.90, 0.95, 0.99):
        z = zr.critical_value(level)
        d = np.linspace(0.01, min(float(zr.delta_05(b, se, 0.06, IND, z)), float(zr.threshold(b, se, z))), 50)
        assert zr.p0(b, se, 0.06, d, IND, z).max() <= 0.05 + 1e-12


def test_zero_standard_errors_and_exact_boundary():
    df = pd.DataFrame({"b_H": [0.2, 0.1], "SE_H": [0.0, 0.0], "m": [0.0, 0.1], "SE_m": [0.0, 0.0]})
    out = zr.contrast_table(df, 0.2, IND)
    assert out["zone"].tolist() == ["selective", "zero_passing"] and out["decision"].tolist() == ["not equivalent", "equivalent"]
    assert out["direction_test"].tolist() == ["unresolved"] * 2 and out["delta_05_status"].tolist()[0] == "undefined"
    se = 0.1 / zr.critical_value()
    edge = zr.contrast_table(pd.DataFrame({"b_H": [0.1], "SE_H": [se]}), 0.2, IND)
    assert edge["zone"].tolist() == ["selective"]


def test_joint_design_without_covariance_is_unresolved(tmp_path, capsys):
    df = TWO.drop(columns="cluster")
    assert zr.contrast_table(df, 0.2, JOINT)["decision"].tolist() == ["unresolved"] * 3
    assert zr.summarize(df, 0.2, JOINT)["undecided"] == 3
    part = zr.contrast_table(df.assign(cov=[0.0001, np.nan, 0.0001]), 0.4, JOINT)
    assert part["decision"].tolist() == ["equivalent", "unresolved", "not equivalent"]
    main([save(df, tmp_path / "j.csv"), "--design", JOINT, "--delta", "0.2"])
    assert "unresolved for every contrast" in capsys.readouterr().out


def test_reference_sd_sensitivity():
    row = ARCHIVE[ARCHIVE.contrast_id == "pedullaS18|hiring recommendation|hyp1"].assign(n0=317)
    for z, fixed, estimated in ((1.645, 0.1999323, 0.2000119), (zr.critical_value(), 0.1999207, 0.2000003)):
        out = zr.contrast_table(row, 0.2, IND, z).iloc[0]
        assert (out.simulation_threshold, out.simulation_threshold_ref_sd) == pytest.approx((fixed, estimated), abs=1e-7)
        assert (out.equivalent, out.equivalent_ref_sd) == (1, 0)
        assert out.T0_ref_sd == pytest.approx(abs(out.b_H) + z * math.sqrt(out.SE_H ** 2 + out.b_H ** 2 / 632))
    assert "T0_ref_sd" not in zr.contrast_table(ARCHIVE, 0.2, IND)


# ------------------------------------------------------------------------------- claims

def test_claims_cover_every_contrast():
    for claim in zr.CLAIMS:
        out = zr.claim_table(ARCHIVE, 0.2, IND, claim)
        assert len(out) == len(ARCHIVE) and out["evidence_required"].nunique() == 1
    e = zr.claim_counts(zr.claim_table(ARCHIVE, 0.2, IND, "equivalence"))
    assert (e["supported"], e["supported, coinciding with a zero prediction"]) == (58, 42)
    out = zr.claim_table(ARCHIVE, 0.2, IND, "content")
    assert set(out["evidence"]) == {"not supplied"}
    fails = out["zone"] != zr.ZERO_PASSING
    assert out.loc[fails, "nonresponsive_pass_probability"].notna().all()
    assert (out["human_side_feasible"] >= out["feasible_at_SE_m"]).all()
    with pytest.raises(ValueError):
        zr.required_evidence("other", IND)


# ------------------------------------------------------------------------------- cost

STATES = pd.read_csv(DATA / "states_model.csv")


@pytest.fixture(scope="module")
def rates():
    return zr.state_rates(STATES, zr.shrunken_effects(ARCHIVE.b_H, ARCHIVE.SE_H), ARCHIVE.SE_H, 0.5 * ARCHIVE.SE_H, 0.2, z=1.645, z_direction=1.645)


def test_losses_of_the_archive(rates):
    out = zr.expected_loss(rates, [4, 8]).set_index("rule")
    expected = {"T": (845.629, 1516.63), "TN": (375.107, 421.73), "TD": (322.412, 371.14), "TND": (350.717, 365.17), "TD2": (312.471, 336.83),
                "D": (279.736, 379.71), "D2": (250.850, 300.85), "TND2": (348.177, 356.136), "accept all": (2000, 4000), "accept none": (500, 500)}
    for rule, (a, b) in expected.items():
        assert out.loc[rule, "loss_4"] == pytest.approx(a, abs=0.01) and out.loc[rule, "loss_8"] == pytest.approx(b, abs=0.01)
    assert out.index[out["lowest_4"]].tolist() == ["D2"] and out.index[out["lowest_8"]].tolist() == ["D2"]


def cli_losses(capsys, extra):
    main([str(DATA / "archive_hypothesized.csv"), "--design", IND, "--delta", "0.2", "--cost", str(DATA / "states_model.csv"), "--ratio", "0.5",
          "--cost-ratio", "4", "8", "--z", "1.645", "--z-direction", "1.645", *extra])
    text = capsys.readouterr().out
    block = text[text.index("Expected loss per 1,000 decisions"):]
    rows = [[c.strip() for c in line.strip("|").split("|")] for line in block.splitlines() if line.startswith("|")][2:]
    return {r[0]: (float(r[3]), float(r[4])) for r in rows}


def test_cli_z_direction_reproduces_the_archive_losses(capsys):
    out = cli_losses(capsys, [])
    expected = {"T": (845.6292, 1516.6317), "TN": (375.1072, 421.7271), "TD": (322.4119, 371.1392), "TND": (350.7167, 365.1740),
                "TD2": (312.4714, 336.8323), "D": (279.7356, 379.7054), "D2": (250.8496, 300.8496), "TND2": (348.1771, 356.1359), "accept all": (2000, 4000), "accept none": (500, 500)}
    assert out.keys() == expected.keys()
    for rule, (a, b) in expected.items():
        assert abs(out[rule][0] - a) < 0.01 and abs(out[rule][1] - b) < 0.01


def test_supplied_rates_and_ties():
    s = pd.DataFrame({"probability": [0.5, 0.5], "acceptable": [0, 1], "T": [0.2, 0.8], "D": [0.2, 0.8]})
    out = zr.expected_loss(s, 1).set_index("rule")
    assert out.loc["T", ["false_acceptances", "misses", "loss_1"]].tolist() == pytest.approx([100, 100, 200])
    assert out.index[out["lowest_1"]].tolist() == ["T", "D"] and "TN" not in out.index


def test_pass_probabilities_match_simulation():
    rng, n = np.random.default_rng(5), 400_000
    b, m = rng.normal(0.15, 0.06, n), rng.normal(0.15, 0.04, n)
    equal, fails, side = np.abs(m - b) + zr.critical_value() * np.hypot(0.06, 0.04) < 0.2, np.abs(b) + zr.critical_value() * 0.06 >= 0.2, np.sign(b) * m / 0.04
    c = {"T": equal, "TN": equal & fails, "TD": equal & (side > 1.644854), "TND": equal & fails & (side > 1.644854), "TD2": equal & (side > 1.959964), "D": side > 1.644854}
    p = zr.pass_probabilities(0.15, 0.06, 0.04, 0.2)
    for r, x in c.items():
        assert p[r][0] == pytest.approx(x.mean(), abs=0.004)


def test_human_sample_size():
    s = zr.human_sample_size("T", 0.10, 0.2, 0.5)
    p = [zr.pass_probabilities(0.10, np.sqrt(2 / n), 0.5 * np.sqrt(2 / n), 0.2)["T"][0] for n in (s["n"] - 1, s["n"])]
    assert p[0] < 0.80 <= p[1] and s["holds_to"] is None
    never = zr.human_sample_size("TN", 0.10, 0.2, 0.5)
    assert never["n"] is None and never["highest_power"] == pytest.approx(0.408, abs=0.002)
    window = zr.human_sample_size("TN", 0.19, 0.2, 0.5, max_n=10**8)
    q = [zr.pass_probabilities(0.19, np.sqrt(2 / n), 0.5 * np.sqrt(2 / n), 0.2)["TN"][0] for n in (window["n"] - 1, window["n"], window["holds_to"], window["holds_to"] + 1)]
    assert q[0] < 0.80 <= q[1] and q[2] >= 0.80 > q[3]


def test_human_sample_size_uses_the_direction_critical_value():
    n = zr.human_sample_size("D", 0.072, 0.2, 0.5, 0.8, z=1.645, z_direction=1.645, max_n=1000)["n"]
    power = lambda k, zd: zr.pass_probabilities(0.072, np.sqrt(2 / k), 0.5 * np.sqrt(2 / k), 0.2, z=1.645, z_direction=zd)["D"][0]
    assert n == 746 and power(745, 1.645) < 0.8 <= power(746, 1.645)
    assert zr.human_sample_size("D", 0.072, 0.2, 0.5, 0.8, z_direction=zr.Z_EXACT, max_n=1000)["n"] == 745


# ------------------------------------------------------------------------------- scale and sham

def small_arms():
    rng = np.random.default_rng(11)
    b = rng.normal(0.2, 0.2, 24)
    base = pd.DataFrame({"match_id": [f"c{i}" for i in range(24)], "study": np.repeat([f"s{i}" for i in range(8)], 3), "b_H": b, "SE_H": 0.05, "SE_m": 0.04})
    return base.assign(m=2 * b + rng.normal(0, 0.05, 24)), base.assign(m=rng.normal(0, 0.1, 24))


def test_statistics_do_not_depend_on_coding():
    real, control = small_arms()
    flip = np.where(np.arange(24) % 2, 1, -1)
    turned = [x.assign(b_H=x.b_H * flip, m=x.m * flip) for x in (real, control)]
    a, b = (zr.sham(*x, flips=999, n_boot=50, seed=1)["statistics"]["estimate"] for x in ((real, control), turned))
    assert a.to_numpy() == pytest.approx(b.to_numpy())
    assert (a > 0).all()


def test_raw_units_and_sd_ratio():
    real, control = small_arms()
    raw = [x.assign(**{c: 10 * x[c] for c in ("b_H", "SE_H", "m", "SE_m")}, sd_H=10.0, sd_m=5.0, cov_arms=0.05) for x in (real, control)]
    a, b = zr.sham(real, control, flips=999, n_boot=50, seed=1), zr.sham(*raw, flips=999, n_boot=50, seed=1)
    pd.testing.assert_frame_equal(a["statistics"], b["statistics"])
    assert b["real"]["outcome SD, simulated / human: median"] == 0.5
    assert b["items"]["SE_difference"].iloc[0] == pytest.approx(math.sqrt(2 * 0.04 ** 2 - 2 * 0.0005))


def test_scale_recovers_the_slope():
    real = small_arms()[0]
    out, items = zr.scale(real.assign(m=2 * real.b_H))
    assert out["slope, all experiments"] == pytest.approx(0.5) and out["mean absolute error, scaled"] == pytest.approx(0)
    assert items["m_scaled"].to_numpy() == pytest.approx(real.b_H.to_numpy()) and items["SE_m_scaled"].iloc[0] == pytest.approx(0.02)


def test_single_contrasts_need_the_covariance():
    real, control = small_arms()
    paired = zr.sham(real, control, flips=99, n_boot=20)["items"]
    assert set(paired["status"]) == {"unresolved"} and paired["p_holm"].isna().all()
    free = zr.sham(real, control, "independent", flips=99, n_boot=20)["items"]
    assert free["SE_difference"].iloc[0] == pytest.approx(math.hypot(0.04, 0.04))
    r = free.iloc[0]
    assert r.p == pytest.approx(2 * norm.sf(abs(r.difference / r.SE_difference))) and (free["p_holm"] >= free["p"]).all()
    some = zr.sham(real.assign(cov_arms=[0.0004] * 12 + [np.nan] * 12), control, flips=99, n_boot=20)["items"]
    assert some["status"].value_counts().to_dict() == {"tested": 12, "unresolved": 12}


def test_match_quality_and_repeated_ids():
    real, control = small_arms()
    control = control.iloc[:-2].assign(length=[100] * 21 + [103])
    _, q = zr.match_arms(real.assign(length=100), control.assign(b_H=lambda x: x.b_H + np.r_[0.1, np.zeros(21)]))
    assert (q["matched"], q["real only"], q["control only"], q["human estimate differs between tables"]) == (22, 2, 0, 1)
    assert q["length difference above 0.02"] == 1
    with pytest.raises(ValueError, match="c0"):
        zr.sham(real, pd.concat([control, control.iloc[:1]]))


def test_all_zero_arm_has_alignment_and_slope_zero():
    real, control = small_arms()
    s = zr.sham(real, control.assign(m=0.0), flips=99, n_boot=20, seed=1)["statistics"]
    b, m, study = real.b_H.to_numpy(), real.m.to_numpy(), np.repeat(np.arange(8), 3)
    assert s.notna().all(axis=None) and s.loc["A", "estimate"] == pytest.approx(zr.arms.alignment(m, b, study))
    zero = zr.scale(control.assign(m=0.0))[0]
    assert zero["slope, all experiments"] == 0 and zero["alignment r0"] == 0


def test_zero_denominators_follow_the_registered_analysis():
    """One contrast in each of two experiments: the real arm has a zero denominator when the first experiment is left out. The control-arm slopes are -1 and 1."""
    b, mr, mc = np.array([1.0, 1.0]), np.array([1.0, 0.0]), np.array([1.0, -1.0])
    arm = lambda m: pd.DataFrame({"match_id": ["a", "b"], "study": ["s1", "s2"], "b_H": b, "SE_H": 0.1, "m": m, "SE_m": 0.1})
    s = zr.sham(arm(mr), arm(mc), "independent", flips=99, n_boot=200, seed=1)["statistics"]
    assert s["estimate"].to_numpy() == pytest.approx([0.7071067812, 1.0])     # values of confirmatory.statistics on the same data
    assert s.notna().all(axis=None) and s.loc["D", "low"] == 0 and s.loc["D", "high"] == 1


def test_leave_one_out_slope_keeps_a_small_positive_sum():
    """b = m_R = (1, 1e-9), m_C = (1, -1): the other experiment's sum of squares 1e-18 is not lost against a total of 1."""
    b, mr, mc = np.array([1.0, 1e-9]), np.array([1.0, 1e-9]), np.array([1.0, -1.0])
    study = np.arange(2)
    _, xb, xx, _ = zr.arms.experiment_sums(mr, b, study)
    assert zr.arms.slopes_without(xb, xx) == pytest.approx([1.0, 1.0])
    s = zr.arms.per_experiment(mr, mc, b, study)
    assert np.mean(s[1]) == pytest.approx(1.000000001, abs=1e-12)     # value of confirmatory.statistics on the same data


def test_human_sample_size_positional_max_n():
    """max_n keeps its position after k, offset, side and z; z_direction follows it."""
    n = zr.human_sample_size("D", 0.072, 0.2, 0.5, 0.8, 1.0, 0.0, None, 1.645, 1000, zr.Z_EXACT)
    assert n["n"] == 745


def test_fewer_than_two_experiments_are_inestimable():
    real, control = small_arms()
    one = zr.sham(real.iloc[:3], control.iloc[:3], flips=99, n_boot=20)["statistics"]
    assert one.isna().all(axis=None)
    none = zr.sham(real, control.assign(match_id="z" + control.match_id), flips=99, n_boot=20)
    assert none["quality"]["used"] == 0 and none["statistics"].isna().all(axis=None)


def test_sign_flip_test_is_calibrated():
    rng = np.random.default_rng(8)
    p = zr.sign_flip_p(rng.standard_normal((12, 4000)), 1999, rng)
    assert np.mean(p <= 0.05) == pytest.approx(0.05, abs=0.012)


# ------------------------------------------------------------------------------- command line

def test_items_at_every_margin(tmp_path):
    f = save(ARCHIVE, tmp_path / "a.csv")
    main([f, "--design", IND, "--delta", "0.1", "0.2", "--n-boot", "0", "--items", str(tmp_path / "i.csv"), "--items-margins", "all"])
    out = pd.read_csv(tmp_path / "i.csv")
    assert out.columns[0] == "delta" and len(out) == 2 * len(ARCHIVE)
    assert out.groupby("delta")["equivalent"].sum().to_dict() == {0.1: 3, 0.2: 58}


def test_command_line_options(tmp_path, capsys):
    f = save(ARCHIVE, tmp_path / "a.csv")
    main([f, "--design", IND, "--delta", "0.2", "--n-boot", "0", "--group", "cluster", "--df", "200", "9", "--claim", "equivalence"])
    out = capsys.readouterr().out
    assert "scenario value" in out and "Simulated coverage" in out and "Claim: equivalence" in out and "Direction: observed" in out
    main([save(TWO, tmp_path / "t.csv"), "--design", IND, "--delta", "0.2", "--n-boot", "0", "--direction", "prespecified", "--claim", "response"])
    assert "Direction: prespecified" in capsys.readouterr().out
    main([save(pd.concat([TWO, TWO]), tmp_path / "d.csv"), "--design", IND, "--delta", "0.2", "--n-boot", "0"])
    assert "3 rows repeat a contrast_id" in capsys.readouterr().err
    for bad in (["--df", "1", "2", "3"], ["--direction", "prespecified"]):
        with pytest.raises(SystemExit):
            main([f, "--design", IND, "--delta", "0.2", *bad])
    with pytest.raises(SystemExit):
        main([f, "--design", JOINT, "--delta", "0.2", "--group", "cluster"])


def test_cost_command(tmp_path, capsys):
    main(["--cost", str(DATA / "states_rates.csv"), "--cost-ratio", "4", "8"])
    out = capsys.readouterr().out
    assert "Lowest at cost ratio 4: D." in out and "Lowest at cost ratio 8: TD2." in out and "other rules were not compared" in out
    main([str(DATA / "archive_hypothesized.csv"), "--design", IND, "--delta", "0.2", "--cost", str(DATA / "states_model.csv"), "--ratio", "0.5", "--effect", "0.1"])
    out = capsys.readouterr().out
    assert "not reached up to 1,000,000" in out and "Lowest at cost ratio 1: D." in out
    with pytest.raises(SystemExit):
        main(["--cost", str(DATA / "states_model.csv")])


def test_scale_and_sham_commands(tmp_path, capsys):
    files = [str(DATA / "arms_real.csv"), str(DATA / "arms_control.csv")]
    main(["sham", *files, "--by", "model", "--flips", "999", "--n-boot", "100", "--seed", "1", "--items", str(tmp_path / "s.csv")])
    out = capsys.readouterr().out
    assert all(x in out for x in (*MODELS, "0.774", "0.716", "0.164", "0.048", "0.086", "-0.002", "0 tested, 156 unresolved"))
    assert len(pd.read_csv(tmp_path / "s.csv")) == 468
    main(["scale", *files, "--by", "model", "--items", str(tmp_path / "k.csv")])
    assert "slope, all experiments" in capsys.readouterr().out
    assert len(pd.read_csv(tmp_path / "k.csv")) == 2 * 468
