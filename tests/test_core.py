import math
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import zeroref as zr
from zeroref.cli import main

Z90 = 1.6448536269514722
Z = 1.645
Z95 = 1.959963984540054
IND, JOINT = "independent", "joint"
EXAMPLES = Path(__file__).resolve().parents[1] / "examples" / "data"


def phi(x):
    return 0.5 * (1 + math.erf(x / math.sqrt(2)))


def test_critical_value():
    assert zr.Z_DEFAULT == Z and zr.Z_EXACT == pytest.approx(Z90)
    assert zr.critical_value(0.90) == pytest.approx(Z90)
    assert zr.critical_value(0.95) == pytest.approx(Z95)


# ------------------------------------------------------------------------------- human data alone

def test_threshold_and_lower_bound():
    assert zr.threshold(0.30, 0.05) == pytest.approx(0.38225)
    assert zr.threshold(-0.30, 0.05) == pytest.approx(0.38225)
    assert zr.threshold(0.30, 0.05, z=zr.Z_EXACT) == pytest.approx(0.30 + Z90 * 0.05)
    assert zr.threshold(pd.Series([0.0, 0.1]), pd.Series([0.1, 0.1])).to_numpy() == pytest.approx([Z * 0.1, 0.1 + Z * 0.1])
    assert zr.lower_bound(0.04, IND) == pytest.approx(0.0658, abs=1e-4)


def test_classify_independent():
    b = np.array([0.04, 0.18, 0.30, 0.0])
    se = np.array([0.04, 0.04, 0.04, 0.15])
    assert list(zr.classify(b, se, 0.20, IND)) == [zr.ZERO_PASSING, zr.SELECTIVE, zr.SELECTIVE, zr.INFEASIBLE]


def test_classify_joint_has_no_independent_zones():
    assert list(zr.classify(np.array([0.0, 0.0]), np.array([0.15, 0.05]), 0.20, JOINT)) == [zr.ZERO_FAILING, zr.ZERO_PASSING]


def test_boundaries_are_strict():
    # T0 = delta fails, and delta = L is infeasible
    assert zr.classify(np.array([0.2]), np.array([0.0]), 0.2, IND)[0] == zr.SELECTIVE
    assert zr.classify(np.array([0.2 - 1e-9]), np.array([0.0]), 0.2, IND)[0] == zr.ZERO_PASSING
    assert zr.classify(np.array([0.0]), np.array([0.125]), 0.25, IND, z=2.0)[0] == zr.INFEASIBLE
    df = pd.DataFrame({"b_H": [0.0], "SE_H": [0.0], "SE_m": [0.0], "m": [0.2]})
    assert zr.summarize(df, 0.2, IND)["simulation_passes"] == 0


def test_design_is_required_and_checked():
    with pytest.raises(TypeError):
        zr.classify(np.array([0.0]), np.array([0.1]), 0.2)
    with pytest.raises(ValueError):
        zr.classify(np.array([0.0]), np.array([0.1]), 0.2, "paired")
    for f, a in ((zr.lower_bound, (0.1,)), (zr.delta_05, (0.1, 0.1, 0.1)), (zr.p0, (0.1, 0.1, 0.1, 0.2)),
                 (zr.nonresponsive_pass_probability, (0.1, 0.1, 0.1, 0.2))):
        with pytest.raises(ValueError):
            f(*a, JOINT)


# ------------------------------------------------------------------------------- planned precision

def test_worked_example():
    # b = 0.118, SE_H = 0.05, SE_E = 0.051, delta = 0.20, z = 1.645
    s = math.sqrt(0.051 ** 2 - 0.05 ** 2)
    assert zr.p0(0.118, 0.05, s, 0.20, IND, z=1.645) == pytest.approx(0.4252, abs=5e-5)
    assert zr.delta_05(0.118, 0.05, s, IND, z=1.645) == pytest.approx(0.18536, abs=5e-6)
    assert zr.threshold(0.118, 0.05, z=1.645) == pytest.approx(0.20025)


def test_pass_probability_closed_form():
    w = 0.3 - Z * math.hypot(0.05, 0.05)
    assert zr.nonresponsive_pass_probability(0.0, 0.05, 0.05, 0.3, IND) == pytest.approx(2 * phi(w / 0.05) - 1)
    assert zr.nonresponsive_pass_probability(0.25, 0.05, 0.05, 0.3, IND) == pytest.approx(phi((0.25 + w) / 0.05) - phi((0.25 - w) / 0.05))


def test_pass_probability_and_p0_differ_where_the_zero_reference_passes():
    assert zr.nonresponsive_pass_probability(0.0, 0.05, 0.05, 0.3, IND) > 0.9
    assert zr.p0(0.0, 0.05, 0.05, 0.3, IND) == 0.0


def test_pass_probability_edges():
    assert zr.nonresponsive_pass_probability(0.0, 0.2, 0.05, 0.2, IND) == 0.0  # w <= 0
    assert zr.nonresponsive_pass_probability(0.1, 0.05, 0.0, 0.3, IND) == 1.0  # the zero reference itself
    assert zr.nonresponsive_pass_probability(0.25, 0.05, 0.0, 0.3, IND) == 0.0


def test_p0_is_at_most_five_percent_up_to_delta_05():
    b, se, s = 0.15, 0.04, 0.03
    d = zr.delta_05(b, se, s, IND)
    assert zr.p0(b, se, s, d, IND) <= 0.05 + 1e-12 < zr.p0(b, se, s, d + 0.005, IND)


def test_poisson_binomial_pmf():
    assert zr.poisson_binomial_pmf([0.5, 0.5]) == pytest.approx([0.25, 0.5, 0.25])
    pmf = zr.poisson_binomial_pmf([0.2, 0.7, 0.9])
    assert pmf.sum() == pytest.approx(1.0)
    assert (pmf * np.arange(4)).sum() == pytest.approx(1.8)


def test_expected_passes_use_zero_failing_contrasts():
    out = zr.expected_zero_failing_passes(np.array([0.0, 0.25]), np.full(2, 0.05), np.full(2, 0.05), 0.20, IND)
    assert out["probabilities"][0] == 0.0
    assert out["expected"] == pytest.approx(float(zr.nonresponsive_pass_probability(0.25, 0.05, 0.05, 0.20, IND)))


def test_expected_passes_upper_bound():
    out = zr.expected_zero_failing_passes(np.full(20, 0.25), np.full(20, 0.05), np.full(20, 0.05), 0.30, IND)
    p = float(zr.nonresponsive_pass_probability(0.25, 0.05, 0.05, 0.30, IND))
    pmf = zr.poisson_binomial_pmf(np.full(20, p))
    assert out["expected"] == pytest.approx(20 * p) and 0 < p < 0.5
    assert out["upper"] == int(np.argmax(np.cumsum(pmf) >= 0.95))


def test_sample_size():
    assert [zr.sample_size(d, z=1.645)["floor"] for d in (0.10, 0.20)] == [542, 136]
    assert [zr.sample_size(0.10, r, z=1.645)["floor_at_ratio"] for r in (0, 1)] == [542, 1083]
    assert [zr.sample_size(0.10, r, z=1.645)["power"] for r in (0, 0.5, 1)] == [1713, 2142, 3426]
    assert [zr.sample_size(0.20, r, z=1.645)["power"] for r in (0, 0.5, 1)] == [429, 536, 857]


# ------------------------------------------------------------------------------- simulated estimates

def test_simulation_threshold_by_design():
    assert zr.simulation_threshold(0.30, 0.03, 0.28, IND, SE_m=0.04) == pytest.approx(0.02 + Z * 0.05)
    assert zr.simulation_threshold(0.30, 0.05, 0.38, JOINT, SE_E=0.04, z=1.645) == pytest.approx(0.1458)
    v = 0.03 ** 2 + 0.04 ** 2 - 2 * 0.0006
    assert zr.simulation_threshold(0.30, 0.03, 0.28, JOINT, SE_m=0.04, cov=0.0006) == pytest.approx(0.02 + Z * math.sqrt(v))


def test_joint_design_needs_the_covariance():
    with pytest.raises(ValueError):
        zr.simulation_threshold(0.30, 0.03, 0.28, JOINT, SE_m=0.04)
    s = zr.summarize(pd.DataFrame({"b_H": [0.0], "SE_H": [0.05], "m": [0.0], "SE_m": [0.05]}), 0.2, JOINT)
    assert s[zr.ZERO_PASSING] == 1 and "simulation_passes" not in s and "expected" not in s


def test_illegal_covariance():
    with pytest.raises(ValueError):
        zr.difference_se(0.03, JOINT, SE_m=0.04, cov=0.0013)
    with pytest.raises(ValueError):
        zr.difference_se(0.03, JOINT, SE_m=0.04, cov=-0.0013)


def test_high_correlation():
    # equal standard errors and correlation 1: the difference has no sampling error, and SE_E is below SE_H
    assert zr.difference_se(0.05, JOINT, SE_m=0.05, cov=0.0025) == pytest.approx(0.0, abs=1e-8)
    se = zr.difference_se(0.05, JOINT, SE_m=0.05, cov=0.99 * 0.0025)
    assert se == pytest.approx(0.05 * math.sqrt(0.02)) and se < 0.05
    df = pd.DataFrame({"b_H": [0.1], "SE_H": [0.15], "m": [0.1], "SE_m": [0.15], "cov": [0.99 * 0.0225]})
    assert zr.summarize(df, 0.2, JOINT)["zero_failing_passes"] == 1  # below the bound of an independent design


def test_own_direction():
    d = zr.own_direction(np.array([0.2, -0.2, 0.2, 0.2]), np.array([0.1, 0.1, 0.01, 0.1]), np.array([0.02, 0.02, 0.02, 0.0]), IND)
    assert list(d[:3]) == [1.0, 0.0, 0.0] and np.isnan(d[3])


def test_ratio():
    assert np.isnan(zr.ratio(0, 0)) and np.isinf(zr.ratio(3, 0)) and zr.ratio(3, 4) == 0.75


FOUR = pd.DataFrame({
    "contrast_id": list("abcd"), "b_H": [0.0, 0.18, 0.30, 0.0], "SE_H": [0.04, 0.04, 0.04, 0.15],
    "m": [0.0, 0.18, 0.30, 0.0], "SE_m": [0.02, 0.02, 0.02, 0.02], "cluster": [1, 1, 2, 2]})


def test_summarize():
    s = zr.summarize(FOUR, 0.20, IND)
    assert (s["n"], s[zr.ZERO_PASSING], s[zr.SELECTIVE], s[zr.INFEASIBLE], s[zr.ZERO_FAILING]) == (4, 1, 2, 1, 3)
    assert (s["shared"], s["zero_failing_passes"], s["zero_reference_only"], s["neither"]) == (1, 2, 0, 1)
    assert s["shared_fraction"] == pytest.approx(1 / 3)


def test_no_passes():
    s = zr.summarize(FOUR.assign(m=5.0), 0.20, IND)
    assert s["simulation_passes"] == 0 and np.isnan(s["shared_fraction"])
    assert "not estimable" in zr.report(FOUR.assign(m=5.0), 0.20, IND, n_boot=0)


def test_expected_count_is_available_before_the_simulation():
    planned = zr.summarize(FOUR.drop(columns="m"), 0.20, IND)
    assert planned["expected"] == zr.summarize(FOUR, 0.20, IND)["expected"]
    assert "simulation_passes" not in planned


def test_contrast_table_by_design():
    t = zr.contrast_table(FOUR, 0.20, IND)
    assert {"lower_bound", "P0", "nonresponsive_pass_probability", "delta_05", "equivalent", "own_direction"} <= set(t)
    j = zr.contrast_table(FOUR.drop(columns="SE_m").assign(SE_E=0.05), 0.20, JOINT)
    assert {"T0", "equivalent"} <= set(j) and not {"lower_bound", "P0", "nonresponsive_pass_probability", "delta_05"} & set(j)


def test_report_matches_library_and_design():
    text = zr.report(FOUR, [0.20], IND, n_boot=20, seed=1)
    assert "| ±0.2 | 4 | 1 | 2 | 1 |" in text and "| 3 | 1 (0.33) | 2 |" in text
    joint = zr.report(FOUR, [0.20], JOINT)
    assert joint.splitlines()[0] == "| Margin | Contrasts | Zero reference fails | Zero-passing |"
    assert joint.splitlines()[2] == "| ±0.2 | 4 | 3 | 1 |"


def test_command_line(tmp_path, capsys):
    f, items = tmp_path / "c.csv", tmp_path / "items.csv"
    FOUR.to_csv(f, index=False)
    main([str(f), "--design", IND, "--delta", "0.2", "--z", "1.645", "--n-boot", "20", "--seed", "1", "--items", str(items), "--equal-arms"])
    out = capsys.readouterr().out
    assert zr.report(FOUR, [0.2], IND, z=1.645, n_boot=20, seed=1) in out and "n per arm at ±0.2: 136" in out
    pd.testing.assert_frame_equal(pd.read_csv(items), zr.contrast_table(FOUR, 0.2, IND, z=1.645), check_dtype=False)
    with pytest.raises(SystemExit):
        main([str(f), "--delta", "0.2"])
    with pytest.raises(SystemExit):
        main([str(f), "--design", JOINT, "--delta", "0.2", "--equal-arms"])


def test_zero_simulated_se_is_the_zero_reference_at_the_boundary():
    a = 0.04, 0.04, 0.0, 0.1058
    assert zr.threshold(0.04, 0.04, 1.645) >= 0.1058
    assert zr.nonresponsive_pass_probability(*a, IND, 1.645) == 0 and zr.p0(*a, IND, 1.645) == 0


def test_joint_inputs_are_read_row_by_row():
    df = pd.DataFrame({"b_H": [0.3, 0.3, 0.3], "SE_H": [0.05] * 3, "m": [0.3] * 3, "SE_m": [0.05, 0.05, np.nan],
                       "cov": [np.nan, 0.002, np.nan], "SE_E": [0.04, np.nan, np.nan]})
    s = zr.summarize(df, 0.2, JOINT)
    assert (s["simulation_passes"], s["neither"], s["undecided"]) == (2, 0, 1)
    t = zr.contrast_table(df, 0.2, JOINT)
    assert t.equivalent.tolist()[:2] == [1, 1] and np.isnan(t.equivalent[2])
    assert not {"lower_bound", "P0", "nonresponsive_pass_probability", "delta_05", "own_direction"} & set(t)


def test_observed_and_expected_passes_cover_the_same_contrasts():
    s = zr.summarize(FOUR.assign(m=[np.nan] + list(FOUR.m[1:])), 0.20, IND)
    rest = zr.summarize(FOUR[1:], 0.20, IND)
    assert s["undecided"] == 1 and all(s[k] == rest[k] for k in ("expected", "upper", "simulation_passes", "zero_failing_passes"))
    t = zr.contrast_table(FOUR.assign(m=[np.nan] + list(FOUR.m[1:])), 0.20, IND)
    assert np.isnan(t.own_direction[0]) and np.isnan(t.equivalent[0])


def test_decimal_boundaries_are_strict():
    x = pd.DataFrame(dict(b_H=[0.118], SE_H=[0.05], SE_m=[np.sqrt(0.051 ** 2 - 0.05 ** 2)], m=[0.01]))
    at = {d: zr.summarize(x, d, IND, z=1.645) for d in (0.191895, 0.20, 0.20025)}
    assert [at[d]["simulation_passes"] for d in at] == [0, 1, 1]
    assert [at[d]["zero_passing"] for d in at] == [0, 0, 0]
    assert zr.sample_size(0.07, 1, z=1.645)["floor_at_ratio"] == 2210 and zr.sample_size(0.035, z=1.645)["floor"] == 4419


def test_probabilities_are_undefined_without_precision():
    p = zr.p0(np.array([0.3, 0.3]), 0.05, np.array([0.03, np.nan]), 0.2, IND)
    assert p[0] >= 0 and np.isnan(p[1])


def test_direction_level_is_fixed_when_the_interval_changes():
    b, se, s = 0.3, 0.05, 0.03
    d = float(zr.delta_05(b, se, s, IND, z=zr.critical_value(0.95)))
    assert zr.nonresponsive_pass_probability(b, se, s, d, IND, zr.critical_value(0.95)) <= 0.05 + 1e-12
    assert np.isnan(zr.delta_05(b, se, 0.0, IND))


# ------------------------------------------------------------------------------- resampling

def test_cluster_bootstrap_resamples_whole_clusters():
    df = pd.DataFrame({"x": [0.0, 0.0, 1.0, 1.0], "g": ["a", "a", "b", "b"]})
    seen = set()

    def stat(d):
        seen.add(tuple(sorted(d.g.value_counts())))
        return {"mean": d.x.mean()}

    res = zr.cluster_bootstrap(df, stat, "g", n_boot=200, seed=3)
    assert seen == {(4,), (2, 2)}
    assert res.loc["mean"].tolist() == [0.5, 0.0, 1.0]


def test_cluster_bootstrap_reproducible():
    df = pd.DataFrame({"x": np.random.default_rng(0).normal(size=40), "g": np.repeat(np.arange(10), 4)})
    a, b = (zr.cluster_bootstrap(df, lambda d: {"mean": d.x.mean()}, "g", n_boot=100, seed=5) for _ in range(2))
    assert a.equals(b)


def test_cluster_bootstrap_rejects_missing_clusters():
    with pytest.raises(ValueError):
        zr.cluster_bootstrap(pd.DataFrame({"x": [1.0, 2.0], "g": ["a", None]}), lambda d: {"m": d.x.mean()}, "g", n_boot=5, seed=1)


# ------------------------------------------------------------------------------- published example

def test_archive_example():
    df = pd.read_csv(EXAMPLES / "archive_hypothesized.csv")
    for z in (1.645, Z90):
        s = zr.summarize(df, 0.20, IND, z)
        assert (s["shared"], s["zero_failing_passes"], s["zero_reference_only"], s["neither"]) == (42, 16, 30, 68)
        assert round(s["expected"], 2) == 1.58 and s["upper"] == 4
