from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy.stats import norm, t

import zeroref as zr
from zeroref.cli import main

EXAMPLES = Path(__file__).parent.parent / "examples"
DATA = EXAMPLES / "data"
OPEN = ["qwen3.8-27b", "gemma-4-31b-it", "olmo-3-7b-instruct"]
TABLE = pd.read_csv(EXAMPLES / "matched_127.csv")
Z90 = zr.critical_value(0.90)
GEMMA = ["gemma-4-31b-it"]
IND, JOINT = "independent", "joint"


@pytest.fixture(scope="module")
def full():
    return zr.matched_report(TABLE, holm_models=OPEN).set_index("model")


# ------------------------------------------------------------------------------- report on the registered input

def test_report_counts_and_alignment(full):
    assert full["contrasts"].tolist() == [127] * 4 and full["experiments"].tolist() == [40] * 4 and full["zero_reference_fails"].tolist() == [66] * 4
    assert full["passes_real"].tolist() == [34, 38, 26, 37] and full["passes_control"].tolist() == [38, 37, 31, 49]
    assert full["passes_real_zero_fails"].tolist() == [5, 5, 6, 12] and full["passes_control_zero_fails"].tolist() == [7, 5, 8, 8]
    assert full["r0_real"].round(3).tolist() == [0.660, 0.812, 0.280, 0.866] and full["r0_control"].round(3).tolist() == [0.136, -0.183, 0.068, -0.054]
    assert full["A"].round(3).tolist() == [0.524, 0.995, 0.212, 0.920]


def test_report_p_values_and_holm_family(full):
    assert full["p_holm"].round(5).tolist()[:3] == [0.06312, 0.00006, 0.08506] and np.isnan(full.loc["gpt-6-sol", "p_holm"])
    assert full["p"].round(5).tolist() == [0.03156, 0.00002, 0.08506, 0.00006]
    assert full["p_exchange"].round(5).tolist() == [0.03156, 0.00002, 0.08506, 0.00001]
    assert full["p_scaled_exchange"].round(5).tolist() == [0.01755, 0.00001, 0.08481, 0.00006]
    assert full["p_influence"].round(5).tolist() == [0.00284, 0.00001, 0.07410, 0.00001]


def test_report_error_differences_and_intervals(full):
    assert full["raw_error_difference"].round(3).tolist() == [0.039, 0.003, 0.010, -0.066]
    assert full["D"].round(4).tolist() == [0.0375, 0.0815, 0.0020, 0.1036]
    for col, low, high in (("A", [0.082, 0.701, -0.074, 0.451], [0.862, 1.271, 0.440, 1.329]),
                           ("raw_error_difference", [-0.026, -0.076, -0.021, -0.154], [0.111, 0.085, 0.044, 0.011]),
                           ("D", [0.0043, 0.0269, -0.0090, 0.0466], [0.0936, 0.1430, 0.0137, 0.1790])):
        digits = 4 if col == "D" else 3
        assert full[col + "_low"].round(digits).tolist() == low and full[col + "_high"].round(digits).tolist() == high


def test_report_rules_and_scaled_passes(full):
    """Counts of the rule comparison and of the calibrated passes in the paper."""
    assert full["TD2_real"].tolist() == [8, 10, 7, 19] and full["TD2_control"].tolist() == [6, 11, 5, 19]
    assert full["direction_real"].tolist() == [47, 58, 30, 75] and full["direction_control"].tolist() == [24, 24, 23, 37]
    assert full["scaled_passes_real_zero_fails"].tolist() == [12, 12, 0, 22] and full["scaled_passes_control_zero_fails"].tolist() == [1, 3, 1, 0]
    assert full["positive_slope_passes_real_zero_fails"].tolist() == [12, 12, 0, 22] and full["positive_slope_passes_control_zero_fails"].tolist() == [1, 0, 1, 0]


def test_p_of_each_arm_alone(full):
    assert full["p_real"].tolist() == pytest.approx([0.00296, 0.00002, 0.05117, 0.00001], abs=0.0015)
    assert full["p_control"].tolist() == pytest.approx([0.16996, 0.93435, 0.27867, 0.57814], abs=0.006)
    b, x, study = np.array([1.0, 2.0, -1.0]), np.array([0.5, 1.0, -0.5]), np.arange(3)
    E = np.vstack([np.ones(3), np.array([[i, j, k] for i in (-1, 1) for j in (-1, 1) for k in (-1, 1)])])
    assert zr.matched_report.__globals__["arm_p"](x, b, study, E) == pytest.approx(2 / 9)


def test_results_do_not_depend_on_the_order_of_the_rows():
    turned = TABLE.sample(frac=1, random_state=4)
    a, b = (zr.matched_report(t, rows=999, n_boot=50).set_index("model").sort_index() for t in (TABLE, turned))
    pd.testing.assert_frame_equal(a, b)
    a, b = (zr.matched(t, rows=999, experiment_order="appearance").set_index("model").sort_index() for t in (TABLE, turned))
    assert not np.allclose(a["p_exchange"], b["p_exchange"])
    with pytest.raises(ValueError):
        zr.matched(TABLE, rows=9, experiment_order="random")


def test_the_example_table_gives_the_registered_values_in_both_orders():
    a, b = (zr.matched(TABLE, rows=999, experiment_order=o) for o in ("sorted", "appearance"))
    pd.testing.assert_frame_equal(a, b)


def test_report_without_intervals_and_other_family():
    out = zr.matched_report(TABLE, rows=999, n_boot=0, holm_models=["qwen3.8-27b", "gemma-4-31b-it"]).set_index("model")
    assert out[["A_low", "A_high", "D_low", "D_high", "raw_error_difference_low", "raw_error_difference_high"]].isna().all(axis=None)
    assert out["A"].notna().all() and out["p_holm"].notna().tolist() == [True, True, False, False]
    assert out.loc["olmo-3-7b-instruct", "p"] == pytest.approx(0.085, abs=0.02)


def test_report_holm_family_defaults_to_every_model():
    out = zr.matched_report(TABLE, rows=999, n_boot=0)
    assert out["p_holm"].notna().all()
    assert zr.matched_report(TABLE, rows=999, n_boot=0, holm_models=OPEN)["p_holm"].notna().tolist() == [True, True, True, False]


def test_report_is_deterministic_in_its_seeds():
    a = zr.matched_report(TABLE, rows=999, n_boot=50)
    b = zr.matched_report(TABLE, rows=999, n_boot=50)
    pd.testing.assert_frame_equal(a, b)


def test_each_seed_governs_its_own_output():
    base = zr.matched_report(TABLE, rows=999, n_boot=50)
    test_seed = zr.matched_report(TABLE, rows=999, n_boot=50, seed=1)
    boot_seed = zr.matched_report(TABLE, rows=999, n_boot=50, boot_seed=2)
    p = ["p_exchange", "p_scaled_exchange", "p_influence", "p"]
    interval = ["A_low", "A_high", "D_low", "D_high", "raw_error_difference_low", "raw_error_difference_high"]
    assert not np.allclose(base[p], test_seed[p])
    pd.testing.assert_frame_equal(base[interval], test_seed[interval])
    pd.testing.assert_frame_equal(base[p], boot_seed[p])
    assert not np.allclose(base["A_low"], boot_seed["A_low"])
    assert base["A"].tolist() == test_seed["A"].tolist() == boot_seed["A"].tolist()


def one_experiment_of_qwen():
    one = TABLE[TABLE["model"].eq("qwen3.8-27b") & TABLE["experiment"].eq(TABLE["experiment"].iloc[0])]
    return pd.concat([one, TABLE[TABLE["model"].isin(OPEN[1:])]])


def test_report_with_one_experiment_is_not_estimable():
    out = zr.matched_report(one_experiment_of_qwen(), rows=99, n_boot=20, holm_models=OPEN).set_index("model")
    assert out.loc["qwen3.8-27b", "experiments"] == 1 and np.isfinite(out.loc["qwen3.8-27b", "r0_real"])
    assert out.loc["qwen3.8-27b", ["A", "p", "p_holm", "A_low", "D"]].isna().all()
    assert np.isfinite(out.loc["gemma-4-31b-it", "A"]) and np.isfinite(out.loc["gemma-4-31b-it", "p_holm"])


def test_model_that_is_not_estimable_stays_in_the_holm_family_with_p_one():
    out = zr.matched_report(one_experiment_of_qwen(), rows=999, n_boot=0, holm_models=OPEN).set_index("model")
    p = out.loc[OPEN[1:], "p"]
    # family of three: the missing model counts with p = 1, so the others are multiplied by 3 and 2 in order of p
    first, second = p.sort_values().index
    assert out.loc[first, "p_holm"] == pytest.approx(min(3 * p[first], 1))
    assert out.loc[second, "p_holm"] == pytest.approx(min(max(3 * p[first], 2 * p[second]), 1))
    smaller = zr.matched_report(one_experiment_of_qwen(), rows=999, n_boot=0, holm_models=OPEN[1:]).set_index("model")
    assert (out.loc[OPEN[1:], "p_holm"] >= smaller.loc[OPEN[1:], "p_holm"]).all() and out.loc[second, "p_holm"] > smaller.loc[second, "p_holm"]
    assert out["p_holm"].notna().tolist() == [False, True, True]


def test_registered_holm_values_when_the_third_model_is_missing():
    full = zr.matched_report(TABLE, rows=99_999, n_boot=0, holm_models=OPEN).set_index("model")
    cut = zr.matched_report(one_experiment_of_qwen(), rows=99_999, n_boot=0, holm_models=OPEN).set_index("model")
    assert cut.loc["gemma-4-31b-it", "p_holm"] == pytest.approx(0.00006, abs=1e-5)
    assert cut.loc["olmo-3-7b-instruct", "p_holm"] == pytest.approx(2 * full.loc["olmo-3-7b-instruct", "p"], abs=1e-5)


def test_matched_with_one_experiment_matches_the_sham_rule():
    one = TABLE[TABLE["model"].eq("qwen3.8-27b") & TABLE["experiment"].eq(TABLE["experiment"].iloc[0])]
    out = zr.matched(pd.concat([one, TABLE[TABLE["model"].eq("gemma-4-31b-it")]]), rows=99, holm_models=["qwen3.8-27b", "gemma-4-31b-it"]).set_index("model")
    assert out.loc["qwen3.8-27b", ["A", "p"]].isna().all() and np.isfinite(out.loc["gemma-4-31b-it", "p_holm"])


def test_report_command(tmp_path, capsys):
    out = tmp_path / "r.csv"
    main(["report", str(EXAMPLES / "matched_127.csv"), "--rows", "999", "--n-boot", "0", "--holm", *OPEN, "--out", str(out)])
    r = pd.read_csv(out)
    assert r["model"].tolist() == [*OPEN, "gpt-6-sol"] and r["p_holm"].notna().tolist() == [True, True, True, False]
    main(["report", str(EXAMPLES / "matched_127.csv"), "--rows", "99", "--n-boot", "0", "--holm", "gpt-6-sol", "gemma-4-31b-it"])
    shown = pd.read_csv(pd.io.common.StringIO(capsys.readouterr().out))
    assert shown["p_holm"].notna().tolist() == [False, True, False, True]
    main(["report", str(EXAMPLES / "matched_127.csv"), "--rows", "99", "--n-boot", "0"])
    assert pd.read_csv(pd.io.common.StringIO(capsys.readouterr().out))["p_holm"].notna().all()


# ------------------------------------------------------------------------------- rules D2 and TND2

STATES = pd.read_csv(DATA / "states_model.csv")
ARCHIVE = pd.read_csv(DATA / "archive_hypothesized.csv")


def states_rates(z_direction=1.645):
    return zr.state_rates(STATES, zr.shrunken_effects(ARCHIVE.b_H, ARCHIVE.SE_H), ARCHIVE.SE_H, 0.5 * ARCHIVE.SE_H, 0.2, z=1.645, z_direction=z_direction)


EIGHT = ["T", "TN", "TD", "TND", "TD2", "D", "accept all", "accept none"]
REQUIRED = ["T", "TN", "TD", "TND", "TD2", "TND2", "accept none"]


def winners(rates, rules, ratio=8):
    out = zr.expected_loss(rates, ratio, rules)
    return out["rule"][out[f"lowest_{ratio:g}"]].tolist()


def test_ten_rule_menu_switch_points():
    rates = states_rates()
    assert zr.RULES == ("T", "TN", "TD", "TND", "TD2", "D", "D2", "TND2")
    steps = zr.switch_points(rates)
    assert steps["cost_ratio"].round(3).tolist()[1:] == [0.378, 1.688, 13.260, 80.305]
    assert steps["rule"].tolist()[1:] == ["D", "D2", "TND2", "accept none"] and steps["rule"][0] == "accept all"


def test_equivalence_required_menu_switch_points():
    steps = zr.switch_points(states_rates(), REQUIRED)
    assert steps["cost_ratio"].round(3).tolist()[1:] == [0.637, 2.368, 12.708, 80.305]
    assert steps["rule"].tolist()[1:] == ["TD", "TD2", "TND2", "accept none"] and steps["rule"][0] == "T"


def test_three_menus_have_their_own_winner_at_cost_ratio_eight():
    rates = states_rates()
    assert winners(rates, EIGHT) == ["TD2"] and winners(rates, None) == ["D2"] and winners(rates, REQUIRED) == ["TD2"]
    assert len(zr.expected_loss(rates, 8)) == 10 and len(zr.expected_loss(rates, 8, REQUIRED)) == 7
    assert "accept all" not in set(zr.expected_loss(rates, 8, REQUIRED)["rule"])


def test_menu_restricts_the_lowest_loss_not_the_loss_of_a_rule():
    rates = states_rates()
    full = zr.expected_loss(rates, 8).set_index("rule")
    part = zr.expected_loss(rates, 8, REQUIRED).set_index("rule")
    assert part.loc["TD2", "loss_8"] == pytest.approx(full.loc["TD2", "loss_8"]) and part.loc["TD2", "loss_8"] == pytest.approx(336.83, abs=0.01)
    assert full.loc["D2", "loss_8"] == pytest.approx(300.85, abs=0.01)


def test_cli_rules_select_the_menu(capsys):
    main([str(DATA / "archive_hypothesized.csv"), "--design", "independent", "--delta", "0.2", "--cost", str(DATA / "states_model.csv"), "--ratio", "0.5",
          "--cost-ratio", "8", "--z", "1.645", "--z-direction", "1.645", "--rules", *REQUIRED])
    out = capsys.readouterr().out
    assert "Lowest at cost ratio 8: TD2." in out and "accept all" not in out.split("Expected loss per 1,000")[1]
    assert "T from 0.000; TD from 0.637; TD2 from 2.368; TND2 from 12.708; accept none from 80.305." in out


def test_d2_and_tnd2_pass_probabilities_match_simulation():
    rng, n = np.random.default_rng(11), 400_000
    b, m = rng.normal(0.15, 0.06, n), rng.normal(0.15, 0.04, n)
    equal = np.abs(m - b) + zr.critical_value() * np.hypot(0.06, 0.04) < 0.2
    fails = np.abs(b) + zr.critical_value() * 0.06 >= 0.2
    two_sided = np.sign(b) * m / 0.04 > norm.ppf(0.975)
    p = zr.pass_probabilities(0.15, 0.06, 0.04, 0.2)
    assert p["D2"][0] == pytest.approx(two_sided.mean(), abs=0.004)
    assert p["TND2"][0] == pytest.approx((equal & fails & two_sided).mean(), abs=0.004)
    assert p["D2"][0] <= p["D"][0] and p["TND2"][0] <= p["TND"][0] + 1e-12


def test_d2_does_not_use_the_direction_critical_value():
    a = zr.pass_probabilities(0.1, 0.06, 0.03, 0.2, z_direction=Z90)
    b = zr.pass_probabilities(0.1, 0.06, 0.03, 0.2, z_direction=1.645)
    assert a["D2"][0] == b["D2"][0] and a["TND2"][0] == b["TND2"][0] and a["D"][0] > b["D"][0]


def test_d2_and_tnd2_follow_the_sign_of_the_human_effect_not_the_prespecified_side():
    own = zr.pass_probabilities(.20, .02, .03, .20)
    for side in (1, -1):
        p = zr.pass_probabilities(.20, .02, .03, .20, side=side)
        assert p["D2"][0] == own["D2"][0] and p["TND2"][0] == own["TND2"][0]
    opposite = zr.pass_probabilities(.20, .02, .03, .20, side=-1)
    assert own["D2"][0] > 0.999 and own["TND2"][0] == pytest.approx(0.94995, abs=1e-5)
    assert opposite["D"][0] < 1e-10 and opposite["TD"][0] < own["TD"][0]


def test_only_the_two_critical_values_of_the_direction_test_are_accepted():
    for bad in (1.0, 1.64, 1.96, 2.5):
        with pytest.raises(ValueError):
            zr.pass_probabilities(0.1, 0.06, 0.03, 0.2, z_direction=bad)
        with pytest.raises(ValueError):
            zr.direction_test([1], [0.2], [0.1], "prespecified", IND, z_direction=bad)
        with pytest.raises(ValueError):
            zr.delta_05(0.2, 0.05, 0.05, IND, z_direction=bad)
    for value in ("1", "2.5", "1.64"):
        with pytest.raises(SystemExit):
            main([str(DATA / "archive_hypothesized.csv"), "--design", IND, "--delta", "0.2", "--z-direction", value])


def test_cli_effect_uses_the_menu_of_rules(capsys):
    main([str(DATA / "archive_hypothesized.csv"), "--design", IND, "--delta", "0.2", "--cost", str(DATA / "states_model.csv"), "--ratio", "0.5",
          "--effect", "0.18", "--max-n", "2000", "--rules", "D2", "TND2", "accept none"])
    table = capsys.readouterr().out.split("Respondents per arm")[1]
    rows = [line.split("|")[1].strip() for line in table.splitlines() if line.startswith("| ") and "---" not in line][1:]
    assert rows == ["D2", "TND2"]


def test_cli_z_direction_accepts_the_rounded_literal_and_the_exact_quantile(tmp_path):
    csv = tmp_path / "c.csv"
    pd.DataFrame({"contrast_id": [1], "b_H": [0.2], "SE_H": [0.05], "SE_m": [0.1], "m": [0.16449]}).to_csv(csv, index=False)
    for value in ("1.644854", "1.645"):
        main([str(csv), "--design", IND, "--delta", "0.3", "--z-direction", value])


def test_sample_size_of_the_new_rules():
    size = lambda rule, effect=0.072: zr.human_sample_size(rule, effect, 0.2, 0.5, 0.8, z=1.645, max_n=100_000)["n"]
    d, d2 = size("D"), size("D2")
    assert d is not None and d2 is not None and d2 >= d
    td2, tnd2 = size("TD2", 0.18), size("TND2", 0.18)
    assert size("D2", 0.18) <= td2 <= tnd2 and tnd2 == 578
    assert size("TND2") is None   # at a true effect of .072 the zero reference passes at large samples and TND2 never reaches the power


# ------------------------------------------------------------------------------- exact lower bound

LEVELS = {0.90: Z90, 0.95: zr.critical_value(0.95), 0.99: zr.critical_value(0.99)}


@pytest.mark.parametrize("level, nu, factor", [
    (0.90, 1, 3.0085), (0.90, 2, 2.5298), (0.90, 4, 2.1273), (0.90, 5, 2.01505), (0.90, 30, 1.6973),
    (0.95, 1, 3.8292), (0.95, 2, 3.2200), (0.95, 4, 2.7077), (0.95, 5, 2.5608), (0.95, 30, 2.0423),
    (0.99, 1, 5.6288), (0.99, 2, 4.7332), (0.99, 4, 3.9802), (0.99, 5, 3.7642), (0.99, 30, 2.7500)])
def test_bound_factor_values(level, nu, factor):
    assert zr.bound_factor(LEVELS[level], nu) == pytest.approx(factor, abs=2e-4)


def test_bound_with_infinite_degrees_of_freedom_is_the_normal_quantile():
    assert zr.bound_factor(Z90, np.inf) == Z90
    assert zr.lower_bound(0.04, "independent") == pytest.approx(1.645 * 0.04)
    assert zr.bound_factor(LEVELS[0.99], np.inf) == LEVELS[0.99]


def test_bound_equals_t_quantile_where_the_minimum_is_at_zero_ratio():
    for nu in (5, 6, 10, 50):
        assert zr.bound_factor(Z90, nu) == pytest.approx(t.ppf(norm.cdf(Z90), nu), rel=1e-9)
    for level, nus in ((0.95, (6, 10, 50)), (0.99, (30, 50))):
        for nu in nus:
            assert zr.bound_factor(LEVELS[level], nu) == pytest.approx(t.ppf(norm.cdf(LEVELS[level]), nu), rel=1e-9)


def test_bound_is_below_the_t_quantile_with_five_degrees_of_freedom_at_95_and_99_percent():
    for level in (0.95, 0.99):
        z = LEVELS[level]
        assert zr.bound_factor(z, 5) < t.ppf(norm.cdf(z), 5) - 0.005
        half = lambda r: float(zr.critical(z, 5 * (1 + r * r) ** 2) * np.sqrt(1 + r * r))
        assert min(half(r) for r in np.linspace(0, 3, 3001)) == pytest.approx(zr.bound_factor(z, 5), abs=1e-4)


@pytest.mark.parametrize("level", [0.90, 0.95, 0.99])
def test_bound_is_below_every_half_width_whatever_the_model_side(level):
    z = LEVELS[level]
    rng = np.random.default_rng(3)
    for nu_h in (1, 2, 3, 4, 5, 8):
        bound = zr.lower_bound(1.0, "independent", z, dof=[nu_h, np.inf])
        for r in np.r_[0, rng.uniform(0, 5, 200)]:
            for nu_2 in (1, 3, 10, 1e4, np.inf):
                nu_e = zr.difference_dof(1.0, "independent", r, [nu_h, nu_2])
                half = float(zr.critical(z, nu_e) * np.hypot(1.0, r))
                assert bound <= half + 1e-9


def test_a_more_precise_model_does_not_always_narrow_the_interval_with_few_degrees_of_freedom():
    b, se, delta, dof, z = 0.01, 0.04, 0.13, [1, np.inf], zr.Z_EXACT
    assert zr.lower_bound(se, "independent", z, dof=dof) == pytest.approx(0.12034, abs=1e-5) and zr.classify(b, se, delta, "independent", dof=dof) == zr.SELECTIVE
    assert float(zr.half_width(se, 0.04, z, dof)) == pytest.approx(0.12060, abs=1e-5) and float(zr.half_width(se, 0.04, z, dof)) < delta
    assert float(zr.half_width(se, 0.0, z, dof)) == pytest.approx(0.25255, abs=1e-5) and float(zr.half_width(se, 0.0, z, dof)) > delta
    table = zr.contrast_table(pd.DataFrame({"b_H": [b, b], "SE_H": [se, se], "SE_m": [0.04, 0.0]}), delta, IND, dof=dof)
    assert table["zone"].tolist() == [zr.SELECTIVE] * 2 and table["feasible_at_SE_m"].tolist() == [1.0, 0.0]


def test_bound_scales_with_the_human_standard_error():
    assert zr.lower_bound(0.08, "independent", dof=[3, 9]) == pytest.approx(2 * zr.lower_bound(0.04, "independent", dof=[3, 9]))


# ------------------------------------------------------------------------------- claim content

def test_content_claim_names_the_missing_evidence(capsys):
    main([str(DATA / "archive_hypothesized.csv"), "--design", "independent", "--delta", "0.2", "--n-boot", "0", "--claim", "content"])
    out = capsys.readouterr().out
    assert "Content: not supplied" in out and "--matched" in out and "se_control" in out


def content_command(capsys, *extra, table=None):
    main([str(DATA / "archive_hypothesized.csv"), "--design", "independent", "--delta", "0.2", "--claim", "content",
          "--matched", str(table or EXAMPLES / "matched_127.csv"), *extra])
    return capsys.readouterr().out


def test_content_claim_reports_matched_results_and_scope(capsys):
    out = content_command(capsys, "--holm", *OPEN)
    line = [x for x in out.splitlines() if x.startswith("Content, matched-control results")][0]
    assert "qwen3.8-27b: A = 0.524, p = 0.06312 (Holm-adjusted), 127 contrasts in 40 experiments" in line
    assert "gemma-4-31b-it: A = 0.995, p = 0.00006 (Holm-adjusted), 127 contrasts in 40 experiments" in line
    assert "gpt-6-sol: A = 0.920, p = 0.00006 (unadjusted), 127 contrasts in 40 experiments" in line
    assert "a single contrast does not carry it" in line


def test_content_claim_rows_carry_the_model_level_state_not_a_missing_input(capsys):
    out = content_command(capsys, "--holm", *OPEN)
    assert "model-level claim; per-contrast rows do not carry it" in out and "not supplied" not in out.split("Claim: content.")[1]
    plain = zr.claim_table(ARCHIVE, 0.2, IND, "content", model_level=True)
    assert set(plain["evidence"]) == {zr.claims.MODEL_LEVEL} and zr.claim_counts(plain)[zr.claims.MODEL_LEVEL] == len(ARCHIVE)


def test_content_claim_without_holm_option_works_for_any_model_names(capsys, tmp_path):
    other = TABLE.assign(model=TABLE["model"].map(dict(zip(TABLE["model"].unique(), ["m1", "m2", "m3", "m4"]))))
    path = tmp_path / "other.csv"
    other.to_csv(path, index=False)
    line = [x for x in content_command(capsys, table=path).splitlines() if x.startswith("Content, matched-control results")][0]
    assert "m1: A = 0.524" in line and "m4: A = 0.920" in line and line.count("Holm-adjusted") == 4


def test_content_evidence_gives_each_models_own_scope():
    table = one_experiment_of_qwen()
    gemma = table[table["model"].eq("gemma-4-31b-it")]
    short = pd.concat([table[~table["model"].eq("gemma-4-31b-it")], gemma[gemma["experiment"].isin(gemma["experiment"].unique()[:10])]])
    text = zr.content_evidence(zr.matched_report(short, rows=99, n_boot=0))
    count = lambda m: f"{(short['model'] == m).sum()} contrasts in {short.loc[short['model'] == m, 'experiment'].nunique()} experiments"
    assert count("gemma-4-31b-it") != count("olmo-3-7b-instruct") and "127 contrasts in 40 experiments" in text
    assert f"olmo-3-7b-instruct: A = " in text and count("olmo-3-7b-instruct") in text and count("gemma-4-31b-it") in text
    assert f"qwen3.8-27b: A not estimable, 1 experiment(s) and {(short['model'] == 'qwen3.8-27b').sum()} contrasts" in text


def test_content_evidence_without_report_and_with_one_experiment():
    assert zr.content_evidence().startswith("Content: not supplied")
    one = zr.matched_report(TABLE[TABLE["model"].eq("qwen3.8-27b") & TABLE["experiment"].eq(TABLE["experiment"].iloc[0])], rows=9, n_boot=0)
    assert "A not estimable, 1 experiment(s)" in zr.content_evidence(one)


def test_required_evidence_for_content_names_the_matched_control():
    assert "matched control" in zr.required_evidence("content", "independent") and "report" in zr.required_evidence("content", "independent")


# ------------------------------------------------------------------------------- critical value of the direction test

def test_direction_statistic_at_the_critical_point():
    args = ([1], [0.16449], [0.1], "prespecified", IND)   # statistic 1.6449, between 1.644854 and 1.645
    assert zr.direction_test(*args).tolist() == ["not supported"]
    assert zr.direction_test(*args, z_direction=zr.Z_EXACT).tolist() == ["supported"]
    assert zr.own_direction([0.2], [0.16449], [0.1], IND).tolist() == [0.0]
    assert zr.own_direction([0.2], [0.16449], [0.1], IND, z_direction=zr.Z_EXACT).tolist() == [1.0]


def test_delta_05_follows_the_direction_critical_value():
    a = float(zr.delta_05(0.118, 0.05, 0.05, IND, z_direction=zr.Z_EXACT))
    b = float(zr.delta_05(0.118, 0.05, 0.05, IND))
    assert a - b == pytest.approx((1.645 - Z90) * 0.05, abs=1e-12)


def test_cli_z_direction_reaches_the_direction_test(tmp_path):
    csv = tmp_path / "c.csv"
    pd.DataFrame({"contrast_id": [1], "b_H": [0.2], "SE_H": [0.05], "SE_m": [0.1], "m": [0.16449]}).to_csv(csv, index=False)
    read = lambda *extra: (main([str(csv), "--design", IND, "--delta", "0.3", "--items", str(tmp_path / "i.csv"), *extra]), pd.read_csv(tmp_path / "i.csv"))[1]
    assert read("--z-direction", "1.644854")["direction_test"].tolist() == ["supported"]
    out = read()
    assert out["direction_test"].tolist() == ["not supported"] and out["own_direction"].tolist() == [0.0]


def test_side_zero_takes_priority_over_a_zero_standard_error():
    words = zr.direction_test([0.0, 0.3, 0.0, np.nan], 0.1, [0.0, 0.0, 0.02, 0.0], "prespecified", IND)
    assert words.tolist() == ["undetermined", "unresolved", "undetermined", "unresolved"]
    assert np.isnan(zr.own_direction(0.0, 0.1, 0.0, IND))
