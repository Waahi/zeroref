from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import zeroref as zr
from zeroref.calibrated import calibration_slopes, copies
from zeroref.cli import main
from zeroref.matched_report import held_out_slopes

TABLE = Path(__file__).parent.parent / "examples" / "matched_127.csv"


def synthetic(seed=1, units=12, per_unit=3, signal=1.0, name="m"):
    """b with large effects; the real arm follows signal * b, the control arm is noise."""
    rng = np.random.default_rng(seed)
    n = units * per_unit
    b = np.repeat(rng.choice([-1, 1], units), per_unit) * rng.uniform(0.3, 0.9, n)
    return pd.DataFrame({"model": name, "experiment": np.repeat([f"e{k:02d}" for k in range(units)], per_unit), "contrast": np.arange(n), "b": b,
                         "real": signal * b + rng.normal(0, 0.03, n), "control": rng.normal(0, 0.3, n), "se_h": 0.05, "se_real": 0.02, "se_control": 0.02})


def tiny(real, control, b, experiment=None):
    n = len(b)
    return pd.DataFrame({"model": "m", "experiment": experiment or [f"e{k}" for k in range(n)], "contrast": range(n), "b": b, "real": real, "control": control,
                         "se_h": 0.01, "se_real": 0.01, "se_control": 0.01})


def test_copies_hold_the_observed_data_first_and_s_units_in_every_resample():
    n = copies(7, 50, 3)
    assert n.shape == (51, 7) and (n[0] == 1).all() and (n.sum(1) == 7).all()
    draws = np.random.default_rng(3).integers(7, size=(50, 7))
    assert (n[1:] == [np.bincount(d, minlength=7) for d in draws]).all()
    assert copies(7, 0, 3).tolist() == [[1] * 7]


def test_slopes_are_the_held_out_slopes_of_the_report_with_negative_ones_at_zero():
    d = synthetic()
    x, b, unit = d["control"].to_numpy(), d["b"].to_numpy(), pd.factorize(d["experiment"])[0]
    xb, xx = np.bincount(unit, x * b), np.bincount(unit, x * x)
    n = copies(12, 20, 5)
    slopes = calibration_slopes(n * xb, n * xx, unit)
    assert slopes[0] == pytest.approx(np.maximum(held_out_slopes(x, b, unit), 0))
    pick = np.repeat(np.arange(12), n[4])                 # the same resample written out copy by copy
    index = np.concatenate([np.flatnonzero(unit == q) for q in pick])
    written = np.maximum(held_out_slopes(x[index], b[index], np.repeat(np.arange(12), 3), pick), 0)
    assert written == pytest.approx(slopes[4][index])


# ------------------------------------------------------------------------------- calibrated passes

def test_calibrated_passes_equal_the_report_counts_with_a_positive_slope():
    table = pd.read_csv(TABLE)
    new, old = zr.calibrated_passes(table, rows=99, n_boot=0), zr.matched_report(table, rows=99, n_boot=0)
    for a in ("real", "control"):
        assert new[f"calibrated_passes_{a}"].tolist() == old[f"positive_slope_passes_{a}_zero_fails"].tolist()
    assert new["zero_reference_fails"].tolist() == old["zero_reference_fails"].tolist()
    assert new[["difference_low", "difference_high"]].isna().all(axis=None)


def test_calibrated_passes_and_p_do_not_depend_on_the_scale_of_an_arm():
    d = synthetic()
    scaled = d.assign(real=8 * d["real"], se_real=8 * d["se_real"], control=d["control"] / 4, se_control=d["se_control"] / 4)
    pd.testing.assert_frame_equal(*(zr.calibrated_passes(t, rows=999, n_boot=200) for t in (d, scaled)))


def test_real_arm_with_the_human_effects_passes_and_rejects():
    r = zr.calibrated_passes(synthetic(), rows=4999, n_boot=500).iloc[0]
    assert r["calibrated_passes_real"] == 36 == r["zero_reference_fails"] and r["difference"] == r["calibrated_passes_real"] - r["calibrated_passes_control"]
    assert r["difference_low"] > 0 and r["difference_low"] <= r["difference"] <= r["difference_high"]
    assert r["p"] == max(r["p_exchange"], r["p_sign"]) and r["p"] < 0.01


def test_real_arm_against_the_human_direction_never_passes():
    r = zr.calibrated_passes(synthetic(signal=-1.0), rows=499, n_boot=0).iloc[0]
    assert r["calibrated_passes_real"] == 0 and r["p_sign"] == 1


def test_equal_arms_give_no_difference_and_exchange_p_one():
    d = synthetic()
    r = zr.calibrated_passes(d.assign(control=d["real"]), rows=499, n_boot=100).iloc[0]
    assert r["difference"] == r["difference_low"] == r["difference_high"] == 0 and r["p_exchange"] == r["p"] == 1


def test_calibrated_passes_do_not_depend_on_the_order_of_the_rows():
    d = synthetic()
    pd.testing.assert_frame_equal(*(zr.calibrated_passes(t, rows=499, n_boot=100) for t in (d, d.sample(frac=1, random_state=2))))


def test_holm_family_of_the_calibrated_passes():
    d = pd.concat([synthetic(1, name="a"), synthetic(2, signal=0.0, name="b"), synthetic(3, units=1, name="c"), synthetic(4, name="outside")])
    out = zr.calibrated_passes(d, rows=999, n_boot=0, holm_models=["a", "b", "c", "absent"]).set_index("model")
    assert out.index.tolist() == ["a", "b", "c", "outside", "absent"]
    assert out.loc[["c", "absent"], ["difference", "p", "p_holm"]].isna().all(axis=None) and np.isnan(out.loc["outside", "p_holm"])
    first, second = out.loc[["a", "b"], "p"].sort_values().index
    assert out.loc[first, "p_holm"] == pytest.approx(min(4 * out.loc[first, "p"], 1))
    assert out.loc[second, "p_holm"] == pytest.approx(min(max(4 * out.loc[first, "p"], 3 * out.loc[second, "p"]), 1))


# ------------------------------------------------------------------------------- break-even cost ratio

def test_break_even_counts_ratio_and_decision():
    # D accepts three contrasts with the real and one with the control arm
    d = tiny(real=[0.5, 0.5, 0.5, 0.0], control=[0.5, -0.5, 0.0, 0.0], b=[0.5, 0.5, 0.5, 0.5])
    out = zr.break_even(d, [2, 3, 4], n_boot=0).set_index("rule")
    assert out.index.tolist() == ["T", "TN", "TD2", "D", "calibrated TN"]
    r = out.loc["D"]
    assert (r["accepted_real"], r["accepted_control"], r["h"], r["f"]) == (3, 1, 0.75, 0.25) and r["ratio"] == pytest.approx(3)
    assert r[["beats_accept_none_2", "beats_accept_none_3", "beats_accept_none_4"]].tolist() == [True, False, False]
    assert zr.break_even(d, 2, odds=1.5, n_boot=0).set_index("rule").loc["D", "beats_accept_none_2"] == False  # noqa: E712
    assert zr.break_even(d, 4, odds=0.5, n_boot=0).set_index("rule").loc["D", "beats_accept_none_4"] == True  # noqa: E712


def test_break_even_is_infinite_without_control_passes_and_undefined_without_any():
    none = tiny(real=[0.5, 0.5, 0.5], control=[0.0, 0.0, 0.0], b=[0.5, 0.5, 0.5])
    r = zr.break_even(none, 1e6, n_boot=50).set_index("rule").loc["T"]
    assert r["f"] == 0 and r["ratio"] == r["ratio_low"] == r["ratio_high"] == np.inf and r["beats_accept_none_1e+06"]
    r = zr.break_even(none.assign(real=0.0), 0.001, n_boot=50).set_index("rule").loc["T"]
    assert np.isnan(r[["ratio", "ratio_low", "ratio_high"]].astype(float)).all() and not r["beats_accept_none_0.001"]


def test_break_even_agrees_with_the_expected_loss():
    """The states of module cost: the real arm is the acceptable state, the control arm the nonresponsive one."""
    odds, cost = 1.5, [0.5, 1, 2, 4, 8]
    out = zr.break_even(synthetic(signal=0.8), cost, odds, n_boot=0, delta=0.3).set_index("rule")
    states = pd.DataFrame({"probability": [odds / (1 + odds), 1 / (1 + odds)], "acceptable": [0, 1]})
    for rule in ("T", "TN", "TD2", "D"):
        loss = zr.expected_loss(states.assign(**{rule: [out.loc[rule, "f"], out.loc[rule, "h"]]}), cost, [rule, "accept none"]).set_index("rule")
        for c in cost:
            assert out.loc[rule, f"beats_accept_none_{c:g}"] == (loss.loc[rule, f"loss_{c:g}"] < loss.loc["accept none", f"loss_{c:g}"] - 1e-9)


def test_break_even_counts_equal_the_report():
    table = pd.read_csv(TABLE)
    out, old = zr.break_even(table, n_boot=0), zr.matched_report(table, rows=99, n_boot=0)
    names = {"T": "passes_{}", "TN": "passes_{}_zero_fails", "TD2": "TD2_{}", "D": "direction_{}", "calibrated TN": "positive_slope_passes_{}_zero_fails"}
    for rule, name in names.items():
        for a in ("real", "control"):
            assert out.loc[out["rule"] == rule, f"accepted_{a}"].tolist() == old[name.format(a)].tolist()


# ------------------------------------------------------------------------------- choice of experiments

def test_choice_takes_the_largest_sizes_and_scores_in_the_predicted_direction():
    d = tiny(real=[0.9, -0.8, 0.1, 0.2, -0.3, 0.0, 0.1, 0.1], control=[0.0] * 8, b=[0.6, -0.4, 0.1, 0.1, 0.2, 5.0, 0.1, -0.1])
    out = zr.choose_experiments(d, calibrate=False, n_boot=0).set_index("arm")
    assert out.loc["real", ["experiments", "chosen"]].tolist() == [8, 2]
    assert out.loc["real", "mean_chosen"] == pytest.approx(0.5)                       # sizes 0.9 and 0.8, scores 0.6 and 0.4
    assert out.loc["real", "mean_all"] == pytest.approx((0.6 + 0.4 + 0.1 + 0.1 - 0.2 + 0 + 0.1 - 0.1) / 8)
    assert out.loc["real", "difference"] == pytest.approx(out.loc["real", "mean_chosen"] - out.loc["real", "mean_all"])
    assert out.loc["control", ["mean_chosen", "mean_all"]].tolist() == [0, 0]
    assert out.loc["real minus control", "mean_chosen"] == pytest.approx(0.5)


def test_choice_uses_the_contrast_with_the_largest_size_of_every_experiment():
    d = tiny(real=[0.1, -0.9, 0.2, 0.3], control=[0.0] * 4, b=[1.0, 0.5, 0.2, 0.4], experiment=["a", "a", "b", "b"])
    out = zr.choose_experiments(d, share=0.5, calibrate=False, n_boot=0).set_index("arm")
    assert out.loc["real", ["experiments", "chosen"]].tolist() == [2, 1]
    assert out.loc["real", "mean_chosen"] == pytest.approx(-0.5) and out.loc["real", "mean_all"] == pytest.approx((-0.5 + 0.4) / 2)


def test_choice_ties_and_rounding():
    d = tiny(real=[0.5] * 10, control=[0.5] * 10, b=np.arange(1, 11) / 10)
    chosen = lambda share: zr.choose_experiments(d, share, False, n_boot=0).set_index("arm").loc["real", ["chosen", "mean_chosen"]].tolist()
    assert chosen(0.25) == pytest.approx([2, 0.15]) and chosen(0.35) == pytest.approx([4, 0.25])      # 2.5 and 3.5 round to the even number
    assert chosen(0.01) == pytest.approx([1, 0.1]) and chosen(1.0) == pytest.approx([10, 0.55])


def test_calibrated_choice_gives_zero_where_the_slope_is_negative():
    out = zr.choose_experiments(synthetic(signal=-1.0), n_boot=0).set_index("arm")
    assert out.loc["real", ["mean_chosen", "mean_all"]].tolist() == [0, 0]
    out = zr.choose_experiments(synthetic(signal=-1.0), calibrate=False, n_boot=0).set_index("arm")
    assert out.loc["real", "mean_chosen"] < out.loc["real", "mean_all"] < 0


def test_choice_among_experiments_nested_in_the_units():
    d = synthetic()
    d["study"] = d["experiment"] + "_" + (d["contrast"] % 3).astype(str)
    out = zr.choose_experiments(d, choose_from="study", n_boot=200).set_index("arm")
    assert out.loc["real", ["experiments", "chosen"]].tolist() == [36, 9]
    assert out.loc["real", "mean_all"] == pytest.approx(d["b"].abs().mean())          # every direction is right
    for name in ("mean_chosen", "mean_all", "difference"):
        assert (out[f"{name}_low"] <= out[f"{name}_high"]).all()


def test_model_with_one_unit_is_not_estimable():
    d = synthetic(units=1)
    assert zr.break_even(d, n_boot=0)[["rule", "ratio"]].isna().all(axis=None) and zr.choose_experiments(d, n_boot=0)["mean_chosen"].isna().all()


# ------------------------------------------------------------------------------- commands

def test_commands_write_the_tables_of_the_functions(tmp_path, capsys):
    path, out, d = tmp_path / "t.csv", tmp_path / "o.csv", synthetic().assign(study=lambda t: t["contrast"].astype(str))
    d.to_csv(path, index=False)
    read = lambda *argv: (main([*map(str, argv), "--n-boot", "50", "--out", str(out)]), pd.read_csv(out))[1]
    d = pd.read_csv(path)
    same = lambda a, b: pd.testing.assert_frame_equal(a, b, check_dtype=False)
    same(read("calibrated", path, "--rows", "99", "--delta", "0.3"), zr.calibrated_passes(d, rows=99, n_boot=50, delta=0.3))
    same(read("decision", "break-even", path, "--cost-ratio", "4", "8", "--odds", "0.5"), zr.break_even(d, [4, 8], 0.5, n_boot=50))
    same(read("decision", "choice", path, "--share", "0.5", "--uncalibrated", "--choose-from", "study"), zr.choose_experiments(d, 0.5, False, "study", n_boot=50))
    main(["decision", "choice", str(path), "--n-boot", "0"])
    assert pd.read_csv(pd.io.common.StringIO(capsys.readouterr().out))["arm"].tolist() == ["real", "control", "real minus control"]


def test_missing_columns_are_named():
    with pytest.raises(ValueError, match="se_control"):
        zr.break_even(synthetic().drop(columns="se_control"))
