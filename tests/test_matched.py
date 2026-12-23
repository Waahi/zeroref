import itertools
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from zeroref.cli import main
from zeroref.matched import alignment, holm, matched, signs
from zeroref.matched import test as sign_test

EXAMPLES = Path(__file__).parent.parent / "examples"


def design(S, seed, zero_control=False):
    rng = np.random.default_rng(seed)
    study = np.repeat(np.arange(S), rng.integers(2, 5, S))
    b = rng.normal(size=len(study))
    real = 0.8 * b + 0.5 * rng.normal(size=len(study))
    control = np.zeros(len(study)) if zero_control else 0.2 * b + rng.normal(size=len(study))
    return real, control, b, study


def all_signs(S):
    return np.vstack([np.ones(S), np.array(list(itertools.product([-1.0, 1.0], repeat=S)))])


def brute_force(real, control, b, study, E):
    """The three p-values from the definitions, by recomputing A on rebuilt contrast vectors."""
    S = study.max() + 1
    A = alignment(real, b, study) - alignment(control, b, study)

    def exchanged(x, y, sign):
        swap = (sign < 0)[study]
        return alignment(np.where(swap, y, x), b, study) - alignment(np.where(swap, x, y), b, study)

    rms = lambda x: np.sqrt(np.mean([np.mean(x[study == s] ** 2) for s in range(S)]))
    sr, sc = rms(real), rms(control)
    drop = lambda x, s: alignment(x[study != s], b[study != s], pd.factorize(study[study != s])[0]) if S > 1 else 0.0
    a = np.array([drop(real, s) - drop(control, s) for s in range(S)])
    u = A + (S - 1) * (a.mean() - a)
    share = lambda d: np.mean(d >= d[0] - 1e-12)
    return [share(np.array([exchanged(real, control, e) for e in E])),
            share(np.array([exchanged(real / sr, control / sc, e) for e in E])),
            share(E @ u / S)]


@pytest.mark.parametrize("S, seed", [(5, 1), (6, 2), (6, 3)])
def test_three_p_values_by_full_enumeration(S, seed):
    real, control, b, study = design(S, seed)
    E = all_signs(S)
    A, p, *parts = sign_test(real, control, b, study, E)
    assert A == pytest.approx(alignment(real, b, study) - alignment(control, b, study))
    assert parts == pytest.approx(brute_force(real, control, b, study, E))
    assert p == max(parts)


def test_exchange_is_exact_under_exchangeable_arms():
    real, _, b, study = design(5, 4)
    assert sign_test(real, real.copy(), b, study, all_signs(5))[1:] == pytest.approx([1.0] * 4)


def test_all_zero_arm_has_zero_alignment():
    real, control, b, study = design(6, 5, zero_control=True)
    assert alignment(control, b, study) == 0.0
    t = sign_test(real, control, b, study, all_signs(6))
    assert t[0] == pytest.approx(alignment(real, b, study))
    assert np.all(np.isfinite(t))


def test_both_arms_zero_gives_p_one():
    _, _, b, study = design(5, 6)
    z = np.zeros(len(b))
    assert list(sign_test(z, z, b, study, all_signs(5))) == [0.0, 1.0, 1.0, 1.0, 1.0]


def test_single_experiment():
    real, control, b, study = design(1, 7)
    E = signs(1, 999, np.random.default_rng(1))
    t = sign_test(real, control, b, study, E)
    assert np.all(np.isfinite(t)) and 0 < t[1] <= 1
    assert t[2] == pytest.approx(brute_force(real, control, b, study, E)[0])


def test_signs_first_row_observed_and_reproducible():
    E = signs(7, 50, np.random.default_rng(3))
    assert E.shape == (51, 7) and (E[0] == 1).all() and set(np.unique(E)) == {-1.0, 1.0}
    assert (E == signs(7, 50, np.random.default_rng(3))).all()


def test_holm_is_step_down():
    adjusted, rejected = holm([0.01, 0.04, 0.03])
    assert adjusted == pytest.approx([0.03, 0.06, 0.06]) and list(rejected) == [True, False, False]
    assert holm([0.5, 0.5])[0] == pytest.approx([1.0, 1.0])


def table(models):
    rows = []
    for k, m in enumerate(models):
        real, control, b, study = design(6, 10 + k)
        rows.append(pd.DataFrame(dict(model=m, experiment=[f"e{s}" for s in study], contrast=range(len(b)), b=b, real=real, control=control)))
    return pd.concat(rows, ignore_index=True)


def test_models_adjusted_over_the_family_only():
    t = table(["a", "b", "c"])
    full = matched(t, rows=999, seed=1)
    assert full["p_holm"].tolist() == pytest.approx(holm(full["p"])[0].tolist())
    sub = matched(t, rows=999, seed=1, holm_models=["a", "b"])
    assert np.isnan(sub.set_index("model").loc["c", "p_holm"])
    assert sub["p_holm"].iloc[:2].tolist() == pytest.approx(holm(full["p"].iloc[:2])[0].tolist())
    assert (sub["p"] == full["p"]).all()


def test_input_errors():
    t = table(["a"])
    with pytest.raises(ValueError):
        matched(t.drop(columns="control"))


OPEN = ["qwen3.8-27b", "gemma-4-31b-it", "olmo-3-7b-instruct"]
NOT_ESTIMABLE = ["A", "p_exchange", "p_scaled_exchange", "p_influence", "p", "p_holm"]


def with_qwen_control_missing():
    t = pd.read_csv(EXAMPLES / "matched_127.csv")
    t.loc[1, "control"] = np.nan   # the second row is a contrast of qwen3.8-27b
    assert t.loc[1, "model"] == "qwen3.8-27b"
    return t


def test_model_absent_from_the_data_is_not_estimable_and_stays_in_the_family():
    t = pd.read_csv(EXAMPLES / "matched_127.csv")
    t = t[t["model"] != "qwen3.8-27b"]
    r = matched(t, rows=999, seed=1, holm_models=OPEN).set_index("model")
    assert list(r.index) == ["gemma-4-31b-it", "olmo-3-7b-instruct", "gpt-6-sol", "qwen3.8-27b"]
    assert r.loc["qwen3.8-27b", NOT_ESTIMABLE].isna().all()
    p = r.loc[OPEN[1:], "p"]
    assert r.loc[OPEN[1:], "p_holm"].tolist() == pytest.approx(holm(np.r_[1.0, p.to_numpy()])[0][1:].tolist())


def test_non_finite_effect_makes_the_model_not_estimable():
    full = matched(pd.read_csv(EXAMPLES / "matched_127.csv"), rows=999, seed=1, holm_models=OPEN).set_index("model")
    cut = matched(with_qwen_control_missing(), rows=999, seed=1, holm_models=OPEN).set_index("model")
    assert cut.loc["qwen3.8-27b", NOT_ESTIMABLE].isna().all() and np.isnan(cut.loc["qwen3.8-27b", "r0_control"])
    rest = cut.loc[OPEN[1:]]
    assert (rest["p"] == full.loc[OPEN[1:], "p"]).all()
    assert rest["p_holm"].tolist() == pytest.approx(holm(np.r_[1.0, rest["p"].to_numpy()])[0][1:].tolist())
    assert (rest["p_holm"] >= full.loc[OPEN[1:], "p_holm"] - 1e-12).all()


def test_registered_decision_does_not_change_when_an_effect_is_missing():
    cut = matched(with_qwen_control_missing(), holm_models=OPEN).set_index("model")
    assert cut.loc["qwen3.8-27b", "p_holm"] != cut.loc["qwen3.8-27b", "p_holm"]
    assert cut.loc["gemma-4-31b-it", "p_holm"] <= 0.05 and cut.loc["olmo-3-7b-instruct", "p_holm"] > 0.05


def test_ratio_keeps_a_missing_denominator_missing():
    from zeroref.matched import ratio
    assert ratio(np.array([1.0, 1.0, 1.0]), np.array([2.0, 0.0, np.nan])).tolist()[:2] == [0.5, 0.0]
    assert np.isnan(ratio(np.array([1.0, 1.0, 1.0]), np.array([2.0, 0.0, np.nan]))[2])


def test_cli_on_the_example(tmp_path, capsys):
    out = tmp_path / "r.csv"
    main(["matched", str(EXAMPLES / "matched_127.csv"), "--rows", "999", "--holm", "qwen3.8-27b", "gemma-4-31b-it", "olmo-3-7b-instruct", "--out", str(out)])
    r = pd.read_csv(out).set_index("model")
    assert list(r.columns) == ["A", "r0_real", "r0_control", "p_exchange", "p_scaled_exchange", "p_influence", "p", "p_holm"]
    assert r["p_holm"].drop("gpt-6-sol").notna().all() and np.isnan(r.loc["gpt-6-sol", "p_holm"])
    assert r["A"].to_numpy() == pytest.approx((r["r0_real"] - r["r0_control"]).to_numpy())
    main(["matched", str(EXAMPLES / "matched_127.csv"), "--rows", "99"])
    assert capsys.readouterr().out.startswith("model,A,r0_real")


def test_registered_values_on_the_example():
    r = matched(pd.read_csv(EXAMPLES / "matched_127.csv"), holm_models=["qwen3.8-27b", "gemma-4-31b-it", "olmo-3-7b-instruct"]).set_index("model")
    assert r["p_exchange"].round(5).tolist() == [0.03156, 2e-05, 0.08506, 1e-05]
    assert r["p_scaled_exchange"].round(5).tolist() == [0.01755, 1e-05, 0.08481, 6e-05]
    assert r["p_influence"].round(5).tolist() == [0.00284, 1e-05, 0.0741, 1e-05]
    assert r["p_holm"].round(5).tolist()[:3] == [0.06312, 6e-05, 0.08506]
    assert r["A"].round(12).tolist() == [0.523982675361, 0.994673381611, 0.212451548785, 0.920152528524]
