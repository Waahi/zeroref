"""Matched-control test of the alignment difference A, with experiments as the units.

Input, one row per contrast and model: model, experiment, contrast, b (human effect), real (simulated effect of the
real-stimulus arm), control (simulated effect of the matched-control arm). A column se is carried but does not enter A.
Effects are in human reference-group SD units. The random signs are assigned to experiment numbers, which follow the sorted
experiment labels (experiment_order="sorted"), so the p-values do not depend on the order of the rows;
experiment_order="appearance" numbers the experiments by their first row, as the registered analysis did.

    A = r0(real, b) - r0(control, b),   r0(x, b) = mean(x b) / sqrt(mean(x^2) mean(b^2))

Means are taken within an experiment and then over experiments. An arm whose effects are all zero has r0 = 0.
Correlations go through the origin, so A is unchanged when a contrast is coded the other way round. With fewer than
two experiments the experiments cannot serve as units: r0 is reported, and A and every p-value are NaN, as in the
command sham. A model is not estimable also when b, real or control holds a value that is not finite, and when the
Holm family names it and the table has no row of it (r0 is then NaN too). A model that is not estimable is reported
with NaN in A, every p-value and p_holm, and stays in the Holm family with p = 1.

One-sided p, the largest of three p-values that use the same random signs (one per experiment; the first draw is all +1
and stands for the observed data):
  exchange          the effects of the two arms are exchanged within the experiments whose sign is negative, and A is
                    recomputed; exact when the two arms are exchangeable within every experiment
  scaled exchange   the same after each arm is scaled to unit root mean square, for arms that differ in spread
  influence         A is recomputed without each experiment, which gives one influence value per experiment with A as
                    their mean; the signs of these values are flipped at random
p = share of the draws at least as large as the observed one. Over several models p is adjusted by Holm's step-down
procedure: the p-values in increasing order are multiplied by m, m - 1, ..., 1 (m the size of the family), the running
maximum is taken, and the result is capped at 1. arm_p tests one arm alone against no alignment. A model that is not estimable counts in m with p = 1, so the adjusted
values of the other models are those of the full family.
"""
import numpy as np
import pandas as pd

from .core import experiment_numbers

COLUMNS = ["model", "experiment", "contrast", "b", "real", "control"]
OUTPUT = ["model", "A", "r0_real", "r0_control", "p_exchange", "p_scaled_exchange", "p_influence", "p", "p_holm"]


def ratio(a, b):
    """a / b, 0 where b is 0, and NaN where b is NaN."""
    b = np.broadcast_to(b, np.shape(a))
    return np.divide(a, b, out=np.zeros(np.shape(a)), where=(b > 0) | np.isnan(b))


def by_experiment(v, study):
    return np.bincount(study, v) / np.bincount(study)


def alignment(x, b, study):
    mean = lambda v: by_experiment(v, study).mean()
    return float(ratio(mean(x * b), np.sqrt(mean(x * x) * mean(b * b))))


def signs(S, rows, rng):
    """First row all +1 (the observed data), then rows independent equiprobable signs."""
    return np.vstack([np.ones(S), rng.choice([-1.0, 1.0], (rows, S))])


def p_value(draws):
    """Share of the draws at least as large as the first one."""
    return np.mean(draws >= draws[0] - 1e-12)


def test(real, control, b, study, E):
    """A, p, and the p-values of the three parts (exchange, scaled exchange, influence)."""
    mean = lambda v: by_experiment(v, study)
    bb = mean(b * b)
    xb, xx = (np.stack([mean(f(x)) for x in (real, control)]) for f in (lambda x: x * b, lambda x: x * x))
    r = lambda p, q, w: ratio(p, np.sqrt(q * w))
    take = E < 0

    def exchanged(p, q):
        arm = lambda own, other: r(np.where(take, p[other], p[own]).sum(1), np.where(take, q[other], q[own]).sum(1), bb.sum())
        return arm(0, 1) - arm(1, 0)

    scale = xx.mean(1, keepdims=True)
    without = [r(p.sum() - p, q.sum() - q, bb.sum() - bb) for p, q in zip(xb, xx)]
    a = without[0] - without[1]
    A = alignment(real, b, study) - alignment(control, b, study)
    u = A + (len(bb) - 1) * (a.mean() - a)
    parts = [p_value(exchanged(xb, xx)), p_value(exchanged(ratio(xb, np.sqrt(scale)), ratio(xx, scale))), p_value(E @ u / len(u))]
    return np.array([A, max(parts), *parts])


def arm_p(x, b, study, E):
    """One-sided p of r0(x, b) > 0 for one arm: the sign of the effects of an experiment is flipped at random, which
    exchanges the conditions of that experiment. A flip leaves the mean squares unchanged, so r0 and the mean cross-product
    order the draws in the same way."""
    return float(p_value(E @ by_experiment(x * b, study)))


def holm(p, alpha=0.05):
    """Holm's step-down procedure: adjusted p-values and decisions."""
    p = np.asarray(p, float)
    order = np.argsort(p, kind="stable")
    adjusted = np.empty(len(p))
    adjusted[order] = np.minimum(np.maximum.accumulate(p[order] * np.arange(len(p), 0, -1)), 1)
    return adjusted, adjusted <= alpha


def holm_family(out, family=None):
    """out, one row per model with its p, with the column p_holm added: p adjusted over the models of the family (all when None).
    An empty p counts as 1 in the family and keeps an empty p_holm; a model outside the family gets NaN."""
    inside = np.ones(len(out), bool) if family is None else out["model"].isin(family).to_numpy()
    out["p_holm"] = np.nan
    adjusted = holm(out.loc[inside, "p"].fillna(1.0))[0]
    out.loc[inside, "p_holm"] = np.where(out.loc[inside, "p"].notna(), adjusted, np.nan)
    return out


def matched(table, rows=99_999, seed=20261219, holm_models=None, experiment_order="sorted"):
    """One row per model: A, r0 of both arms, the three p-values, their maximum p, and p_holm for the models in
    holm_models. The family is every model of the table when holm_models is None, and p_holm is NaN for a model outside
    it. A model of the family that is not estimable (fewer than two experiments, a value of b, real or control that is
    not finite, or no rows in the table, in which case it gets a row at the end) keeps p = 1 in the family, so the
    other models are adjusted as members of the full family, and its own A, p-values and p_holm are NaN. Models with
    the same number of experiments share the signs. experiment_order: see the module description."""
    missing = [c for c in COLUMNS if c not in table]
    if missing:
        raise ValueError(f"missing columns: {', '.join(missing)}")
    models = list(dict.fromkeys(table["model"]))
    family = models if holm_models is None else list(holm_models)
    models += [m for m in family if m not in models]
    signed, out = {}, []
    for model in models:
        d = table[table["model"] == model]
        study = experiment_numbers(d["experiment"], experiment_order)
        S = len(set(study))
        real, control, b = (d[c].to_numpy(float) for c in ("real", "control", "b"))
        if S < 2 or not np.isfinite([real, control, b]).all():
            r0 = lambda x: alignment(x, b, study) if S else np.nan
            out.append(dict(model=model, A=np.nan, r0_real=r0(real), r0_control=r0(control),
                            p_exchange=np.nan, p_scaled_exchange=np.nan, p_influence=np.nan, p=np.nan))
            continue
        if S not in signed:
            signed[S] = signs(S, rows, np.random.default_rng(seed))
        t = test(real, control, b, study, signed[S])
        out.append(dict(model=model, A=t[0], r0_real=alignment(real, b, study),
                        r0_control=alignment(control, b, study), p_exchange=t[2], p_scaled_exchange=t[3], p_influence=t[4], p=t[1]))
    return holm_family(pd.DataFrame(out), family)[OUTPUT]
