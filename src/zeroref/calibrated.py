"""Calibrated passes of the two arms with their test, break-even cost ratios of decision rules, and choice of experiments by
predicted size.

Input, one row per contrast and model (the table of `matched_report`):
    model, experiment, contrast, b (human effect), real, control (simulated effects of the two arms),
    se_h (standard error of b), se_real, se_control (standard errors of the two simulated effects)
Effects and standard errors are in human reference-group SD units. The column experiment holds the units: they carry the
random signs, are resampled for the intervals and are left out of their own slope. Experiments that share participants or
authors, for example those of one article, can form one unit.

Calibration: slope c of b on the simulated effects of an arm through the origin, fitted on the other units, every contrast
weighted equally, and set to zero where it is negative. The calibrated effect is c m with the standard error c SE_m. The slope
is refitted in every draw of the test and in every resample, and no copy of the scored unit enters its own slope.

Intervals are 95 percent percentile intervals over n_boot resamples of the units, drawn from one generator seeded with
boot_seed as one block of integers (n_boot rows of S); n_boot = 0 leaves them out. The units are numbered by their sorted labels;
experiment_order="appearance" numbers them by their first row. A model that is not estimable (fewer than two units, or a
value of b, real or control that is not finite) is reported with NaN.
"""
import numpy as np
import pandas as pd

from .core import Z_DEFAULT, below, critical_value, experiment_numbers, simulation_threshold, threshold
from .matched import holm_family, p_value, ratio, signs
from .matched_report import COLUMNS

BREAK_EVEN_RULES = ("T", "TN", "TD2", "D", "calibrated TN")


def by_model(table, experiment_order, models=()):
    """For every model of the table, then every other name in models: its rows, the unit of every row, b, se_h, the simulated
    effects and their standard errors (real arm first), and whether the model is estimable."""
    missing = [c for c in COLUMNS if c not in table]
    if missing:
        raise ValueError(f"missing columns: {', '.join(missing)}")
    for model in dict.fromkeys([*table["model"], *models]):
        d = table[table["model"] == model]
        unit = experiment_numbers(d["experiment"], experiment_order)
        b, se_h = d["b"].to_numpy(float), d["se_h"].to_numpy(float)
        x, s = (d[[f"{p}real", f"{p}control"]].to_numpy(float).T for p in ("", "se_"))
        yield model, d, unit, b, se_h, x, s, len(set(unit)) >= 2 and np.isfinite(b).all() and np.isfinite(x).all()


def copies(S, n_boot, seed):
    """Number of copies of each of S units: the observed data in the first row, then n_boot resamples."""
    draws = np.random.default_rng(seed).integers(S, size=(n_boot, S))
    count = np.bincount((draws + S * np.arange(n_boot)[:, None]).ravel(), minlength=n_boot * S).reshape(n_boot, S)
    return np.vstack([np.ones(S, int), count])


def limits(draws, method="linear"):
    """Percentile limits of the draws after the first one, without the undefined draws; NaN when none is left."""
    kept = draws[1:][~np.isnan(draws[1:])]
    return np.quantile(kept, [0.025, 0.975], method=method) if len(kept) else (np.nan, np.nan)


def calibration_slopes(xb, xx, unit):
    """Held-out slopes, zero where negative: one row per draw, one column per contrast. xb and xx hold the sums of x b and
    x^2 of every unit (columns) in every draw (rows)."""
    others = 1 - np.eye(xb.shape[1])
    return np.maximum(ratio(xb @ others, xx @ others), 0)[:, unit]


def calibrated_verdicts(xb, xx, unit, x, s, b, se_h, delta, z):
    """Equivalence of the calibrated effects at the margin where the zero reference fails, one row per draw."""
    c = calibration_slopes(xb, xx, unit)
    fails = ~below(threshold(b, se_h, z), delta)
    return below(np.abs(c * x - b) + z * np.sqrt(se_h ** 2 + (c * s) ** 2), delta) & fails


def resampled_verdicts(n, unit, x, s, b, se_h, delta, z):
    """calibrated_verdicts of one arm in every resample of n (see copies)."""
    return calibrated_verdicts(n * np.bincount(unit, x * b), n * np.bincount(unit, x * x), unit, x, s, b, se_h, delta, z)


def calibrated_pass_test(unit, x, s, b, se_h, flip, delta, z):
    """The p-values of the two parts, exchange and sign (see calibrated_passes). flip: one row per draw, True for a unit whose
    arms are exchanged or whose effects change sign; the first row is the observed data."""
    size = np.sqrt((x ** 2).mean(1, keepdims=True))
    x, s = ratio(x, size), ratio(s, size)
    xb, xx = (np.stack([np.bincount(unit, v) for v in m]) for m in (x * b, x * x))
    count = lambda *arm: calibrated_verdicts(*arm[:2], unit, *arm[2:], b, se_h, delta, z).sum(1)
    exchange, sign = [], []
    for block in np.array_split(flip, 50):
        rows = block[:, unit]
        arm = lambda own, other: count(*(np.where(block, m[other], m[own]) for m in (xb, xx)), *(np.where(rows, m[other], m[own]) for m in (x, s)))
        exchange.append(arm(0, 1) - arm(1, 0))
        turn = np.where(block, -1.0, 1.0)
        sign.append(count(turn * xb[0], np.broadcast_to(xx[0], block.shape), turn[:, unit] * x[0], s[0]))
    return float(p_value(np.concatenate(exchange))), float(p_value(np.concatenate(sign)))


def calibrated_passes(table, rows=99_999, seed=20261219, n_boot=10_000, boot_seed=20261220, holm_models=None, delta=0.20, z=Z_DEFAULT,
                      experiment_order="sorted"):
    """One row per model: the calibrated passes of both arms where the zero reference fails, their difference (real minus control)
    with its interval, and the one-sided p of a difference above zero.

    p is the larger one of two p-values that use the same random signs (one per unit; the first draw is the observed data):
      p_exchange  the arms are exchanged within the units whose sign is negative. Calibration makes the passes of an arm
                  independent of its scale, so both arms are first divided by the root mean square of their effects.
      p_sign      the effects of the real arm change sign within these units and the passes of the real arm are counted; the
                  control arm stays as it is
    p_holm adjusts p over holm_models, by default every model of the table; as in `matched`, a model of the family that is not
    estimable or has no rows stays in it with p = 1, and a model outside the family gets NaN. rows and seed belong to the
    test, n_boot and boot_seed to the interval."""
    out = []
    for model, d, unit, b, se_h, x, s, estimable in by_model(table, experiment_order, holm_models or ()):
        row = dict(model=model, contrasts=len(d), experiments=len(set(unit)), zero_reference_fails=int((~below(threshold(b, se_h, z), delta)).sum()))
        if estimable:
            S = unit.max() + 1
            n = copies(S, n_boot, boot_seed)
            real, control = ((n[:, unit] * resampled_verdicts(n, unit, x[k], s[k], b, se_h, delta, z)).sum(1) for k in (0, 1))
            low, high = limits(real - control)
            p = calibrated_pass_test(unit, x, s, b, se_h, signs(S, rows, np.random.default_rng(seed)) < 0, delta, z)
            row |= dict(calibrated_passes_real=real[0], calibrated_passes_control=control[0], difference=real[0] - control[0],
                        difference_low=low, difference_high=high, p_exchange=p[0], p_sign=p[1], p=max(p))
        out.append(row)
    out = pd.DataFrame(out).reindex(columns=["model", "contrasts", "experiments", "zero_reference_fails", "calibrated_passes_real",
                                             "calibrated_passes_control", "difference", "difference_low", "difference_high", "p_exchange", "p_sign", "p"])
    return holm_family(out, holm_models)


def break_even(table, cost_ratio=1.0, odds=1.0, n_boot=10_000, boot_seed=20261220, delta=0.20, z=Z_DEFAULT, experiment_order="sorted"):
    """Break-even cost ratio of five acceptance rules, one row per model and rule.

    The real arm stands for an acceptable simulator and the control arm for a nonresponsive one. h and f are the shares of all
    contrasts that the rule accepts with the real and with the control arm. With the prior odds of nonresponsive to acceptable
    and the cost ratio of module cost, the expected loss of the rule is below that of accept none if and only if
    cost_ratio * odds < h / f.
    Rules: T, TN and TD2 of module cost, D (one-sided test at z), both directions taken from the sign of b, and calibrated TN
    (equivalence of the calibrated effect where the zero reference fails).
    Columns: accepted_real, accepted_control, h, f, ratio = h / f with its interval (limits are values of single resamples, so
    that they can be infinite), and beats_accept_none_<cost ratio> for each cost ratio. ratio is inf where only f is zero and
    NaN where the rule accepts nothing in either arm; resamples of the second kind do not enter the interval."""
    cost_ratio = np.atleast_1d(cost_ratio)
    out = []
    for model, d, unit, b, se_h, x, s, estimable in by_model(table, experiment_order):
        if not estimable:
            out.append(dict(model=model, contrasts=len(d)))
            continue
        n = copies(unit.max() + 1, n_boot, boot_seed)
        w = n[:, unit]
        fails = ~below(threshold(b, se_h, z), delta)
        accepted = []
        for m, se in zip(x, s):
            T, along = below(simulation_threshold(b, se_h, m, "independent", SE_m=se, z=z), delta), np.sign(b) * m
            accepted.append((T, T & fails, T & (along > critical_value(0.95) * se), along > z * se, resampled_verdicts(n, unit, m, se, b, se_h, delta, z)))
        for rule, *arms in zip(BREAK_EVEN_RULES, *accepted):
            count = [(w * ok).sum(1) for ok in arms]
            h, f = (k / w.sum(1) for k in count)
            q = np.divide(h, f, out=np.where(h > 0, np.inf, np.nan), where=f > 0)
            low, high = limits(q, "nearest")
            out.append(dict(model=model, rule=rule, contrasts=len(d), accepted_real=count[0][0], accepted_control=count[1][0], h=h[0], f=f[0],
                            ratio=q[0], ratio_low=low, ratio_high=high) | {f"beats_accept_none_{c:g}": bool(below(c * odds, q[0])) for c in cost_ratio})
    return pd.DataFrame(out).reindex(columns=["model", "rule", "contrasts", "accepted_real", "accepted_control", "h", "f", "ratio", "ratio_low", "ratio_high",
                                              *(f"beats_accept_none_{c:g}" for c in cost_ratio)])


def mean_of_chosen(size, score, held, share):
    """Mean score of the chosen share of the experiments in every draw. held: copies of each experiment in the draw."""
    order = np.argsort(-size, axis=1, kind="stable")
    held, score = (np.take_along_axis(v, order, 1) for v in (held, score))
    quota = np.maximum(np.round(held.sum(1) * share), 1)[:, None]
    take = np.clip(quota - (np.cumsum(held, 1) - held), 0, held)
    return (take * score).sum(1) / take.sum(1)


def choose_experiments(table, share=0.25, calibrate=True, choose_from="experiment", n_boot=10_000, boot_seed=20261220, experiment_order="sorted"):
    """Mean human effect of the experiments with the largest predicted size, three rows per model: real, control, and real
    minus control.

    Every experiment enters with the contrast of the largest predicted size |c m| (|m| with calibrate=False); its score is the
    human effect in the predicted direction, sgn(m) b, and zero where the predicted size is zero. The share of the experiments with the
    largest predicted size is chosen: share times their number, rounded to the nearest integer (halves to the even one), at least one.
    Ties go to the first contrast in the table and to the experiment with the lower number.
    choose_from names the column of the experiments to choose from when a unit of the column experiment holds several of them;
    the slopes and the resamples keep the units.
    Columns: experiments, chosen (their numbers), mean_chosen, mean_all and difference (chosen minus all), each with its interval."""
    measures = ("mean_chosen", "mean_all", "difference")
    out = []
    for model, d, unit, b, _, x, _, estimable in by_model(table, experiment_order):
        if not estimable:
            out.append(dict(model=model))
            continue
        experiment = experiment_numbers(d[choose_from], experiment_order)
        members = [np.flatnonzero(experiment == q) for q in range(experiment.max() + 1)]
        n = copies(unit.max() + 1, n_boot, boot_seed)
        held = n[:, unit[[i[0] for i in members]]]
        draws = {}
        for arm, m in zip(("real", "control"), x):
            top = np.array([i[np.argmax(np.abs(m[i]))] for i in members])
            c = calibration_slopes(n * np.bincount(unit, m * b), n * np.bincount(unit, m * m), unit)[:, top] if calibrate else np.ones(held.shape)
            size = np.abs(c * m[top])
            score = np.where(size > 0, np.sign(m[top]) * b[top], 0.0)
            chosen, everyone = (mean_of_chosen(size, score, held, k) for k in (share, 1.0))
            draws[arm] = np.stack([chosen, everyone, chosen - everyone])
        draws["real minus control"] = draws["real"] - draws["control"]
        for arm, values in draws.items():
            row = dict(model=model, arm=arm, experiments=len(members), chosen=int(max(np.round(len(members) * share), 1)))
            for name, v in zip(measures, values):
                row |= dict(zip((name, f"{name}_low", f"{name}_high"), (v[0], *limits(v))))
            out.append(row)
    return pd.DataFrame(out).reindex(columns=["model", "arm", "experiments", "chosen", *(name + end for name in measures for end in ("", "_low", "_high"))])
