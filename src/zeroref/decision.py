"""Two-step method or all-or-none use of simulated intervention effects, set on past experiments.

One contrast is the difference between two groups of an experiment and stands for one intervention. For each contrast
    b_H, SE_H   human estimate and standard error, in human SD units
    m, SE_m     simulated estimate and standard error, both as shares of the range of the answer scale, a unit known
                before a new human experiment is run
    experiment  label of the experiment, the unit of the test, of the averages and of the splits
A team has completed past experiments with human and simulated results. For a new contrast it acts on the direction that the
simulator gives or runs the human experiment. Acting in the direction of the human estimate scores +1, acting in the other
direction -cost_ratio, the human experiment 0, and a contrast with b_H = 0 scores 0. Acting has a positive expected value when
the probability of a wrong direction is below 1 / (1 + cost_ratio). avg(x) below is the mean of x within each past experiment,
then over the past experiments with equal weight.

Two-step method (case_by_case), the test and then the risk rule:
    1. test of the simulator. x_e is the mean of m b_H in past experiment e, and T = sum x_e. The signs of the x_e are drawn at
       random, one per experiment, and p = (1 + draws with a sum at least T) / (draws + 1). The products are not centred. A
       simulator that does not pass at the 5 percent level leaves every new contrast to the human experiment.
    2. risk rule: the stated risk of each new contrast. S_xx = max(avg m^2 - avg SE_m^2, 0), S_yy = max(avg b_H^2 - avg SE_H^2, 0) and
       S_xy = avg(m b_H), limited to +-sqrt(S_xx S_yy). With k = S_xy / (S_xx + SE_m^2), 0 where the denominator is 0, and
       v = max(S_yy - S_xy k, 1e-12), the risk is Phi(-|k m| / sqrt(v)): the probability that the true effect has the other
       direction than k m when true and simulated effects are jointly normal with mean zero. Act on sign(k m) when the risk
       is at most 1 / (1 + cost_ratio).

All or none follows the simulator on every new contrast when its past share of wrong directions,
avg(1[m b_H < 0]) / avg(1[m != 0]), is at most 1 / (1 + cost_ratio), and otherwise runs all human experiments.
"""
import numpy as np
import pandas as pd
from scipy.special import ndtr

from .core import INFEASIBLE, SELECTIVE, Z_DEFAULT, ZERO_PASSING, classify, experiment_numbers
from .matched import by_experiment

COST_RATIOS = (1, 1.5, 2, 3, 4, 6, 8, 12, 16)
ACT = "act"
HUMAN = "run the human experiment"
EPS = 1e-12


# ------------------------------------------------------------------------------- human data alone

def design_check(b_H, SE_H, delta, z=Z_DEFAULT, dof=None):
    """What each contrast of a benchmark can show at margin delta, from the human data alone (classify, independent design):
      zero_passing  the zero prediction passes
      selective     a prediction can pass where the zero prediction fails
      infeasible    no prediction can pass
    Returns a dict with zones, one per contrast, and counts, the number of contrasts in each zone."""
    zones = classify(b_H, SE_H, delta, "independent", z, dof)
    return {"zones": zones, "counts": {name: int((zones == name).sum()) for name in (ZERO_PASSING, SELECTIVE, INFEASIBLE)}}


def experiments_needed(correlation, power=0.80, draws=999, sims=20_000, max_experiments=260, seed=None):
    """Number of past experiments at which the test of the simulator reaches the power, at an assumed correlation between the
    simulated and the human effects.

    Each experiment gives one pair (m, b), standard normal with this correlation. The search halves the interval from 5 to
    max_experiments until its ends differ by 1 and returns the upper end, so the smallest number it reports is 6; each step
    simulates sims data sets, and each block of 2,000 of them shares one set of sign vectors. None when the power is not
    reached with max_experiments. seed is anything numpy.random.default_rng accepts."""
    rng = np.random.default_rng(seed)

    def reached(n):
        hits = 0
        for start in range(0, sims, 2000):
            size = (min(2000, sims - start), n)
            m = rng.standard_normal(size)
            products = m * (correlation * m + np.sqrt(1 - correlation ** 2) * rng.standard_normal(size))
            hits += (_sign_flip_p(products, rng.choice([-1.0, 1.0], (draws, n))) < 0.05).sum()
        return hits / sims >= power

    low, high = 5, max_experiments
    while high - low > 1:
        n = (low + high) // 2
        low, high = (low, n) if reached(n) else (n, high)
    if high == max_experiments and not reached(high):
        return None
    return high


# ------------------------------------------------------------------------------- the two uses

def _sign_flip_p(products, signs):
    """One-sided p of the sum of the values of the experiments (rows of products: data sets; columns: experiments), against
    the rows of signs."""
    draws = products @ signs.T
    return (1 + (draws >= products.sum(1)[:, None] - EPS).sum(1)) / (len(signs) + 1)


def _means(values, unit):
    """Mean of each contrast-level column of values within every experiment (experiments x columns)."""
    return np.column_stack([by_experiment(v, unit) for v in values])


def _moments(b_H, SE_H, m, SE_m):
    return m ** 2, SE_m ** 2, b_H ** 2, SE_H ** 2, m * b_H


def _risk(M, m, SE_m):
    """Slope k and risk Phi(-|k m| / sqrt(v)). M holds the past means of _moments in its last axis; k and the risk have one
    more axis for the contrasts."""
    mm, ss, bb, hh, mb = (M[..., q, None] for q in range(5))
    xx, yy = np.maximum(mm - ss, 0), np.maximum(bb - hh, 0)
    top = np.sqrt(xx * yy)
    xy = np.clip(mb, -top, top)
    total = xx + SE_m ** 2
    k = np.divide(xy, total, out=np.zeros(total.shape), where=total > 0)
    return k, ndtr(-np.abs(k * m) / np.sqrt(np.maximum(yy - xy * k, EPS)))


def simulator_test(b_H, m, experiment, draws=999, seed=None, experiment_order="sorted"):
    """Test of the simulator on past experiments: uncentred sign flip with the experiment as the unit (step 1 of the module
    description). Returns a dict with statistic (T), p, passed (p < .05) and experiments."""
    unit = experiment_numbers(np.asarray(experiment), experiment_order)
    products = by_experiment(np.asarray(m, float) * np.asarray(b_H, float), unit)
    signs = np.random.default_rng(seed).choice([-1.0, 1.0], (draws, len(products)))
    p = float(_sign_flip_p(products[None], signs)[0])
    return {"statistic": float(products.sum()), "p": p, "passed": p < 0.05, "experiments": len(products)}


def stated_risk(past_b_H, past_SE_H, past_m, past_SE_m, past_experiment, m, SE_m):
    """Stated risk of a wrong direction for new predictions m with standard errors SE_m, from past human and simulated effects
    (step 2 of the module description). One row per new contrast: m, SE_m, slope (k), predicted (k m) and risk, the
    probability that the true effect has the other direction than predicted (.5 where k m = 0)."""
    past = _moments(*(np.asarray(v, float) for v in (past_b_H, past_SE_H, past_m, past_SE_m)))
    M = _means(past, experiment_numbers(np.asarray(past_experiment))).mean(0)
    m, SE_m = np.broadcast_arrays(np.atleast_1d(np.asarray(m, float)), np.asarray(SE_m, float))
    k, risk = _risk(M, m, SE_m)
    return pd.DataFrame({"m": m, "SE_m": SE_m, "slope": k, "predicted": k * m, "risk": risk})


def case_by_case(past_b_H, past_SE_H, past_m, past_SE_m, past_experiment, m, SE_m, cost_ratio, draws=999, seed=None,
                 experiment_order="sorted"):
    """The two-step method for new contrasts at one cost ratio. Returns a dict with
      test       simulator_test on the past experiments (draws, seed and experiment_order belong to it)
      contrasts  stated_risk of every new contrast, with direction (+1 or -1 to act on, 0 otherwise) and action,
                 "act" or "run the human experiment\""""
    test = simulator_test(past_b_H, past_m, past_experiment, draws, seed, experiment_order)
    out = stated_risk(past_b_H, past_SE_H, past_m, past_SE_m, past_experiment, m, SE_m)
    act = test["passed"] & (out["risk"] <= 1 / (1 + cost_ratio))
    out["direction"] = (np.sign(out["predicted"]) * act).astype(int)
    out["action"] = np.where(out["direction"] != 0, ACT, HUMAN)
    return {"test": test, "contrasts": out}


def required_correlation(cost_ratio):
    """Correlation of normal simulated and human effects above which following every simulated direction has a positive
    expected net benefit: cos(pi / (1 + cost_ratio))."""
    return np.cos(np.pi / (1 + np.asarray(cost_ratio, float)))


def all_or_none(past_b_H, past_m, past_experiment, cost_ratio=COST_RATIOS):
    """Whether to follow the simulator as a whole, one row per cost ratio: wrong_share, the past share of wrong directions
    among the nonzero simulated effects; largest_share, 1 / (1 + cost_ratio); follow_all, wrong_share <= largest_share; and
    required_correlation."""
    b_H, m = np.asarray(past_b_H, float), np.asarray(past_m, float)
    wrong, used = _means((m * b_H < 0, m != 0), experiment_numbers(np.asarray(past_experiment))).mean(0)
    share = wrong / max(used, EPS)
    cost_ratio = np.atleast_1d(cost_ratio)
    limit = 1 / (1 + cost_ratio)
    return pd.DataFrame({"cost_ratio": cost_ratio, "wrong_share": share, "largest_share": limit, "follow_all": share <= limit + EPS,
                         "required_correlation": required_correlation(cost_ratio)})


# ------------------------------------------------------------------------------- decision curve

def _score(direction, b_H, cost_ratio):
    hit = direction * b_H
    return np.where(hit > 0, 1.0, np.where(hit < 0, -cost_ratio, 0.0))


def decision_curve(b_H, SE_H, m, SE_m, experiment, past_experiments, splits=2000, cost_ratio=COST_RATIOS, draws=999, seed=None,
                   experiment_order="sorted"):
    """Net benefit per 100 decisions of the two-step method, all-or-none use and following everything, over cost ratios, from
    repeated splits of a team's own past experiments.

    In each split past_experiments experiments are drawn at random as the past ones (those with the smallest of one uniform
    number per experiment) and the others are new; both uses are set on the past experiments and scored on the new ones, with
    draws random sign vectors of its own for the test. The score of an experiment is the mean over its contrasts, then over the
    splits in which it is new; the net benefit is the mean of these scores over the experiments, each with equal weight (an
    experiment that is new in no split has no score). seed is anything numpy.random.default_rng accepts.
    Columns: cost_ratio, case_by_case, all_or_none, follow_all."""
    b, h, m, s = (np.asarray(v, float) for v in (b_H, SE_H, m, SE_m))
    unit = experiment_numbers(np.asarray(experiment), experiment_order)
    N, E = unit.max() + 1, past_experiments
    rng = np.random.default_rng(seed)
    order = np.argsort(rng.random((splits, N)), axis=1)
    past = np.zeros((splits, N))
    past[np.arange(splits)[:, None], order[:, :E]] = 1
    signs = 2 * rng.integers(0, 2, (splits, draws, N), np.int8) - 1
    means = _means((*_moments(b, h, m, s), (m * b < 0), m != 0), unit)
    M = past @ means / E
    moments, wrong, used = M[:, :5], M[:, 5], M[:, 6]
    share = wrong / np.maximum(used, EPS)
    products = past * means[:, 4]
    passed = np.array([_sign_flip_p(x[None], e)[0] for x, e in zip(products, signs)]) < 0.05
    k, risk = _risk(moments, m, s)
    side = np.sign(k * m)
    inside = np.zeros((len(b), N))                                 # contrasts -> mean of the experiment
    inside[np.arange(len(b)), unit] = 1 / np.bincount(unit)[unit]
    new = 1 - past
    count = new.sum(0)
    scored = count > 0
    cost_ratio = np.atleast_1d(cost_ratio)
    out = []
    for c in cost_ratio:
        limit = 1 / (1 + c)
        follow = np.broadcast_to(_score(np.sign(m), b, c) @ inside, (splits, N))
        case = passed[:, None] * (_score(side * (risk <= limit), b, c) @ inside)
        whole = (share <= limit + EPS)[:, None] * follow
        net = [100 * ((v * new).sum(0)[scored] / count[scored]).mean() for v in (case, whole, follow)]
        out.append((c, *net))
    return pd.DataFrame(out, columns=["cost_ratio", "case_by_case", "all_or_none", "follow_all"])
