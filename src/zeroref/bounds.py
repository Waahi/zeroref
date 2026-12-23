"""Upper bounds on the number of passes that a nonresponsive simulation produces where the zero reference fails.

Contrast i passes with probability p_i (P0 of module core). The expected count, the sum of p_i, holds under any
dependence among contrasts. An upper bound is a count that is exceeded with probability at most alpha, and it
depends on how the passes hang together. Four versions:

    independent         independent contrasts (Poisson-binomial quantile).
    shared_uniform      contrasts of one group pass or fail by one common uniform number, groups independent. This
                        is a scenario value. Other dependence inside a group can give a larger count.
    any_within_group    any dependence inside a group, groups independent. Conservative.
    any_dependence      any dependence among all contrasts. Conservative.

The two conservative versions use E max(X - t, 0): among all joint distributions with the given p_i it is largest
when the contrasts of a group share one uniform number, and Pr(X >= y) <= E max(X - t, 0) / (y - t) for every t < y.
The smallest ratio over the integers t is taken.
"""
import numpy as np

from .core import Z_DEFAULT, p0, poisson_binomial_pmf, with_precision

LABELS = {"independent": "Independent contrasts", "shared_uniform": "One shared uniform number per group (scenario value)",
          "any_within_group": "Any dependence within groups (conservative)", "any_dependence": "Any dependence (conservative)"}


def shared_uniform_pmf(p, group):
    """Distribution of the count when the contrasts of a group share one uniform number and groups are independent."""
    p, group = np.asarray(p, dtype=float), np.asarray(group)
    pmf = np.array([1.0])
    for g in dict.fromkeys(group.tolist()):
        s = np.r_[1.0, np.sort(p[group == g])[::-1], 0.0]
        pmf = np.convolve(pmf, s[:-1] - s[1:])
    return pmf


def quantile(pmf, alpha):
    return int(np.searchsorted(np.cumsum(pmf), 1 - alpha - 1e-12))


def conservative_upper(pmf, alpha):
    """Smallest x whose bound on Pr(X > x) is at most alpha, for every X below pmf in the convex order."""
    k = np.arange(len(pmf))
    excess = np.array([(pmf * np.maximum(k - t, 0)).sum() for t in k])  # E max(X - t, 0)
    return next(x for x in k if x == k[-1] or min(1.0, (excess[:x + 1] / (x + 1 - k[:x + 1])).min()) <= alpha + 1e-12)


def upper_bounds(p, group, alpha=0.05):
    """The four upper counts for pass probabilities p and group labels."""
    p = np.asarray(p, dtype=float)
    within = shared_uniform_pmf(p, group)
    return {"independent": quantile(poisson_binomial_pmf(p), alpha), "shared_uniform": quantile(within, alpha),
            "any_within_group": int(conservative_upper(within, alpha)),
            "any_dependence": int(conservative_upper(shared_uniform_pmf(p, np.zeros(len(p))), alpha))}


def group_bounds(df, delta, design, group, z=Z_DEFAULT, dof=None, alpha=0.05):
    """The four bounds at margin delta for the contrasts that summarize counts, with the expected count and the
    number of groups. group names the column of the group labels."""
    if df[group].isna().any():
        raise ValueError(f"column {group!r} has rows without a group")
    d = with_precision(df)
    p = p0(d["b_H"], d["SE_H"], d["SE_m"], delta, design, z, dof)
    return {"groups": int(d[group].nunique()), "expected": float(p.sum()), **upper_bounds(p, d[group], alpha)}
