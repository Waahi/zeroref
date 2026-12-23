"""Expected loss of candidate decision rules, and the human sample size at which a rule reaches a target power.

Rules, for a simulated estimate m and a human estimate b_H:
    T            equivalence at the margin
    TN           T, and the zero reference fails
    TD           T, and the direction test passes
    TND          T, the zero reference fails, and the direction test passes
    TD2          T, and m differs from zero in a two-sided 5 percent test with the sign of the direction
    D            the direction test alone
    D2           the direction test alone, as a two-sided 5 percent test of m whose sign agrees with the sign of b_H
    TND2         T, the zero reference fails, and D2 passes (the same two-sided test, sign of b_H)

The one-sided rules D, TD and TND take the side from the prespecified direction when one is given, else from the sign
of b_H; TD2 takes its sign from the same side. D2 and TND2 always take the sign of b_H.
    accept all, accept none

A state is a kind of simulator with a probability of occurring. It is acceptable or not. The loss of a rule is
    cost_ratio * Pr(accepted and not acceptable) + Pr(acceptable and not accepted),
in missed acceptable predictions per 1,000 decisions; cost_ratio is the cost of one false acceptance over the cost
of one miss. The lowest loss is the lowest among the rules of the menu and says nothing about rules left out. The menu
is the set of rules named in the argument rules of expected_loss and switch_points (by default every rule with a
column of pass probabilities, with accept all and accept none); accept all and accept none belong to a menu only when
the set names them, so a menu that requires equivalence leaves out accept all and D, D2.

Pass probabilities are supplied, or integrated from a generating model: b_H ~ N(beta, SE_H^2) and, independently,
m ~ N(k * beta + offset, SE_m^2), with beta the true human effect. k = 1 is a correct simulator, k = 0 one that does
not respond, and offset a shift common to all contrasts. The probability over m is exact and the one over b_H uses
the midpoints of equal-probability intervals. All quantiles here are normal.
"""
import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from scipy.stats import norm

from .core import Z_DEFAULT, check_z_direction, critical_value

RULES = ("T", "TN", "TD", "TND", "TD2", "D", "D2", "TND2")
TRIVIAL = {"accept all": 1.0, "accept none": 0.0}


def shrunken_effects(b_H, SE_H):
    """Empirical-Bayes estimates of the true human effects: REML mean and between-contrast variance, normal prior."""
    b, s = np.asarray(b_H, dtype=float), np.asarray(SE_H, dtype=float)

    def weights(tau2):
        w = 1 / (s ** 2 + tau2)
        return w, np.sum(w * b) / np.sum(w)

    def objective(log_tau2):
        w, mu = weights(np.exp(log_tau2))
        return 0.5 * (np.sum(np.log(1 / w)) + np.log(np.sum(w)) + np.sum(w * (b - mu) ** 2))
    tau2 = np.exp(minimize_scalar(objective, bounds=(-20, 2), method="bounded").x)
    mu = weights(tau2)[1]
    return mu + tau2 / (tau2 + s ** 2) * (b - mu)


def pass_probabilities(beta, SE_H, SE_m, delta, k=1.0, offset=0.0, side=None, z=Z_DEFAULT, z_direction=Z_DEFAULT, points=4001):
    """Pass probability of every rule for each contrast, SE_m > 0. side is the prespecified direction (+1 or -1)
    of each contrast; None takes the sign of the observed b_H. It governs D, TD, TD2 and TND; D2 and TND2 take the sign
    of b_H. z_direction is 1.645 (the default) or 1.644854."""
    check_z_direction(z_direction)
    beta, SE_H, SE_m = (np.atleast_1d(x) for x in np.broadcast_arrays(*(np.asarray(x, dtype=float) for x in (beta, SE_H, SE_m))))
    b = beta + SE_H * norm.ppf((np.arange(points) + 0.5) / points)[:, None]
    up = b > 0 if side is None else np.broadcast_to(np.asarray(side) > 0, b.shape)
    w = np.maximum(delta - z * np.hypot(SE_H, SE_m), 0)
    fails = np.abs(b) + z * SE_H >= delta
    F = lambda x: norm.cdf((x - k * beta - offset) / SE_m)
    lo, hi = F(b - w), F(b + w)

    def beyond(c, up):
        """Probability of T with m past c standard errors on the stated side, and of that condition alone."""
        cp, cm = F(c * SE_m), F(-c * SE_m)
        return np.where(up, np.maximum(hi - np.maximum(lo, cp), 0), np.maximum(np.minimum(hi, cm) - lo, 0)), np.where(up, 1 - cp, cm)
    two_sided = critical_value(0.95)
    (td, d), (td2, _), (td2_h, d2) = beyond(z_direction, up), beyond(two_sided, up), beyond(two_sided, b > 0)
    return {r: x.mean(0) for r, x in zip(RULES, (hi - lo, (hi - lo) * fails, td, td * fails, td2, d, d2, td2_h * fails))}


def state_rates(states, beta, SE_H, SE_m, delta, **kw):
    """states with the pass probability of every rule added, each averaged over the contrasts. states has the
    column k and optionally offset; kw goes to pass_probabilities."""
    offset = states["offset"] if "offset" in states else np.zeros(len(states))
    p = [{r: x.mean() for r, x in pass_probabilities(beta, SE_H, SE_m, delta, k, c, **kw).items()} for k, c in zip(states["k"], offset)]
    return states.reset_index(drop=True).join(pd.DataFrame(p))


def error_rates(states, rules=None):
    """False acceptances and misses per 1,000 decisions of each rule of the menu, one row per rule. states has one row
    per state with probability, acceptable (1 or 0) and one column of pass probabilities per rule, named as in RULES.
    rules is the menu: names from RULES (each with a column in states) and "accept all", "accept none". By default
    the menu is every rule with a column, then both trivial rules."""
    q, good = states["probability"].to_numpy(float), states["acceptable"].to_numpy(float)
    menu = [r for r in RULES if r in states] + list(TRIVIAL) if rules is None else list(rules)
    rates = {r: np.full(len(states), TRIVIAL[r]) if r in TRIVIAL else states[r].to_numpy(float) for r in menu}
    return pd.DataFrame({"rule": menu, "false_acceptances": [1000 * (q * (1 - good) * p).sum() for p in rates.values()],
                         "misses": [1000 * (q * good * (1 - p)).sum() for p in rates.values()]})


def expected_loss(states, cost_ratio, rules=None):
    """Loss table, one row per rule of the menu (see error_rates; rules=None takes every rule with a column in states
    and both trivial rules). cost_ratio is one number or several.
    Columns: false_acceptances and misses per 1,000 decisions, then for each cost ratio the loss and whether it is
    the lowest of the menu; rules tied for the lowest loss are all marked."""
    out = error_rates(states, rules)
    loss = {c: c * out["false_acceptances"] + out["misses"] for c in np.atleast_1d(cost_ratio)}
    added = {f"{name}_{c:g}": x for c, v in loss.items() for name, x in (("loss", v), ("lowest", v <= v.min() + 1e-9))}
    return pd.concat([out, pd.DataFrame(added)], axis=1)


def switch_points(states, rules=None):
    """Cost ratios at which the rule with the lowest loss changes, over the menu (see error_rates). The loss of a rule
    is a straight line, cost_ratio * false_acceptances + misses, so the points are the breaks of the lower envelope of
    these lines. One row per segment: cost_ratio is where the rule in column rule becomes the lowest (0 for the first
    segment), up to the next row; a rule that is lowest only at a single ratio is not listed."""
    lines = error_rates(states, rules).set_index("rule")
    now = lines.sort_values(["misses", "false_acceptances"]).index[0]
    out, at = [(0.0, now)], 0.0
    while True:
        a = lines.loc[now]
        flatter = lines[lines["false_acceptances"] < a["false_acceptances"]]
        if flatter.empty:
            break
        cross = (flatter["misses"] - a["misses"]) / (a["false_acceptances"] - flatter["false_acceptances"])
        cross = cross[cross > at + 1e-12]
        if cross.empty:
            break
        at = float(cross.min())
        now = flatter.loc[cross.index[np.isclose(cross, at, rtol=0, atol=1e-12)]].sort_values("false_acceptances").index[0]
        out.append((at, now))
    return pd.DataFrame(out, columns=["cost_ratio", "rule"])


def human_sample_size(rule, effect, delta, ratio, power=0.80, k=1.0, offset=0.0, side=None, z=Z_DEFAULT, max_n=1_000_000, z_direction=Z_DEFAULT):
    """Respondents per arm of a two-arm human benchmark (equal arms, unit variance, SE_H = sqrt(2 / n)) at which the
    rule passes with the given power, for a true human effect and a simulation with mean k * effect + offset and
    SE_m = ratio * SE_H, independent of the benchmark.

    n: smallest such size, None when no size up to max_n reaches the power. holds_to: the last size of the run
    that starts at n, None when the power holds up to max_n. A rule that needs the zero reference to fail can lose its
    power again as the benchmark grows. highest_power and n_at_highest describe the best size examined."""
    def at(n):
        se = np.sqrt(2 / np.atleast_1d(n))
        return pass_probabilities(np.full(len(se), float(effect)), se, ratio * se, delta, k, offset, side, z, z_direction)[rule]

    def crossing(a, b, reached):
        """Last size of (a, b) on the side of a, where at(a) >= power equals reached and at(b) >= power does not."""
        while b - a > 1:
            c = (a + b) // 2
            a, b = (c, b) if (at(c)[0] >= power) == reached else (a, c)
        return a
    grid = np.unique(np.geomspace(2, max_n, 400).round().astype(int))
    p = at(grid)
    i = int(p.argmax())
    fine = np.unique(np.linspace(grid[max(i - 1, 0)], grid[min(i + 1, len(grid) - 1)], 200).round().astype(int))
    grid, j = np.unique(np.r_[grid, fine], return_index=True)
    p = np.r_[p, at(fine)][j]
    best = {"highest_power": float(p.max()), "n_at_highest": int(grid[p.argmax()])}
    hit = np.flatnonzero(p >= power)
    if not len(hit):
        return {"n": None, "holds_to": None} | best
    i = hit[0]
    n = int(grid[0]) if i == 0 else crossing(int(grid[i - 1]), int(grid[i]), False) + 1
    later = np.flatnonzero(p[i:] < power)
    return {"n": n, "holds_to": crossing(int(grid[i + later[0] - 1]), int(grid[i + later[0]]), True) if len(later) else None} | best
