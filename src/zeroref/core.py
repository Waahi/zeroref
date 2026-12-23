"""Zero-reference checks for equivalence validation of a simulated treatment effect.

A benchmark gives a human estimate b_H with standard error SE_H, in any units. A simulation is
declared equivalent at margin delta when the 90 percent interval of its difference from the human
estimate lies strictly inside (-delta, delta). A zero reference, a simulation whose effect is fixed
at zero, takes the same test, and its verdict depends on the human study alone:

    T0 = |b_H| + z * SE_H           zero-reference threshold, passes when T0 < delta
    L  = SE_H * min over r >= 0 of t_q(nu_H (1 + r^2)^2) sqrt(1 + r^2)
                                    lower bound on the margins an independent simulation can pass
                                    (z * SE_H when nu_H is infinite)

with z the critical value of the interval. The default, for the 90 percent interval and for the one-sided 5 percent
tests alike, is Z_DEFAULT = 1.645, the usual rounding of the 95th percentile of the standard normal distribution;
critical_value(level) gives the exact quantile of any level (1.644854 at 90 percent).

Every function that depends on how the two estimates were sampled takes a design:

    "independent"  separate samples, SE_E^2 = SE_H^2 + SE_m^2. The bound L, the zones and the
                   probabilities for a nonresponsive simulation apply.
    "joint"        the same respondents, SE_E^2 = SE_H^2 + SE_m^2 - 2 Cov. The threshold T0 applies.
                   An equivalence decision needs SE_E, or SE_m with the covariance; without them it is
                   unresolved.

The zero reference is a diagnostic of what the human benchmark can separate. Whether it passes or fails,
a claim that the model responds needs the model's own direction test, and a claim that the intervention
content matters needs a matched control (module arms).

Degrees of freedom (dof, or --df on the command line). z is the normal quantile of the interval level.
With dof = (nu_H, nu_2) the quantiles of Student's t at the same level replace it:
    zero-reference threshold and lower bound   b_H / SE_H,            nu_H
    equivalence, independent design            (m - b_H) / SE_E,      joint variance SE_H^2 + SE_m^2 with
                                               (SE_H^2 + SE_m^2)^2 / (SE_H^4 / nu_H + SE_m^4 / nu_m), nu_m = nu_2
    equivalence, joint design                  (m - b_H) / SE_E,      nu_2, the degrees of freedom of SE_E
    direction test                             m / SE_m,              nu_2
    expected count and its upper bounds        m = SE_m * t(nu_m) with SE_m at its observed value, in place of
                                               m ~ N(0, SE_m^2)
One number stands for both, and inf leaves a part at the normal quantile. The quantity L is a lower bound on
the margins an independent simulation can pass, whatever its standard error SE_m and degrees of freedom nu_2:
the half-width of its difference interval is t_q(nu_E) sqrt(SE_H^2 + SE_m^2), with t_q the t quantile at the level
of z. With r = SE_m / SE_H, nu_E is at most nu_H (1 + r^2)^2 for every nu_2, with equality at nu_2 = inf, so the
half-width is at least SE_H t_q(nu_H (1 + r^2)^2) sqrt(1 + r^2). L is the minimum of this over r >= 0. For infinite
nu_H it is z * SE_H. For finite nu_H the minimum lies at r = 0, where L = t_q(nu_H) * SE_H, when nu_H is above a limit
that depends on the level (about 4.5 at 90 percent); below it the minimum lies at r > 0 and L is smaller. A simulation
with many degrees of freedom can then pass at a margin below t_q(nu_H) * SE_H. dof_coverage gives the simulated coverage. The
expected count is approximate with few degrees of freedom: over four settings of examples/df_coverage.py the average
computed pass probability was 0.6 to 1.3 times the simulated one at nu_m = 5 and 0.8 to 1.1 times at nu_m = 30.

Reference-group SD (column n0, respondents in the human reference group). Effects in reference-group SD units
treat that SD as known. The sensitivity columns add its sampling error:
    difference        SE_E^2 + (m - b_H)^2 / [2 (n0 - 1)]
    zero reference    SE_H^2 + b_H^2 / [2 (n0 - 1)]
for approximately normal outcomes, a mean and an SD that are independent, and one common denominator.
"""
from __future__ import annotations

from math import ceil, floor

import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from scipy.stats import multivariate_normal, norm, t

INFEASIBLE = "infeasible"
SELECTIVE = "selective"
ZERO_PASSING = "zero_passing"
ZERO_FAILING = "zero_failing"
DESIGNS = ("independent", "joint")
DIRECTIONS = ("prespecified", "observed")


def critical_value(level=0.90):
    """Normal quantile z of a two-sided interval with the given confidence level."""
    return float(norm.ppf(0.5 + level / 2))


Z_DEFAULT = 1.645              # critical value of every function and command that is not given another one
Z_EXACT = critical_value()     # 1.644854, the quantile without rounding
Z_DIRECTION = (Z_DEFAULT, Z_EXACT)


def check_z_direction(z_direction):
    """The critical value of the one-sided direction test is 1.645 or the exact quantile 1.644854, so
    that the test has the 5 percent level it is reported at."""
    if z_direction not in Z_DIRECTION:
        raise ValueError(f"z_direction must be 1.645 or 1.644854, got {z_direction!r}")


def split_dof(dof):
    """(nu_H, nu_2) from None, one number for both, or a pair."""
    return np.broadcast_to(np.inf if dof is None else np.asarray(dof, dtype=float), 2)


def critical(z, dof):
    """Quantile of Student's t at the level of the normal quantile z; z itself for infinite degrees of freedom."""
    dof = np.asarray(dof, dtype=float)
    return np.where(np.isinf(dof), z, t.ppf(norm.cdf(z), dof))


def difference_dof(SE_H, design, SE_m=None, dof=None):
    """Degrees of freedom of SE_E: nu_2 under a joint design, the effective number of two independent variance
    estimates otherwise (infinite where both standard errors are 0)."""
    nu_H, nu_2 = split_dof(dof)
    if design == "joint":
        return nu_2
    a, b = np.asarray(SE_H, dtype=float) ** 2, np.asarray(SE_m, dtype=float) ** 2
    q = a ** 2 / nu_H + b ** 2 / nu_2
    return np.where(q > 0, (a + b) ** 2 / np.where(q > 0, q, 1.0), np.inf)


def below(x, margin):
    """Strict x < margin, with differences under 1e-12 counted as equality, so that a threshold entered in
    decimals stays outside the margin it equals. False where x is missing."""
    return np.round(np.asarray(margin, dtype=float) - x, 12) > 0


def above(x):
    """Smallest integer strictly greater than x, under the same reading of equality."""
    return floor(round(x, 9)) + 1


def check_design(design):
    if design not in DESIGNS:
        raise ValueError(f"design must be one of {DESIGNS}, got {design!r}")


def independent_only(design, what):
    check_design(design)
    if design != "independent":
        raise ValueError(f"{what} applies to independent estimates only")


# ------------------------------------------------------------------------------- human data alone

def threshold(b_H, SE_H, z=Z_DEFAULT, dof=None):
    """Zero-reference threshold: the larger absolute endpoint of the human estimate's interval."""
    return np.abs(b_H) + critical(z, split_dof(dof)[0]) * np.asarray(SE_H)


def bound_factor(z, nu_H):
    """min over r >= 0 of t_q(nu_H (1 + r^2)^2) sqrt(1 + r^2): the factor of SE_H in the exact infimum of the
    half-width of the difference interval over every SE_m and every nu_2. The function of r has one local minimum."""
    nu_H = float(nu_H)
    if np.isinf(nu_H):
        return float(z)
    half = lambda r: float(critical(z, nu_H * (1 + r * r) ** 2) * np.sqrt(1 + r * r))
    grid = np.r_[0.0, np.geomspace(1e-3, 1e3, 2001)]
    i = int(np.argmin([half(r) for r in grid]))
    refined = minimize_scalar(half, bounds=(grid[max(i - 1, 0)], grid[min(i + 1, len(grid) - 1)]), method="bounded", options={"xatol": 1e-13})
    return min(half(0.0), float(refined.fun))


def lower_bound(SE_H, design, z=Z_DEFAULT, dof=None):
    """Lower bound on the margins an independent simulation can pass. It is the infimum of the half-width of the
    interval of the difference over every standard error SE_m and degrees of freedom nu_2 of the simulated estimate,
    so it holds whatever the model side is: SE_H * bound_factor(z, nu_H). With nu_H infinite it is z * SE_H; only
    the degrees of freedom of the human estimate enter."""
    independent_only(design, "the lower bound")
    return bound_factor(z, split_dof(dof)[0]) * np.asarray(SE_H)


def half_width(SE_H, SE_m, z=Z_DEFAULT, dof=None):
    """Half-width of the interval of the difference between independent estimates. A simulation with standard
    error SE_m can pass at delta when this is below delta."""
    return critical(z, difference_dof(SE_H, "independent", SE_m, dof)) * np.hypot(SE_H, SE_m)


def classify(b_H, SE_H, delta, design, z=Z_DEFAULT, dof=None):
    """Assign each contrast to a zone at margin delta.

    Independent design, in the order of an increasing margin:
      infeasible    delta <= L: no independent simulation can pass, whatever its standard error and degrees of freedom.
      selective     L < delta <= T0: some combination of model-side standard error and degrees of freedom gives a
                    half-width below delta, and the zero reference fails. Whether a given model can pass is read from
                    its actual half-width (half_width, column feasible_at_SE_m): with few degrees of freedom, a more
                    precise model does not always narrow the interval.
      zero_passing  T0 < delta: the zero reference passes.
    Joint design: zero_passing or zero_failing.
    """
    check_design(design)
    t0 = threshold(b_H, SE_H, z, dof)
    zone = np.full(np.shape(t0), SELECTIVE if design == "independent" else ZERO_FAILING, dtype=object)
    if design == "independent":
        zone[~below(lower_bound(SE_H, design, z, dof), delta)] = INFEASIBLE
    zone[below(t0, delta)] = ZERO_PASSING
    return zone


# ------------------------------------------------------------------------------- planned precision

def nonresponsive_pass_probability(b_H, SE_H, SE_m, delta, design, z=Z_DEFAULT, dof=None):
    """Probability that a simulation with true effect zero and standard error SE_m passes equivalence
    at delta, given the observed human estimate. Its estimate is drawn from N(0, SE_m^2), or from
    SE_m * t(nu_m) with degrees of freedom, and passes when |m - b_H| < w with w = delta - half_width;
    for w <= 0 the probability is 0. At SE_m = 0 it is the zero reference, which passes or fails with
    certainty. NaN where SE_m is missing."""
    independent_only(design, "the pass probability of a nonresponsive simulation")
    b = np.abs(np.asarray(b_H, dtype=float))
    se_m = np.asarray(SE_m, dtype=float)
    nu = split_dof(dof)[1]
    F = norm.cdf if np.isinf(nu) else t(nu).cdf
    w = delta - half_width(SE_H, se_m, z, dof)
    s = np.where(se_m > 0, se_m, 1.0)
    p = np.where(se_m > 0, F((b + w) / s) - F((b - w) / s), below(threshold(b, SE_H, z, dof), delta).astype(float))
    return np.where(np.isnan(se_m), np.nan, np.where(below(-w, 0), p, 0.0))


def p0(b_H, SE_H, SE_m, delta, design, z=Z_DEFAULT, dof=None):
    """P0: probability of the joint event that such a simulation passes and the zero reference fails. It is 0
    where the zero reference passes; it is not the pass probability conditional on that failure."""
    return nonresponsive_pass_probability(b_H, SE_H, SE_m, delta, design, z, dof) * ~below(threshold(b_H, SE_H, z, dof), delta)


def delta_05(b_H, SE_H, SE_m, design, z=Z_DEFAULT, dof=None, z_direction=Z_DEFAULT):
    """Margin |b_H| + z * SE_E - c * SE_m, with c the critical value z_direction of the one-sided 5 percent direction test
    (1.645 by default, 1.644854 as the other choice, or the t counterpart). At every margin up to it, a pass implies that the simulated effect itself
    differs from zero in the observed human direction by that test, and P0 is at most .05.

    Domain: independent estimates, SE_m > 0, b_H other than 0, and margins delta <= T0(z), where the zero
    reference fails. For margins above T0 P0 is 0 by definition. For z <= c the value never exceeds T0. For z > c
    (an interval level above 90 percent) it can exceed T0, and the domain ends at T0. Where |b_H| <= c * SE_m no
    simulation with this SE_m can pass at a margin up to the value. z belongs to the equivalence interval; the
    test keeps its 5 percent level. NaN where SE_m is missing or 0, and where b_H is 0. delta_05_status reads a margin against it."""
    independent_only(design, "delta_05")
    check_z_direction(z_direction)
    SE_m, b_H = np.asarray(SE_m, dtype=float), np.asarray(b_H, dtype=float)
    return np.where((SE_m > 0) & (b_H != 0), np.abs(b_H) + half_width(SE_H, SE_m, z, dof) - critical(z_direction, split_dof(dof)[1]) * SE_m, np.nan)


def delta_05_status(b_H, SE_H, SE_m, delta, design, z=Z_DEFAULT, dof=None, z_direction=Z_DEFAULT):
    """Position of the margin delta in the domain of delta_05: "applies", "margin above delta_05",
    "zero reference passes" (delta > T0), or "undefined" (b_H = 0, SE_m missing or 0)."""
    d = delta_05(b_H, SE_H, SE_m, design, z, dof, z_direction)
    out = np.where(below(d, delta), "margin above delta_05", "applies").astype(object)
    out[below(threshold(b_H, SE_H, z, dof), delta)] = "zero reference passes"
    out[np.isnan(d) | (np.asarray(b_H) == 0)] = "undefined"
    return out


def poisson_binomial_pmf(p):
    """Probability mass function of the number of successes among independent Bernoulli(p_i)."""
    pmf = np.array([1.0])
    for pi in np.asarray(p, dtype=float):
        pmf = np.convolve(pmf, [1 - pi, pi])
    return pmf


def expected_zero_failing_passes(b_H, SE_H, SE_m, delta, design, z=Z_DEFAULT, alpha=0.05, dof=None):
    """Passes on zero-failing contrasts expected from a nonresponsive simulation.

    The expectation is the sum of P0 and holds under any dependence among contrasts. The upper bound
    is the smallest k whose cumulative Poisson-binomial probability is at least 1 - alpha, and
    assumes independent contrasts; module bounds gives bounds for dependent contrasts."""
    p = p0(b_H, SE_H, SE_m, delta, design, z, dof)
    upper = int(np.searchsorted(np.cumsum(poisson_binomial_pmf(p)), 1 - alpha - 1e-12))
    return {"expected": float(p.sum()), "upper": upper, "probabilities": p}


def sample_size(delta, ratio=0.0, power=0.80, z=Z_DEFAULT):
    """Respondents per arm of a two-arm benchmark with equal arms and unit variance, SE_H = sqrt(2 / n),
    for a simulation that is independent of the benchmark.

    floor: smallest n at which the lower bound of the benchmark, z * SE_H, is below delta.
    floor_at_ratio: smallest n at which a simulation with SE_m = ratio * SE_H can pass at delta.
    power: n at which equivalence passes with the given power when the simulated and human effects are
    equal and SE_m = ratio * SE_H."""
    return {"floor": above(2 * (z / delta) ** 2),
            "floor_at_ratio": above(2 * (1 + ratio ** 2) * (z / delta) ** 2),
            "power": ceil(2 * (1 + ratio ** 2) * (z + norm.ppf((1 + power) / 2)) ** 2 / delta ** 2)}


# ------------------------------------------------------------------------------- simulated estimates

def difference_se(SE_H, design, SE_m=None, cov=None, SE_E=None):
    """Standard error of the simulated-minus-human difference. A joint design takes, for each contrast,
    SE_E where it is given and otherwise SE_m with the covariance; a contrast with neither gets NaN."""
    check_design(design)
    if design == "independent":
        return np.hypot(SE_H, SE_m)
    if SE_m is None or cov is None:
        if SE_E is not None:
            return np.asarray(SE_E, dtype=float)
        raise ValueError("a joint design needs SE_E, or SE_m with the covariance, for an equivalence decision")
    SE_H, SE_m, cov = (np.asarray(x, dtype=float) for x in (SE_H, SE_m, cov))
    if np.any(np.abs(cov) > SE_H * SE_m * (1 + 1e-12)):
        raise ValueError("a covariance exceeds SE_H * SE_m in absolute value")
    from_cov = np.sqrt(np.maximum(SE_H ** 2 + SE_m ** 2 - 2 * cov, 0.0))
    return from_cov if SE_E is None else np.where(np.isnan(SE_E), from_cov, SE_E)


def simulation_threshold(b_H, SE_H, m, design, SE_m=None, cov=None, SE_E=None, z=Z_DEFAULT, dof=None):
    """Threshold of a simulated estimate m: |m - b_H| + z * SE_E. The simulation passes at margin
    delta when it is below delta."""
    se = difference_se(SE_H, design, SE_m, cov, SE_E)
    return np.abs(np.asarray(m) - np.asarray(b_H)) + critical(z, difference_dof(SE_H, design, SE_m, dof)) * se


def direction_test(side, m, SE_m, source, design, dof=None, z_direction=Z_DEFAULT):
    """One-sided 5 percent test that the simulated effect differs from zero towards side, at the critical value
    z_direction (1.645 by default, 1.644854 as the other choice).

    source states where the side comes from, and with it what a false pass means:
      "prespecified"  side is fixed before either estimate is seen (+1 or -1). Without a response the test passes
                      at 5 percent, whatever the correlation between the simulated and the human error.
      "observed"      side is the sign of the human estimate b_H. The 5 percent holds for independent errors only.
                      With a true human effect of zero and correlated errors it rises to the value of
                      observed_direction_error, and using the covariance in SE_E leaves that inflation in place.
                      The joint design is therefore refused; same_sign_test is the two-sided alternative.
    Returns "supported", "not supported", "undetermined" (side 0) or "unresolved" (a missing value, or SE_m = 0)."""
    if source not in DIRECTIONS:
        raise ValueError(f"source must be one of {DIRECTIONS}, got {source!r}")
    check_design(design)
    check_z_direction(z_direction)
    if source == "observed":
        independent_only(design, "the one-sided test in the observed human direction")
    return verdict(side, m, SE_m, critical(z_direction, split_dof(dof)[1]))


def same_sign_test(b_H, m, SE_m, dof=None):
    """Two-sided 5 percent test of the simulated effect, followed by a check that its sign equals that of b_H.
    Without a response it passes at 2.5 percent for independent errors and at 5 percent at most for any
    correlation. Returns the words of direction_test."""
    return verdict(b_H, m, SE_m, critical(critical_value(0.95), split_dof(dof)[1]))


def verdict(side, m, SE_m, c):
    side, m, SE_m = np.broadcast_arrays(*(np.asarray(x, dtype=float) for x in (side, m, SE_m)))
    out = np.where(m * np.sign(side) > c * SE_m, "supported", "not supported").astype(object)
    out[np.isnan(side) | np.isnan(m) | ~(SE_m > 0)] = "unresolved"
    out[side == 0] = "undetermined"
    return out


def observed_direction_error(correlation, z=Z_DEFAULT):
    """Probability that a simulation without a response passes the direction test at critical value z towards the
    observed sign of b_H, when the true human effect is zero and the two errors have this correlation."""
    return float(2 * multivariate_normal.cdf([0, -z], cov=[[1, correlation], [correlation, 1]]))


def own_direction(b_H, m, SE_m, design, dof=None, z_direction=Z_DEFAULT):
    """The observed-direction test as numbers: 1.0 supported, 0.0 not supported, NaN where direction_test returns
    undetermined (b_H = 0) or unresolved. It needs independent estimates."""
    v = direction_test(b_H, m, SE_m, "observed", design, dof, z_direction)
    return np.where(v == "supported", 1.0, np.where(v == "not supported", 0.0, np.nan))


def ratio(numerator, denominator):
    """A ratio of two counts or rates: NaN for 0/0 (not estimable), inf for a positive number over 0."""
    if denominator == 0:
        return np.nan if numerator == 0 else np.inf
    return numerator / denominator


def columns(df, *names):
    """Keyword arguments for the columns of df that exist."""
    return {n: df[n] for n in names if n in df}


def decides(df, design):
    """Whether the columns of df support an equivalence decision under the design."""
    return "m" in df and ("SE_m" in df if design == "independent" else "SE_E" in df or {"SE_m", "cov"} <= set(df))


def flag(condition, known):
    """1.0 or 0.0 where the inputs are known, NaN elsewhere."""
    return np.where(known, np.asarray(condition, dtype=float), np.nan)


def contrast_table(df, delta, design, z=Z_DEFAULT, dof=None, direction="observed", z_direction=Z_DEFAULT):
    """One row per contrast with every quantity that the columns of df and the design support. The contrasts
    behind the observed and expected counts of summarize are those with a value in equivalent.

    decision is "equivalent", "not equivalent" or "unresolved" (the standard error of the difference cannot be
    computed). direction states the source of the side of the direction test; "prespecified" reads the column
    direction (+1 or -1). Under a joint design with the observed direction the test is the two-sided one with a
    check of the sign. z_direction is the critical value of the one-sided direction test and of delta_05. Column n0 adds the reference-group SD sensitivity (names ending in _ref_sd)."""
    out = df[[c for c in ("contrast_id", "b_H", "SE_H", "SE_m", "m") if c in df]].copy()
    independent = design == "independent"
    b, se = df["b_H"], df["SE_H"]
    out["T0"] = threshold(b, se, z, dof)
    if independent:
        out["lower_bound"] = lower_bound(se, design, z, dof)
    out["zone"] = classify(b, se, delta, design, z, dof)
    if independent and "SE_m" in df:
        a = b, se, df["SE_m"]
        out["nonresponsive_pass_probability"] = nonresponsive_pass_probability(*a, delta, design, z, dof)
        out["P0"] = p0(*a, delta, design, z, dof)
        out["delta_05"] = delta_05(*a, design, z, dof, z_direction)
    decided = decides(df, design)
    if decided:
        out["simulation_threshold"] = simulation_threshold(b, se, df["m"], design, z=z, dof=dof, **columns(df, "SE_m", "cov", "SE_E"))
        known = out["simulation_threshold"].notna()
        out["equivalent"] = flag(below(out["simulation_threshold"], delta), known)
        if independent and direction == "observed":
            out["own_direction"] = own_direction(b, df["m"], df["SE_m"], design, dof, z_direction)
    if "m" in df:
        out["decision"] = np.where(known, np.where(out["equivalent"] == 1, "equivalent", "not equivalent"), "unresolved") if decided else "unresolved"
    if {"m", "SE_m"} <= set(df):
        out["direction_source"] = direction
        if direction == "prespecified":
            out["direction_test"] = direction_test(df["direction"], df["m"], df["SE_m"], direction, design, dof, z_direction)
        else:
            out["direction_test"] = (direction_test(b, df["m"], df["SE_m"], direction, design, dof, z_direction) if independent
                                     else same_sign_test(b, df["m"], df["SE_m"], dof))
    if independent:
        out["human_side_feasible"] = below(out["lower_bound"], delta).astype(float)
        if "SE_m" in df:
            out["feasible_at_SE_m"] = flag(below(half_width(se, df["SE_m"], z, dof), delta), df["SE_m"].notna())
            out["delta_05_status"] = delta_05_status(*a, delta, design, z, dof, z_direction)
    if "n0" in df:
        extra = 1 / (2 * (df["n0"] - 1))
        out["T0_ref_sd"] = threshold(b, np.sqrt(se ** 2 + b ** 2 * extra), z, dof)
        out["zero_passing_ref_sd"] = flag(below(out["T0_ref_sd"], delta), df["n0"].notna())
        if decided:
            e = (df["m"] - b).abs()
            width = out["simulation_threshold"] - e  # critical value times SE_E
            c = critical(z, difference_dof(se, design, df.get("SE_m"), dof))
            out["simulation_threshold_ref_sd"] = e + np.sqrt(width ** 2 + c ** 2 * e ** 2 * extra)
            out["equivalent_ref_sd"] = flag(below(out["simulation_threshold_ref_sd"], delta), out["simulation_threshold_ref_sd"].notna())
    return out


def summarize(df, delta, design, z=Z_DEFAULT, dof=None):
    """Counts at margin delta: zones; with planned or observed SE_m the passes expected from a
    nonresponsive simulation (independent design); with simulated estimates the four cells and the number
    of contrasts whose threshold cannot be computed (undecided). Observed and expected passes then cover
    the same contrasts, those with an estimate; before the simulation the expectation covers every
    contrast with a planned SE_m. When m is given without the inputs of SE_E every contrast is undecided."""
    zone = classify(df["b_H"], df["SE_H"], delta, design, z, dof)
    zero = zone == ZERO_PASSING
    out = {"n": len(df), ZERO_PASSING: int(zero.sum()), ZERO_FAILING: int((~zero).sum())}
    if design == "independent":
        out.update({INFEASIBLE: int(np.sum(zone == INFEASIBLE)), SELECTIVE: int(np.sum(zone == SELECTIVE))})
        if "SE_m" in df:
            d = with_precision(df)
            e = expected_zero_failing_passes(d["b_H"], d["SE_H"], d["SE_m"], delta, design, z, dof=dof)
            out.update(expected=e["expected"], upper=e["upper"])
    if decides(df, design):
        sim_threshold = np.asarray(simulation_threshold(df["b_H"], df["SE_H"], df["m"], design, z=z, dof=dof, **columns(df, "SE_m", "cov", "SE_E")))
        known, sim = ~np.isnan(sim_threshold), below(sim_threshold, delta)
        out.update(undecided=int((~known).sum()), simulation_passes=int(sim.sum()), shared=int((zero & sim).sum()), zero_failing_passes=int((~zero & sim).sum()),
                   zero_reference_only=int((zero & ~sim & known).sum()), neither=int((~zero & ~sim & known).sum()))
        out["shared_fraction"] = ratio(out["shared"], out["simulation_passes"])
        if "expected" in out:
            out["observed_to_expected"] = ratio(out["zero_failing_passes"], out["expected"])
    elif "m" in df:
        out["undecided"] = len(df)
    return out


def with_precision(df):
    """The contrasts that expected counts cover: those with SE_m and, once estimates are given, with m."""
    return df[df[["SE_m", "m"] if "m" in df else ["SE_m"]].notna().all(axis=1)]


def dof_coverage(dof, se_ratio=1.0, design="independent", level=0.90, reps=100_000, seed=1):
    """Simulated coverage of the interval of the difference when both true effects are equal. The two variances
    are drawn as scaled chi-square variables with the given degrees of freedom, SE_m / SE_H = se_ratio in
    truth (under a joint design one variance, SE_E, with nu_2). Returns the coverage with the t quantile, with
    the normal quantile, and the Monte Carlo standard error."""
    rng = np.random.default_rng(seed)
    nu_H, nu_2 = split_dof(dof)
    draw = lambda nu: np.ones(reps) if np.isinf(nu) else np.sqrt(rng.chisquare(nu, reps) / nu)
    if design == "joint":
        se, df_E, true = draw(nu_2), nu_2, 1.0
    else:
        a, b = draw(nu_H), se_ratio * draw(nu_2)
        se, df_E, true = np.hypot(a, b), difference_dof(a, design, b, dof), np.hypot(1, se_ratio)
    x, z = np.abs(rng.standard_normal(reps)) * true, critical_value(level)
    out = {"t": float(np.mean(x < critical(z, df_E) * se)), "normal": float(np.mean(x < z * se))}
    return out | {"mc_se": float(np.sqrt(level * (1 - level) / reps))}


# ------------------------------------------------------------------------------- resampling and report

EXPERIMENT_ORDERS = ("sorted", "appearance")


def experiment_numbers(labels, order="sorted"):
    """Number of the experiment of every row, 0 to S - 1. Random signs and resamples are assigned to these numbers. With
    "sorted" the numbers follow the sorted experiment labels, so a result does not depend on the order of the rows;
    with "appearance" they follow the first appearance of each label in the table."""
    check_order(order)
    return pd.factorize(labels, sort=order == "sorted")[0]


def check_order(order):
    if order not in EXPERIMENT_ORDERS:
        raise ValueError(f"experiment_order must be one of {EXPERIMENT_ORDERS}, got {order!r}")


def cluster_bootstrap(data, statistic, cluster, n_boot=2000, seed=None, rng=None, ci=0.95, experiment_order="sorted"):
    """Percentile intervals from resampling clusters with replacement.

    statistic maps a DataFrame to a dict of named numbers; cluster names the column that holds the
    cluster identifier. experiment_order numbers the clusters for the draws (see experiment_numbers). Pass rng (a numpy
    Generator) to continue an existing stream, otherwise seed creates one. Returns a DataFrame
    with the estimate on the full data and the lower and upper interval ends.
    """
    if data[cluster].isna().any():
        raise ValueError(f"column {cluster!r} has rows without a cluster")
    rng = rng if rng is not None else np.random.default_rng(seed)
    check_order(experiment_order)
    groups = {c: g for c, g in data.groupby(cluster, sort=experiment_order == "sorted")}
    ids = np.array(list(groups))
    point = statistic(data)
    draws = pd.DataFrame(
        [statistic(pd.concat([groups[c] for c in rng.choice(ids, size=len(ids), replace=True)],
                             ignore_index=True)) for _ in range(n_boot)]
    )
    q = [100 * (1 - ci) / 2, 100 * (1 + ci) / 2]
    lo, hi = np.nanpercentile(draws, q, axis=0)
    return pd.DataFrame({"estimate": pd.Series(point), "low": lo, "high": hi}, index=draws.columns)


def show_ratio(x):
    return "not estimable" if np.isnan(x) else "no finite ratio" if np.isinf(x) else f"{x:.2f}"


def report(df, deltas, design, z=Z_DEFAULT, n_boot=2000, seed=None, dof=None, experiment_order="sorted"):
    """Markdown table with one row per margin. The columns follow from the design and from the columns
    of df (contrast_id, b_H, SE_H; optionally SE_m, m, cov, SE_E, cluster). n_boot, seed and experiment_order belong to
    the interval of the excess over resampled clusters."""
    check_design(design)
    independent, planned, decided = design == "independent", "SE_m" in df, decides(df, design)
    head = ["Margin", "Contrasts"] + (["Infeasible", "Selective"] if independent else ["Zero reference fails"]) + ["Zero-passing"]
    if independent and planned:
        head += ["Expected nonresponsive passes where the zero reference fails (95% bound)"]
    if decided:
        head += ["Undecided", "Simulation passes", "Shared with the zero reference", "Where the zero reference fails"]
        if independent and "cluster" in df and n_boot > 0:
            head += ["Excess over expected [95% CI]"]
    rows = []
    for delta in np.atleast_1d(deltas):
        s = summarize(df, delta, design, z, dof)
        row = [f"±{delta:g}", s["n"]] + ([s[INFEASIBLE], s[SELECTIVE]] if independent else [s[ZERO_FAILING]]) + [s[ZERO_PASSING]]
        if independent and planned:
            row += [f"{s['expected']:.2f} ({s['upper']})"]
        if decided:
            row += [s["undecided"], s["simulation_passes"], f"{s['shared']} ({show_ratio(s['shared_fraction'])})", s["zero_failing_passes"]]
            if len(head) > len(row):
                def excess(d):
                    q = summarize(d, delta, design, z, dof)
                    return {"excess": q["zero_failing_passes"] - q["expected"]}
                e = cluster_bootstrap(df, excess, "cluster", n_boot, seed, experiment_order=experiment_order).loc["excess"]
                row += [f"{e.estimate:.1f} [{e.low:.1f}, {e.high:.1f}]"]
        rows.append(row)
    lines = [head, ["---"] * len(head)] + rows
    return "\n".join("| " + " | ".join(str(c) for c in r) + " |" for r in lines)
