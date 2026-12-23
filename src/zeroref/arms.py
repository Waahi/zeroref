"""Scale of a simulated arm, and comparison of a real-stimulus arm with a matched-control (sham) arm.

Each arm is a table with one row per contrast, in the raw units of the outcome:
    match_id   identifies the contrast in both arms (required)
    study      experiment of the contrast
    b_H, SE_H  human estimate and standard error
    m, SE_m    simulated estimate and standard error in this arm
    sd_H       SD of the human reference group; effects are divided by it (without it they are read as standardized)
    sd_m       SD of the simulated outcome in this arm, optional
    length     length of the stimulus text, optional, for the match of the two arms
    cov_arms   covariance of the two simulated estimates of a contrast, optional, in either table
The human columns are read from the real-stimulus table.

With m_R, m_C the two arms and b the human effects, all in human reference-group SD units, means taken within an
experiment and then over experiments, and r0(x, b) = mean(x b) / sqrt(mean(x^2) mean(b^2)):
    A = r0(m_R, b) - r0(m_C, b)                          difference in alignment
    D = mean |c_C m_C - b| - mean |c_R m_R - b|          improvement in error after calibration
where c is the slope of b on m through the origin with the scored experiment left out. Correlations and slopes go
through the origin, so neither statistic changes when a contrast is coded the other way round. Both are means of one
value per experiment. The p value is one-sided: the signs of these values are flipped at random by experiment, and
p = (1 + flips with a mean at least the observed one) / (flips + 1). The test assumes that the values of the
experiments are independent and, without an effect, symmetric about 0. The interval resamples experiments with
replacement, refits the slopes, and leaves every copy of the scored experiment out; it is a percentile interval.

A and D compare the real stimuli with this control material. They do not say which property of the stimuli matters, and
they cover the experiments supplied. Match quality is reported beside them, since a control that differs in form
leaves form as an explanation.
"""
import numpy as np
import pandas as pd
from scipy.stats import norm

from .core import difference_se, experiment_numbers

ARM_INPUTS = ("independent", "paired")


# ------------------------------------------------------------------------------- input

def standardize(arm):
    """Copy of an arm with b_H, SE_H, m and SE_m in human reference-group SD units, and sd_ratio = sd_m / sd_H."""
    out = arm.copy()
    if "sd_H" in arm:
        for c in ("b_H", "SE_H", "m", "SE_m"):
            if c in arm:
                out[c] = arm[c] / arm["sd_H"]
        if "cov_arms" in arm:
            out["cov_arms"] = arm["cov_arms"] / arm["sd_H"] ** 2
        if "sd_m" in arm:
            out["sd_ratio"] = arm["sd_m"] / arm["sd_H"]
    return out


def unique_ids(arm, name):
    repeated = arm["match_id"][arm["match_id"].duplicated()].unique()
    if len(repeated):
        raise ValueError(f"{name}: match_id occurs more than once: {', '.join(map(str, repeated[:5]))}")


def match_arms(real, control, length_tolerance=0.02):
    """Join the arms on match_id. Returns the contrasts with an estimate in both arms, in standardized units with
    the suffixes _real and _control, and the quality of the match:
      contrasts in each table and in both, found in one table only, dropped for a missing estimate, experiments;
      with human columns in both tables, the contrasts whose human estimate differs between them;
      with length in both tables, the median and largest relative difference in length and the contrasts beyond
      length_tolerance."""
    unique_ids(real, "real"), unique_ids(control, "control")
    if "sd_H" in real and "sd_H" not in control:
        control = control.merge(real[["match_id", "sd_H"]], on="match_id", how="left")
    r, c = standardize(real), standardize(control)
    both = r.merge(c, on="match_id", suffixes=("_real", "_control"))
    d = pd.DataFrame({"match_id": both["match_id"]})
    for name in ("study", "b_H", "SE_H"):
        d[name] = both[name + "_real" if name + "_real" in both else name]
    for name in ("m", "SE_m", "sd_ratio", "length"):
        for arm in ("_real", "_control"):
            if name + arm in both:
                d[name + arm] = both[name + arm]
    cov = [both[x] for x in ("cov_arms", "cov_arms_real", "cov_arms_control") if x in both]
    if cov:
        d["cov_arms"] = cov[0]
    usable = d[["b_H", "m_real", "m_control"]].notna().all(axis=1)
    q = {"contrasts, real": len(r), "contrasts, control": len(c), "matched": len(d), "real only": len(r) - len(d),
         "control only": len(c) - len(d), "dropped for a missing estimate": int((~usable).sum())}
    d = d[usable].reset_index(drop=True)
    q["used"], q["experiments"] = len(d), int(d["study"].nunique())
    if "b_H_control" in both:
        q["human estimate differs between tables"] = int((~np.isclose(both["b_H_real"], both["b_H_control"], equal_nan=True)).sum())
    if {"length_real", "length_control"} <= set(d):
        diff = (d["length_control"] - d["length_real"]).abs() / d["length_real"]
        q |= {"median relative length difference": float(diff.median()), "largest relative length difference": float(diff.max()),
              f"length difference above {length_tolerance:g}": int((diff > length_tolerance).sum())}
    return d, q


# ------------------------------------------------------------------------------- statistics

def experiment_sums(x, b, study):
    """Per experiment: number of contrasts, sums of x b, x^2 and b^2."""
    S = study.max() + 1
    return tuple(np.bincount(study, v, S) for v in (np.ones(len(b)), x * b, x * x, b * b))


def ratio(a, b):
    """a / b, and 0 where b is 0: an arm whose estimates are all 0 has alignment 0 and slope 0, as in the registered analysis."""
    a, b = np.broadcast_arrays(np.asarray(a, dtype=float), np.asarray(b, dtype=float))
    return np.divide(a, b, out=np.zeros(a.shape), where=b > 0)


def slopes_without(xb, xx, weight=1.0):
    """Slope through the origin for each experiment with all its copies left out; weight counts the copies. The slope is 0
    where the other experiments have no nonzero estimate of the arm. The other experiments are summed directly, as in
    the registered analysis, so that a small positive sum is not cancelled by subtracting from a total."""
    others = 1 - np.eye(np.shape(xb)[-1])
    return ratio((weight * xb) @ others, (weight * xx) @ others)


def alignment(x, b, study):
    """r0(x, b): correlation through the origin, experiments weighted equally. 0 for an arm that is all 0."""
    n, xb, xx, bb = experiment_sums(x, b, study)
    return float(ratio(np.mean(xb / n), np.sqrt(np.mean(xx / n) * np.mean(bb / n))))


def per_experiment(m_real, m_control, b, study):
    """Contributions of the experiments to A and to D, whose means are the two statistics."""
    n = np.bincount(study)
    a, err = 0.0, []
    for sign, x in ((1, m_real), (-1, m_control)):
        _, xb, xx, bb = experiment_sums(x, b, study)
        d = np.mean(xx / n) * np.mean(bb / n)
        a = a + sign * ratio(xb / n, np.sqrt(d))
        err.append(np.bincount(study, np.abs(slopes_without(xb, xx)[study] * x - b)) / n)
    return a, err[1] - err[0]


def sign_flip_p(values, flips=99_999, rng=None):
    """One-sided p values for the columns of values (experiments in rows), from the same sign flips by experiment."""
    values = np.asarray(values, dtype=float).reshape(len(values), -1)
    rng = rng if rng is not None else np.random.default_rng()
    observed, count = values.sum(0), np.ones(values.shape[1])
    for start in range(0, flips, 10_000):
        e = rng.choice([-1.0, 1.0], (min(10_000, flips - start), len(values)))
        count += (e @ values >= observed - 1e-12 * len(values)).sum(0)
    return np.where(np.isnan(observed), np.nan, count / (flips + 1))


def resampled(m_real, m_control, b, study, n_boot=10_000, rng=None):
    """A and D (two columns) for n_boot resamples of experiments, slopes refitted in each."""
    rng = rng if rng is not None else np.random.default_rng()
    S, n = study.max() + 1, np.bincount(study)
    W = rng.multinomial(S, np.full(S, 1 / S), n_boot).astype(float)
    A, D = np.zeros(n_boot), np.zeros(n_boot)
    for sign, x in ((1, m_real), (-1, m_control)):
        _, xb, xx, bb = experiment_sums(x, b, study)
        A += sign * ratio(W @ (xb / n), np.sqrt((W @ (xx / n)) * (W @ (bb / n))))
        for start in range(0, n_boot, 1000):
            w = W[start:start + 1000]
            e = np.abs(slopes_without(xb, xx, w)[:, study] * x - b)
            e = np.stack([e[:, study == s].mean(1) for s in range(S)], 1)
            D[start:start + 1000] -= sign * np.where(w > 0, w * e, 0).sum(1) / S
    return np.column_stack([A, D])


def holm(p):
    """Holm-adjusted p values; missing values stay missing and do not count."""
    p = np.asarray(p, dtype=float)
    out, ok = np.full(len(p), np.nan), np.flatnonzero(~np.isnan(p))
    order = ok[np.argsort(p[ok], kind="stable")]
    out[order] = np.minimum(1, np.maximum.accumulate((len(ok) - np.arange(len(ok))) * p[order])) if len(ok) else []
    return out


# ------------------------------------------------------------------------------- the two commands

def scale(arm):
    """Scale of one arm. Returns a dict of summary numbers and a table with one row per contrast:
    the estimates in SD units, the leave-one-experiment-out slope, and the scaled estimate and standard error. The scaled
    standard error is conditional on the fitted slope. The table can be read by the main command after m_scaled and
    SE_m_scaled are renamed to m and SE_m."""
    unique_ids(arm, "arm")
    d = standardize(arm)
    d = d[d[["b_H", "m"]].notna().all(axis=1)].reset_index(drop=True)
    b, m, study = d["b_H"].to_numpy(float), d["m"].to_numpy(float), experiment_numbers(d["study"])
    n, xb, xx, bb = experiment_sums(m, b, study)
    c = slopes_without(xb, xx)
    by = lambda v: float((np.bincount(study, v) / n).mean())
    out = {"contrasts": len(d), "experiments": len(n), "slope, all experiments": float(ratio(xb.sum(), xx.sum())),
           "slope, experiment left out: lowest": float(c.min()), "slope, experiment left out: median": float(np.median(c)),
           "slope, experiment left out: highest": float(c.max()), "alignment r0": alignment(m, b, study),
           "spread of effects, simulated / human (root mean square)": float(np.sqrt(by(m * m) / by(b * b))) if b.any() else np.nan,
           "mean absolute error": by(np.abs(m - b)), "mean absolute error, scaled": by(np.abs(c[study] * m - b))}
    if "sd_ratio" in d:
        s = d["sd_ratio"]
        out |= {"outcome SD, simulated / human: median": float(s.median()), "outcome SD, simulated / human: lowest": float(s.min()),
                "outcome SD, simulated / human: highest": float(s.max())}
    items = pd.DataFrame({"contrast_id": d["match_id"], "cluster": d["study"], "b_H": b})
    for name in ("SE_H", "SE_m"):
        if name in d:
            items[name] = d[name]
    items["m"], items["slope"], items["m_scaled"] = m, c[study], c[study] * m
    if "SE_m" in d:
        items["SE_m_scaled"] = np.abs(items["slope"]) * d["SE_m"]
    return out, items


def single_contrasts(d, arms="paired"):
    """Real minus control for each contrast, two-sided normal test, Holm adjustment over the contrasts. arms states how the
    two simulated estimates were sampled: "paired" needs cov_arms (a contrast without it is unresolved),
    "independent" takes a covariance of 0."""
    if arms not in ARM_INPUTS:
        raise ValueError(f"arms must be one of {ARM_INPUTS}, got {arms!r}")
    out = d[["match_id", "study", "b_H", "m_real", "m_control"]].copy()
    out["difference"] = d["m_real"] - d["m_control"]
    out["SE_difference"] = np.nan
    if {"SE_m_real", "SE_m_control"} <= set(d):
        if arms == "independent":
            out["SE_difference"] = np.hypot(d["SE_m_real"], d["SE_m_control"])
        elif "cov_arms" in d:
            out["SE_difference"] = difference_se(d["SE_m_real"], "joint", d["SE_m_control"], d["cov_arms"])
    se = out["SE_difference"].where(out["SE_difference"] > 0)
    out["p"] = 2 * norm.sf((out["difference"] / se).abs())
    out["p_holm"] = holm(out["p"])
    out["status"] = np.where(out["p"].notna(), "tested", "unresolved")
    return out


def sham(real, control, arms="paired", flips=99_999, n_boot=10_000, seed=None, ci=0.95, length_tolerance=0.02, experiment_order="sorted"):
    """Matched-control comparison. Returns a dict with
      statistics  A and D: estimate, one-sided p, interval
      quality     quality of the match (match_arms)
      real, control  scale of each arm on the matched contrasts
      items       real minus control for each contrast (single_contrasts)
    A and D are NaN with fewer than two experiments. An all-zero arm has alignment 0 and slope 0. experiment_order numbers
    the experiments for the signs and the resamples: "sorted" by their labels, whatever the order of the rows, or by
    first "appearance"."""
    d, quality = match_arms(real, control, length_tolerance)
    out = {"quality": quality, "items": single_contrasts(d, arms)}
    table = pd.DataFrame(np.nan, index=["A", "D"], columns=["estimate", "p", "low", "high"])
    if len(d):
        b, mr, mc, study = d["b_H"].to_numpy(float), d["m_real"].to_numpy(float), d["m_control"].to_numpy(float), experiment_numbers(d["study"], experiment_order)
        for arm in ("real", "control"):
            x = d[["match_id", "study", "b_H"]].assign(m=d[f"m_{arm}"])
            if f"sd_ratio_{arm}" in d:
                x["sd_ratio"] = d[f"sd_ratio_{arm}"]
            out[arm] = scale(x)[0]
        if study.max() > 0:
            rng = np.random.default_rng(seed)
            u = np.column_stack(per_experiment(mr, mc, b, study))
            table["estimate"], table["p"] = u.mean(0), sign_flip_p(u, flips, rng)
            r = resampled(mr, mc, b, study, n_boot, rng)
            q = [50 * (1 - ci), 50 * (1 + ci)]
            table["low"], table["high"] = np.percentile(r, q, axis=0)
    return out | {"statistics": table}
