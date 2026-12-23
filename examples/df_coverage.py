"""Example 7: simulated coverage with estimated variances, and accuracy of the expected count.

coverage  90 percent interval of the difference, independent samples, equal true effects; nu_H and nu_m are the
          degrees of freedom of SE_H and SE_m.
counts    pass probability of a nonresponsive simulation whose SE_m is estimated with nu_m degrees of freedom. The human
          estimate and its standard error are fixed. "simulated" draws m from N(0, true SE^2) and an independent variance
          estimate; "computed" averages the probability that the tool returns for the drawn SE_m.
"""
import numpy as np
import pandas as pd

import zeroref as zr

CASES = [(9, 9), (9, float("inf")), (200, 9), (30, 30), (3, 3)]
SETTINGS = [(0.17, 0.06, 0.05), (0.17, 0.06, 0.08), (0.30, 0.03, 0.10), (0.12, 0.09, 0.05)]  # b_H, SE_H, true SE of m


def coverage(reps=100_000, seed=1):
    return pd.DataFrame([{"nu_H": a, "nu_m": b, "SE_m / SE_H": r, **zr.dof_coverage((a, b), r, reps=reps, seed=seed)}
                         for a, b in CASES for r in (0.5, 1.0)])


def counts(delta=0.20, reps=400_000, seed=1):
    rng, rows = np.random.default_rng(seed), []
    for nu in (5, 9, 30):
        for b, se, true in SETTINGS:
            SE_m, m = true * np.sqrt(rng.chisquare(nu, reps) / nu), rng.normal(0, true, reps)
            dof = (np.inf, nu)
            simulated = np.mean(zr.simulation_threshold(b, se, m, "independent", SE_m=SE_m, dof=dof) < delta)
            computed = np.mean(zr.nonresponsive_pass_probability(b, se, SE_m, delta, "independent", dof=dof))
            rows.append({"nu_m": nu, "b_H": b, "SE_H": se, "true SE_m": true, "simulated": simulated, "computed": computed, "ratio": computed / simulated})
    return pd.DataFrame(rows)


if __name__ == "__main__":
    print(coverage().round(4).to_string(index=False), "\n")
    print(counts().round(4).to_string(index=False))
