"""Example 10: two-step method or all-or-none use of simulated effects, synthetic data.

A team has 40 past experiments with three contrasts each, with human and simulated results, and five new contrasts with
simulated results only.
"""
import numpy as np
import pandas as pd

import zeroref as zr


def data(seed=1, experiments=40, contrasts=3):
    """Past contrasts and the simulated effects of new ones. Human effects in human SD, simulated ones as shares of the range."""
    rng = np.random.default_rng(seed)
    n = experiments * contrasts
    true = rng.normal(0, 0.25, n + 5)
    past = pd.DataFrame({"experiment": np.repeat([f"e{k:02d}" for k in range(experiments)], contrasts),
                         "b_H": true[:n] + rng.normal(0, 0.09, n), "SE_H": 0.09,
                         "m": 0.2 * true[:n] + rng.normal(0, 0.05, n), "SE_m": 0.01})
    new = pd.DataFrame({"m": 0.2 * true[n:] + rng.normal(0, 0.05, 5), "SE_m": 0.01})
    return past, new


def run(splits=2000, cost_ratio=3):
    past, new = data()
    history = (past.b_H, past.SE_H, past.m, past.SE_m, past.experiment)
    two_steps = zr.case_by_case(*history, new.m, new.SE_m, cost_ratio, seed=1)
    return {"design check": pd.DataFrame([zr.design_check(past.b_H, past.SE_H, 0.20)["counts"]]),
            "past experiments needed for the test": pd.DataFrame([{"correlation": r, "experiments": zr.experiments_needed(r, seed=1)} for r in (0.5, 0.7)]),
            "test of the simulator": pd.DataFrame([two_steps["test"]]),
            "new contrasts": two_steps["contrasts"],
            "all or none": zr.all_or_none(past.b_H, past.m, past.experiment),
            "decision curve, 20 past experiments": zr.decision_curve(*history, past_experiments=20, splits=splits, seed=1)}


if __name__ == "__main__":
    for name, out in run().items():
        print(name, "\n", out.round(3).to_string(index=False), "\n")
