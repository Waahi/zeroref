"""Example 1: GPT-4 predictions for 156 hypothesized contrasts from 51 survey experiments.

Effects are in the SD of the human reference group. m and SE_m are GPT-4's prediction and its
paired prediction standard error; human and simulated estimates are treated as independent.
"""
from pathlib import Path

import numpy as np
import pandas as pd

import zeroref as zr

DATA = Path(__file__).parent / "data" / "archive_hypothesized.csv"
SEED = 20261106
N_BOOT = 2000


def statistic(d):
    """Quantities that get cluster-bootstrap intervals: both margins in one resampling."""
    out = {}
    for delta in (0.20, 0.10):
        s = zr.summarize(d, delta, "independent")
        out[f"zero_share_{delta:.2f}"] = s[zr.ZERO_PASSING] / s["n"]
        out[f"infeasible_share_{delta:.2f}"] = s[zr.INFEASIBLE] / s["n"]
        out[f"shared_fraction_{delta:.2f}"] = s["shared"] / s["simulation_passes"] if s["simulation_passes"] >= 10 else np.nan
        out[f"excess_{delta:.2f}"] = s["zero_failing_passes"] - s["expected"]
    return out


def run(n_boot=N_BOOT, seed=SEED, skip_draws=0):
    """Counts at both margins and bootstrap intervals. skip_draws advances the random stream by
    that many resamples of 70 clusters before this analysis begins, for matching an earlier run
    that drew the 70-experiment all-pairs table from the same generator first."""
    df = pd.read_csv(DATA)
    rng = np.random.default_rng(seed)
    for _ in range(skip_draws):
        rng.choice(70, size=70, replace=True)
    boot = zr.cluster_bootstrap(df, statistic, "cluster", n_boot=n_boot, rng=rng)
    return {
        "n": len(df),
        "clusters": df.cluster.nunique(),
        "at_0.20": zr.summarize(df, 0.20, "independent"),
        "at_0.10": zr.summarize(df, 0.10, "independent"),
        "boot": boot,
        "table": zr.report(df.drop(columns="cluster"), [0.20, 0.10], "independent"),  # intervals are in boot
    }


if __name__ == "__main__":
    r = run()
    print(r["table"])
    print(r["boot"].round(3))
