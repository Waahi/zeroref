"""Example 4: upper bounds on the passes of a nonresponsive simulation when contrasts share an experiment.

Matched sham stimuli of 156 survey-experiment contrasts in 51 experiments, three language models, margin 0.20 SD. The
shared-uniform column is a scenario value; the last two columns are conservative.
"""
from pathlib import Path

import pandas as pd

import zeroref as zr

DATA = Path(__file__).parent / "data" / "arms_control.csv"


def run(delta=0.20):
    df = pd.read_csv(DATA)
    return pd.DataFrame({m: zr.group_bounds(d, delta, "independent", "study") for m, d in df.groupby("model", sort=False)}).T


if __name__ == "__main__":
    print(run().round(2).to_string())
