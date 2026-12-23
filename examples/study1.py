"""Example 3: four preregistered intention targets (two average effects, two intention gradients).

Human coefficients and standard errors are in control-group SD units (gradients in SD per unit of
prior misperception). The margin is the preregistered +/-0.10. Simulated
and human estimates come from the same respondents, so the design is joint.
"""
from pathlib import Path

import pandas as pd

import zeroref as zr

DATA = Path(__file__).parent / "data" / "study1_targets.csv"


def run():
    df = pd.read_csv(DATA)
    df["T0"] = zr.threshold(df.b_H, df.SE_H)
    df["zone_0.10"] = zr.classify(df.b_H, df.SE_H, 0.10, "joint")
    return {"targets": df, "at_0.10": zr.summarize(df, 0.10, "joint")}


if __name__ == "__main__":
    r = run()
    print(r["targets"].round(3).to_string(index=False))
