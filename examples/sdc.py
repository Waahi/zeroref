"""Example 2: 25 interventions of the Strengthening Democracy Challenge against one blank control.

Outcome: out-party feeling thermometer (0-100), effects in SD of the control group (23.01 points).
No model output is involved, so the zones for independent estimates are known before any simulation runs.
"""
from pathlib import Path

import pandas as pd

import zeroref as zr

DATA = Path(__file__).parent / "data" / "sdc_effects.csv"


def run():
    df = pd.read_csv(DATA)
    return {
        "n": len(df),
        "at_0.20": zr.summarize(df, 0.20, "independent"),
        "at_0.10": zr.summarize(df, 0.10, "independent"),
        "zero_pass_ids_0.20": df.contrast_id[zr.threshold(df.b_H, df.SE_H) < 0.20].tolist(),
        "table": zr.report(df, [0.20, 0.10], "independent"),
    }


if __name__ == "__main__":
    r = run()
    print(r["table"])
    print(r["zero_pass_ids_0.20"])
