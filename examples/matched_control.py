"""Example 6: real stimuli against matched sham stimuli, 156 contrasts in 51 experiments, three language models.

A is the difference in alignment with the human effects, D the improvement in calibrated error. The covariance of the two
arms of a contrast is absent from the data, so every single contrast is unresolved under paired arms.
"""
from pathlib import Path

import pandas as pd

import zeroref as zr

DATA = Path(__file__).parent / "data"


def run(**kw):
    real, control = (pd.read_csv(DATA / f"arms_{a}.csv") for a in ("real", "control"))
    return {m: zr.sham(real[real.model == m], control[control.model == m], **kw) for m in real.model.unique()}


if __name__ == "__main__":
    for model, r in run(seed=1).items():
        print(model, "\n", r["statistics"].round(4).to_string())
        print(pd.DataFrame({a: r[a] for a in ("real", "control")}).round(3).to_string())
        print(r["quality"], r["items"]["status"].value_counts().to_dict(), "\n")
