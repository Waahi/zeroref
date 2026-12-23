"""Example 5: expected loss of ten candidate rules on the archive benchmark, and the human sample size they need.

Two simulator states with equal probability: no response (k = 0) and a correct simulator (k = 1), SE_m = SE_H / 2,
margin 0.20 SD. The lowest loss is the lowest among the rules listed. Switch points are found by comparing the rules
over a grid of cost ratios.
"""
from pathlib import Path

import numpy as np
import pandas as pd

import zeroref as zr

DATA = Path(__file__).parent / "data"


def run(delta=0.20, ratio=0.5, effect=0.10):
    df, states = pd.read_csv(DATA / "archive_hypothesized.csv"), pd.read_csv(DATA / "states_model.csv")
    rates = zr.state_rates(states, zr.shrunken_effects(df.b_H, df.SE_H), df.SE_H, ratio * df.SE_H, delta)
    grid = np.geomspace(0.05, 100, 2001)
    t = zr.expected_loss(rates, grid)
    best = [t["rule"][t[f"lowest_{c:g}"]].iloc[0] for c in grid]
    switches = [(best[i], best[i + 1], float(grid[i + 1])) for i in range(len(grid) - 1) if best[i] != best[i + 1]]
    sizes = pd.DataFrame({r: zr.human_sample_size(r, effect, delta, ratio) for r in zr.RULES}).T
    return {"rates": rates, "loss": zr.expected_loss(rates, [1, 4, 8]), "switches": switches, "sizes": sizes}


if __name__ == "__main__":
    r = run()
    print(r["rates"].round(4).to_string(index=False), "\n")
    print(r["loss"].round(1).to_string(index=False), "\n")
    for a, b, c in r["switches"]:
        print(f"lowest loss changes from {a} to {b} near cost ratio {c:.2f}")
    print("\nRespondents per arm for 80% power, true effect 0.10 (None: not reached)")
    print(r["sizes"].to_string())
