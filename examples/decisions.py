"""Example 9: calibrated passes, break-even cost ratios and choice of experiments, 127 contrasts in 40 experiments, four models.

The same tables from the command line:
    python -m zeroref calibrated examples/matched_127.csv --holm qwen3.8-27b gemma-4-31b-it olmo-3-7b-instruct
    python -m zeroref decision break-even examples/matched_127.csv --cost-ratio 8
    python -m zeroref decision choice examples/matched_127.csv
"""
from pathlib import Path

import pandas as pd

import zeroref as zr

DATA = Path(__file__).parent / "matched_127.csv"
HOLM = ["qwen3.8-27b", "gemma-4-31b-it", "olmo-3-7b-instruct"]


def run(rows=99_999, n_boot=10_000):
    table = pd.read_csv(DATA)
    return {"calibrated passes": zr.calibrated_passes(table, rows, n_boot=n_boot, holm_models=HOLM), "break-even": zr.break_even(table, 8, n_boot=n_boot),
            "choice of experiments": zr.choose_experiments(table, n_boot=n_boot)}


if __name__ == "__main__":
    for name, out in run().items():
        print(name, "\n", out.round(3).to_string(index=False), "\n")
