"""Example 8: one row per contrast at several margins, for the archive with GPT-4 estimates.

The same table from the command line:
    python -m zeroref examples/data/archive_hypothesized.csv --design independent --delta 0.1 0.2 0.3 --items items.csv --items-margins all
"""
from pathlib import Path

import pandas as pd

import zeroref as zr

DATA = Path(__file__).parent / "data" / "archive_hypothesized.csv"


def run(deltas=(0.1, 0.2, 0.3)):
    df = pd.read_csv(DATA)
    return pd.concat([zr.contrast_table(df, d, "independent").assign(delta=d) for d in deltas], ignore_index=True)


if __name__ == "__main__":
    t = run()
    print(t.groupby(["delta", "zone", "decision"]).size().unstack(fill_value=0).to_string())
    print(t.groupby(["delta", "direction_test"]).size().unstack(fill_value=0).to_string())
