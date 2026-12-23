"""Long table for `zeroref matched` and `zeroref report` from per-arm effect tables.

Reads effect tables with columns study, outcome, contrast, b_sd, se_h_sd, m_sd, se_m_sd, model, arm, analysis_set, keeps the
contrasts of the analysis set of the arms real and matched_a, and writes one row per contrast and model:
model, experiment, contrast, b, real, control, se_h (standard error of b), se_real, se_control (standard errors of the two
simulated effects). `matched` uses the first six columns; `report` uses all nine.
Rows keep the order of the real arm, in which the experiments are sorted by their labels, so both numberings of the experiments (--experiment-order) give the registered p-values.

Usage: python export_matched_input.py effects.csv [more_effects.csv ...] --out matched_127.csv
The frozen files of the matched experiment are matched_experiment/results/effects.csv and gpt-6-sol_effects.csv.
"""
import argparse

import pandas as pd

KEY = ["model", "study", "outcome", "contrast"]


def export(files):
    d = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    d = d[d["analysis_set"] & d["arm"].isin(["real", "matched_a"])]
    real, control = (d[d["arm"] == arm] for arm in ("real", "matched_a"))
    t = real.merge(control[KEY + ["m_sd", "se_m_sd"]], on=KEY, suffixes=("_real", "_control"), validate="one_to_one")
    return pd.DataFrame({"model": t["model"], "experiment": t["study"], "contrast": t["outcome"] + ":" + t["contrast"], "b": t["b_sd"],
                         "real": t["m_sd_real"], "control": t["m_sd_control"], "se_h": t["se_h_sd"],
                         "se_real": t["se_m_sd_real"], "se_control": t["se_m_sd_control"]})


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("effects", nargs="+")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    export(a.effects).to_csv(a.out, index=False, lineterminator="\n")
