"""Write the example inputs from derived summary tables.

Usage: python make_example_data.py <archive_effects.csv> <sdc_effects.csv> <study1_zero_reference.csv> <contrasts_both_arms.csv>

archive_effects.csv  per-contrast table of the 70-experiment survey-experiment archive
                     (human and GPT-4 estimates in human reference-group SD units)
sdc_effects.csv      25 interventions of the Strengthening Democracy Challenge against the blank
                     control, in SD units of the control group
study1_zero_reference.csv  human coefficients and standard errors of four preregistered targets
contrasts_both_arms.csv  the archive's hypothesized contrasts with the estimates of three language models under the
                     real stimuli and under matched sham stimuli, in SD units of the human reference group

Each output holds only summary columns: contrast_id, b_H, SE_H, and for the archive m, SE_m, cluster.
The two arm files hold model, match_id, study, b_H, SE_H, m, SE_m.
"""
import sys
from pathlib import Path

import pandas as pd

out = Path(__file__).parent / "data"
out.mkdir(exist_ok=True)
archive, sdc, study1, arms = (pd.read_csv(p) for p in sys.argv[1:5])

h = archive[archive["set"] == "hypothesized"]
pd.DataFrame({
    "contrast_id": h.study + "|" + h.outcome + "|" + h.contrast,
    "b_H": h.b_sd, "SE_H": h.se_h_sd, "m": h.pred_sd, "SE_m": h.se_p_sd, "cluster": h.study,
}).to_csv(out / "archive_hypothesized.csv", index=False)

pd.DataFrame({
    "contrast_id": sdc.effect_id.astype(str) + " " + sdc.contrast.str.replace(" vs Null Control", "", regex=False),
    "b_H": sdc.b_sd, "SE_H": sdc.SE_sd,
}).to_csv(out / "sdc_effects.csv", index=False)

pd.DataFrame({
    "contrast_id": study1.experiment + " " + study1.term,
    "b_H": study1.human_coefficient, "SE_H": study1.human_se,
}).to_csv(out / "study1_targets.csv", index=False)

for name, arm in (("real", "real"), ("control", "sham")):
    pd.DataFrame({
        "model": arms.model, "match_id": arms.study + "|" + arms.outcome + "|" + arms.contrast, "study": arms.study,
        "b_H": arms.b_sd, "SE_H": arms.se_h_sd, "m": arms[f"m_sd_{arm}"], "SE_m": arms[f"se_m_sd_{arm}"],
    }).to_csv(out / f"arms_{name}.csv", index=False)
