"""Evidence that each claim needs, contrast by contrast.

    equivalence  the simulated effect lies within the margin of the human effect.
    response     the simulated effect differs from zero in a stated direction.
    content      the effect comes from the content of the intervention.

The evidence is asked of every contrast, whether the zero reference passes or fails there. Where it passes, an
equivalence pass coincides with the verdict for a zero prediction. Where it fails, a nonresponsive simulation can
still pass, with the probability given for the stated SE_m.
"""
import numpy as np

from .core import ZERO_PASSING, Z_DEFAULT, check_design, contrast_table

CLAIMS = ("equivalence", "response", "content")


def required_evidence(claim, design, direction="observed"):
    """One sentence on the evidence that the claim needs under the design."""
    check_design(design)
    if claim == "equivalence":
        return "the interval of the simulated-minus-human difference lies inside the margin" + (
            ", with SE_E or the covariance of the two estimates" if design == "joint" else "")
    if claim == "response":
        if direction == "prespecified":
            return "one-sided 5% test of the simulated effect in the prespecified direction"
        return ("one-sided 5% test of the simulated effect in the observed human direction" if design == "independent"
                else "two-sided 5% test of the simulated effect, with the sign of the observed human effect")
    if claim == "content":
        return ("alignment A of the real-stimulus estimates above that of a matched control with the same form, per model and "
                "over experiments (commands report and sham); a single contrast does not carry it")
    raise ValueError(f"claim must be one of {CLAIMS}, got {claim!r}")


def direction_meaning(direction, design):
    """What a false pass of the direction test means for this source of the direction."""
    if direction == "prespecified":
        return ("Direction: prespecified. Without a response the test passes at 5%, also when the simulated and human errors "
                "are correlated. The direction has to be fixed before either estimate is seen.")
    if design == "independent":
        return ("Direction: observed. The side is the sign of b_H. Without a response the test passes at 5% when the two errors are "
                "independent; with a true human effect of zero and correlated errors the rate rises, to 10.0% at correlation .90.")
    return ("Direction: observed, same respondents. The one-sided test is inflated by choosing the side from b_H, and adjusting SE_E for the "
            "covariance leaves that inflation in place. The test shown is two-sided at 5% with equal sign: 2.5% false passes for "
            "independent errors, 5.0% at most under correlation.")


def content_evidence(report=None):
    """Sentences on the evidence for the content claim: what the matched-control results say and cover, or which input is missing.
    report is the output of matched_report."""
    if report is None:
        return ("Content: not supplied. The claim needs a table of matched contrasts, one row per contrast and model with columns model, "
                "experiment, contrast, b, real, control, se_h, se_real and se_control, passed as --matched; the command report tests the "
                "alignment A against the matched control. Without it, nothing here says whether the effect comes from the content.")
    rows = []
    for _, r in report.iterrows():
        scope = f"{int(r['contrasts'])} contrasts in {int(r['experiments'])} experiments"
        if np.isfinite(r["A"]):
            holm = np.isfinite(r["p_holm"])
            rows.append(f"{r['model']}: A = {r['A']:.3f}, p = {r['p_holm'] if holm else r['p']:.5f} "
                        f"({'Holm-adjusted' if holm else 'unadjusted'}), {scope}")
        else:
            rows.append(f"{r['model']}: A not estimable, {int(r['experiments'])} experiment(s) and {int(r['contrasts'])} contrasts "
                        "(at least two experiments and finite effects are needed; the model stays in the Holm family with p = 1 when the family names it)")
    return ("Content, matched-control results by model (" + "; ".join(rows) + "). Each model is tested over its own experiments; "
            "the result holds for the model and the stimulus family, and a single contrast does not carry it. "
            "Adjusted p-values (p_holm) come from the Holm family of the report; a model outside it is unadjusted.")


MODEL_LEVEL = "model-level claim; per-contrast rows do not carry it"


def claim_table(df, delta, design, claim, z=Z_DEFAULT, dof=None, direction="observed", z_direction=Z_DEFAULT, model_level=False):
    """contrast_table with the claim, the evidence it requires, the state of that evidence ("supported",
    "not supported", "undetermined", "unresolved", "not supplied") and a note from the zero reference. With
    model_level, the content claim is carried by the model-level results of the matched control (content_evidence)
    and each row says so instead of "not supplied"."""
    out = contrast_table(df, delta, design, z, dof, direction, z_direction)
    out["claim"], out["evidence_required"] = claim, required_evidence(claim, design, direction)
    if claim == "equivalence" and "decision" in out:
        out["evidence"] = out["decision"].map({"equivalent": "supported", "not equivalent": "not supported", "unresolved": "unresolved"})
    elif claim == "response" and "direction_test" in out:
        out["evidence"] = out["direction_test"]
    else:
        out["evidence"] = MODEL_LEVEL if claim == "content" and model_level else "not supplied"
    out["zero_reference_note"] = np.where(out["zone"] == ZERO_PASSING, "a pass coincides with the verdict for a zero prediction",
                                          "the zero prediction fails here")
    return out


def claim_counts(table):
    """Counts of claim_table: states of the evidence by zero-reference result, feasibility on the human side and at
    the given SE_m, and the largest pass probability of a nonresponsive simulation where the zero reference fails."""
    zero = table["zone"] == ZERO_PASSING
    states = ("supported", "not supported", "undetermined", "unresolved", MODEL_LEVEL if (table["evidence"] == MODEL_LEVEL).any() else "not supplied")
    out = {"contrasts": len(table), **{k: int((table["evidence"] == k).sum()) for k in states},
           "supported, coinciding with a zero prediction": int(((table["evidence"] == "supported") & zero).sum())}
    if "human_side_feasible" in table:
        out["margin above the human-side lower bound"] = int((table["human_side_feasible"] == 1).sum())
    if "feasible_at_SE_m" in table:
        out["margin attainable at SE_m"] = int((table["feasible_at_SE_m"] == 1).sum())
        p = table["nonresponsive_pass_probability"][~zero]
        out["largest nonresponsive pass probability, zero reference fails"] = float(p.max()) if p.notna().any() else np.nan
    return out
