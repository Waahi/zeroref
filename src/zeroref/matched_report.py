"""Report of the matched-control experiment: one row per model with the columns of the results table.

Input, one row per contrast and model (the table of `matched`, with the three standard errors):
    model, experiment, contrast, b (human effect), real, control (simulated effects of the two arms),
    se_h (standard error of b), se_real, se_control (standard errors of the two simulated effects)
Effects and standard errors are in human reference-group SD units. The signs of the test and the resamples are assigned to
experiment numbers: by default the numbers follow the sorted experiment labels, whatever the order of the rows;
experiment_order="appearance" numbers the experiments by their first row, as the registered analysis did.

Output columns:
    contrasts, experiments, zero_reference_fails (contrasts where the zero reference fails at the margin)
    passes_real, passes_control   equivalence passes of each arm at the margin, all contrasts
    passes_real_zero_fails, passes_control_zero_fails   the same where the zero reference fails (rule TN)
    TD2_real, TD2_control         contrasts that pass and whose simulated effect has the human direction at the two-sided 5 percent level
    direction_real, direction_control   contrasts whose simulated effect has the human direction at the one-sided 5 percent level
                                  (rule D of module cost), whether they pass or not
    scaled_passes_real_zero_fails, scaled_passes_control_zero_fails   passes where the zero reference fails after every effect
                                  and its standard error are multiplied by the slope of D below, the slope taken as known
    positive_slope_passes_real_zero_fails, positive_slope_passes_control_zero_fails   those of them whose slope is above 0
    r0_real, r0_control, A        alignment of each arm and their difference (module matched)
    p_exchange, p_scaled_exchange, p_influence, p, p_holm   the registered test of A (module matched); p_holm is
                                  adjusted over the Holm family, in which a model that is not estimable stays with p = 1
    p_real, p_control             one-sided p of r0 > 0 for each arm alone (arm_p of module matched), unadjusted
    raw_error_difference          mean absolute error of the control minus that of the real arm
    D                             the same after calibration: each arm is scaled by the slope of b on its effects through
                                  the origin, fitted on the other experiments, every contrast weighted equally
    A_low, A_high, ...            95 percent percentile intervals over resampled experiments

Intervals: n_boot resamples of the experiments, each a draw of S experiments with replacement from one generator
seeded with boot_seed (drawn as one block of integers, n_boot rows of S); the slopes are refitted in every
resample and all copies of the scored experiment are left out. A model that is not estimable (fewer than two
experiments, a value of b, real or control that is not finite, or no rows although the Holm family names it) gets NaN
for A, D, the error difference, the scaled passes, the intervals and the p-values.
"""
import numpy as np
import pandas as pd

from .core import Z_DEFAULT, below, critical_value, experiment_numbers, simulation_threshold, threshold
from .matched import alignment, arm_p, by_experiment, matched, ratio, signs

COLUMNS = ["model", "experiment", "contrast", "b", "real", "control", "se_h", "se_real", "se_control"]
MEASURES = ("A", "D", "raw_error_difference")
OUTPUT = ["model", "contrasts", "experiments", "zero_reference_fails", "passes_real", "passes_control",
          "passes_real_zero_fails", "passes_control_zero_fails", "TD2_real", "TD2_control", "direction_real", "direction_control",
          "scaled_passes_real_zero_fails", "scaled_passes_control_zero_fails",
          "positive_slope_passes_real_zero_fails", "positive_slope_passes_control_zero_fails", "r0_real", "r0_control", "A", "A_low", "A_high",
          "p_exchange", "p_scaled_exchange", "p_influence", "p", "p_holm", "p_real", "p_control",
          "raw_error_difference", "raw_error_difference_low", "raw_error_difference_high", "D", "D_low", "D_high"]


def held_out_slopes(x, b, study, pick=None):
    """Slope of b on x through the origin for every row, fitted on the contrasts of the other experiments. pick: the
    experiment that each resampled copy comes from; all copies of the scored experiment are left out of its slope."""
    source = np.arange(study.max() + 1) if pick is None else pick
    others = (source[:, None] != source[None]).astype(float)
    return ratio(others @ np.bincount(study, x * b), others @ np.bincount(study, x * x))[study]


def measures(real, control, b, study, pick=None):
    """A, D and the raw error difference (pick as in held_out_slopes)."""
    n = np.bincount(study)
    error, raw = [], []
    for x in (control, real):
        error.append((np.bincount(study, np.abs(held_out_slopes(x, b, study, pick) * x - b)) / n).mean())
        raw.append((np.bincount(study, np.abs(x - b)) / n).mean())
    return np.array([alignment(real, b, study) - alignment(control, b, study), error[0] - error[1], raw[0] - raw[1]])


def interval(real, control, b, study, n_boot, seed):
    """95 percent percentile intervals of measures over resampled experiments: array (2, 3), lower then upper."""
    S = int(study.max()) + 1
    members = [np.flatnonzero(study == s) for s in range(S)]
    out = []
    for pick in np.random.default_rng(seed).integers(S, size=(n_boot, S)):
        index = np.concatenate([members[q] for q in pick])
        out.append(measures(real[index], control[index], b[index], np.repeat(np.arange(S), [len(members[q]) for q in pick]), pick))
    return np.percentile(out, [2.5, 97.5], axis=0)


def matched_report(table, rows=99_999, seed=20261219, n_boot=10_000, boot_seed=20261220, holm_models=None, delta=0.20, z=Z_DEFAULT,
                   experiment_order="sorted"):
    """One row per model, with the columns listed in the module description. rows and seed belong to the test of A
    (as in matched), n_boot and boot_seed to the intervals (n_boot = 0 leaves them out), delta and z to the passes and
    the direction test at one-sided 5 percent. experiment_order numbers the experiments (module description).
    The Holm family is holm_models, by default every model of the table (the registered test names its three open-weight
    models); a model outside the family gets its unadjusted p and an empty p_holm, and a model of the family that is not
    estimable stays in it with p = 1 (see matched)."""
    missing = [c for c in COLUMNS if c not in table]
    if missing:
        raise ValueError(f"missing columns: {', '.join(missing)}")
    out = matched(table, rows, seed, holm_models, experiment_order).set_index("model")
    result = []
    for model in out.index:
        d = table[table["model"] == model]
        study = experiment_numbers(d["experiment"], experiment_order)
        estimable = bool(np.isfinite(out.loc[model, "A"]))
        b, real, control = (d[c].to_numpy(float) for c in ("b", "real", "control"))
        se_h, se = d["se_h"].to_numpy(float), {a: d[f"se_{a}"].to_numpy(float) for a in ("real", "control")}
        fails = ~below(threshold(b, se_h, z), delta)
        effect = {"real": real, "control": control}
        passes = lambda x, s: below(simulation_threshold(b, se_h, x, "independent", SE_m=s, z=z), delta)
        passed = {a: passes(effect[a], se[a]) for a in effect}
        beyond = lambda a, c: np.sign(b) * effect[a] > c * se[a]
        row = dict(model=model, contrasts=len(d), experiments=len(set(study)), zero_reference_fails=int(fails.sum()),
                   passes_real=int(passed["real"].sum()), passes_control=int(passed["control"].sum()),
                   passes_real_zero_fails=int((passed["real"] & fails).sum()), passes_control_zero_fails=int((passed["control"] & fails).sum()),
                   **{f"TD2_{a}": int((passed[a] & beyond(a, critical_value(0.95))).sum()) for a in effect},
                   **{f"direction_{a}": int(beyond(a, z).sum()) for a in effect})
        row |= out.loc[model].to_dict()
        point = np.full(3, np.nan)
        low = high = np.full(3, np.nan)
        if estimable:
            E = signs(int(study.max()) + 1, rows, np.random.default_rng(seed))
            for a, x in effect.items():
                c = held_out_slopes(x, b, study)
                scaled = passes(c * x, np.abs(c) * se[a]) & fails
                row |= {f"scaled_passes_{a}_zero_fails": int(scaled.sum()), f"positive_slope_passes_{a}_zero_fails": int((scaled & (c > 0)).sum()),
                        f"p_{a}": arm_p(x, b, study, E)}
            point = measures(real, control, b, study)
            if n_boot > 0:
                low, high = interval(real, control, b, study, n_boot, boot_seed)
        for name, x, lo, hi in zip(MEASURES, point, low, high):
            row |= {name: x, f"{name}_low": lo, f"{name}_high": hi}
        result.append(row)
    return pd.DataFrame(result).reindex(columns=OUTPUT)
