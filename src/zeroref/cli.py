"""Command line. python -m zeroref --help, python -m zeroref scale --help and so on for sham, matched, report, calibrated, decision and neutral list the options.

Before the simulation, human estimates (and, if known, the planned simulated standard error SE_m):
    python -m zeroref benchmark.csv --design independent --delta 0.2 0.1
After the simulation, the same file with the simulated estimates m, and the claim to be made from them:
    python -m zeroref contrasts.csv --design independent --delta 0.2 --claim equivalence --items items.csv
Every margin in the file of items, and bounds for contrasts that share an experiment:
    python -m zeroref contrasts.csv --design independent --delta 0.2 0.1 --items items.csv --items-margins all --group cluster
Small samples:
    python -m zeroref contrasts.csv --design independent --delta 0.2 --df 30 60
Expected loss of the decision rules, from supplied pass rates or from a generating model:
    python -m zeroref --cost rates.csv --cost-ratio 4 8
    python -m zeroref benchmark.csv --design independent --delta 0.2 --cost states.csv --cost-ratio 4 --ratio 0.5 --effect 0.1
Scale of a simulated arm, and real stimuli against a matched control:
    python -m zeroref scale arm_real.csv arm_control.csv
    python -m zeroref sham arm_real.csv arm_control.csv --arms paired --items single.csv
Registered matched-control test of A per model, one long table of contrasts, Holm over the models named:
    python -m zeroref matched contrasts.csv --holm model_1 model_2 model_3 --out result.csv
The same test with passes, alignment, error differences and intervals, the columns of the results table (the table also
needs se_h, se_real and se_control; Holm over every model of the table unless --holm names the family):
    python -m zeroref report examples/matched_127.csv --holm qwen3.8-27b gemma-4-31b-it olmo-3-7b-instruct --out result.csv
Calibrated passes of both arms where the zero reference fails, with the test and the interval of their difference, same table:
    python -m zeroref calibrated examples/matched_127.csv --holm qwen3.8-27b gemma-4-31b-it olmo-3-7b-instruct
Break-even cost ratio h / f of the acceptance rules, and the experiments with the largest predicted size, same table:
    python -m zeroref decision break-even examples/matched_127.csv --cost-ratio 4 8 --odds 1
    python -m zeroref decision choice examples/matched_127.csv --share 0.25
The content claim from the same table:
    python -m zeroref contrasts.csv --design independent --delta 0.2 --claim content --matched examples/matched_127.csv --holm qwen3.8-27b gemma-4-31b-it olmo-3-7b-instruct
Neutral texts of the form and length of the stimuli, for a matched control arm (lengths in words, or in tokens with --tokenizer):
    python -m zeroref neutral examples/data/neutral_stimuli.csv examples/data/neutral_passages.csv --out neutral.csv
Menu of rules for the expected loss (here every rule that requires equivalence, without accept all):
    python -m zeroref --cost rates.csv --cost-ratio 8 --rules T TN TD TND TD2 TND2 "accept none"
"""
import argparse
import sys

import numpy as np
import pandas as pd
from scipy.stats import norm

from .arms import ARM_INPUTS, match_arms, scale, sham
from .bounds import LABELS, group_bounds
from .calibrated import break_even, calibrated_passes, choose_experiments
from .claims import CLAIMS, claim_counts, claim_table, content_evidence, direction_meaning, required_evidence
from .core import (
    DESIGNS, DIRECTIONS, EXPERIMENT_ORDERS, Z_DEFAULT, Z_EXACT, contrast_table, critical_value, decides, dof_coverage, report, sample_size,
)
from .cost import RULES, TRIVIAL, expected_loss, human_sample_size, shrunken_effects, state_rates, switch_points
from .matched import matched
from .matched_report import matched_report
from .neutral import KEEP, neutral_texts, token_counter, words

RAW = argparse.RawDescriptionHelpFormatter


def z_direction_value(text):
    """The two accepted critical values of the direction test: 1.645 and 1.644854 (the exact quantile)."""
    x = float(text)
    if x == Z_DEFAULT:
        return x
    if round(x, 6) == round(Z_EXACT, 6):
        return Z_EXACT
    raise argparse.ArgumentTypeError(f"{text} is not accepted; use 1.645 or 1.644854")


def markdown(head, rows):
    return "\n".join("| " + " | ".join(str(c) for c in r) + " |" for r in [head, ["---"] * len(head), *rows])


def number(x, digits=3):
    if isinstance(x, (float, np.floating)):
        return "not estimable" if np.isnan(x) else f"{x:.{digits}f}"
    return str(x)


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv[:1] == ["scale"]:
        return scale_command(argv[1:])
    if argv[:1] == ["sham"]:
        return sham_command(argv[1:])
    if argv[:1] == ["matched"]:
        return matched_command(argv[1:])
    if argv[:1] == ["report"]:
        return report_command(argv[1:])
    if argv[:1] == ["calibrated"]:
        return calibrated_command(argv[1:])
    if argv[:1] == ["decision"]:
        return decision_command(argv[1:])
    if argv[:1] == ["neutral"]:
        return neutral_command(argv[1:])
    return check_command(argv)


# ------------------------------------------------------------------------------- equivalence checks

def check_command(argv):
    ap = argparse.ArgumentParser(prog="zeroref", description=__doc__, formatter_class=RAW)
    ap.add_argument("csv", nargs="?", help="columns contrast_id, b_H, SE_H; optional SE_m, m, cov, SE_E, cluster, n0, direction, beta")
    ap.add_argument("--design", choices=DESIGNS, help="separate samples, or the same respondents")
    ap.add_argument("--delta", type=float, nargs="+", help="one or more margins")
    g = ap.add_mutually_exclusive_group()
    g.add_argument("--z", type=float, default=Z_DEFAULT, help="critical value of the interval (default 1.645, the 90%% interval)")
    g.add_argument("--level", type=float, help="confidence level of the interval in place of --z; the exact normal quantile is used, "
                                               "1.644854 at 0.90")
    ap.add_argument("--df", type=float, nargs="+", metavar="NU",
                    help="degrees of freedom: of SE_H, then of SE_m (independent) or SE_E (joint); one number stands for both, "
                         "inf keeps the normal quantile. Applies to b_H/SE_H, to (m-b_H)/SE_E with effective degrees of freedom of the "
                         "joint variance, to m/SE_m, and to the reference distribution of the expected counts (SE_m times Student's t). "
                         "Simulated coverage is printed. --equal-arms and --cost use normal quantiles")
    ap.add_argument("--claim", choices=CLAIMS, help="the claim to be made; prints the evidence it needs for every contrast")
    ap.add_argument("--matched", metavar="TABLE", help="with --claim content: matched-contrast table (columns of the command report); "
                                                       "the report is computed from it and shown with its scope")
    ap.add_argument("--holm", nargs="+", metavar="MODEL", help="with --matched: models of the Holm family; default all models in the table")
    ap.add_argument("--direction", choices=DIRECTIONS, default="observed",
                    help="source of the side of the direction test: column direction (+1 or -1) fixed beforehand, or the sign of b_H")
    ap.add_argument("--group", metavar="COLUMN", help="also print upper bounds of the expected count for contrasts dependent within this column")
    ap.add_argument("--items", help="write one row per contrast at the first margin to this file")
    ap.add_argument("--items-margins", choices=("first", "all"), default="first", help="all writes every margin, with a column delta")
    ap.add_argument("--equal-arms", action="store_true",
                    help="also print respondents per arm for a two-arm benchmark with equal arms and unit variance")
    ap.add_argument("--ratio", type=float, default=0.0, help="SE_m / SE_H for --equal-arms and --cost")
    ap.add_argument("--cost", metavar="STATES", help="file with one row per simulator state: state, probability, acceptable (1 or 0), and either "
                                                     f"pass rates in columns named {', '.join(RULES)}, or k and optionally offset for the model m ~ N(k beta + offset, SE_m^2)")
    ap.add_argument("--z-direction", type=z_direction_value, default=Z_DEFAULT,
                    help="critical value of the one-sided direction test (column direction_test, own_direction and delta_05, and with --cost the "
                         "rules TD, TND and D), which keeps the 5%% level: 1.645 (default) or the 95th percentile of the standard normal "
                         "distribution without rounding, 1.644854; no other value is accepted")
    ap.add_argument("--rules", nargs="+", metavar="RULE",
                    help="with --cost: the menu of candidate rules, from " + ", ".join([*RULES, *TRIVIAL]) + "; the lowest loss and the switch points "
                         "are taken over this menu; default every rule with pass rates, with accept all and accept none")
    ap.add_argument("--cost-ratio", type=float, nargs="+", default=[1.0], help="cost of one false acceptance over the cost of one miss")
    ap.add_argument("--effect", type=float, help="with --cost: true effect for the human sample size at --power")
    ap.add_argument("--power", type=float, default=0.80, help="target power for --effect")
    ap.add_argument("--max-n", type=int, default=1_000_000, help="largest number of respondents per arm examined for --effect")
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--experiment-order", choices=EXPERIMENT_ORDERS, default="sorted",
                    help="numbering of the clusters for the resamples, and of the experiments of --matched for the random signs: sorted by their labels, whatever the order of the rows (default), or by first appearance in the table")
    a = ap.parse_args(argv)
    z = a.z if a.level is None else critical_value(a.level)
    if a.df and len(a.df) > 2:
        ap.error("--df takes one or two numbers")
    if a.cost:
        return cost_output(a, z, ap)
    if not (a.csv and a.design and a.delta):
        ap.error("the following arguments are required: csv, --design, --delta")
    if a.equal_arms and a.design != "independent":
        ap.error("--equal-arms requires --design independent")
    df = pd.read_csv(a.csv)
    if a.group and not (a.design == "independent" and "SE_m" in df):
        ap.error("--group requires --design independent and the column SE_m")
    if a.direction == "prespecified" and "direction" not in df:
        ap.error("--direction prespecified requires the column direction")
    dof = None if a.df is None else a.df if len(a.df) == 2 else a.df[0]
    if "contrast_id" in df and df["contrast_id"].duplicated().any():
        print(f"note: {int(df['contrast_id'].duplicated().sum())} rows repeat a contrast_id; every row is counted", file=sys.stderr)
    print(report(df, a.delta, a.design, z, a.n_boot, a.seed, dof, a.experiment_order))
    if "m" in df and not decides(df, a.design):
        print("Equivalence is unresolved for every contrast: the joint design needs SE_E, or SE_m with cov.")
    if {"m", "SE_m"} <= set(df):
        print(direction_meaning(a.direction, a.design))
    if dof is not None:
        print_coverage(df, a.design, dof, z)
    if a.group:
        print_bounds(df, a, z, dof)
    if a.claim:
        print_claim(df, a, z, dof)
    else:
        print("note: state the claim with --claim equivalence, response or content to see the evidence it needs", file=sys.stderr)
    if a.equal_arms:
        for d in a.delta:
            n = sample_size(d, a.ratio, z=z)
            print(f"n per arm at ±{d:g}: {n['floor']} for the lower bound to fall below the margin, {n['floor_at_ratio']} for a pass "
                  f"to be possible at ratio {a.ratio:g}, {n['power']} for 80% power at that ratio")
    if a.items:
        table = lambda d: (claim_table(df, d, a.design, a.claim, z, dof, a.direction, a.z_direction, bool(a.matched)) if a.claim
                           else contrast_table(df, d, a.design, z, dof, a.direction, a.z_direction))
        if a.items_margins == "all":
            out = pd.concat([table(d).assign(delta=d) for d in a.delta], ignore_index=True)
            out = out[["delta", *out.columns.drop("delta")]]
        else:
            out = table(a.delta[0])
        out.to_csv(a.items, index=False)


def print_coverage(df, design, dof, z):
    ratio = float((df["SE_m"] / df["SE_H"]).median()) if design == "independent" and "SE_m" in df else 1.0
    level = 2 * norm.cdf(z) - 1
    c = dof_coverage(dof, ratio, design, level)
    print(f"Simulated coverage of the {level:.1%} interval of the difference with these degrees of freedom"
          + (f" at SE_m / SE_H = {ratio:.2f}" if design == "independent" else "")
          + f": {c['t']:.1%} with t quantiles, {c['normal']:.1%} with normal quantiles (Monte Carlo SE {c['mc_se']:.2%}).")


def print_bounds(df, a, z, dof):
    rows = []
    for d in a.delta:
        g = group_bounds(df, d, a.design, a.group, z, dof)
        rows.append([f"±{d:g}", g["groups"], f"{g['expected']:.2f}", *(g[k] for k in LABELS)])
    print(f"\nUpper 95% bounds on the expected count, groups from column {a.group}")
    print(markdown(["Margin", "Groups", "Expected", *LABELS.values()], rows))


def print_claim(df, a, z, dof):
    scope = "each model and experiment" if a.claim == "content" else f"each of the {len(df)} contrasts"
    print(f"\nClaim: {a.claim}. Evidence required for {scope}: {required_evidence(a.claim, a.design, a.direction)}.")
    if a.claim == "response":
        print("Equivalence and the zero reference do not enter this claim.")
    if a.claim == "content":
        print(content_evidence(matched_report(pd.read_csv(a.matched), n_boot=0, holm_models=a.holm, experiment_order=a.experiment_order) if a.matched else None))
    counts = {f"±{d:g}": claim_counts(claim_table(df, d, a.design, a.claim, z, dof, a.direction, a.z_direction, bool(a.matched))) for d in a.delta}
    first = next(iter(counts.values()))
    print(markdown(["", *counts], [[k, *(number(c[k]) for c in counts.values())] for k in first]))
    print("Where the zero reference passes, an equivalence pass coincides with the verdict for a zero prediction.")


def cost_output(a, z, ap):
    states = pd.read_csv(a.cost)
    if "k" in states:
        if not (a.csv and a.delta) or a.design != "independent":
            ap.error("--cost with a generating model (column k) requires csv, --delta and --design independent")
        df = pd.read_csv(a.csv)
        if a.ratio <= 0 and "SE_m" not in df:
            ap.error("--cost with a generating model requires the column SE_m or --ratio above 0")
        beta = df["beta"] if "beta" in df else shrunken_effects(df["b_H"], df["SE_H"])
        SE_m = a.ratio * df["SE_H"] if a.ratio > 0 else df["SE_m"]
        side = df["direction"] if a.direction == "prespecified" else None
        print(f"Pass rates integrated over {len(df)} contrasts. True human effects: "
              + ("column beta." if "beta" in df else "empirical-Bayes estimates from b_H and SE_H.")
              + f" Direction: {a.direction}. Normal quantiles.")
        tables = {f"±{d:g}": state_rates(states, beta, df["SE_H"], SE_m, d, side=side, z=z, z_direction=a.z_direction) for d in a.delta}
    else:
        tables = {"supplied pass rates": states}
    for name, s in tables.items():
        loss = expected_loss(s, a.cost_ratio, a.rules)
        used = [r for r in RULES if r in s]
        label = s["state"] if "state" in s else range(1, len(s) + 1)
        print(f"\nPass rates, {name}")
        print(markdown(["State", "Probability", "Acceptable", *used],
                       [[n, f"{r.probability:g}", "yes" if r.acceptable else "no", *(f"{r[x]:.4f}" for x in used)] for n, (_, r) in zip(label, s.iterrows())]))
        print(f"\nExpected loss per 1,000 decisions, in missed acceptable predictions, {name}")
        print(markdown(["Rule", "False acceptances", "Misses", *(f"Loss at cost ratio {c:g}" for c in a.cost_ratio)],
                       [[r["rule"], f"{r['false_acceptances']:.4f}", f"{r['misses']:.4f}", *(f"{r[f'loss_{c:g}']:.4f}" for c in a.cost_ratio)] for _, r in loss.iterrows()]))
        for c in a.cost_ratio:
            best = loss["rule"][loss[f"lowest_{c:g}"]].tolist()
            print(f"Lowest at cost ratio {c:g}: {', '.join(best)}" + (" (tied)." if len(best) > 1 else "."))
        steps = switch_points(s, a.rules)
        print("Lowest-loss rule by cost ratio: " + "; ".join(f"{r.rule} from {r.cost_ratio:.3f}" for r in steps.itertuples()) + ".")
        print(f"The lowest loss is the lowest among these {len(loss)} candidates and these states; other rules were not compared.")
    if a.effect is not None:
        if not a.delta or a.ratio <= 0:
            ap.error("--effect requires --delta and --ratio above 0")
        side = None if a.direction == "observed" else 1 if a.effect >= 0 else -1
        for d in a.delta:
            print(f"\nRespondents per arm of the human benchmark for {a.power:.0%} power at ±{d:g}, true effect {a.effect:g}, a simulation with the same "
                  f"effect, SE_m / SE_H = {a.ratio:g}")
            rows = []
            for r in [r for r in a.rules if r in RULES] if a.rules else RULES:
                n = human_sample_size(r, a.effect, d, a.ratio, a.power, side=side, z=z, z_direction=a.z_direction, max_n=a.max_n)
                if n["n"] is None:
                    rows.append([r, f"not reached up to {a.max_n:,}", "", f"{n['highest_power']:.3f} at {n['n_at_highest']:,}"])
                else:
                    rows.append([r, f"{n['n']:,}", f"{n['holds_to']:,}" if n["holds_to"] else f"{a.max_n:,} (largest examined)",
                                 f"{n['highest_power']:.3f} at {n['n_at_highest']:,}"])
            print(markdown(["Rule", "n per arm", "Power holds up to", "Highest power"], rows))


# ------------------------------------------------------------------------------- scale and sham

COLUMNS = "columns match_id, study, b_H, SE_H, m, SE_m; optional sd_H, sd_m, length, cov_arms, and the column of --by"


def arms_by(real, control, by):
    """(value, real rows, control rows) for each value of the column by; one part without it."""
    if by is None:
        return [(None, real, control)]
    pick = lambda t, v: t if t is None or by not in t else t[t[by] == v]
    return [(v, pick(real, v), pick(control, v)) for v in real[by].unique()]


def units_note(*arms):
    if not all("sd_H" in x for x in arms if x is not None):
        print("note: no column sd_H in every table; effects without it are read as standardized", file=sys.stderr)


def scale_command(argv):
    ap = argparse.ArgumentParser(prog="zeroref scale", formatter_class=RAW,
                                 description="Scale of one or two simulated arms: calibration slope, SD ratio, error before and after scaling.")
    ap.add_argument("real", help=COLUMNS)
    ap.add_argument("control", nargs="?", help="matched-control arm with the same columns")
    ap.add_argument("--by", metavar="COLUMN", help="one analysis per value of this column, for example model")
    ap.add_argument("--length-tolerance", type=float, default=0.02)
    ap.add_argument("--items", help="write the scaled estimates to this file")
    a = ap.parse_args(argv)
    real, control = pd.read_csv(a.real), pd.read_csv(a.control) if a.control else None
    units_note(real)
    items = []
    for value, r, c in arms_by(real, control, a.by):
        if a.by:
            print(f"\n{a.by}: {value}")
        arms = {"real": r} | ({} if c is None else {"control": c.merge(r[["match_id", "sd_H"]], on="match_id", how="left")
                                                    if "sd_H" in r and "sd_H" not in c else c})
        res = {k: scale(x) for k, x in arms.items()}
        keys = list(dict.fromkeys(k for s, _ in res.values() for k in s))
        print(markdown(["Scale", *res], [[k, *(number(s.get(k, np.nan)) for s, _ in res.values())] for k in keys]))
        if c is not None:
            print("\n" + markdown(["Match quality", ""], [[k, number(v)] for k, v in match_arms(r, c, a.length_tolerance)[1].items()]))
        items += [t.assign(arm=k, **({a.by: value} if a.by else {})) for k, (_, t) in res.items()]
    if a.items:
        pd.concat(items, ignore_index=True).to_csv(a.items, index=False)


def matched_command(argv):
    ap = argparse.ArgumentParser(prog="zeroref matched", formatter_class=RAW,
                                 description="Matched-control test of A per model: r0 of both arms, the p-values of exchange, scaled exchange and "
                                             "influence, their maximum p, and Holm adjustment over the models of --holm.")
    ap.add_argument("table", help="columns model, experiment, contrast, b, real, control; other columns are ignored")
    ap.add_argument("--rows", type=int, default=99_999, help="random sign rows after the observed one")
    ap.add_argument("--seed", type=int, default=20261219)
    ap.add_argument("--holm", nargs="+", metavar="MODEL", help="models of the Holm family; default all models in the table")
    ap.add_argument("--experiment-order", choices=EXPERIMENT_ORDERS, default="sorted",
                    help="numbering of the experiments for the random signs: sorted by their labels, whatever the order of the rows (default), or by first appearance in the table")
    ap.add_argument("--out", help="write the result to this file instead of the standard output")
    a = ap.parse_args(argv)
    out = matched(pd.read_csv(a.table), a.rows, a.seed, a.holm, a.experiment_order)
    if a.out:
        out.to_csv(a.out, index=False, lineterminator="\n")
    else:
        print(out.to_csv(index=False, lineterminator="\n"), end="")


def report_command(argv):
    ap = argparse.ArgumentParser(prog="zeroref report", formatter_class=RAW,
                                 description="Results table of the matched-control experiment per model: passes of both arms at the margin (all and where "
                                             "the zero reference fails, also after scaling by the held-out slope, with and without a positive slope required), passes with the human direction, r0 and A with its "
                                             "interval, the p-values of the registered test with Holm adjustment, the p-values of each arm alone, "
                                             "the raw error difference and the calibrated error difference D with intervals.")
    ap.add_argument("table", help="columns model, experiment, contrast, b, real, control, se_h, se_real, se_control")
    ap.add_argument("--holm", nargs="+", metavar="MODEL",
                    help="models of the Holm family; default all models in the table (the registered test names the three open-weight models); "
                         "a model outside the family gets its unadjusted p, and a model of the family with fewer than two experiments stays in it with p = 1")
    ap.add_argument("--delta", type=float, default=0.20, help="margin of the passes")
    ap.add_argument("--z", type=float, default=Z_DEFAULT, help="critical value of the equivalence interval, the zero reference and the one-sided direction test")
    ap.add_argument("--rows", type=int, default=99_999, help="random sign rows of the test after the observed one")
    ap.add_argument("--seed", type=int, default=20261219, help="seed of the signs of the test")
    ap.add_argument("--n-boot", type=int, default=10_000, help="resamples of the experiments for the intervals; 0 leaves the intervals out")
    ap.add_argument("--boot-seed", type=int, default=20261220, help="seed of the resampling of experiments")
    ap.add_argument("--experiment-order", choices=EXPERIMENT_ORDERS, default="sorted",
                    help="numbering of the experiments for the random signs and the resamples: sorted by their labels, whatever the order of the rows (default), or by first appearance in the table")
    ap.add_argument("--out", help="write the result to this file instead of the standard output")
    a = ap.parse_args(argv)
    out = matched_report(pd.read_csv(a.table), a.rows, a.seed, a.n_boot, a.boot_seed, a.holm, a.delta, a.z, a.experiment_order)
    if a.out:
        out.to_csv(a.out, index=False, lineterminator="\n")
    else:
        print(out.to_csv(index=False, lineterminator="\n"), end="")


def calibrated_command(argv):
    ap = argparse.ArgumentParser(prog="zeroref calibrated", formatter_class=RAW,
                                 description="Calibrated passes where the zero reference fails, per model: both arms (held-out slope, zero where negative), "
                                             "their difference with its interval, the one-sided p-values of exchange and sign, their maximum p, and Holm adjustment.")
    ap.add_argument("table", help="columns model, experiment, contrast, b, real, control, se_h, se_real, se_control; experiment holds the resampled units")
    ap.add_argument("--holm", nargs="+", metavar="MODEL", help="models of the Holm family; default all models in the table")
    ap.add_argument("--delta", type=float, default=0.20, help="margin of the passes")
    ap.add_argument("--z", type=float, default=Z_DEFAULT, help="critical value of the equivalence interval and the zero reference")
    ap.add_argument("--rows", type=int, default=99_999, help="random sign rows of the test after the observed one")
    ap.add_argument("--seed", type=int, default=20261219, help="seed of the signs of the test")
    ap.add_argument("--n-boot", type=int, default=10_000, help="resamples of the experiments for the interval; 0 leaves the interval out")
    ap.add_argument("--boot-seed", type=int, default=20261220, help="seed of the resampling of experiments")
    ap.add_argument("--experiment-order", choices=EXPERIMENT_ORDERS, default="sorted",
                    help="numbering of the experiments for the random signs and the resamples: sorted by their labels, whatever the order of the rows (default), or by first appearance in the table")
    ap.add_argument("--out", help="write the result to this file instead of the standard output")
    a = ap.parse_args(argv)
    out = calibrated_passes(pd.read_csv(a.table), a.rows, a.seed, a.n_boot, a.boot_seed, a.holm, a.delta, a.z, a.experiment_order)
    if a.out:
        out.to_csv(a.out, index=False, lineterminator="\n")
    else:
        print(out.to_csv(index=False, lineterminator="\n"), end="")


def decision_command(argv):
    ap = argparse.ArgumentParser(prog="zeroref decision", formatter_class=RAW,
                                 description="Use of the simulated effects in two decisions, per model. break-even: accepted shares h (real) and f (control) of the "
                                             "rules T, TN, TD2, D and calibrated TN, h / f with its interval, and whether the loss is below that of accept none "
                                             "(cost ratio x odds < h / f). choice: mean human effect in the predicted direction of the experiments with the "
                                             "largest predicted size, of all experiments, and the difference, with intervals.")
    ap.add_argument("quantity", choices=("break-even", "choice"))
    ap.add_argument("table", help="columns model, experiment, contrast, b, real, control, se_h, se_real, se_control; experiment holds the resampled units")
    ap.add_argument("--delta", type=float, default=0.20, help="break-even: margin of the passes")
    ap.add_argument("--z", type=float, default=Z_DEFAULT, help="break-even: critical value of the equivalence interval, the zero reference and the one-sided direction test")
    ap.add_argument("--cost-ratio", type=float, nargs="+", default=[1.0], help="break-even: cost of one false acceptance over the cost of one miss")
    ap.add_argument("--odds", type=float, default=1.0, help="break-even: prior odds of a nonresponsive to an acceptable simulator")
    ap.add_argument("--share", type=float, default=0.25, help="choice: share of the experiments chosen")
    ap.add_argument("--uncalibrated", action="store_true", help="choice: predicted size |m| in place of the calibrated size |c m|")
    ap.add_argument("--choose-from", metavar="COLUMN", default="experiment",
                    help="choice: column of the experiments to choose from, when a unit of the column experiment holds several of them")
    ap.add_argument("--n-boot", type=int, default=10_000, help="resamples of the experiments for the intervals; 0 leaves the intervals out")
    ap.add_argument("--boot-seed", type=int, default=20261220, help="seed of the resampling of experiments")
    ap.add_argument("--experiment-order", choices=EXPERIMENT_ORDERS, default="sorted",
                    help="numbering of the experiments for the resamples: sorted by their labels, whatever the order of the rows (default), or by first appearance in the table")
    ap.add_argument("--out", help="write the result to this file instead of the standard output")
    a = ap.parse_args(argv)
    table = pd.read_csv(a.table)
    if a.quantity == "break-even":
        out = break_even(table, a.cost_ratio, a.odds, a.n_boot, a.boot_seed, a.delta, a.z, a.experiment_order)
    else:
        out = choose_experiments(table, a.share, not a.uncalibrated, a.choose_from, a.n_boot, a.boot_seed, a.experiment_order)
    if a.out:
        out.to_csv(a.out, index=False, lineterminator="\n")
    else:
        print(out.to_csv(index=False, lineterminator="\n"), end="")


def sham_command(argv):
    ap = argparse.ArgumentParser(prog="zeroref sham", formatter_class=RAW,
                                 description="Real stimuli against a matched control: A (alignment), D (error after calibration), one-sided p values from sign "
                                             "flips by experiment, intervals from resampled experiments, match quality, and single contrasts.")
    ap.add_argument("real", help=COLUMNS)
    ap.add_argument("control", help="matched-control arm with the same columns")
    ap.add_argument("--arms", choices=ARM_INPUTS, default="paired",
                    help="sampling of the two simulated estimates of a contrast: paired needs cov_arms for the single contrasts")
    ap.add_argument("--by", metavar="COLUMN", help="one analysis per value of this column, for example model")
    ap.add_argument("--flips", type=int, default=99_999)
    ap.add_argument("--n-boot", type=int, default=10_000)
    ap.add_argument("--length-tolerance", type=float, default=0.02)
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--experiment-order", choices=EXPERIMENT_ORDERS, default="sorted",
                    help="numbering of the experiments for the random signs and the resamples: sorted by their labels, whatever the order of the rows (default), or by first appearance in the table")
    ap.add_argument("--items", help="write the single contrasts to this file")
    a = ap.parse_args(argv)
    real, control = pd.read_csv(a.real), pd.read_csv(a.control)
    units_note(real)
    items = []
    for value, r, c in arms_by(real, control, a.by):
        if a.by:
            print(f"\n{a.by}: {value}")
        s = sham(r, c, a.arms, a.flips, a.n_boot, a.seed, length_tolerance=a.length_tolerance, experiment_order=a.experiment_order)
        label = {"A": "A, real minus control alignment", "D": "D, control minus real error after calibration"}
        print(markdown(["Statistic", "Estimate", "One-sided p", "95% interval"],
                       [[label[k], number(x.estimate), number(x.p, 5), "not estimable" if np.isnan(x.low) else f"[{x.low:.3f}, {x.high:.3f}]"]
                        for k, x in s["statistics"].iterrows()]))
        if "real" in s:
            print("\n" + markdown(["Scale, matched contrasts", "real", "control"], [[k, number(v), number(s["control"][k])] for k, v in s["real"].items()]))
        print("\n" + markdown(["Match quality", ""], [[k, number(v)] for k, v in s["quality"].items()]))
        t = s["items"]
        tested = t["status"] == "tested"
        print(f"\nSingle contrasts, two-sided: {int(tested.sum())} tested, {int((~tested).sum())} unresolved, "
              f"{int((t['p'] < 0.05).sum())} with p < .05, {int((t['p_holm'] < 0.05).sum())} after Holm adjustment.")
        if a.arms == "paired" and (~tested).any():
            print("Unresolved contrasts lack the covariance of the two arms (cov_arms) or a positive standard error.")
        items.append(t.assign(**({a.by: value} if a.by else {})))
    if a.items:
        pd.concat(items, ignore_index=True).to_csv(a.items, index=False)


def neutral_command(argv):
    ap = argparse.ArgumentParser(prog="zeroref neutral", formatter_class=RAW,
                                 description="Neutral texts for a matched control arm: every stimulus text keeps its page frames, participant-action lines, "
                                             "paragraphs and length, and its other words are replaced by complete sentences of a neutral passage.")
    ap.add_argument("stimuli", help="columns text_id, group, text; every text of a group gets its own passage")
    ap.add_argument("passages", help="columns passage_id, sentence, one row per sentence in source order")
    ap.add_argument("--tokenizer", nargs="+", metavar="FILE", help="tokenizer.json files; the length is then matched in the tokens of every model, "
                                                                   "in place of words (needs the package tokenizers)")
    ap.add_argument("--tolerance", type=float, default=0.02, help="largest relative difference in length")
    ap.add_argument("--least", type=int, default=2, help="difference in length that is always accepted, in words or tokens")
    ap.add_argument("--keep", nargs="+", metavar="PATTERN", default=list(KEEP),
                    help="regular expressions of the lines that stay as they are, matched against the whole line; default "
                         + " and ".join(f'"{k}"' for k in KEEP))
    ap.add_argument("--seed", type=int, default=1, help="seed of the allocation of passages")
    ap.add_argument("--out", required=True, help="write one row per text to this file")
    a = ap.parse_args(argv)
    counters = [token_counter(f) for f in a.tokenizer] if a.tokenizer else [words]
    out = neutral_texts(pd.read_csv(a.stimuli), pd.read_csv(a.passages), counters, a.tolerance, a.least, a.keep, a.seed)
    out.to_csv(a.out, index=False, lineterminator="\n")
    rows = [[name, number(float(v))] for j, name in enumerate(a.tokenizer or ["words"]) for v in
            [(out[f"neutral_length_{j + 1}"] - out[f"length_{j + 1}"]).abs().max()]]
    print(f"{len(out)} texts in {out['group'].nunique()} groups; {int((out['deviation'] <= 1).sum())} within the length bound.")
    print(markdown(["Length in", "Largest absolute difference"], rows))


if __name__ == "__main__":
    main()
