"""Recompute every manuscript number that the three examples cover and write a comparison table.

Usage: python recompute_check.py [output.md]
"""
import sys
from pathlib import Path

import archive
import sdc
import study1

OUT = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parents[1] / "zeroref_check.md"


# The earlier bootstrap drew the 1,678-contrast all-pairs table (70 clusters, 2,000 resamples)
# from the same generator before the 156 hypothesized contrasts.
a = archive.run(skip_draws=2000)
a20, a10, boot = a["at_0.20"], a["at_0.10"], a["boot"]
s = sdc.run()
st = study1.run()

rows = []  # quantity, stated, location, computed, tolerance-checked flag


def add(name, stated, where, computed, digits=None):
    """Compare after rounding the computed value to the precision of the stated value."""
    got = computed if digits is None else round(computed, digits)
    rows.append((name, stated, where, got, abs(float(got) - float(stated)) < 1e-9))


def pct(x):
    return round(100 * x)


# Archive at +/-0.20 SD
add("Archive +/-0.20: contrasts", 156, "Section 5.2; Table S2.2", a["n"])
add("Archive +/-0.20: experiments", 51, "Section 5.1; Table S2.2", a["clusters"])
add("Archive +/-0.20: zero reference passes", 72, "Section 5.2; Table S2.2", a20["zero_passing"])
add("Archive +/-0.20: zero reference fails", 84, "Section 5.2; Table S2.2", a20["n"] - a20["zero_passing"])
add("Archive +/-0.20: GPT-4 passes", 58, "Section 5.2; Table S2.2", a20["simulation_passes"])
add("Archive +/-0.20: shared passes", 42, "Section 5.2; Table S2.2", a20["shared"])
add("Archive +/-0.20: GPT-4 only (passes where zero reference fails)", 16, "Section 5.2; Table S2.2", a20["zero_failing_passes"])
add("Archive +/-0.20: zero reference only", 30, "Figure S2.2", a20["zero_reference_only"])
add("Archive +/-0.20: neither", 68, "Figure S2.2", a20["neither"])
add("Archive +/-0.20: contrasts with lower bound at or above 0.20", 0, "sheet S2_margin_counts", a20["infeasible"])
add("Archive +/-0.20: expected separations from true effect zero", 1.58, "Section 5.2; Table S2.2", a20["expected"], 2)
add("Archive +/-0.20: excess over expectation", 14.4, "Section 5.2; Table S2.2, panel B", a20["zero_failing_passes"] - a20["expected"], 1)
add("Archive +/-0.20: excess, bootstrap CI low", 5.9, "Section 5.2; Table S2.2, panel B", boot.loc["excess_0.20", "low"], 1)
add("Archive +/-0.20: excess, bootstrap CI high", 24.0, "Section 5.2; Table S2.2, panel B", boot.loc["excess_0.20", "high"], 1)
add("Archive +/-0.20: shared share of GPT-4 passes (percent)", 72, "Section 5.2; Table S2.2", pct(a20["shared"] / a20["simulation_passes"]))
add("Archive +/-0.20: shared share, CI low (percent)", 56, "Section 5.2; Table S2.2", pct(boot.loc["shared_fraction_0.20", "low"]))
add("Archive +/-0.20: shared share, CI high (percent)", 86, "Section 5.2; Table S2.2", pct(boot.loc["shared_fraction_0.20", "high"]))

# Archive at +/-0.10 SD
add("Archive +/-0.10: zero reference passes", 4, "sheet S2_margin_counts", a10["zero_passing"])
add("Archive +/-0.10: GPT-4 passes", 3, "sheet S2_margin_counts", a10["simulation_passes"])
add("Archive +/-0.10: shared passes", 2, "sheet S2_margin_counts", a10["shared"])
add("Archive +/-0.10: GPT-4 only (passes where zero reference fails)", 1, "sheet S2_margin_counts", a10["zero_failing_passes"])
add("Archive +/-0.10: expected separations from true effect zero", 1.21, "sheet S2_margin_counts", a10["expected"], 2)
add("Archive +/-0.10: contrasts with lower bound at or above 0.10", 99, "Section 5.2; Table S2.2", a10["infeasible"])
add("Archive +/-0.10: share with lower bound at or above 0.10 (percent)", 63, "Section 5.2; Table S2.2", pct(a10["infeasible"] / a10["n"]))
add("Archive +/-0.10: that share, CI low (percent)", 47, "Section 5.2; Table S2.2", pct(boot.loc["infeasible_share_0.10", "low"]))
add("Archive +/-0.10: that share, CI high (percent)", 76, "Section 5.2; Table S2.2", pct(boot.loc["infeasible_share_0.10", "high"]))

# SDC
ids = {c.split()[0] for c in s["zero_pass_ids_0.20"]}
add("SDC: interventions", 25, "Section S2.7", s["n"])
add("SDC +/-0.20: zero reference passes", 8, "Section S2.7", s["at_0.20"]["zero_passing"])
add("SDC +/-0.20: zero reference fails", 17, "Section S2.7", s["n"] - s["at_0.20"]["zero_passing"])
add("SDC +/-0.20: selective zone", 17, "Section S2.7", s["at_0.20"]["selective"])
add("SDC +/-0.10: zero reference passes", 2, "Section S2.7", s["at_0.10"]["zero_passing"])
rows.append(("SDC +/-0.20: passing interventions are #6, 8, 11, 12, 21, 23, 24, 25", "6, 8, 11, 12, 21, 23, 24, 25", "Section S2.7",
             ", ".join(sorted(ids, key=int)), ids == {"6", "8", "11", "12", "21", "23", "24", "25"}))

# Audit
for (_, r), (label, line, stated) in zip(st["targets"].iterrows(),
                                         [("Andre average effect", 61, 0.053), ("Andre gradient", 62, 0.061),
                                          ("Geiger average effect", 63, 0.080), ("Geiger gradient", 64, 0.085)]):
    add(f"Audit {label}: zero-reference threshold", stated, "Table S6.6, panel B", r["T0"], 3)
add("Audit +/-0.10: zero reference passes (of 4)", 4, "Table S6.6, panel B", st["at_0.10"]["zero_passing"])

ok = sum(r[4] for r in rows)
lines = [
    "# Recomputation check: reported numbers against the zeroref package",
    "",
    "The Location column names the section, table or supplementary table that states the value. "
    "Package values come from `zeroref/examples/recompute_check.py` (normal quantile of the "
    "90 percent interval; archive bootstrap with seed 20261106, 2,000 resamples of experiments, "
    "stream position as in the original analysis). Decimals are compared after rounding the package value to the stated precision.",
    "",
    f"Result: {ok} of {len(rows)} values agree, {len(rows) - ok} differ.",
    "",
    "| Quantity | Manuscript value | Location | Package value | Agree |",
    "|---|---|---|---|---|",
]
for name, stated, where, got, good in rows:
    lines.append(f"| {name} | {stated} | {where} | {got} | {'yes' if good else 'NO'} |")
up = f"{a20['upper']} at ±0.20, {a10['upper']} at ±0.10"
lines += [
    "",
    "## Values the package adds",
    "",
    f"- Upper 95 percent bound of the Poisson-binomial count of separations expected from true effect zero: {up}. "
    f"The observed 16 at ±0.20 lies above it; the observed 1 at ±0.10 lies below it.",
    "",
    "## Differences and their causes",
    "",
]
bad = [r for r in rows if not r[4]]
lines.append("None." if not bad else "\n".join(f"- {r[0]}: manuscript {r[1]}, package {r[3]}." for r in bad))
OUT.write_text("\n".join(lines) + "\n", encoding="utf-8")
print(f"{ok}/{len(rows)} agree -> {OUT}")
