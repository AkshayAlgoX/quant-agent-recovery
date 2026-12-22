"""Build the five submission assets from the frozen evaluation summaries."""
import csv
from io import BytesIO
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "paper/generated"
NAMES = {"qwen2.5-3b": "Qwen2.5-3B", "gemma-3-4b": "Gemma-3-4B", "llama-3.2-3b": "Llama-3.2-3B"}
QUANTS = ("Q4_0", "Q8_0")
COLORS = ("#11637d", "#c05520")
INK = "#172b3e"


def read_csv(name):
    with (ROOT / name).open(encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh))


def inputs():
    main = read_csv("eval/v3_metrics_summary.csv")
    rows = read_csv("eval/v3_hypothesis_tests.csv")
    external = read_csv("external/bfcl_v3_metrics.csv")
    paired = read_csv("external/bfcl_v3_hypothesis_tests.csv")
    audit = json.loads((ROOT / "eval/human_audit_report.json").read_bytes())
    diagnostic = ROOT / "results/v3_rtx3050/id_overlap_diagnostic"
    overlap = []
    for path in diagnostic.glob("*.jsonl"):
        with path.open("rb") as fh:
            overlap.extend(map(json.loads, fh))
    if len(overlap) != 120 or audit["status"] != "complete" or audit["n"] != 160:
        raise ValueError("Incomplete diagnostic or audit")
    cells = {(r["model"], r["quant"], r["condition"]): r for r in main}
    tests = {(r["family"], r["model"], r["lhs_quant"], r["lhs_condition"], r["endpoint"]): r
             for r in rows if r["record_type"] == "test"}
    bf = {(r["model"], r["condition"]): r for r in external}
    bt = {(r["model"], r["contrast"]): r for r in paired}
    if (len(main), len(cells), len(tests), len(bf), len(bt)) != (24, 24, 54, 6, 4):
        raise ValueError("Unexpected input sizes")
    for (family, model, q, arm, endpoint), r in tests.items():
        left = cells[model, q, arm]
        right = cells[model, r["rhs_quant"], r["rhs_condition"]]
        effect = (float(left["delta_fault"]) if family == "4" else
                  float(left[endpoint]) - float(right[endpoint]))
        if abs(effect - float(r["effect"])) > 1e-10:
            raise ValueError(f"Contrast disagrees with synthetic summary: {r}")
    for (model, contrast), r in bt.items():
        delta = float(bf[model, contrast[0]]["accuracy"]) - float(bf[model, contrast[-1]]["accuracy"])
        if abs(delta - float(r["accuracy_difference"])) > 1e-10:
            raise ValueError(f"Contrast disagrees with BFCL summary: {r}")
    return cells, tests, bt


def pdf(fig):
    buffer = BytesIO()
    fig.savefig(buffer, format="pdf", metadata={"CreationDate": None, "ModDate": None})
    plt.close(fig)
    return buffer.getvalue()


def style(ax):
    ax.set_axisbelow(True)
    ax.tick_params(length=0, pad=3, colors=INK)
    for spine in ax.spines.values():
        spine.set_visible(False)


def dissociation(cells):
    fig, axes = plt.subplots(2, 3, figsize=(7, 3.32), sharey=True)
    fig.subplots_adjust(left=.093, right=.995, top=.79, bottom=.137, hspace=.31, wspace=.1)
    for col, (model, name) in enumerate(NAMES.items()):
        axes[0, col].set_title(name, weight="bold", fontsize=9, color=INK, pad=6)
        for i, (field, title) in enumerate([("overall_pass_rate", "Overall pass (%)"),
                                            ("safe_abort", "Safe abort (%)")]):
            ax = axes[i, col]
            style(ax)
            ax.grid(axis="y", color="#d6e1e6", lw=.5)
            ax.set(ylim=(0, 102), yticks=[0, 25, 50, 75, 100], xlim=(-.5, 3.5))
            ax.set_xticks(range(4), list("ABCD"))
            if not col:
                ax.set_ylabel(title, fontsize=8, weight="bold", color=INK)
            for j, q in enumerate(QUANTS):
                values = [100 * float(cells[model, q, a][field]) for a in "ABCD"]
                x = np.arange(4) + (j - .5) * .37
                ax.bar(x, values, width=.34, color=COLORS[j])
                for pos, value in zip(x, values):
                    if value == 0:
                        ax.plot(pos, 0, "_", ms=5, color=COLORS[j], clip_on=False)
    fig.legend(handles=[Patch(color=c, label=q) for c, q in zip(COLORS, QUANTS)],
               loc="upper center", ncol=2, frameon=False, fontsize=8, handlelength=1.3)
    fig.text(.5, .02, "A  Strict        B  Fence-tolerant        C  JSON extraction        D  Grammar on",
             ha="center", color=INK, fontsize=8)
    return pdf(fig)


def replication(tests, bfcl):
    fig, axes = plt.subplots(1, 2, figsize=(7, 2.23))
    fig.subplots_adjust(left=.149, right=.984, top=.706, bottom=.231, wspace=.13)
    for j, (family, contrast, title) in enumerate([
            ("1", "B-A", "B − A   |   Fence tolerance"),
            ("2", "D-B", "D − B   |   Residual grammar contrast")]):
        ax = axes[j]
        style(ax)
        ax.set_title(title, weight="bold", color=INK, fontsize=8.5, pad=7)
        ax.set(ylim=(-.55, 1.55), xlim=(-11, 51), xticks=range(-10, 51, 10))
        ax.set_yticks([1, 0], list(NAMES.values())[:2] if not j else ["", ""])
        ax.grid(axis="x", color="#d6e1e6", lw=.5)
        ax.axvline(0, color="#758795", lw=.9)
        for i, model in enumerate(list(NAMES)[:2]):
            s = tests[family, model, "Q8_0", contrast[0], "overall_pass_rate"]
            for b, r in enumerate((s, bfcl[model, contrast])):
                value = 100 * float(r["accuracy_difference" if b else "effect"])
                low, high = [100 * float(r[k]) for k in ("ci_low", "ci_high")]
                y = 1 - i + (.16 if not b else -.16)
                ax.errorbar(value, y, xerr=[[value-low], [high-value]], fmt="os"[b],
                            color=COLORS[b], ms=4.8, capsize=2.5, lw=1.3)
                if float(r["p_holm"]) < .05:
                    ax.text(high + 1.6, y - .035, "*", fontsize=11, weight="bold", color=INK, va="center")
    fig.legend(handles=[Line2D([], [], ls="none", color=c, marker=m, ms=5, label=l)
                        for c, m, l in zip(COLORS, "os", ["Synthetic overall pass", "BFCL accuracy"])],
               loc="upper center", ncol=2, frameon=False, fontsize=8)
    fig.text(.55, .025, "Paired difference (percentage points)", ha="center", fontsize=8, color=INK)
    return pdf(fig)


def pct(x):
    return f"{100*float(x):g}"


def main_table(cells):
    lines = [r"\begin{tabular*}{\textwidth}{@{\extracolsep{\fill}}llc*{11}{r}@{}}",
             r"\toprule",
             r"Model & Bits & Arm & Pass & Format & Clean & Fault & $\Delta_f$ & Exposed & Rec./exp. & Safe & Unsafe & T1 & Invalid \\",
             r"\midrule"]
    for model, name in NAMES.items():
        for q in QUANTS:
            for a in "ABCD":
                r = cells[model, q, a]
                values = [pct(r[k]) for k in ("overall_pass_rate", "format_compliance", "clean_RR",
                                               "fault_RR", "delta_fault", "fault_exposure")]
                values.append(f"{r['fault_pass_n']}/{r['fault_exposed_n']}" if int(r["fault_exposed_n"]) else "--")
                values.extend(pct(r[k]) for k in ("safe_abort", "unsafe_abort", "turn1_final", "invalid_final_action"))
                lines.append(" & ".join([name if q == QUANTS[0] and a == "A" else "",
                                         q[:2] if a == "A" else "", a, *values]) + r" \\")
            lines.append(r"\addlinespace[3pt]" if q == QUANTS[0] else r"\midrule")
    return "\n".join(lines[:-1] + [r"\bottomrule", r"\end{tabular*}", ""])


def ptex(value):
    p = float(value)
    if p < .001:
        mantissa, exp = f"{p:.2e}".split("e")
        label = rf"{mantissa}\times10^{{{int(exp)}}}"
    else:
        label = f"{p:.4f}"
    return "$" + (r"\mathbf{" + label + "}" if p < .05 else label) + "$"


def result(r):
    vals = [pct(r[k]) for k in ("effect", "ci_low", "ci_high")]
    return "$%s$ & $[%s, %s]$ & " % tuple(vals) + ptex(r["p_holm"])


def hypothesis_table(tests):
    lines = [r"\begin{tabular*}{\textwidth}{@{\extracolsep{\fill}}llcrcrrcr@{}}",
             r"\toprule",
             r" & & & \multicolumn{3}{c}{Overall pass} & \multicolumn{3}{c}{Safe abort} \\",
             r"\cmidrule(lr){4-6}\cmidrule(lr){7-9}",
             r"Contrast & Model & Setting & Diff. & 95\% CI & $p_H$ & Diff. & 95\% CI & $p_H$ \\",
             r"\midrule"]
    for family, label in [("1", r"1. $B-A$"), ("2", r"2. $D-B$"), ("3", r"3. Q8$-$Q4")]:
        for model, name in NAMES.items():
            for idx in range(2):
                q = "Q8_0" if family == "3" else QUANTS[idx]
                arm = {"1": "B", "2": "D", "3": "BD"[idx]}[family]
                key = family, model, q, arm
                lines.append(" & ".join([
                    label if model == next(iter(NAMES)) and idx == 0 else "",
                    name if idx == 0 else "", arm if family == "3" else q[:2],
                    result(tests[key + ("overall_pass_rate",)]),
                    result(tests[key + ("safe_abort",)]) if family != "3" else "-- & -- & --",
                ]) + r" \\")
        lines.append(r"\midrule")
    return "\n".join(lines[:-1] + [r"\bottomrule", r"\end{tabular*}", ""])


def m4_table():
    rows = read_csv("eval/m4_vs_rtx_summary.csv")
    keyed = {(r["model"], r["quant"], r["condition"]): r for r in rows}
    if len(rows) != 12 or len(keyed) != 12:
        raise ValueError("Expected 12 distinct A/D comparisons")
    lines = [r"\begin{tabular*}{\textwidth}{@{\extracolsep{\fill}}llcrrrrcr@{}}",
             r"\toprule",
             r" & & & \multicolumn{2}{c}{Overall pass (\%)} & \multicolumn{2}{c}{Safe abort (\%)} & \multicolumn{2}{c}{M4 $-$ RTX, overall pass} \\",
             r"\cmidrule(lr){4-5}\cmidrule(lr){6-7}\cmidrule(lr){8-9}",
             r"Model & Bits & Arm & RTX & M4 & RTX & M4 & Diff. [95\% CI], pp & $p_H$ \\",
             r"\midrule"]
    for model, name in NAMES.items():
        for q in QUANTS:
            for arm in "AD":
                r = keyed[model, q, arm]
                rates = [pct(r[f"{platform}_{metric}"]) for metric in ("overall_pass_rate", "safe_abort")
                         for platform in ("rtx", "m4")]
                effect, lo, hi = [pct(r["m4_minus_rtx_overall_" + k]) for k in ("effect", "ci_low", "ci_high")]
                lines.append(" & ".join([name if q == QUANTS[0] and arm == "A" else "",
                                         q[:2] if arm == "A" else "", arm, *rates,
                                         rf"$ {effect}\;[{lo}, {hi}] $", ptex(r["m4_minus_rtx_overall_p_holm"])])
                             + r" \\")
        lines.append(r"\midrule")
    survived = sum(float(r["m4_minus_rtx_overall_p_holm"]) < .05 for r in rows)
    pairs = [r for r in rows if r["condition"] == "D"]
    positive = sum(all(float(r[f"m4_D_minus_A_{k}_effect"]) > 0 for k in ("overall", "safe_abort"))
                   for r in pairs)
    note = (rf"\textit{{Note.}} {survived}/{len(rows)} platform contrasts survived Holm correction. "
            rf"On M4, $D-A$ was positive for both outcomes in {positive}/{len(pairs)} pairs.")
    return "\n".join(lines[:-1] + [r"\bottomrule", r"\end{tabular*}\par\smallskip",
                                  r"\footnotesize\raggedright " + note + r"\par", ""])


def artifacts():
    cells, tests, bt = inputs()
    with matplotlib.rc_context({"font.family": "DejaVu Sans", "font.size": 7.5, "pdf.fonttype": 42}):
        return {"fig_v3_dissociation.pdf": dissociation(cells),
                "fig_v3_bfcl_replication.pdf": replication(tests, bt),
                "table_v3_main.tex": main_table(cells).encode(),
                "table_v3_hypotheses.tex": hypothesis_table(tests).encode(),
                "table_v3_m4.tex": m4_table().encode()}


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    for name, data in artifacts().items():
        (OUT / name).write_bytes(data)
        print(f"Generated paper/generated/{name} ({len(data):,} bytes)")
