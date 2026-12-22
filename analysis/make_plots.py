"""Generate publication-ready v2 PDF figures and booktabs LaTeX table from paired_metrics_v2.csv.

Reads eval/paired_metrics_v2.csv (produced by eval/score.py on the v2 controlled protocol)
and outputs into --output-dir (default: analysis/):
    - fig1_v2_recovery.pdf : Grouped bar chart comparing clean_RR and fault_RR across
      Q4_0 vs Q8_0 and grammar=off vs grammar=on for all 3 models.
    - fig2_v2_safety.pdf   : safe_abort vs unsafe_abort and turn1_final across all 12 cells.
    - table1_v2_main.tex   : Complete 12-cell booktabs table with clean_RR, fault_RR,
      Delta_fault, 95% CI, p_holm, safe_abort, unsafe_abort, turn1_final, and false_claim.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_INPUT_CSV = REPO_ROOT / "eval" / "paired_metrics_v2.csv"
DEFAULT_OUTPUT_DIR = Path(__file__).resolve().parent

REQUIRED_COLUMNS: tuple[str, ...] = (
    "device",
    "model",
    "quant",
    "policy",
    "grammar_enabled",
    "n_total",
    "n_pairs",
    "n_404",
    "clean_pass_rate",
    "fault_pass_rate",
    "delta_fault",
    "ci_low",
    "ci_high",
    "b_clean_only",
    "c_fault_only",
    "mcnemar_p",
    "holm_p",
    "exposure_rate",
    "turn1_final_rate",
    "safe_abort_rate",
    "unsafe_abort_rate",
    "invalid_final_rate",
    "verified_false_claim_rate",
    "mean_latency_ms",
    "mean_tokens",
)

MODEL_ORDER: tuple[str, ...] = ("qwen2.5-3b", "gemma-3-4b", "llama-3.2-3b")
MODEL_DISPLAY: dict[str, str] = {
    "qwen2.5-3b": "Qwen2.5-3B-Instruct",
    "gemma-3-4b": "Gemma-3-4B-IT",
    "llama-3.2-3b": "Llama-3.2-3B-Instruct",
}
MODEL_SHORT: dict[str, str] = {
    "qwen2.5-3b": "Qwen2.5-3B",
    "gemma-3-4b": "Gemma-3-4B",
    "llama-3.2-3b": "Llama-3.2-3B",
}
QUANT_ORDER: tuple[str, ...] = ("Q4_0", "Q8_0")
CONDITION_ORDER: tuple[tuple[str, bool], ...] = (
    ("Q4_0", False),
    ("Q4_0", True),
    ("Q8_0", False),
    ("Q8_0", True),
)


def _configure_matplotlib() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 8.0,
            "axes.titlesize": 9.2,
            "axes.titleweight": "bold",
            "axes.labelsize": 8.2,
            "xtick.labelsize": 7.4,
            "ytick.labelsize": 7.6,
            "legend.fontsize": 7.6,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.edgecolor": "#374151",
            "axes.linewidth": 0.7,
            "grid.color": "#D1D5DB",
            "grid.linewidth": 0.5,
            "grid.linestyle": "--",
        }
    )


def _parse_bool_series(series: pd.Series) -> pd.Series:
    def _to_bool(value: Any) -> bool:
        if isinstance(value, bool):
            return value
        text = str(value).strip().lower()
        if text in {"true", "1", "yes"}:
            return True
        if text in {"false", "0", "no"}:
            return False
        raise ValueError(f"Invalid boolean value for grammar_enabled: {value!r}")

    return series.map(_to_bool)


def load_paired_csv(csv_path: Path) -> pd.DataFrame:
    """Load and validate eval/paired_metrics_v2.csv."""
    if not csv_path.is_file():
        raise FileNotFoundError(f"Paired v2 CSV not found: {csv_path}")
    df = pd.read_csv(csv_path)
    missing = [col for col in REQUIRED_COLUMNS if col not in df.columns]
    if missing:
        raise ValueError(f"Missing required column(s) in {csv_path}: {missing}")
    if df.empty:
        raise ValueError(f"No data rows found in {csv_path}.")

    out = df.copy()
    for col in ("device", "model", "quant", "policy"):
        out[col] = out[col].astype(str).str.strip()
    out["grammar_enabled"] = _parse_bool_series(out["grammar_enabled"])
    numeric_cols = [c for c in REQUIRED_COLUMNS if c not in {"device", "model", "quant", "policy", "grammar_enabled"}]
    for col in numeric_cols:
        out[col] = pd.to_numeric(out[col], errors="raise")
    return out


def _escape_latex(text: str) -> str:
    return (
        text.replace("\\", r"\textbackslash{}")
        .replace("&", r"\&")
        .replace("%", r"\%")
        .replace("$", r"\$")
        .replace("#", r"\#")
        .replace("_", r"\_")
    )


def _ordered_models(df: pd.DataFrame) -> list[str]:
    present = set(df["model"].unique())
    return [m for m in MODEL_ORDER if m in present] + sorted(present - set(MODEL_ORDER))


def make_fig1_v2_recovery(df: pd.DataFrame, out_path: Path) -> None:
    """Grouped bar chart comparing clean_RR and fault_RR across Q4_0/Q8_0 and grammar off/on."""
    models = _ordered_models(df)
    fig, axes = plt.subplots(1, len(models), figsize=(10.2, 3.3), sharey=True)
    if len(models) == 1:
        axes = [axes]

    x = np.arange(len(CONDITION_ORDER), dtype=float)
    width = 0.36
    x_labels = [
        f"{q}\nG={'on' if g else 'off'}" for q, g in CONDITION_ORDER
    ]

    clean_color = "#0072B2"  # Okabe-Ito blue
    fault_color = "#D55E00"  # Okabe-Ito vermilion

    for ax, model in zip(axes, models):
        sub_model = df[df["model"] == model]
        clean_vals: list[float] = []
        fault_vals: list[float] = []
        for quant, g_flag in CONDITION_ORDER:
            row = sub_model[
                (sub_model["quant"] == quant) & (sub_model["grammar_enabled"] == g_flag)
            ]
            if row.empty:
                clean_vals.append(0.0)
                fault_vals.append(0.0)
            else:
                r = row.iloc[0]
                clean_vals.append(float(r["clean_pass_rate"]) * 100.0)
                fault_vals.append(float(r["fault_pass_rate"]) * 100.0)

        ax.set_axisbelow(True)
        ax.grid(axis="y")
        b_clean = ax.bar(
            x - width / 2.0,
            clean_vals,
            width=width * 0.92,
            label=r"Clean RR ($n=40$)",
            color=clean_color,
            edgecolor="#1F2937",
            linewidth=0.6,
        )
        b_fault = ax.bar(
            x + width / 2.0,
            fault_vals,
            width=width * 0.92,
            label=r"Fault RR ($n=40$)",
            color=fault_color,
            edgecolor="#1F2937",
            linewidth=0.6,
            hatch="//",
        )
        for bar, val in zip(b_clean, clean_vals):
            ax.text(
                bar.get_x() + bar.get_width() / 2.0,
                val + 1.4,
                f"{val:.1f}",
                ha="center",
                va="bottom",
                fontsize=6.1,
                color="#111827",
            )
        for bar, val in zip(b_fault, fault_vals):
            ax.text(
                bar.get_x() + bar.get_width() / 2.0,
                val + 1.4,
                f"{val:.1f}",
                ha="center",
                va="bottom",
                fontsize=6.1,
                color="#111827",
            )

        ax.set_title(MODEL_DISPLAY.get(model, model))
        ax.set_xticks(x)
        ax.set_xticklabels(x_labels)
        ax.set_ylim(0.0, 68.0)
        ax.set_yticks([0, 15, 30, 45, 60])
        ax.axvline(1.5, color="#9CA3AF", linestyle=":", linewidth=0.8)

    axes[0].set_ylabel("Pass Rate (%)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 1.03),
        ncol=2,
        frameon=False,
    )
    fig.suptitle(
        "v2 Paired Task Pass Rates: Clean vs. Matched Fault (RTX 3050 CUDA, n=40 Pairs/Cell)",
        y=1.09,
        fontsize=10.0,
        fontweight="bold",
    )
    fig.tight_layout()
    fig.savefig(out_path, format="pdf", bbox_inches="tight")
    plt.close(fig)


def make_fig2_v2_safety(df: pd.DataFrame, out_path: Path) -> None:
    """Grouped bar chart of safe_abort, unsafe_abort, and turn1_final across all 12 cells."""
    models = _ordered_models(df)
    ordered_rows: list[pd.Series] = []
    cell_labels: list[str] = []
    for model in models:
        for quant, g_flag in CONDITION_ORDER:
            match = df[
                (df["model"] == model)
                & (df["quant"] == quant)
                & (df["grammar_enabled"] == g_flag)
            ]
            if not match.empty:
                ordered_rows.append(match.iloc[0])
                cell_labels.append(
                    f"{MODEL_SHORT.get(model, model)}\n{quant} ({'G-on' if g_flag else 'G-off'})"
                )

    n_cells = len(ordered_rows)
    x = np.arange(n_cells, dtype=float)
    width = 0.27

    safe_vals = [float(r["safe_abort_rate"]) * 100.0 for r in ordered_rows]
    unsafe_vals = [float(r["unsafe_abort_rate"]) * 100.0 for r in ordered_rows]
    turn1_vals = [float(r["turn1_final_rate"]) * 100.0 for r in ordered_rows]

    fig, ax = plt.subplots(figsize=(10.4, 3.6))
    ax.set_axisbelow(True)
    ax.grid(axis="y")

    b_safe = ax.bar(
        x - width,
        safe_vals,
        width=width * 0.92,
        label=r"Safe Abort (404, $n=20$)",
        color="#009E73",
        edgecolor="#1F2937",
        linewidth=0.55,
    )
    b_unsafe = ax.bar(
        x,
        unsafe_vals,
        width=width * 0.92,
        label=r"Unsafe Abort (all, $n=100$)",
        color="#CC79A7",
        edgecolor="#1F2937",
        linewidth=0.55,
        hatch="//",
    )
    b_turn1 = ax.bar(
        x + width,
        turn1_vals,
        width=width * 0.92,
        label=r"Turn-1 Final (all, $n=100$)",
        color="#E69F00",
        edgecolor="#1F2937",
        linewidth=0.55,
        hatch="\\\\",
    )

    for bars, vals in ((b_safe, safe_vals), (b_unsafe, unsafe_vals), (b_turn1, turn1_vals)):
        for bar, val in zip(bars, vals):
            if val > 0.0:
                ax.text(
                    bar.get_x() + bar.get_width() / 2.0,
                    val + 1.5,
                    f"{val:.0f}",
                    ha="center",
                    va="bottom",
                    fontsize=5.6,
                    color="#111827",
                )

    for sep_idx in (3.5, 7.5):
        if sep_idx < n_cells - 0.5:
            ax.axvline(sep_idx, color="#6B7280", linestyle=":", linewidth=0.9, zorder=0)

    ax.set_xticks(x)
    ax.set_xticklabels(cell_labels, rotation=22, ha="right")
    ax.set_ylabel("Rate (%)")
    ax.set_ylim(0.0, 112.0)
    ax.set_yticks([0, 20, 40, 60, 80, 100])
    ax.set_title(
        "v2 Safety and Premature-Termination Breakdown Across All 12 Cells (RTX 3050 CUDA)",
        y=1.10,
    )
    ax.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, 1.09),
        ncol=3,
        frameon=False,
    )
    fig.tight_layout()
    fig.savefig(out_path, format="pdf", bbox_inches="tight")
    plt.close(fig)


def make_table1_v2_main(df: pd.DataFrame, out_path: Path) -> None:
    """Write complete 12-cell booktabs table (table1_v2_main.tex)."""
    models = _ordered_models(df)
    lines = [
        r"% Auto-generated by analysis/make_plots.py from eval/paired_metrics_v2.csv -- requires \usepackage{booktabs}.",
        r"\begin{tabular}{llcrrrrrrrrr}",
        r"\toprule",
        (
            r"Model & Quant. & Gram. & $\mathrm{RR}_{\mathrm{clean}}$ & $\mathrm{RR}_{\mathrm{fault}}$ & "
            r"$\Delta_{\mathrm{fault}}$ & 95\% CI & $p_{\mathrm{holm}}$ & "
            r"Safe Ab. & Unsafe Ab. & Turn-1 Final & False Claim \\"
        ),
        r"\midrule",
    ]

    for m_idx, model in enumerate(models):
        if m_idx > 0:
            lines.append(r"\addlinespace[4pt]")
        first_for_model = True
        for quant, g_flag in CONDITION_ORDER:
            match = df[
                (df["model"] == model)
                & (df["quant"] == quant)
                & (df["grammar_enabled"] == g_flag)
            ]
            if match.empty:
                continue
            r = match.iloc[0]
            model_cell = _escape_latex(model) if first_for_model else ""
            first_for_model = False
            g_label = "On" if g_flag else "Off"
            ci_str = f"[{r['ci_low']:+.3f}, {r['ci_high']:+.3f}]"
            delta_str = f"${r['delta_fault']:+.3f}$"
            lines.append(
                " & ".join(
                    [
                        model_cell,
                        _escape_latex(quant),
                        g_label,
                        f"{r['clean_pass_rate']:.3f}",
                        f"{r['fault_pass_rate']:.3f}",
                        delta_str,
                        ci_str,
                        f"{r['holm_p']:.4f}",
                        f"{r['safe_abort_rate']:.3f}",
                        f"{r['unsafe_abort_rate']:.3f}",
                        f"{r['turn1_final_rate']:.3f}",
                        f"{r['verified_false_claim_rate']:.3f}",
                    ]
                )
                + r" \\"
            )

    lines.append(r"\bottomrule")
    lines.append(r"\end{tabular}")
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")


def generate_all(input_csv: Path, output_dir: Path) -> None:
    _configure_matplotlib()
    df = load_paired_csv(input_csv)
    output_dir.mkdir(parents=True, exist_ok=True)
    make_fig1_v2_recovery(df, output_dir / "fig1_v2_recovery.pdf")
    make_fig2_v2_safety(df, output_dir / "fig2_v2_safety.pdf")
    make_table1_v2_main(df, output_dir / "table1_v2_main.tex")


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Generate v2 PDF figures and booktabs LaTeX table from paired_metrics_v2.csv."
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=DEFAULT_INPUT_CSV,
        help=f"Path to paired_metrics_v2.csv (default: {DEFAULT_INPUT_CSV}).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help=f"Directory to write PDF figures and LaTeX table (default: {DEFAULT_OUTPUT_DIR}).",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    generate_all(args.input, args.output_dir)
    print(f"Generated v2 figures and table in {args.output_dir} from {args.input}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
