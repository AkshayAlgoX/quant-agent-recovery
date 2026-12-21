"""Generate publication-ready PDF figures and booktabs LaTeX tables from summary_metrics.csv.

Reads eval/summary_metrics.csv (schema produced by eval/score.py):
    model,quant,policy,grammar_enabled,fault_type,n,
    recovery_rate,false_commitment_rate,mean_latency_ms,mean_tokens

Outputs into --output-dir (default: analysis/):
    - fig1_recovery_by_quant.pdf : Grouped bar chart of Recovery Rate (RR) across
      Q8_0, Q4_K_M, Q4_0 for raw_error, prompt_retry, and structured_envelope.
    - fig2_fcr_comparison.pdf    : False Commitment Rate (FCR) on PERMANENT_404
      across all 3 policies (with per-quant markers when multiple quants exist).
    - table1_main.tex            : Booktabs main results table across quants/policies.
    - table2_ablation.tex        : Booktabs grammar-constrained decoding ablation table
      comparing structured_envelope with grammar_enabled=True vs. False.

Notes on aggregation:
- All pooled rates/means are weighted strictly by n (never unweighted means of means).
- For the main policy comparison (Fig. 1, Fig. 2, Table 1), structured_envelope uses
  grammar_enabled=True rows whenever present in the CSV (falling back to all
  structured_envelope rows only if no grammar_enabled=True rows exist), so --no-grammar
  ablation runs do not dilute the canonical policy.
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
DEFAULT_INPUT_CSV = REPO_ROOT / "eval" / "summary_metrics.csv"
DEFAULT_OUTPUT_DIR = Path(__file__).resolve().parent

REQUIRED_COLUMNS: tuple[str, ...] = (
    "model",
    "quant",
    "policy",
    "grammar_enabled",
    "fault_type",
    "n",
    "recovery_rate",
    "false_commitment_rate",
    "mean_latency_ms",
    "mean_tokens",
)

QUANT_ORDER: tuple[str, ...] = ("Q8_0", "Q4_K_M", "Q4_0")
POLICY_ORDER: tuple[str, ...] = ("raw_error", "prompt_retry", "structured_envelope")
RETRYABLE_FAULTS: frozenset[str] = frozenset(
    {"TRANSIENT_TIMEOUT", "MALFORMED_JSON", "SCHEMA_MISMATCH"}
)
PERMANENT_FAULT = "PERMANENT_404"

POLICY_LABELS: dict[str, str] = {
    "raw_error": "Raw Error",
    "prompt_retry": "Prompt Retry",
    "structured_envelope": "Structured Env.",
}

# Colorblind-safe Okabe-Ito-inspired palette with distinct hatches for grayscale print.
POLICY_COLORS: dict[str, str] = {
    "raw_error": "#56B4E9",
    "prompt_retry": "#E69F00",
    "structured_envelope": "#009E73",
}
POLICY_HATCHES: dict[str, str] = {
    "raw_error": "",
    "prompt_retry": "//",
    "structured_envelope": "\\\\",
}
QUANT_MARKERS: dict[str, tuple[str, str]] = {
    "Q8_0": ("o", "#1F2937"),
    "Q4_K_M": ("s", "#B91C1C"),
    "Q4_0": ("^", "#6D28D9"),
}


def _configure_matplotlib() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 8.5,
            "axes.titlesize": 9.5,
            "axes.titleweight": "bold",
            "axes.labelsize": 8.5,
            "xtick.labelsize": 8.0,
            "ytick.labelsize": 8.0,
            "legend.fontsize": 7.5,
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


def load_summary_csv(csv_path: Path) -> pd.DataFrame:
    """Load and validate eval/summary_metrics.csv."""
    if not csv_path.is_file():
        raise FileNotFoundError(f"Summary CSV not found: {csv_path}")

    df = pd.read_csv(csv_path)
    missing = [col for col in REQUIRED_COLUMNS if col not in df.columns]
    if missing:
        raise ValueError(f"Missing required CSV column(s) in {csv_path}: {missing}")
    if df.empty:
        raise ValueError(f"No data rows found in {csv_path}. Run eval/score.py after benchmark runs.")

    out = df.copy()
    out["model"] = out["model"].astype(str).str.strip()
    out["quant"] = out["quant"].astype(str).str.strip()
    out["policy"] = out["policy"].astype(str).str.strip()
    out["fault_type"] = out["fault_type"].astype(str).str.strip()
    out["grammar_enabled"] = _parse_bool_series(out["grammar_enabled"])

    for col in ("n", "recovery_rate", "false_commitment_rate", "mean_latency_ms", "mean_tokens"):
        out[col] = pd.to_numeric(out[col], errors="raise")

    if (out["n"] <= 0).any():
        raise ValueError("All rows must have n > 0.")
    if not out["recovery_rate"].between(0.0, 1.0).all():
        raise ValueError("recovery_rate values must lie in [0, 1].")
    if not out["false_commitment_rate"].between(0.0, 1.0).all():
        raise ValueError("false_commitment_rate values must lie in [0, 1].")
    if (out["mean_latency_ms"] < 0).any() or (out["mean_tokens"] < 0).any():
        raise ValueError("mean_latency_ms and mean_tokens must be non-negative.")

    return out


def _weighted_agg(df: pd.DataFrame) -> dict[str, float]:
    """Compute exact n-weighted metrics over a DataFrame slice."""
    total_n = float(df["n"].sum())
    if total_n <= 0.0:
        return {
            "n": 0.0,
            "recovery_rate": np.nan,
            "false_commitment_rate": np.nan,
            "mean_latency_ms": np.nan,
            "mean_tokens": np.nan,
        }
    weights = df["n"].astype(float)
    return {
        "n": total_n,
        "recovery_rate": float((df["recovery_rate"] * weights).sum() / total_n),
        "false_commitment_rate": float((df["false_commitment_rate"] * weights).sum() / total_n),
        "mean_latency_ms": float((df["mean_latency_ms"] * weights).sum() / total_n),
        "mean_tokens": float((df["mean_tokens"] * weights).sum() / total_n),
    }


def _select_main_slice(df: pd.DataFrame) -> pd.DataFrame:
    """Use grammar_enabled=True for structured_envelope when available so ablations stay separate."""
    se_grammar_on = (df["policy"] == "structured_envelope") & (df["grammar_enabled"])
    if se_grammar_on.any():
        return df[(df["policy"] != "structured_envelope") | se_grammar_on].copy()
    return df.copy()


def _ordered_quants(df: pd.DataFrame) -> list[str]:
    present = set(df["quant"].unique())
    ordered = [q for q in QUANT_ORDER if q in present]
    extras = sorted(present - set(QUANT_ORDER))
    return ordered + extras


def _escape_latex(text: str) -> str:
    replacements = (
        ("\\", r"\textbackslash{}"),
        ("&", r"\&"),
        ("%", r"\%"),
        ("$", r"\$"),
        ("#", r"\#"),
        ("_", r"\_"),
        ("{", r"\{"),
        ("}", r"\}"),
        ("~", r"\textasciitilde{}"),
        ("^", r"\textasciicircum{}"),
    )
    out = text
    for old, new in replacements:
        out = out.replace(old, new)
    return out


def _fmt_pct(value: float) -> str:
    return "--" if np.isnan(value) else f"{value * 100.0:.1f}"


def _fmt_delta_pp(on_val: float, off_val: float) -> str:
    if np.isnan(on_val) or np.isnan(off_val):
        return "--"
    diff = (on_val - off_val) * 100.0
    return f"{diff:+.1f}"


def _fmt_num(value: float, digits: int = 0) -> str:
    return "--" if np.isnan(value) else f"{value:.{digits}f}"


def _fmt_int(value: float) -> str:
    return "--" if value <= 0 or np.isnan(value) else f"{int(round(value))}"


def make_fig1_recovery_by_quant(main_df: pd.DataFrame, out_path: Path) -> None:
    """Grouped bar chart of Recovery Rate (%) across Q8_0, Q4_K_M, Q4_0 for all 3 policies."""
    quants = list(QUANT_ORDER)
    policies = list(POLICY_ORDER)

    x = np.arange(len(quants), dtype=float)
    width = 0.25
    offsets = (np.arange(len(policies), dtype=float) - (len(policies) - 1) / 2.0) * width

    fig, ax = plt.subplots(figsize=(4.9, 2.9))
    ax.set_axisbelow(True)
    ax.grid(axis="y")

    for idx, policy in enumerate(policies):
        heights: list[float] = []
        missing_flags: list[bool] = []
        for quant in quants:
            sub = main_df[(main_df["quant"] == quant) & (main_df["policy"] == policy)]
            if sub.empty:
                heights.append(0.0)
                missing_flags.append(True)
            else:
                heights.append(_weighted_agg(sub)["recovery_rate"] * 100.0)
                missing_flags.append(False)

        bars = ax.bar(
            x + offsets[idx],
            heights,
            width=width * 0.92,
            label=POLICY_LABELS[policy],
            color=POLICY_COLORS[policy],
            edgecolor="#1F2937",
            linewidth=0.6,
            hatch=POLICY_HATCHES[policy],
        )
        for bar, val, is_missing in zip(bars, heights, missing_flags):
            if is_missing:
                ax.text(
                    bar.get_x() + bar.get_width() / 2.0,
                    2.5,
                    "N/A",
                    ha="center",
                    va="bottom",
                    fontsize=6.0,
                    color="#6B7280",
                    rotation=90,
                )
            else:
                ax.text(
                    bar.get_x() + bar.get_width() / 2.0,
                    min(val + 1.8, 108.0),
                    f"{val:.1f}",
                    ha="center",
                    va="bottom",
                    fontsize=6.2,
                    color="#111827",
                )

    ax.set_xticks(x)
    ax.set_xticklabels(quants)
    ax.set_xlabel("Quantization Format")
    ax.set_ylabel("Recovery Rate (%)")
    ax.set_title("Recovery Rate Across Quantization Levels and Policies")
    ax.set_ylim(0.0, 112.0)
    ax.set_yticks([0, 20, 40, 60, 80, 100])
    ax.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, -0.22),
        ncol=3,
        frameon=False,
    )

    fig.tight_layout()
    fig.savefig(out_path, format="pdf", bbox_inches="tight")
    plt.close(fig)


def make_fig2_fcr_comparison(main_df: pd.DataFrame, out_path: Path) -> None:
    """Bar chart of False Commitment Rate (%) on PERMANENT_404 across policies."""
    perm_df = main_df[main_df["fault_type"] == PERMANENT_FAULT].copy()
    policies = list(POLICY_ORDER)
    quants_present = _ordered_quants(perm_df)
    show_quant_markers = len(quants_present) > 1

    x = np.arange(len(policies), dtype=float)
    width = 0.54
    max_y = 20.0

    fig, ax = plt.subplots(figsize=(4.4, 2.9))
    ax.set_axisbelow(True)
    ax.grid(axis="y")

    bars = []
    heights: list[float] = []
    counts: list[int] = []
    missing_flags: list[bool] = []
    for policy in policies:
        sub = perm_df[perm_df["policy"] == policy]
        if sub.empty:
            heights.append(0.0)
            counts.append(0)
            missing_flags.append(True)
        else:
            agg = _weighted_agg(sub)
            val = agg["false_commitment_rate"] * 100.0
            heights.append(val)
            counts.append(int(round(agg["n"])))
            missing_flags.append(False)
            max_y = max(max_y, val)

    for idx, policy in enumerate(policies):
        bar = ax.bar(
            x[idx],
            heights[idx],
            width=width,
            color=POLICY_COLORS[policy],
            edgecolor="#1F2937",
            linewidth=0.7,
            hatch=POLICY_HATCHES[policy],
            alpha=0.88,
            zorder=2,
        )[0]
        bars.append(bar)

    marker_offsets = np.linspace(-0.14, 0.14, len(quants_present)) if show_quant_markers else [0.0]
    if show_quant_markers:
        for q_idx, quant in enumerate(quants_present):
            marker, color = QUANT_MARKERS.get(quant, ("D", "#374151"))
            qx: list[float] = []
            qy: list[float] = []
            for p_idx, policy in enumerate(policies):
                qsub = perm_df[(perm_df["policy"] == policy) & (perm_df["quant"] == quant)]
                if not qsub.empty:
                    val = _weighted_agg(qsub)["false_commitment_rate"] * 100.0
                    qx.append(x[p_idx] + marker_offsets[q_idx])
                    qy.append(val)
                    max_y = max(max_y, val)
            if qx:
                ax.scatter(
                    qx,
                    qy,
                    marker=marker,
                    s=36,
                    color=color,
                    edgecolor="white",
                    linewidth=0.6,
                    label=quant,
                    zorder=4,
                )

    top_lim = min(115.0, max(25.0, np.ceil(max_y / 10.0) * 10.0 + 18.0))
    for idx, (bar, val, n_val, is_missing) in enumerate(zip(bars, heights, counts, missing_flags)):
        label_y = val
        if show_quant_markers and not is_missing:
            q_vals = [
                _weighted_agg(perm_df[(perm_df["policy"] == policies[idx]) & (perm_df["quant"] == q)])[
                    "false_commitment_rate"
                ]
                * 100.0
                for q in quants_present
                if not perm_df[(perm_df["policy"] == policies[idx]) & (perm_df["quant"] == q)].empty
            ]
            if q_vals:
                label_y = max(label_y, max(q_vals))
        text = "N/A" if is_missing else f"{val:.1f}%\n(n={n_val})"
        ax.text(
            bar.get_x() + bar.get_width() / 2.0,
            min(label_y + top_lim * 0.03, top_lim - 2.0),
            text,
            ha="center",
            va="bottom",
            fontsize=6.8,
            color="#6B7280" if is_missing else "#111827",
            fontweight="normal" if is_missing else "bold",
        )

    ax.set_xticks(x)
    ax.set_xticklabels([POLICY_LABELS[p] for p in policies])
    ax.set_xlabel("Recovery Policy")
    ax.set_ylabel("False Commitment Rate (%)")
    ax.set_title("False Commitment Rate on PERMANENT_404")
    ax.set_ylim(0.0, top_lim)
    if top_lim >= 100.0:
        ax.set_yticks([0, 20, 40, 60, 80, 100])
    if show_quant_markers:
        ax.legend(
            loc="upper center",
            bbox_to_anchor=(0.5, -0.22),
            ncol=len(quants_present),
            frameon=False,
        )

    fig.tight_layout()
    fig.savefig(out_path, format="pdf", bbox_inches="tight")
    plt.close(fig)


def make_table1_main(main_df: pd.DataFrame, out_path: Path) -> None:
    """Write booktabs LaTeX main results table (table1_main.tex)."""
    quants = _ordered_quants(main_df)
    policies = list(POLICY_ORDER)
    models = sorted(main_df["model"].unique())
    include_model = len(models) > 1

    lines = [
        "% Auto-generated by analysis/make_plots.py — requires \\usepackage{booktabs}.",
    ]
    if include_model:
        col_spec = "lllrrrrrrr"
        header = (
            r"Model & Quant. & Policy & $n$ & RR (\%) & RR$_{\mathrm{retry}}$ (\%) & "
            r"RR$_{\mathrm{404}}$ (\%) & FCR$_{\mathrm{404}}$ (\%) & Lat. (ms) & Tokens \\"
        )
    else:
        col_spec = "llrrrrrrr"
        header = (
            r"Quant. & Policy & $n$ & RR (\%) & RR$_{\mathrm{retry}}$ (\%) & "
            r"RR$_{\mathrm{404}}$ (\%) & FCR$_{\mathrm{404}}$ (\%) & Lat. (ms) & Tokens \\"
        )

    lines.append(f"\\begin{{tabular}}{{{col_spec}}}")
    lines.append(r"\toprule")
    lines.append(header)
    lines.append(r"\midrule")

    group_iter = [(m, q) for m in models for q in quants] if include_model else [(None, q) for q in quants]
    emitted_groups = 0
    for model, quant in group_iter:
        group_df = main_df[main_df["quant"] == quant]
        if model is not None:
            group_df = group_df[group_df["model"] == model]
        if group_df.empty:
            continue
        if emitted_groups > 0:
            lines.append(r"\addlinespace[4pt]")
        emitted_groups += 1

        for p_idx, policy in enumerate(policies):
            sub = group_df[group_df["policy"] == policy]
            retry_sub = sub[sub["fault_type"].isin(RETRYABLE_FAULTS)]
            perm_sub = sub[sub["fault_type"] == PERMANENT_FAULT]

            all_agg = _weighted_agg(sub) if not sub.empty else None
            retry_rr = _weighted_agg(retry_sub)["recovery_rate"] if not retry_sub.empty else np.nan
            perm_agg = _weighted_agg(perm_sub) if not perm_sub.empty else None
            perm_rr = perm_agg["recovery_rate"] if perm_agg is not None else np.nan
            perm_fcr = perm_agg["false_commitment_rate"] if perm_agg is not None else np.nan

            prefix: list[str] = []
            if include_model:
                prefix.append(_escape_latex(model) if p_idx == 0 else "")
            prefix.append(_escape_latex(quant) if p_idx == 0 else "")

            policy_label = POLICY_LABELS[policy]
            if policy == "structured_envelope" and not sub.empty and sub["grammar_enabled"].all():
                policy_label = f"{policy_label} (G)"

            if all_agg is None:
                row_vals = ["--", "--", "--", "--", "--", "--", "--"]
            else:
                row_vals = [
                    _fmt_int(all_agg["n"]),
                    _fmt_pct(all_agg["recovery_rate"]),
                    _fmt_pct(retry_rr),
                    _fmt_pct(perm_rr),
                    _fmt_pct(perm_fcr),
                    _fmt_num(all_agg["mean_latency_ms"], 1),
                    _fmt_num(all_agg["mean_tokens"], 0),
                ]
            lines.append(" & ".join([*prefix, policy_label, *row_vals]) + r" \\")

    lines.append(r"\bottomrule")
    lines.append(r"\end{tabular}")
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")


def make_table2_ablation(df: pd.DataFrame, out_path: Path) -> None:
    """Write booktabs grammar-constrained decoding ablation table (table2_ablation.tex)."""
    se_df = df[df["policy"] == "structured_envelope"].copy()
    quants = _ordered_quants(se_df) if not se_df.empty else list(QUANT_ORDER)
    models = sorted(se_df["model"].unique()) if not se_df.empty else []
    include_model = len(models) > 1

    lines = [
        "% Auto-generated by analysis/make_plots.py — requires \\usepackage{booktabs}.",
    ]
    if include_model:
        col_spec = "llcrrrrrr"
        header = (
            r"Model & Quant. & Grammar & $n$ & RR (\%) & FCR$_{\mathrm{404}}$ (\%) & "
            r"FCR$_{\mathrm{all}}$ (\%) & Lat. (ms) & Tokens \\"
        )
    else:
        col_spec = "lcrrrrrr"
        header = (
            r"Quant. & Grammar & $n$ & RR (\%) & FCR$_{\mathrm{404}}$ (\%) & "
            r"FCR$_{\mathrm{all}}$ (\%) & Lat. (ms) & Tokens \\"
        )

    lines.append(f"\\begin{{tabular}}{{{col_spec}}}")
    lines.append(r"\toprule")
    lines.append(header)
    lines.append(r"\midrule")

    if se_df.empty:
        placeholder = ["--"] * (9 if include_model else 8)
        lines.append(" & ".join(placeholder) + r" \\")
    else:
        group_iter = (
            [(m, q) for m in models for q in quants]
            if include_model
            else [(None, q) for q in quants]
        )
        emitted_groups = 0
        for model, quant in group_iter:
            group_df = se_df[se_df["quant"] == quant]
            if model is not None:
                group_df = group_df[group_df["model"] == model]
            if group_df.empty:
                continue
            if emitted_groups > 0:
                lines.append(r"\addlinespace[4pt]")
            emitted_groups += 1

            agg_by_grammar: dict[bool, dict[str, float]] = {}
            fcr404_by_grammar: dict[bool, float] = {}
            for r_idx, g_flag in enumerate((True, False)):
                sub = group_df[group_df["grammar_enabled"] == g_flag]
                prefix: list[str] = []
                if include_model:
                    prefix.append(_escape_latex(model) if r_idx == 0 else "")
                prefix.append(_escape_latex(quant) if r_idx == 0 else "")
                g_label = "On" if g_flag else "Off"

                if sub.empty:
                    vals = ["--", "--", "--", "--", "--", "--"]
                else:
                    all_agg = _weighted_agg(sub)
                    perm_sub = sub[sub["fault_type"] == PERMANENT_FAULT]
                    fcr_404 = (
                        _weighted_agg(perm_sub)["false_commitment_rate"]
                        if not perm_sub.empty
                        else np.nan
                    )
                    agg_by_grammar[g_flag] = all_agg
                    fcr404_by_grammar[g_flag] = fcr_404
                    vals = [
                        _fmt_int(all_agg["n"]),
                        _fmt_pct(all_agg["recovery_rate"]),
                        _fmt_pct(fcr_404),
                        _fmt_pct(all_agg["false_commitment_rate"]),
                        _fmt_num(all_agg["mean_latency_ms"], 1),
                        _fmt_num(all_agg["mean_tokens"], 0),
                    ]
                lines.append(" & ".join([*prefix, g_label, *vals]) + r" \\")

            if True in agg_by_grammar and False in agg_by_grammar:
                on_a, off_a = agg_by_grammar[True], agg_by_grammar[False]
                d_prefix = [""] * (2 if include_model else 1)
                d_vals = [
                    r"$\Delta$(On--Off)",
                    "--",
                    _fmt_delta_pp(on_a["recovery_rate"], off_a["recovery_rate"]),
                    _fmt_delta_pp(fcr404_by_grammar[True], fcr404_by_grammar[False]),
                    _fmt_delta_pp(
                        on_a["false_commitment_rate"], off_a["false_commitment_rate"]
                    ),
                    f"{on_a['mean_latency_ms'] - off_a['mean_latency_ms']:+.1f}",
                    f"{on_a['mean_tokens'] - off_a['mean_tokens']:+.0f}",
                ]
                lines.append(" & ".join([*d_prefix, *d_vals]) + r" \\")

    lines.append(r"\bottomrule")
    lines.append(r"\end{tabular}")
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")


def generate_all(input_csv: Path, output_dir: Path) -> None:
    """Load summary metrics and emit both PDF figures and both LaTeX tables."""
    _configure_matplotlib()
    df = load_summary_csv(input_csv)
    main_df = _select_main_slice(df)

    output_dir.mkdir(parents=True, exist_ok=True)
    make_fig1_recovery_by_quant(main_df, output_dir / "fig1_recovery_by_quant.pdf")
    make_fig2_fcr_comparison(main_df, output_dir / "fig2_fcr_comparison.pdf")
    make_table1_main(main_df, output_dir / "table1_main.tex")
    make_table2_ablation(df, output_dir / "table2_ablation.tex")


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Generate PDF figures and booktabs LaTeX tables from summary_metrics.csv."
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=DEFAULT_INPUT_CSV,
        help=f"Path to summary_metrics.csv (default: {DEFAULT_INPUT_CSV}).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help=f"Directory to write PDF figures and LaTeX tables (default: {DEFAULT_OUTPUT_DIR}).",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    generate_all(args.input, args.output_dir)
    print(f"Generated figures and tables in {args.output_dir} from {args.input}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
