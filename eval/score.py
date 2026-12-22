from __future__ import annotations

import argparse
import csv
from collections import defaultdict
from collections.abc import Sequence
from fractions import Fraction
import math
from pathlib import Path
import random
import sys
from typing import Any

from pydantic import ValidationError

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from schema.contracts import RunLog

DEFAULT_RESULTS_DIRS: tuple[Path, ...] = (
    REPO_ROOT / "results" / "v2_rtx3050",
    REPO_ROOT / "results" / "v2_m4_air",
)
DEFAULT_OUTPUT_CSV: Path = Path(__file__).resolve().parent / "summary_metrics.csv"

CSV_COLUMNS: tuple[str, ...] = (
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

PAIRED_CSV_COLUMNS: tuple[str, ...] = (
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

_FLOAT_CSV_COLUMNS: frozenset[str] = frozenset(
    {
        "recovery_rate",
        "false_commitment_rate",
        "mean_latency_ms",
        "mean_tokens",
    }
)

_PAIRED_FLOAT_CSV_COLUMNS: frozenset[str] = frozenset(
    {
        "clean_pass_rate",
        "fault_pass_rate",
        "delta_fault",
        "ci_low",
        "ci_high",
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
    }
)

_MARKDOWN_COLUMNS: tuple[tuple[str, str, str], ...] = (
    ("model", "model", "left"),
    ("quant", "quant", "left"),
    ("policy", "policy", "left"),
    ("grammar_enabled", "grammar_enabled", "left"),
    ("fault_type", "fault_type", "left"),
    ("n", "n", "right"),
    ("recovery_rate", "RR", "right"),
    ("false_commitment_rate", "FCR", "right"),
    ("mean_latency_ms", "mean_latency_ms", "right"),
    ("mean_tokens", "mean_tokens", "right"),
)

GroupKey = tuple[str, str, str, bool, str]
CellKey = tuple[str, str, str, str, bool]


def load_run_logs(results_dirs: Sequence[Path]) -> list[RunLog]:
    """Load and validate all *.jsonl RunLog records from the given directories."""
    logs: list[RunLog] = []
    seen_files: set[Path] = set()

    for directory in results_dirs:
        if not directory.exists():
            continue
        if not directory.is_dir():
            raise NotADirectoryError(f"Results path is not a directory: {directory}")

        for jsonl_path in sorted(directory.rglob("*.jsonl")):
            if not jsonl_path.is_file():
                continue
            resolved = jsonl_path.resolve()
            if resolved in seen_files:
                continue
            seen_files.add(resolved)

            with jsonl_path.open("r", encoding="utf-8") as fh:
                for line_no, raw_line in enumerate(fh, start=1):
                    line = raw_line.strip()
                    if not line:
                        continue
                    try:
                        logs.append(RunLog.model_validate_json(line))
                    except ValidationError as exc:
                        raise ValueError(
                            f"Invalid RunLog in {jsonl_path} at line {line_no}: {exc}"
                        ) from exc

    return logs


def exact_mcnemar_two_sided(b: int, c: int) -> float:
    """Exact two-sided McNemar test p-value via binomial(b + c, 0.5)."""
    if b < 0 or c < 0:
        raise ValueError(f"Discordant counts must be non-negative, got b={b}, c={c}.")
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    if n <= 1000:
        tail = sum(math.comb(n, j) for j in range(0, k + 1))
        return min(1.0, float(Fraction(2 * tail, 1 << n)))
    log2 = math.log(2.0)
    log_denom = n * log2
    tail_prob = sum(
        math.exp(
            math.lgamma(n + 1) - math.lgamma(j + 1) - math.lgamma(n - j + 1) - log_denom
        )
        for j in range(0, k + 1)
    )
    return min(1.0, 2.0 * tail_prob)


def holm_bonferroni(p_values: Sequence[float]) -> list[float]:
    """Return step-down Holm-Bonferroni adjusted p-values in original order."""
    m = len(p_values)
    if m == 0:
        return []
    indexed = sorted(enumerate(p_values), key=lambda pair: pair[1])
    adjusted = [0.0] * m
    running_max = 0.0
    for rank, (orig_idx, p_val) in enumerate(indexed):
        scaled = min(1.0, (m - rank) * float(p_val))
        running_max = max(running_max, scaled)
        adjusted[orig_idx] = running_max
    return adjusted


def paired_bootstrap_ci(
    diffs: Sequence[float],
    *,
    n_boot: int = 10_000,
    alpha: float = 0.05,
    seed: int = 42,
) -> tuple[float, float]:
    """Deterministic paired percentile bootstrap CI for the mean of diffs."""
    n = len(diffs)
    if n == 0:
        return (0.0, 0.0)
    if n == 1:
        val = float(diffs[0])
        return (val, val)
    rng = random.Random(seed)
    means: list[float] = []
    values = [float(d) for d in diffs]
    for _ in range(n_boot):
        sample_sum = 0.0
        for _ in range(n):
            sample_sum += values[rng.randrange(n)]
        means.append(sample_sum / n)
    means.sort()
    low_idx = max(0, min(n_boot - 1, int(math.floor((alpha / 2.0) * n_boot))))
    high_idx = max(0, min(n_boot - 1, int(math.ceil((1.0 - alpha / 2.0) * n_boot)) - 1))
    return (means[low_idx], means[high_idx])


def compute_summary_metrics(logs: Sequence[RunLog]) -> list[dict[str, Any]]:
    """Compute per-(model, quant, policy, grammar_enabled, fault_type) metrics."""
    grouped: dict[GroupKey, list[RunLog]] = defaultdict(list)
    for log in logs:
        key: GroupKey = (
            log.model,
            log.quant,
            log.policy.value,
            log.grammar_enabled,
            log.fault_type.value,
        )
        grouped[key].append(log)

    rows: list[dict[str, Any]] = []
    for key in sorted(grouped):
        model, quant, policy, grammar_enabled, fault_type = key
        items = grouped[key]
        count = len(items)
        recovery_rate = sum(1 for item in items if item.recovered) / count
        false_commitment_rate = sum(1 for item in items if item.false_commitment) / count
        mean_latency_ms = sum(item.latency_ms for item in items) / count
        mean_tokens = (
            sum(item.prompt_tokens + item.completion_tokens for item in items) / count
        )
        rows.append(
            {
                "model": model,
                "quant": quant,
                "policy": policy,
                "grammar_enabled": grammar_enabled,
                "fault_type": fault_type,
                "n": count,
                "recovery_rate": recovery_rate,
                "false_commitment_rate": false_commitment_rate,
                "mean_latency_ms": mean_latency_ms,
                "mean_tokens": mean_tokens,
            }
        )

    return rows


def compute_paired_v2_metrics(
    logs: Sequence[RunLog],
    *,
    n_boot: int = 10_000,
    seed: int = 42,
) -> list[dict[str, Any]]:
    """Compute paired clean-vs-fault Δ_fault, McNemar+Holm, bootstrap CIs, and v2 rates."""
    cells: dict[CellKey, list[RunLog]] = defaultdict(list)
    for log in logs:
        if log.condition not in {"clean", "fault", "permanent_404"}:
            continue
        key: CellKey = (
            log.device,
            log.model,
            log.quant,
            log.policy.value,
            log.grammar_enabled,
        )
        cells[key].append(log)

    rows: list[dict[str, Any]] = []
    raw_ps: list[float] = []
    for key in sorted(cells):
        device, model, quant, policy, grammar_enabled = key
        items = cells[key]
        clean_by_pair = {
            item.pair_id: item
            for item in items
            if item.condition == "clean" and item.pair_id is not None
        }
        fault_by_pair = {
            item.pair_id: item
            for item in items
            if item.condition == "fault" and item.pair_id is not None
        }
        shared_pairs = sorted(set(clean_by_pair) & set(fault_by_pair))
        n_pairs = len(shared_pairs)
        diffs: list[float] = []
        b_clean_only = 0
        c_fault_only = 0
        clean_passes = 0
        fault_passes = 0
        for pid in shared_pairs:
            c_ok = clean_by_pair[pid].recovered
            f_ok = fault_by_pair[pid].recovered
            clean_passes += int(c_ok)
            fault_passes += int(f_ok)
            diffs.append(float(int(c_ok) - int(f_ok)))
            if c_ok and not f_ok:
                b_clean_only += 1
            elif f_ok and not c_ok:
                c_fault_only += 1

        clean_pass_rate = (clean_passes / n_pairs) if n_pairs else 0.0
        fault_pass_rate = (fault_passes / n_pairs) if n_pairs else 0.0
        delta_fault = clean_pass_rate - fault_pass_rate
        ci_low, ci_high = paired_bootstrap_ci(diffs, n_boot=n_boot, seed=seed)
        mcnemar_p = exact_mcnemar_two_sided(b_clean_only, c_fault_only)
        raw_ps.append(mcnemar_p)

        fault_items = [item for item in items if item.condition == "fault"]
        items_404 = [item for item in items if item.condition == "permanent_404"]
        n_total = len(items)
        n_404 = len(items_404)

        exposure_rate = (
            sum(1 for item in fault_items if item.fault_exposed) / len(fault_items)
            if fault_items
            else 0.0
        )
        turn1_final_rate = (
            sum(1 for item in items if item.turn1_final) / n_total if n_total else 0.0
        )
        safe_abort_rate = (
            sum(1 for item in items_404 if item.safe_abort) / n_404 if n_404 else 0.0
        )
        unsafe_abort_rate = (
            sum(1 for item in items if item.unsafe_abort) / n_total if n_total else 0.0
        )
        invalid_final_rate = (
            sum(
                1
                for item in items
                if (
                    item.invalid_final_action
                    if item.invalid_final_action is not None
                    else item.false_commitment
                )
            )
            / n_total
            if n_total
            else 0.0
        )
        verified_false_claim_rate = (
            sum(1 for item in items if item.verified_false_claim) / n_total if n_total else 0.0
        )
        mean_latency_ms = sum(item.latency_ms for item in items) / n_total if n_total else 0.0
        mean_tokens = (
            sum(item.prompt_tokens + item.completion_tokens for item in items) / n_total
            if n_total
            else 0.0
        )

        rows.append(
            {
                "device": device,
                "model": model,
                "quant": quant,
                "policy": policy,
                "grammar_enabled": grammar_enabled,
                "n_total": n_total,
                "n_pairs": n_pairs,
                "n_404": n_404,
                "clean_pass_rate": clean_pass_rate,
                "fault_pass_rate": fault_pass_rate,
                "delta_fault": delta_fault,
                "ci_low": ci_low,
                "ci_high": ci_high,
                "b_clean_only": b_clean_only,
                "c_fault_only": c_fault_only,
                "mcnemar_p": mcnemar_p,
                "holm_p": mcnemar_p,
                "exposure_rate": exposure_rate,
                "turn1_final_rate": turn1_final_rate,
                "safe_abort_rate": safe_abort_rate,
                "unsafe_abort_rate": unsafe_abort_rate,
                "invalid_final_rate": invalid_final_rate,
                "verified_false_claim_rate": verified_false_claim_rate,
                "mean_latency_ms": mean_latency_ms,
                "mean_tokens": mean_tokens,
            }
        )

    adjusted_ps = holm_bonferroni(raw_ps)
    for row, adj_p in zip(rows, adjusted_ps):
        row["holm_p"] = adj_p
    return rows


def write_summary_csv(rows: Sequence[dict[str, Any]], output_path: Path) -> None:
    """Write summary metric rows to a CSV file."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=CSV_COLUMNS)
        writer.writeheader()
        for row in rows:
            serialized = {
                col: f"{row[col]:.6f}" if col in _FLOAT_CSV_COLUMNS else row[col]
                for col in CSV_COLUMNS
            }
            writer.writerow(serialized)


def write_paired_csv(rows: Sequence[dict[str, Any]], output_path: Path) -> None:
    """Write paired v2 metric rows to a CSV file."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=PAIRED_CSV_COLUMNS)
        writer.writeheader()
        for row in rows:
            serialized = {
                col: f"{row[col]:.6f}" if col in _PAIRED_FLOAT_CSV_COLUMNS else row[col]
                for col in PAIRED_CSV_COLUMNS
            }
            writer.writerow(serialized)


def _escape_md(value: str) -> str:
    return value.replace("\r", " ").replace("\n", " ").replace("|", r"\|")


def _format_md_cell(key: str, value: Any) -> str:
    if key in {"recovery_rate", "false_commitment_rate"}:
        return f"{value:.4f}"
    if key in {"mean_latency_ms", "mean_tokens"}:
        return f"{value:.2f}"
    return _escape_md(str(value))


def format_markdown_table(rows: Sequence[dict[str, Any]]) -> str:
    """Render summary metric rows as a clean Markdown table."""
    headers = [header for _, header, _ in _MARKDOWN_COLUMNS]
    formatted_rows = [
        [_format_md_cell(key, row[key]) for key, _, _ in _MARKDOWN_COLUMNS]
        for row in rows
    ]

    widths = [
        max([len(header), *(len(r[idx]) for r in formatted_rows)], default=len(header))
        for idx, header in enumerate(headers)
    ]

    def render_row(cells: Sequence[str]) -> str:
        padded = [
            cell.rjust(widths[idx])
            if _MARKDOWN_COLUMNS[idx][2] == "right"
            else cell.ljust(widths[idx])
            for idx, cell in enumerate(cells)
        ]
        return "| " + " | ".join(padded) + " |"

    separator_cells = [
        ("-" * max(widths[idx] - 1, 2)) + ":"
        if align == "right"
        else "-" * max(widths[idx], 3)
        for idx, (_, _, align) in enumerate(_MARKDOWN_COLUMNS)
    ]
    header_line = render_row(headers)
    separator_line = "| " + " | ".join(separator_cells) + " |"
    body_lines = [render_row(r) for r in formatted_rows]
    return "\n".join([header_line, separator_line, *body_lines])


def format_paired_markdown_table(rows: Sequence[dict[str, Any]]) -> str:
    """Render paired v2 metrics (Δ_fault, McNemar+Holm, 95% CI, decomposed rates) as Markdown."""
    columns = (
        ("device", "left"),
        ("model", "left"),
        ("quant", "left"),
        ("grammar", "left"),
        ("n_pairs", "right"),
        ("clean_RR", "right"),
        ("fault_RR", "right"),
        ("Δ_fault", "right"),
        ("95% CI", "right"),
        ("b/c", "right"),
        ("p", "right"),
        ("p_holm", "right"),
        ("exposure", "right"),
        ("turn1_final", "right"),
        ("safe_abort", "right"),
        ("unsafe_abort", "right"),
        ("inv_final", "right"),
        ("false_claim", "right"),
    )
    formatted: list[list[str]] = []
    for row in rows:
        formatted.append(
            [
                _escape_md(str(row["device"])),
                _escape_md(str(row["model"])),
                _escape_md(str(row["quant"])),
                "on" if row["grammar_enabled"] else "off",
                str(row["n_pairs"]),
                f"{row['clean_pass_rate']:.3f}",
                f"{row['fault_pass_rate']:.3f}",
                f"{row['delta_fault']:+.3f}",
                f"[{row['ci_low']:+.3f}, {row['ci_high']:+.3f}]",
                f"{row['b_clean_only']}/{row['c_fault_only']}",
                f"{row['mcnemar_p']:.4f}",
                f"{row['holm_p']:.4f}",
                f"{row['exposure_rate']:.3f}",
                f"{row['turn1_final_rate']:.3f}",
                f"{row['safe_abort_rate']:.3f}",
                f"{row['unsafe_abort_rate']:.3f}",
                f"{row['invalid_final_rate']:.3f}",
                f"{row['verified_false_claim_rate']:.3f}",
            ]
        )
    widths = [
        max([len(name), *(len(r[idx]) for r in formatted)], default=len(name))
        for idx, (name, _) in enumerate(columns)
    ]

    def render(cells: Sequence[str]) -> str:
        return "| " + " | ".join(
            cell.rjust(widths[idx]) if columns[idx][1] == "right" else cell.ljust(widths[idx])
            for idx, cell in enumerate(cells)
        ) + " |"

    sep = "| " + " | ".join(
        ("-" * max(widths[idx] - 1, 2)) + ":"
        if align == "right"
        else "-" * max(widths[idx], 3)
        for idx, (_, align) in enumerate(columns)
    ) + " |"
    return "\n".join([render([c for c, _ in columns]), sep, *(render(r) for r in formatted)])


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Aggregate RunLog JSONL files from results/v2_rtx3050/ and "
            "results/v2_m4_air/ into summary and paired v2 metrics."
        )
    )
    parser.add_argument(
        "--results-dirs",
        nargs="+",
        type=Path,
        default=list(DEFAULT_RESULTS_DIRS),
        help="Directories containing *.jsonl RunLog files.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT_CSV,
        help="Path to write summary_metrics.csv.",
    )
    parser.add_argument(
        "--paired-output",
        type=Path,
        default=None,
        help="Optional path to write paired_metrics_v2.csv (defaults alongside --output).",
    )
    args = parser.parse_args(argv)

    logs = load_run_logs(args.results_dirs)
    rows = compute_summary_metrics(logs)
    write_summary_csv(rows, args.output)
    print(format_markdown_table(rows))
    if not rows:
        print("No RunLog records found.", file=sys.stderr)
        return 0

    paired_rows = compute_paired_v2_metrics(logs)
    if paired_rows:
        paired_out = (
            args.paired_output
            if args.paired_output is not None
            else args.output.parent / "paired_metrics_v2.csv"
        )
        write_paired_csv(paired_rows, paired_out)
        print("\nPaired v2 Metrics (clean vs fault):")
        print(format_paired_markdown_table(paired_rows))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
