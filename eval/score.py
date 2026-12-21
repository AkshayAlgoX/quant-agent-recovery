from __future__ import annotations

import argparse
import csv
import sys
from collections import defaultdict
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from pydantic import ValidationError

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from schema.contracts import RunLog

DEFAULT_RESULTS_DIRS: tuple[Path, ...] = (
    REPO_ROOT / "results" / "rtx3050",
    REPO_ROOT / "results" / "m4_air",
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

_FLOAT_CSV_COLUMNS: frozenset[str] = frozenset(
    {
        "recovery_rate",
        "false_commitment_rate",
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


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Aggregate RunLog JSONL files from results/rtx3050/ and "
            "results/m4_air/ into summary metrics."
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
    args = parser.parse_args(argv)

    logs = load_run_logs(args.results_dirs)
    rows = compute_summary_metrics(logs)
    write_summary_csv(rows, args.output)
    print(format_markdown_table(rows))
    if not rows:
        print("No RunLog records found.", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
