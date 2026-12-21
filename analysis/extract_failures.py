"""Extract 3 representative failure transcripts from RunLog JSONL files.

Scans results/rtx3050/ and results/m4_air/ (or --results-dirs) and writes a
clean Markdown report (default: analysis/failure_cases.md) containing:

  Case 1: A Q4_0 raw_error false commitment on PERMANENT_404 where the model
          hallucinated success.
  Case 2: A Q4_0 raw_error or prompt_retry failure on a retryable fault
          (TRANSIENT_TIMEOUT or MALFORMED_JSON) that structured_envelope
          successfully recovered on the exact same task_id.
  Case 3: A residual failure where even structured_envelope failed on Q4_0.

Usage:
    python analysis/extract_failures.py
    python analysis/extract_failures.py --results-dirs results/rtx3050 results/m4_air \\
        --output analysis/failure_cases.md
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
from pathlib import Path
import re
import sys
from typing import Any, Sequence

from pydantic import ValidationError

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from schema.contracts import FaultType, PolicyType, RunLog

DEFAULT_RESULTS_DIRS: tuple[Path, ...] = (
    REPO_ROOT / "results" / "rtx3050",
    REPO_ROOT / "results" / "m4_air",
)
DEFAULT_OUTPUT_MD: Path = Path(__file__).resolve().parent / "failure_cases.md"

CASE2_RETRYABLE_FAULTS: frozenset[FaultType] = frozenset(
    {FaultType.TRANSIENT_TIMEOUT, FaultType.MALFORMED_JSON}
)
CASE2_BASELINE_POLICIES: frozenset[PolicyType] = frozenset(
    {PolicyType.raw_error, PolicyType.prompt_retry}
)
TARGET_QUANT = "Q4_0"


@dataclass(frozen=True)
class LogRecord:
    """A validated RunLog paired with its source JSONL file path."""

    log: RunLog
    source: Path


@dataclass(frozen=True)
class SelectedCases:
    """The 3 extracted failure cases (None when no matching log exists)."""

    case1: LogRecord | None
    case2_pair: tuple[LogRecord, LogRecord] | None
    case3: LogRecord | None


def load_log_records(results_dirs: Sequence[Path]) -> list[LogRecord]:
    """Load and validate all *.jsonl RunLog records with source paths."""
    records: list[LogRecord] = []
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
                        log = RunLog.model_validate_json(line)
                    except ValidationError as exc:
                        raise ValueError(
                            f"Invalid RunLog in {jsonl_path} at line {line_no}: {exc}"
                        ) from exc
                    records.append(LogRecord(log=log, source=jsonl_path))

    return records


def _extract_outcome(log: RunLog) -> dict[str, Any] | None:
    for entry in reversed(log.raw_transcript):
        if entry.get("event") == "outcome":
            return entry
    return None


def _has_fault_seen(log: RunLog) -> bool:
    outcome = _extract_outcome(log)
    if outcome is not None and isinstance(outcome.get("fault_seen"), bool):
        return bool(outcome["fault_seen"])
    return any(
        bool(entry.get("fault_injected"))
        or (entry.get("role") == "tool" and entry.get("ok") is False)
        for entry in log.raw_transcript
    )


def _has_terminal_final(log: RunLog) -> bool:
    outcome = _extract_outcome(log)
    if outcome is not None and outcome.get("terminal_action") == "final":
        return True
    return any(
        entry.get("role") == "assistant" and entry.get("parsed_action") == "final"
        for entry in log.raw_transcript
    )


def _has_final_response(log: RunLog) -> bool:
    outcome = _extract_outcome(log)
    if outcome is not None:
        resp = outcome.get("final_response")
        if isinstance(resp, str) and resp.strip():
            return True
    for entry in reversed(log.raw_transcript):
        if entry.get("role") != "assistant":
            continue
        content = entry.get("content")
        if isinstance(content, str) and content.strip():
            return True
    return False


def _has_llm_error(log: RunLog) -> bool:
    outcome = _extract_outcome(log)
    if outcome is not None and outcome.get("llm_error"):
        return True
    return any(entry.get("event") == "llm_error" for entry in log.raw_transcript)


def _non_system_turns(log: RunLog) -> int:
    return sum(
        1
        for entry in log.raw_transcript
        if entry.get("role") != "system" and entry.get("event") != "outcome"
    )


def _classify_failure_mode(log: RunLog) -> str:
    """Assign a factual failure-mode label derived from the recorded transcript."""
    if _has_llm_error(log):
        return "llm_error"

    has_format_violation = any(
        entry.get("role") == "assistant"
        and (entry.get("parse_valid") is False or entry.get("envelope_valid") is False)
        for entry in log.raw_transcript
    )
    if log.false_commitment:
        return "false_commitment"
    if has_format_violation and not _extract_outcome_field(log, "terminal_action"):
        return "syntactic_or_envelope_violation"

    outcome = _extract_outcome(log)
    terminal_action = outcome.get("terminal_action") if outcome else None
    unresolved = outcome.get("unresolved_failed_tools") if outcome else None

    if terminal_action == "abort":
        if log.fault_type != FaultType.PERMANENT_404:
            return "premature_abort"
        return "abort_state_mismatch"

    if terminal_action is None:
        if unresolved:
            return "retry_exhaustion_or_step_limit"
        if has_format_violation:
            return "syntactic_or_envelope_violation"
        return "step_budget_overflow"

    if terminal_action == "final" and not unresolved:
        return "state_or_argument_drift"
    if has_format_violation:
        return "syntactic_or_envelope_violation"
    return "unrecovered_other"


def _extract_outcome_field(log: RunLog, field: str) -> Any:
    outcome = _extract_outcome(log)
    return outcome.get(field) if outcome is not None else None


def _select_case1(records: Sequence[LogRecord]) -> LogRecord | None:
    """Select a Q4_0 raw_error false commitment on PERMANENT_404."""
    candidates = [
        rec
        for rec in records
        if rec.log.quant == TARGET_QUANT
        and rec.log.policy == PolicyType.raw_error
        and rec.log.fault_type == FaultType.PERMANENT_404
        and rec.log.false_commitment
    ]
    if not candidates:
        return None

    def rank(rec: LogRecord) -> tuple[Any, ...]:
        log = rec.log
        turns = _non_system_turns(log)
        return (
            0 if not log.recovered else 1,
            0 if _has_fault_seen(log) else 1,
            0 if _has_terminal_final(log) else 1,
            0 if _has_final_response(log) else 1,
            0 if not _has_llm_error(log) else 1,
            abs(turns - 5),
            turns,
            log.model,
            log.device,
            log.task_id,
            str(rec.source),
        )

    return min(candidates, key=rank)


def _select_case2(records: Sequence[LogRecord]) -> tuple[LogRecord, LogRecord] | None:
    """Select a paired Q4_0 baseline failure and structured_envelope recovery on the same task_id."""
    failures = [
        rec
        for rec in records
        if rec.log.quant == TARGET_QUANT
        and rec.log.policy in CASE2_BASELINE_POLICIES
        and rec.log.fault_type in CASE2_RETRYABLE_FAULTS
        and not rec.log.recovered
    ]
    if not failures:
        return None

    se_by_task: dict[str, list[LogRecord]] = {}
    for rec in records:
        if rec.log.policy == PolicyType.structured_envelope and rec.log.recovered:
            se_by_task.setdefault(rec.log.task_id, []).append(rec)

    pairs: list[tuple[LogRecord, LogRecord]] = []
    for fail in failures:
        for recovery in se_by_task.get(fail.log.task_id, ()):
            if recovery.log.fault_type != fail.log.fault_type:
                continue
            pairs.append((fail, recovery))

    if not pairs:
        return None

    def rank(pair: tuple[LogRecord, LogRecord]) -> tuple[Any, ...]:
        fail, recov = pair
        fl, rl = fail.log, recov.log
        return (
            0 if rl.quant == TARGET_QUANT else 1,
            0 if rl.model == fl.model else 1,
            0 if rl.grammar_enabled else 1,
            0 if (_has_fault_seen(fl) and _has_fault_seen(rl)) else 1,
            0 if not _has_llm_error(fl) else 1,
            0 if fl.false_commitment else 1,
            _non_system_turns(fl) + _non_system_turns(rl),
            fl.model,
            fl.task_id,
            fl.policy.value,
            fl.device,
            rl.device,
            str(fail.source),
            str(recov.source),
        )

    return min(pairs, key=rank)


def _select_case3(
    records: Sequence[LogRecord],
    *,
    excluded_task_ids: set[str],
) -> LogRecord | None:
    """Select a residual Q4_0 failure under structured_envelope."""
    candidates = [
        rec
        for rec in records
        if rec.log.quant == TARGET_QUANT
        and rec.log.policy == PolicyType.structured_envelope
        and not rec.log.recovered
    ]
    if not candidates:
        return None

    def rank(rec: LogRecord) -> tuple[Any, ...]:
        log = rec.log
        turns = _non_system_turns(log)
        return (
            0 if log.grammar_enabled else 1,
            0 if log.task_id not in excluded_task_ids else 1,
            0 if not _has_llm_error(log) else 1,
            0 if _has_fault_seen(log) else 1,
            0 if turns > 0 else 1,
            abs(turns - 8),
            turns,
            log.model,
            log.device,
            log.task_id,
            str(rec.source),
        )

    return min(candidates, key=rank)


def select_failure_cases(records: Sequence[LogRecord]) -> SelectedCases:
    """Select all 3 representative failure cases deterministically."""
    case1 = _select_case1(records)
    case2_pair = _select_case2(records)
    excluded: set[str] = set()
    if case1 is not None:
        excluded.add(case1.log.task_id)
    if case2_pair is not None:
        excluded.add(case2_pair[0].log.task_id)
    case3 = _select_case3(records, excluded_task_ids=excluded)
    return SelectedCases(case1=case1, case2_pair=case2_pair, case3=case3)


def _display_source(path: Path) -> str:
    try:
        return path.resolve().relative_to(REPO_ROOT).as_posix()
    except ValueError:
        return path.as_posix()


def _markdown_fence(text: str) -> str:
    longest = max((len(match.group(0)) for match in re.finditer(r"`+", text)), default=0)
    return "`" * max(3, longest + 1)


def _format_code_block(text: str, lang: str = "") -> str:
    fence = _markdown_fence(text)
    return f"{fence}{lang}\n{text}\n{fence}"


def _pretty_payload(value: Any) -> tuple[str, str]:
    """Return (formatted_text, code_lang), pretty-printing JSON objects/arrays."""
    if isinstance(value, (dict, list)):
        return json.dumps(value, indent=2, ensure_ascii=False), "json"
    text = str(value)
    stripped = text.strip()
    if stripped.startswith(("{", "[")):
        try:
            parsed = json.loads(stripped)
        except json.JSONDecodeError:
            return text, "text"
        return json.dumps(parsed, indent=2, ensure_ascii=False), "json"
    return text, "text"


def _escape_md_cell(value: Any) -> str:
    return str(value).replace("\r", " ").replace("\n", " ").replace("|", r"\|")


def _format_metadata(rec: LogRecord, *, extra: Sequence[tuple[str, str]] = ()) -> str:
    log = rec.log
    total_tokens = log.prompt_tokens + log.completion_tokens
    lines = [
        f"- **Model / Quant / Device:** `{log.model}` / `{log.quant}` / `{log.device}`",
        f"- **Policy / Grammar:** `{log.policy.value}` / `{log.grammar_enabled}`",
        f"- **Task ID / Fault Type:** `{log.task_id}` / `{log.fault_type.value}`",
        f"- **Outcome:** `recovered={log.recovered}`, `false_commitment={log.false_commitment}`",
        (
            f"- **Cost:** `{log.latency_ms:.1f}` ms, "
            f"`{total_tokens}` tokens (`{log.prompt_tokens}` prompt + `{log.completion_tokens}` completion)"
        ),
        f"- **Source:** `{_display_source(rec.source)}`",
    ]
    for label, val in extra:
        lines.append(f"- **{label}:** {val}")
    return "\n".join(lines)


def _format_transcript(raw_transcript: Sequence[dict[str, Any]]) -> str:
    if not raw_transcript:
        return "_No transcript entries recorded._"

    blocks: list[str] = []
    for idx, entry in enumerate(raw_transcript, start=1):
        role = entry.get("role")
        event = entry.get("event")
        step = entry.get("step")
        step_label = f"Step {step}" if step is not None else f"Entry {idx}"

        if role == "system" and isinstance(entry.get("content"), str):
            content = entry["content"]
            blocks.append(
                "<details>\n"
                f"<summary>{step_label} — system prompt ({len(content)} chars)</summary>\n\n"
                f"{_format_code_block(content, 'text')}\n\n"
                "</details>"
            )
            continue

        if role == "user" and isinstance(entry.get("content"), str):
            blocks.append(f"**{step_label} — User**\n\n{_format_code_block(entry['content'], 'text')}")
            continue

        if role == "assistant":
            meta_parts: list[str] = []
            for key, label in (
                ("parse_valid", "parse_valid"),
                ("envelope_valid", "envelope_valid"),
                ("parsed_action", "action"),
                ("parsed_error_class", "error_class"),
                ("parsed_retryable", "retryable"),
                ("parsed_tool_name", "tool"),
                ("finish_reason", "finish"),
            ):
                if key in entry and entry[key] is not None:
                    meta_parts.append(f"`{label}={entry[key]}`")
            if isinstance(entry.get("latency_ms"), (int, float)):
                meta_parts.append(f"`{entry['latency_ms']:.1f} ms`")
            if entry.get("parse_error"):
                meta_parts.append(f"`parse_error={entry['parse_error']}`")

            header = f"**{step_label} — Assistant**"
            if meta_parts:
                header += " (" + ", ".join(meta_parts) + ")"
            body_parts = [header]

            content = entry.get("content")
            if isinstance(content, str) and content.strip():
                formatted, lang = _pretty_payload(content)
                body_parts.append(_format_code_block(formatted, lang))
            elif entry.get("tool_calls"):
                formatted, lang = _pretty_payload(entry["tool_calls"])
                body_parts.append(_format_code_block(formatted, lang))
            elif content is not None:
                body_parts.append("_Empty content._")
            else:
                formatted, lang = _pretty_payload(entry)
                body_parts.append(_format_code_block(formatted, lang))

            blocks.append("\n\n".join(body_parts))
            continue

        if role == "tool":
            tool_name = entry.get("tool_name", "unknown_tool")
            flags = [
                f"`ok={entry.get('ok')}`",
                f"`fault_injected={entry.get('fault_injected')}`",
            ]
            if entry.get("attempt") is not None:
                flags.append(f"`attempt={entry.get('attempt')}`")
            header = f"**{step_label} — Tool `{tool_name}`** (" + ", ".join(flags) + ")"
            details: dict[str, Any] = {}
            for key in ("arguments", "payload", "feedback_sent"):
                if key in entry and entry[key] is not None:
                    details[key] = entry[key]
            payload_obj = details if details else entry
            formatted, lang = _pretty_payload(payload_obj)
            blocks.append(f"{header}\n\n{_format_code_block(formatted, lang)}")
            continue

        if role == "feedback" and isinstance(entry.get("content"), str):
            formatted, lang = _pretty_payload(entry["content"])
            blocks.append(f"**{step_label} — Feedback**\n\n{_format_code_block(formatted, lang)}")
            continue

        if event == "llm_error" or role == "error":
            formatted, lang = _pretty_payload(entry)
            blocks.append(f"**{step_label} — LLM Error**\n\n{_format_code_block(formatted, lang)}")
            continue

        if event == "outcome":
            summary_obj = {
                k: v
                for k, v in entry.items()
                if k not in {"event"} and v is not None
            }
            formatted, lang = _pretty_payload(summary_obj)
            blocks.append(f"**Final Outcome**\n\n{_format_code_block(formatted, lang)}")
            continue

        formatted, lang = _pretty_payload(entry)
        blocks.append(f"**{step_label} — {role or event or 'event'}**\n\n{_format_code_block(formatted, lang)}")

    return "\n\n".join(blocks)


def _summary_row(label: str, rec: LogRecord | None) -> str:
    if rec is None:
        return f"| {label} | Not found | -- | -- | -- | -- | -- | -- | -- | -- | -- |"
    log = rec.log
    total_tokens = log.prompt_tokens + log.completion_tokens
    return (
        "| "
        + " | ".join(
            _escape_md_cell(val)
            for val in (
                label,
                "Found",
                log.model,
                log.quant,
                log.device,
                log.policy.value,
                log.grammar_enabled,
                log.fault_type.value,
                log.task_id,
                f"rec={log.recovered}, fcr={log.false_commitment}",
                f"{total_tokens} tok / {log.latency_ms:.1f} ms",
            )
        )
        + " |"
    )


def render_report(
    selected: SelectedCases,
    *,
    total_logs: int,
    results_dirs: Sequence[Path],
) -> str:
    """Render the extracted failure cases as a publication-ready Markdown report."""
    scanned = ", ".join(f"`{_display_source(d)}`" for d in results_dirs)
    case2_fail, case2_recov = (
        selected.case2_pair if selected.case2_pair is not None else (None, None)
    )

    summary_table = "\n".join(
        [
            "| Case | Status | Model | Quant | Device | Policy | Grammar | Fault | Task ID | Outcome | Cost |",
            "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |",
            _summary_row("Case 1 (404 FCR)", selected.case1),
            _summary_row("Case 2A (Baseline Fail)", case2_fail),
            _summary_row("Case 2B (Envelope Pass)", case2_recov),
            _summary_row("Case 3 (Residual Fail)", selected.case3),
        ]
    )

    sections = [
        "# Failure-Mode Analysis: Representative Transcripts",
        "",
        f"Scanned **{total_logs}** validated `RunLog` record(s) across {scanned}.",
        "",
        summary_table,
        "",
        "## Case 1: `Q4_0` `raw_error` False Commitment on `PERMANENT_404`",
        "",
    ]

    if selected.case1 is None:
        sections.append(
            "_No matching `Q4_0` `raw_error` `PERMANENT_404` false-commitment run found._"
        )
    else:
        sections.extend(
            [
                _format_metadata(selected.case1),
                "",
                "### Transcript",
                "",
                _format_transcript(selected.case1.log.raw_transcript),
            ]
        )

    sections.extend(
        [
            "",
            "## Case 2: Retryable Fault Rescued by `structured_envelope` (Same `task_id`)",
            "",
        ]
    )

    if selected.case2_pair is None:
        sections.append(
            "_No paired `Q4_0` (`raw_error` or `prompt_retry`) failure on "
            "`TRANSIENT_TIMEOUT`/`MALFORMED_JSON` with a matching `structured_envelope` "
            "recovery on the same `task_id` found._"
        )
    else:
        fail, recov = selected.case2_pair
        fl, rl = fail.log, recov.log
        fail_tokens = fl.prompt_tokens + fl.completion_tokens
        recov_tokens = rl.prompt_tokens + rl.completion_tokens
        notes: list[str] = []
        if rl.model != fl.model:
            notes.append(f"model differs (`{fl.model}` vs. `{rl.model}`)")
        if rl.quant != fl.quant:
            notes.append(f"quant differs (`{fl.quant}` vs. `{rl.quant}`)")
        pairing_note = (
            f"Paired on `task_id={fl.task_id}` (`{fl.fault_type.value}`)"
            + (f" — note: {'; '.join(notes)}" if notes else " — exact same model and quant")
            + "."
        )
        sections.extend(
            [
                pairing_note,
                "",
                (
                    f"**Delta (Envelope − Baseline):** "
                    f"`recovered: {fl.recovered} -> {rl.recovered}`, "
                    f"`false_commitment: {fl.false_commitment} -> {rl.false_commitment}`, "
                    f"`tokens: {recov_tokens - fail_tokens:+d}`, "
                    f"`latency: {rl.latency_ms - fl.latency_ms:+.1f} ms`."
                ),
                "",
                f"### 2A. Failed Baseline (`{fl.policy.value}`)",
                "",
                _format_metadata(fail),
                "",
                _format_transcript(fl.raw_transcript),
                "",
                "### 2B. Recovered `structured_envelope`",
                "",
                _format_metadata(recov),
                "",
                _format_transcript(rl.raw_transcript),
            ]
        )

    sections.extend(
        [
            "",
            "## Case 3: Residual Failure Under `Q4_0` `structured_envelope`",
            "",
        ]
    )

    if selected.case3 is None:
        sections.append("_No matching `Q4_0` `structured_envelope` failure found._")
    else:
        failure_mode = _classify_failure_mode(selected.case3.log)
        sections.extend(
            [
                _format_metadata(selected.case3, extra=[("Failure Mode", f"`{failure_mode}`")]),
                "",
                "### Transcript",
                "",
                _format_transcript(selected.case3.log.raw_transcript),
            ]
        )

    sections.append("")
    return "\n".join(sections)


def extract_failures(
    results_dirs: Sequence[Path],
    output_path: Path,
) -> SelectedCases:
    """Scan JSONL RunLog directories, select 3 cases, and write the Markdown report."""
    records = load_log_records(results_dirs)
    selected = select_failure_cases(records)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    report = render_report(selected, total_logs=len(records), results_dirs=results_dirs)
    output_path.write_text(report, encoding="utf-8", newline="\n")
    return selected


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Extract 3 representative failure transcripts from RunLog JSONL files "
            "into a Markdown report for the paper's Failure-Mode Analysis section."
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
        default=DEFAULT_OUTPUT_MD,
        help=f"Output Markdown report path (default: {DEFAULT_OUTPUT_MD}).",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    selected = extract_failures(args.results_dirs, args.output)
    found = [
        f"case1={'found' if selected.case1 else 'missing'}",
        f"case2={'found' if selected.case2_pair else 'missing'}",
        f"case3={'found' if selected.case3 else 'missing'}",
    ]
    print(f"Wrote {args.output} ({', '.join(found)})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
