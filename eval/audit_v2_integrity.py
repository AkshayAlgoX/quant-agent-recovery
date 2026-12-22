"""Read-only integrity and prompt-ID leakage checks for the RTX 3050 v2 release."""

from collections import Counter, defaultdict
import csv
from itertools import product
import json
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[1]
if __package__ in (None, ""):
    sys.path.insert(0, str(ROOT))

from eval.score import PAIRED_CSV_COLUMNS, compute_paired_v2_metrics, load_run_logs
from schema.contracts import FaultType, PolicyType, RunLog, TaskSpec

CELLS = set(product(
    ("qwen2.5-3b", "gemma-3-4b", "llama-3.2-3b"), ("Q4_0", "Q8_0"), (False, True)
))
ID = re.compile(r"\b(?:PROD|ORD|EVT|FL|BKG|USR)-(\d{2})\d+\b")


def benchmark() -> dict[str, TaskSpec]:
    tasks = {}
    pairs = defaultdict(dict)
    with (ROOT / "tasks/benchmark_v2_100.jsonl").open(encoding="utf-8") as handle:
        for line in handle:
            t = TaskSpec.model_validate_json(line)
            if t.task_id in tasks or not t.pair_id or t.condition in pairs[t.pair_id]:
                raise ValueError(f"Duplicate task or invalid pair membership: {t.task_id}")
            tasks[t.task_id] = t
            pairs[t.pair_id][t.condition] = t

    counts = Counter(t.condition for t in tasks.values())
    if counts != {"clean": 40, "fault": 40, "permanent_404": 20}:
        raise ValueError(f"Unexpected benchmark composition: {counts}")
    for pid, group in pairs.items():
        if group.keys() == {"permanent_404"}:
            if group["permanent_404"].fault_type != FaultType.PERMANENT_404:
                raise ValueError(f"Wrong 404 fault type: {pid}")
            continue
        if group.keys() != {"clean", "fault"}:
            raise ValueError(f"Unmatched pair: {pid}")
        a, b = group["clean"], group["fault"]
        if (a.user_prompt != b.user_prompt or a.fault_type != FaultType.NONE
                or b.fault_type in (FaultType.NONE, FaultType.PERMANENT_404)):
            raise ValueError(f"Misaligned clean/fault pair: {pid}")
    return tasks


def check_runs(tasks: dict[str, TaskSpec], logs: list[RunLog]) -> None:
    keys = Counter((r.model, r.quant, r.grammar_enabled, r.task_id) for r in logs)
    duplicates = len(logs) - len(keys)
    expected = {(*cell, tid) for cell in CELLS for tid in tasks}
    if duplicates or keys.keys() != expected:
        raise ValueError(f"{len(logs)} runs, {duplicates} duplicates, "
                         f"{len(expected - keys.keys())} missing, {len(keys.keys() - expected)} unexpected")
    for r in logs:
        t = tasks[r.task_id]
        if (r.device != "rtx3050" or r.policy != PolicyType.structured_envelope
                or (r.pair_id, r.condition, r.fault_type) != (t.pair_id, t.condition, t.fault_type)
                or len(r.raw_transcript) < 2
                or r.raw_transcript[1].get("content") != t.user_prompt):
            raise ValueError(f"Benchmark mismatch: {r.model} {r.quant} {r.grammar_enabled} {r.task_id}")
    print(f"Runs: {len(logs):,}/{len(expected):,} valid | duplicate keys: {duplicates}")
    print(f"Pair IDs aligned in all {len(CELLS)} cells | per cell: 40 clean + 40 fault + 20 permanent_404")


def report_duplicate_keys(logs: list[RunLog]) -> None:
    """Count accepted v2 turns affected by the v3 duplicate-key rule."""
    affected = 0
    for log in logs:
        for turn in log.raw_transcript:
            if turn.get("role") != "assistant" or not turn.get("parse_valid"):
                continue
            duplicate = False

            def inspect_keys(pairs):
                nonlocal duplicate
                duplicate |= len(dict(pairs)) != len(pairs)

            json.loads(turn["content"], object_pairs_hook=inspect_keys)
            affected += duplicate
    print(f"V2-accepted assistant turns containing duplicate JSON keys: {affected}")


def check_metrics(logs: list[RunLog]) -> None:
    rows = compute_paired_v2_metrics(logs)
    with (ROOT / "eval/paired_metrics_v2.csv").open(encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames != list(PAIRED_CSV_COLUMNS):
            raise ValueError("Unexpected paired metrics CSV header")
        actual = list(reader)
    if len(actual) != len(rows) or len(rows) != len(CELLS):
        raise ValueError("Unexpected number of paired metrics rows")
    for row in rows:
        key = (row["model"], row["quant"], str(row["grammar_enabled"]))
        matches = [r for r in actual if (r["model"], r["quant"], r["grammar_enabled"]) == key]
        if len(matches) != 1 or None in matches[0]:
            raise ValueError(f"Missing, duplicated or malformed CSV row: {key}")
        for name, value in row.items():
            expected = f"{value:.6f}" if isinstance(value, float) else str(value)
            if matches[0][name] != expected:
                raise ValueError(f"{key} {name}: CSV={matches[0][name]}, recomputed={expected}")
    print(f"Paired metrics: {len(rows)}/{len(rows)} CSV rows match recomputation")


def check_leakage(tasks: dict[str, TaskSpec]) -> float:
    """Learn the solvable prefix set with the entire evaluated pair held out."""
    samples = []
    for t in tasks.values():
        match = ID.search(t.user_prompt)
        if not match:
            raise ValueError(f"No visible entity ID: {t.task_id}")
        samples.append((t.pair_id, match[1], t.condition == "permanent_404"))
    correct = tp = fp = 0
    for pid, prefix, missing in samples:
        known = {p for group, p, label in samples if group != pid and not label}
        predicted = prefix not in known
        correct += predicted == missing
        tp += predicted and missing
        fp += predicted and not missing
    n_missing = sum(label for _, _, label in samples)
    accuracy = correct / len(samples)
    print("ID leakage probe: first visible ID, first two numeric digits, leave-one-pair-out")
    print(f"Accuracy: {correct}/{len(samples)} ({accuracy:.2%}) | "
          f"404 detected: {tp}/{n_missing} | false positives: {fp}/{len(samples)-n_missing}")
    return accuracy


if __name__ == "__main__":
    tasks = benchmark()
    logs = load_run_logs([ROOT / "results/v2_rtx3050"])
    check_runs(tasks, logs)
    check_metrics(logs)
    check_leakage(tasks)
    report_duplicate_keys(logs)
