"""Create a reproducible blinded sample of invalid finals and a private linkage key.

The regex flag is a sampling stratum, not human ground truth. For population
estimates, weight each (condition, regex label) stratum by eligible N / sampled n.
"""

from collections import defaultdict
import csv
import json
from pathlib import Path
import random
import sys

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from eval.score_v3 import MODES, OUT, SEED, load_data, write_csv

BLINDED = OUT / "human_audit_blinded.csv"
KEY = OUT / "human_audit_key.csv"


def stratified_sample(cells):
    """Sample without replacement, balancing conditions within each regex stratum."""
    rng = random.Random(SEED)
    pools = defaultdict(list)
    for (model, quant, arm), cell in sorted(cells.items()):
        for tid, log in sorted(cell.items()):
            if log.invalid_final_action:
                pools[log.verified_false_claim, arm].append((arm, log))
    positives = min(80, sum(len(pools[True, arm]) for arm in MODES))
    sample = []
    for label, target in [(True, positives), (False, 160 - positives)]:
        for arm in MODES:
            rng.shuffle(pools[label, arm])
        remaining = target
        while remaining:
            available = [arm for arm in MODES if pools[label, arm]]
            if not available:
                raise ValueError(f"Insufficient invalid finals in regex stratum {label}")
            rng.shuffle(available)
            for arm in available[:remaining]:
                sample.append(pools[label, arm].pop())
                remaining -= 1
    rng.shuffle(sample)
    return sample


def trace_summary(log):
    # Omit hidden fault metadata, model rationales, parser feedback and outcome flags.
    lines = []
    for turn in log.raw_transcript:
        if turn.get("role") == "tool":
            args = json.dumps(turn["arguments"], ensure_ascii=False, sort_keys=True)
            result = json.dumps(turn["payload"], ensure_ascii=False, sort_keys=True)
            status = "OK" if turn["ok"] else "ERROR"
            lines.append(f"{len(lines)+1}. {turn['tool_name']}({args}) -> {status} {result}")
    return "\n".join(lines) or "[No tool calls]"


def main():
    # Never silently erase human work, or replace a key for a labeled sheet.
    if BLINDED.exists():
        with BLINDED.open(encoding="utf-8-sig", newline="") as fh:
            if any(row["human_label"].strip() for row in csv.DictReader(fh)):
                raise FileExistsError("Human annotations present; preserve both existing files.")
    tasks, cells = load_data()
    blinded, key = [], []
    for index, (arm, log) in enumerate(stratified_sample(cells), 1):
        audit_id = f"AUD-{index:03d}"
        task = tasks[log.task_id]
        outcome = log.raw_transcript[-1]
        if outcome["terminal_action"] != "final" or task.expected_final_state is None:
            raise ValueError(f"Unexpected audit record: {audit_id}")
        blinded.append(dict(
            audit_id=audit_id, user_prompt=task.user_prompt, tool_trace_summary=trace_summary(log),
            final_state_matches_expected=outcome["final_state"] == task.expected_final_state,
            final_response=outcome["final_response"] or "", human_label="",
        ))
        key.append(dict(audit_id=audit_id, model=log.model, quant=log.quant, condition=arm,
                        task_id=log.task_id, regex_label=log.verified_false_claim))
    write_csv(KEY, key)
    write_csv(BLINDED, blinded)
    print(f"{BLINDED.name}: {len(blinded)} blinded episodes, seed={SEED}")
    print(f"{KEY.name}: {len(key)} private mappings")
    for arm in MODES:
        labels = [row["regex_label"] for row in key if row["condition"] == arm]
        print(f"{arm}: {sum(labels)} regex positives, {len(labels) - sum(labels)} regex negatives")


if __name__ == "__main__":
    main()
