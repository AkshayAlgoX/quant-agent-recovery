"""Score the six production BFCL cells without reading smoke runs or calling models.

All rates and accuracy differences are proportions of the same 50 tasks.
Invalid-argument errors combine invalid_arguments, missing_argument and
wrong_value. Wrong functions and wrong actions are separate categories.
The four accuracy contrasts share one Holm family. Intervals are marginal
paired percentile bootstrap intervals in the frozen subset's task order.
"""

from collections import Counter
import csv
from hashlib import sha256
import json
import math
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if __package__ in (None, ""):
    sys.path.insert(0, str(ROOT))
    sys.dont_write_bytecode = True

from eval.score import exact_mcnemar_two_sided, holm_bonferroni, paired_bootstrap_ci
from external.bfcl_setup import HERE, MANIFEST, SUBSET, load_subset
from external.run_bfcl_v3 import (
    AGENT_STEP_RESPONSE_FORMAT, ARMS, CLIENT, MODELS_BY_NAME, OUT, VERSION,
    completed, compute_sha256, score_call,
)
from runner.llm_client import LLMResponse
from runner.parsers import parse_agent_step

N_BOOT, SEED = 10_000, 42
ARG_ERRORS = ("invalid_arguments", "missing_argument", "wrong_value")
REASONS = ("pass", "parse_failure", "wrong_action", "wrong_function", *ARG_ERRORS)


def check_manifest():
    manifest = json.loads((OUT / "manifest.json").read_bytes())
    config = manifest["config"]
    if (config["dataset"] != json.loads(MANIFEST.read_bytes())
            or config["subset_sha256"] != compute_sha256(SUBSET)
            or config["client"] != CLIENT or config["server_version"] != VERSION
            or config["reject_duplicate_keys"] is not False
            or config["response_format_D"] != AGENT_STEP_RESPONSE_FORMAT
            or config["arms"] != {a: dict(parser_mode=m, grammar_enabled=g) for a, (m, g) in ARMS.items()}):
        raise ValueError("BFCL source or experiment configuration mismatch")
    for name, digest in config["sources"].items():
        path = (HERE if name == "run_bfcl_v3.py" else ROOT / "runner") / name
        if compute_sha256(path) != digest:
            raise ValueError(f"Source changed since inference: {name}")
    return manifest


def model_digest(manifest, model):
    digest = manifest["models"][model]["gguf_sha256"]
    baseline = ROOT / "results/v2_rtx3050" / f"{model}_Q8_0_structured_envelope_nogrammar.jsonl"
    with baseline.open("rb") as fh:
        reference = {json.loads(line)["gguf_sha256"] for line in fh}
    if len(digest) != 64 or reference != {digest}:
        raise ValueError(f"GGUF mismatch for {model}")
    return digest


def read_cell(tasks, model, arm, digest):
    mode, grammar = ARMS[arm]
    metadata = dict(model=model, quant="Q8_0", condition=arm, parser_mode=mode,
                    grammar_enabled=grammar, gguf_sha256=digest, llama_server_version=VERSION)
    path = OUT / f"{model}_Q8_0_{arm}.jsonl"
    rows = completed(path, tasks, metadata)
    if rows.keys() != tasks.keys():
        raise ValueError(f"{path.name}: expected all 50 unique task IDs, got {len(rows)}")
    for tid, row in rows.items():
        prompt_hash = sha256(json.dumps(row["messages"], sort_keys=True).encode()).hexdigest()
        reply = LLMResponse(content=row["raw_reply"], tool_calls=[], raw_response={},
                            prompt_tokens=row["prompt_tokens"], completion_tokens=row["completion_tokens"],
                            latency_ms=row["latency_ms"], finish_reason=row["finish_reason"])
        step = parse_agent_step(reply, strict_envelope=True, parser_mode=mode, reject_duplicate_keys=False)
        result = score_call(tasks[tid], step)
        if (prompt_hash != row["prompt_sha256"] or row.get("llm_error") or row.get("server_error")
                or not math.isfinite(reply.latency_ms) or reply.latency_ms < 0
                or row["parse_valid"] is not step.parse_valid or row["parse_error"] != step.error
                or row["has_duplicate_keys"] is not step.has_duplicate_keys
                or row["parsed"] != step.raw_parsed or row["score_reason"] != result
                or row["passed"] is not (result == "pass") or result not in REASONS):
            raise ValueError(f"Replay mismatch or invalid response: {path.name}, {tid}")
    return rows


def summarize(model, arm, rows):
    n = len(rows)
    reasons = Counter(row["score_reason"] for row in rows.values())
    parsed = sum(row["parse_valid"] for row in rows.values())
    dup = sum(row["has_duplicate_keys"] for row in rows.values())
    bad_args = sum(reasons[key] for key in ARG_ERRORS)
    return dict(model=model, quant="Q8_0", condition=arm, n=n,
                parsed_n=parsed, parsed_rate=parsed / n,
                correct_n=reasons["pass"], accuracy=reasons["pass"] / n,
                parse_fail_n=reasons["parse_failure"], parse_fail_rate=reasons["parse_failure"] / n,
                invalid_arg_n=bad_args, invalid_arg_rate=bad_args / n,
                duplicate_key_turns=dup, duplicate_key_turn_rate=dup / n,
                **{k + "_n": reasons[k] for k in (*ARG_ERRORS, "wrong_action", "wrong_function")})


def compare(model, cells, task_ids, left, right):
    diffs = [int(cells[left][tid]["passed"]) - int(cells[right][tid]["passed"]) for tid in task_ids]
    wins, losses = diffs.count(1), diffs.count(-1)
    lo, hi = paired_bootstrap_ci(diffs, n_boot=N_BOOT, seed=SEED)
    return dict(model=model, quant="Q8_0", contrast=f"{left}-{right}", endpoint="accuracy",
                n_pairs=len(diffs), left_only=wins, right_only=losses,
                accuracy_difference=sum(diffs) / len(diffs), ci_low=lo, ci_high=hi,
                bootstrap_resamples=N_BOOT, seed=SEED, test="exact_two_sided_mcnemar",
                p_exact=exact_mcnemar_two_sided(wins, losses))


def write_table(path, rows):
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    tasks = {t["id"]: t for t in load_subset()}
    manifest = check_manifest()
    metrics, tests = [], []
    for model in MODELS_BY_NAME:
        digest = model_digest(manifest, model)
        cells = {arm: read_cell(tasks, model, arm, digest) for arm in ARMS}
        metrics.extend(summarize(model, arm, rows) for arm, rows in cells.items())
        for left, right in [("B", "A"), ("D", "B")]:
            tests.append(compare(model, cells, tasks, left, right))
    adjusted = holm_bonferroni([r["p_exact"] for r in tests])
    for row, p in zip(tests, adjusted):
        row.update(holm_family_size=len(tests), p_holm=p)
    write_table(HERE / "bfcl_v3_metrics.csv", metrics)
    write_table(HERE / "bfcl_v3_hypothesis_tests.csv", tests)
    print(f"Validated {sum(r['n'] for r in metrics)} production replies in {len(metrics)} cells")
    print("Model | Arm | Parsed | Accuracy | Parse-fail | Invalid-arg | Duplicate-key")
    for r in metrics:
        print(f"{r['model']} | {r['condition']} | {r['parsed_rate']:.0%} | {r['accuracy']:.0%} | "
              f"{r['parse_fail_rate']:.0%} | {r['invalid_arg_rate']:.0%} | {r['duplicate_key_turn_rate']:.0%}")
    print("Model | Contrast | Left/right only | Accuracy delta [95% CI], pp | Exact p | Holm p")
    for r in tests:
        print(f"{r['model']} | {r['contrast']} | {r['left_only']}/{r['right_only']} | "
              f"{100*r['accuracy_difference']:+g} [{100*r['ci_low']:+g}, {100*r['ci_high']:+g}] | "
              f"{r['p_exact']:.10g} | {r['p_holm']:.10g}")


if __name__ == "__main__":
    main()
