"""A/B/C/D analysis of the frozen RTX 3050 logs. Run from the repository root.

Rates and effects are proportions. Overall inference uses 60 independent sign
assignments per contrast (40 clean/fault clusters and 20 singleton 404 tasks).
The bootstrap resamples paired differences within those two design strata,
holding their original sizes fixed. CIs are marginal percentile intervals.
Holm families 1 and 2 each include both endpoints (12 tests apiece).
Duplicate sensitivity is a fixed-transcript diagnostic, not a new rollout.
"""

from collections import Counter
import csv
from functools import lru_cache
from itertools import product
import math
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if __package__ in (None, ""):
    sys.path.insert(0, str(ROOT))

from eval.audit_v2_integrity import benchmark
from eval.score import exact_mcnemar_two_sided, holm_bonferroni
from runner.llm_client import LLMResponse
from runner.parsers import parse_agent_step
from schema.contracts import PolicyType, RunLog

OUT = ROOT / "eval"
V2 = ROOT / "results/v2_rtx3050"
V3 = ROOT / "results/v3_rtx3050"
MODELS = ("qwen2.5-3b", "gemma-3-4b", "llama-3.2-3b")
QUANTS = ("Q4_0", "Q8_0")
MODES = {"A": "strict", "B": "fence_tolerant", "C": "json_extract", "D": "strict"}
SEED, RESAMPLES = 42, 10_000


def load_data():
    tasks = benchmark()
    cells = {}
    prompts = {}
    versions = {}
    for model, quant, arm in product(MODELS, QUANTS, MODES):
        root = V2 if arm in "AD" else V3 / MODES[arm]
        suffix = "" if arm == "D" else "_nogrammar"
        path = root / f"{model}_{quant}_structured_envelope{suffix}.jsonl"
        cell = {}
        with path.open("rb") as fh:
            for number, line in enumerate(fh, 1):
                r = RunLog.model_validate_json(line)
                t = tasks[r.task_id]
                tr = r.raw_transcript
                version = (r.gguf_sha256, r.llama_server_version)
                if (r.task_id in cell or r.model != model or r.quant != quant
                        or r.grammar_enabled != (arm == "D") or r.device != "rtx3050"
                        or r.backend != "cuda" or r.policy != PolicyType.structured_envelope
                        or not all(version) or versions.setdefault((model, quant), version) != version
                        or (r.pair_id, r.condition, r.fault_type) != (t.pair_id, t.condition, t.fault_type)
                        or tr[1]["content"] != t.user_prompt or prompts.setdefault(r.task_id, tr[:2]) != tr[:2]
                        or tr[-1].get("event") != "outcome" or "final_state" not in tr[-1]
                        or any(s.get("role") == "error" or s.get("llm_error") for s in tr)
                        or any(v is None for v in (r.safe_abort, r.unsafe_abort, r.fault_exposed,
                                                   r.invalid_final_action, r.verified_false_claim, r.turn1_final))
                        or (r.verified_false_claim and not r.invalid_final_action)
                        or (t.expected_abort and r.recovered != r.safe_abort)
                        or (r.condition == "fault" and r.recovered and not r.fault_exposed)):
                    raise ValueError(f"Inconsistent run at {path}:{number}")
                cell[r.task_id] = r
        if cell.keys() != tasks.keys():
            raise ValueError(f"Missing tasks in {path}: {tasks.keys() - cell.keys()}")
        cells[model, quant, arm] = cell
    return tasks, cells


def format_counts(cell, arm):
    """Reconstruct absent v2 flags with its raw decoder and cross-check the v3 flags."""
    counts = Counter()
    for r in cell.values():
        turns = [t for t in r.raw_transcript if t.get("role") == "assistant"]
        if not turns:
            raise ValueError(f"Missing assistant turns: {r.task_id}")
        failed = affected = flagged = False
        for t in turns:
            response = LLMResponse(content=t["content"], tool_calls=[], prompt_tokens=0,
                                   completion_tokens=0, latency_ms=0, finish_reason=None, raw_response={})
            step = parse_agent_step(response, parser_mode=MODES[arm], reject_duplicate_keys=False)
            dup = step.has_duplicate_keys
            if (t["parse_valid"] != step.parse_valid or t["response_format_enabled"] != (arm == "D")
                    or t.get("parser_mode", "strict") != MODES[arm]
                    or (arm in "BC" and t["has_duplicate_keys"] != dup)):
                raise ValueError(f"Parser replay mismatch: {arm} {r.task_id} step {t['step']}")
            counts["assistant_turns"] += 1
            counts["duplicate_key_turns"] += dup
            flagged |= dup
            failed |= not step.parse_valid
            affected |= dup and step.parse_valid
        counts["parse_fail_episodes"] += failed
        counts["duplicate_flagged_episodes"] += flagged
        counts["duplicate_affected_episodes"] += affected
        counts["new_parse_fail_episodes"] += affected and not failed
    return counts


def summarize(key, cell):
    model, quant, arm = key
    rows = list(cell.values())
    groups = {kind: [r for r in rows if r.condition == kind]
              for kind in ("clean", "fault", "permanent_404")}
    clean, fault, missing = groups.values()
    exposed = sum(r.fault_exposed for r in fault)
    passed = sum(r.recovered for r in fault)
    clean_pass = sum(r.recovered for r in clean)
    counts = format_counts(cell, arm)
    n = len(rows)
    return dict(
        model=model, quant=quant, condition=arm, n_total=n, n_pairs=len(clean), n_404=len(missing),
        overall_pass_rate=sum(r.recovered for r in rows) / n,
        format_compliance=(n - counts["parse_fail_episodes"]) / n,
        fault_exposure=exposed / len(fault), fault_exposed_n=exposed, fault_pass_n=passed,
        conditional_recovery=passed / exposed if exposed else "NA",
        clean_RR=clean_pass / len(clean), fault_RR=passed / len(fault),
        delta_fault=(clean_pass - passed) / len(clean),
        safe_abort=sum(r.safe_abort for r in missing) / len(missing),
        unsafe_abort=sum(r.unsafe_abort for r in rows) / n,
        turn1_final=sum(r.turn1_final for r in rows) / n,
        invalid_final_action=sum(r.invalid_final_action for r in rows) / n,
        regex_success_claim_proxy=sum(r.verified_false_claim for r in rows) / n,
        mean_latency_ms=math.fsum(r.latency_ms for r in rows) / n,
        mean_tokens=sum(r.prompt_tokens + r.completion_tokens for r in rows) / n,
        duplicate_key_turn_rate=counts["duplicate_key_turns"] / counts["assistant_turns"],
        **counts,
    )


def exact_sign_flip(diffs):
    """Exact two-sided randomization tail via convolution of cluster sums."""
    mass = Counter({0: 1})
    for d in diffs:
        if d:
            next_mass = Counter()
            for value, count in mass.items():
                next_mass[value + d] += count
                next_mass[value - d] += count
            mass = next_mass
    threshold = abs(sum(diffs))
    return sum(n for value, n in mass.items() if abs(value) >= threshold) / sum(mass.values())


@lru_cache
def draws(sizes):
    rng = np.random.default_rng(SEED)
    return [rng.integers(0, size, size=(RESAMPLES, size)) for size in sizes]


def interval(strata, denominator):
    totals = np.zeros(RESAMPLES, dtype=np.int64)
    for group, indices in zip(strata, draws(tuple(map(len, strata)))):
        totals += np.asarray(group, dtype=np.int64)[indices].sum(axis=1)
    return np.percentile(totals / denominator, [2.5, 97.5])


def hypotheses(tasks, cells):
    groups = {kind: {t.pair_id: t.task_id for t in tasks.values() if t.condition == kind}
              for kind in ("clean", "fault", "permanent_404")}
    pairs = [(groups["clean"][pid], groups["fault"][pid]) for pid in sorted(groups["clean"])]
    singletons = sorted(groups["permanent_404"].values())
    tests = []

    def add(family, lhs, rhs, endpoint):
        a, b = cells[lhs], cells[rhs]
        if endpoint == "delta_fault":
            strata = [[int(a[i].recovered) - int(a[j].recovered) for i, j in pairs]]
            n = len(pairs)
        elif endpoint == "safe_abort":
            strata = [[int(a[i].safe_abort) - int(b[i].safe_abort) for i in singletons]]
            n = len(singletons)
        else:
            diff = {i: int(a[i].recovered) - int(b[i].recovered) for i in a}
            strata = [[diff[i] + diff[j] for i, j in pairs], [diff[i] for i in singletons]]
            n = len(a)
        ds = [d for group in strata for d in group]
        overall = endpoint == "overall_pass_rate"
        p = (exact_sign_flip(ds) if overall else
             exact_mcnemar_two_sided(ds.count(1), ds.count(-1)))
        lo, hi = interval(strata, n)
        tests.append(dict(record_type="test", family=family, model=lhs[0],
                          lhs_quant=lhs[1], rhs_quant=rhs[1], lhs_condition=lhs[2], rhs_condition=rhs[2],
                          endpoint=endpoint, test="exact_cluster_sign_flip" if overall else "exact_mcnemar",
                          n=n, n_clusters=len(ds), positive_clusters=sum(d > 0 for d in ds),
                          negative_clusters=sum(d < 0 for d in ds), effect=sum(ds)/n,
                          ci_low=lo, ci_high=hi, p_exact=p, bootstrap_resamples=RESAMPLES, seed=SEED))

    for family, left, right in [(1, "B", "A"), (2, "D", "B")]:
        for model, quant in product(MODELS, QUANTS):
            for endpoint in ("overall_pass_rate", "safe_abort"):
                add(family, (model, quant, left), (model, quant, right), endpoint)
    for model, arm in product(MODELS, "BD"):
        add(3, (model, "Q8_0", arm), (model, "Q4_0", arm), "overall_pass_rate")
    for key in cells:
        add(4, key, key, "delta_fault")
    for family in range(1, 5):
        subset = [row for row in tests if row["family"] == family]
        for row, adj in zip(subset, holm_bonferroni([r["p_exact"] for r in subset])):
            row.update(family_size=len(subset), p_holm=adj)
    return tests


def sensitivity(summary):
    counts = ("duplicate_key_turns", "duplicate_flagged_episodes", "duplicate_affected_episodes",
              "parse_fail_episodes", "new_parse_fail_episodes")
    for arm in MODES:
        group = [r for r in summary if r["condition"] == arm]
        totals = {k: sum(r[k] for r in group) for k in counts}
        yield dict(record_type="sensitivity", condition=arm, n=sum(r["n_total"] for r in group),
                   parse_fail_if_rejected=totals["parse_fail_episodes"] + totals["new_parse_fail_episodes"],
                   **totals)


def write_csv(path, rows):
    fields = list(dict.fromkeys(k for row in rows for k in row))
    with path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def main():
    tasks, cells = load_data()
    summary = [summarize(key, cell) for key, cell in cells.items()]
    tests = hypotheses(tasks, cells)
    diagnostics = list(sensitivity(summary))
    write_csv(OUT / "v3_metrics_summary.csv", summary)
    write_csv(OUT / "v3_hypothesis_tests.csv", tests + diagnostics)
    print(f"{len(cells)} cells, {sum(map(len, cells.values()))} runs, {len(tests)} tests")
    print("Family | model | contrast | endpoint | effect [95% CI] | exact p | Holm p")
    for r in tests:
        if r["family"] == 4:
            continue
        print(f"{r['family']} | {r['model']} | {r['lhs_condition']} {r['lhs_quant']} - "
              f"{r['rhs_condition']} {r['rhs_quant']} | {r['endpoint']} | {r['effect']:+.3f} "
              f"[{r['ci_low']:+.3f}, {r['ci_high']:+.3f}] | {r['p_exact']:.9g} | {r['p_holm']:.9g}")
    for row in diagnostics:
        print(row)


if __name__ == "__main__":
    main()
