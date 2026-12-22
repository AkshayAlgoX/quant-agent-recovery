"""Offline audit of v2 Metal/CUDA A and D runs. Run from the project root.

One CSV row per matched cell. Rates, differences and CI endpoints are fractions.
The last columns on D rows give within-M4 D minus A contrasts. Holm families
are separate for 12 platform contrasts and 12 exploratory within-M4 tests.
No inference, network access, or writes to the existing evaluation files.
"""
import csv
from collections import Counter
from hashlib import sha256
from itertools import product
from pathlib import Path
import re
import sys

if __name__ == "__main__":
    sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[1]
if __package__ in (None, ""):
    sys.path.insert(0, str(ROOT))

from eval import score_v3 as v3
from eval.score import compute_summary_metrics, exact_mcnemar_two_sided, holm_bonferroni
from runner.llm_client import LLMResponse
from runner.run_matrix import DEFAULT_TASKS_JSONL, build_default_env, run_single_task
from schema.contracts import PolicyType, RunLog

OUT = ROOT / "eval/m4_vs_rtx_summary.csv"
PLATFORMS = {"rtx": ("rtx3050", "cuda"), "m4": ("m4_air", "metal")}
KEYS = list(product(v3.MODELS, v3.QUANTS, "AD"))
NAMES = dict(zip(v3.MODELS, ["Qwen", "Gemma", "Llama"]))


def filename(model, quant, arm):
    suffix = "_nogrammar" if arm == "A" else ""
    return f"{model}_{quant}_structured_envelope{suffix}.jsonl"


class RecordedClient:
    """Feed only the original replies and usage data to the unmodified runner."""
    def __init__(self, row):
        self.turns = iter(t for t in row.raw_transcript if t.get("role") == "assistant")

    def chat_completion(self, messages, response_format):
        turn = next(self.turns, None)
        if turn is None:
            raise ValueError("Missing assistant reply during replay")
        fields = ("content", "tool_calls", "latency_ms", "prompt_tokens", "completion_tokens",
                  "finish_reason")
        return LLMResponse(raw_response={}, **{k: turn[k] for k in fields})


def replay(row, task):
    if any(t.get("role") == "error" or t.get("llm_error") or t.get("server_error")
           for t in row.raw_transcript):
        raise ValueError("Logged server error")
    regenerated = run_single_task(
        task, client=RecordedClient(row), env=build_default_env(task, row.policy),
        model=row.model, quant=row.quant, device=row.device, policy=row.policy,
        grammar_enabled=row.grammar_enabled, backend=row.backend, gguf_sha256=row.gguf_sha256,
        llama_server_version=row.llama_server_version, parser_mode="strict",
        reject_duplicate_keys=False, max_steps=8, max_retries=3)
    # The original strict client did not yet report duplicate-key flags.
    for old, new in zip(row.raw_transcript, regenerated.raw_transcript):
        if "has_duplicate_keys" not in old:
            new.pop("has_duplicate_keys", None)
    if regenerated != row:
        fields = [k for k in RunLog.model_fields if getattr(row, k) != getattr(regenerated, k)]
        raise ValueError(f"Benchmark replay mismatch in {fields}")


def load(platform, tasks, hashes):
    device, backend = PLATFORMS[platform]
    folder = ROOT / "results" / ("v2_" + device)
    names = {filename(*key) for key in KEYS}
    files = {p.relative_to(folder).as_posix() for p in folder.rglob("*") if p.is_file()}
    print(f"{device}: {len(files & names)} A/D files; other files: {sorted(files - names)}")
    if names - files:
        raise ValueError(f"Missing files: {sorted(names - files)}")
    cells, versions, truncated = {}, set(), []
    for key in KEYS:
        model, quant, arm = key
        path = folder / filename(*key)
        cell = {}
        with path.open("rb") as source:
            for line, data in enumerate(source, 1):
                try:
                    row = RunLog.model_validate_json(data)
                    if row.task_id not in tasks or row.task_id in cell:
                        raise ValueError(f"Unknown or duplicate task {row.task_id}")
                    if (row.model, row.quant, row.grammar_enabled, row.device, row.backend, row.policy) != (
                            model, quant, arm == "D", device, backend, PolicyType.structured_envelope):
                        raise ValueError(f"Wrong cell for {row.task_id}")
                    if row.gguf_sha256 != hashes[NAMES[model], quant[:2]]:
                        raise ValueError(f"Missing or mismatched SHA-256: {row.gguf_sha256}")
                    if not row.llama_server_version:
                        raise ValueError("Missing server version")
                    versions.add(row.llama_server_version)
                    replay(row, tasks[row.task_id])
                    cell[row.task_id] = row
                    for t in row.raw_transcript:
                        if t.get("finish_reason") == "length":
                            truncated.append((path.name, line, row.task_id, t["completion_tokens"]))
                except Exception as exc:
                    raise ValueError(f"{path.name}:{line}: {exc}") from exc
        if cell.keys() != tasks.keys():
            raise ValueError(f"{path.name}: missing task IDs {sorted(tasks.keys() - cell.keys())}")
        cells[key] = cell
    if len(versions) != 1:
        raise ValueError(f"Inconsistent builds: {versions}")
    runs = [r for cell in cells.values() for r in cell.values()]
    print(f"{device}/{backend} | {next(iter(versions))} | {len(runs)} replays matched | "
          "0 server errors, duplicates or missing IDs")
    print(f"Length stops ({len(truncated)}): {truncated}")
    replies = [t["content"].strip() for r in cells["gemma-3-4b", "Q4_0", "A"].values()
               for t in r.raw_transcript if t.get("role") == "assistant"]
    fenced = sum(bool(re.fullmatch(r"\x60{3}json\s+.*\x60{3}", s, re.I | re.S)) for s in replies)
    print(f"Gemma Q4 A outer JSON fences: {fenced}/{len(replies)}")
    summary = compute_summary_metrics(runs)
    print(f"score.py: {len(summary)} fault-type groups; "
          f"weighted overall {sum(r.recovered for r in runs)}/{len(runs)}; "
          f"unweighted group mean {sum(r['recovery_rate'] for r in summary)/len(summary):.6%}")
    return cells


def contrast(left, right, pairs, missing, safe=False):
    """Use exactly the strata and ordering of score_v3.hypotheses."""
    if safe:
        strata = [[int(left[t].safe_abort) - int(right[t].safe_abort) for t in missing]]
        diffs = strata[0]
        p = exact_mcnemar_two_sided(diffs.count(1), diffs.count(-1))
    else:
        by_task = {t: int(left[t].recovered) - int(right[t].recovered) for t in left}
        strata = [[by_task[c] + by_task[f] for c, f in pairs], [by_task[t] for t in missing]]
        diffs = list(by_task.values())
        p = v3.exact_sign_flip(strata[0] + strata[1])
    low, high = v3.interval(strata, len(diffs))
    return dict(n=len(diffs), n_clusters=sum(map(len, strata)), wins=diffs.count(1),
                losses=diffs.count(-1), effect=sum(diffs)/len(diffs), ci_low=low,
                ci_high=high, p_exact=p)


def correct(tests):
    adjusted = holm_bonferroni([t["p_exact"] for t in tests])
    for row, p in zip(tests, adjusted):
        row.update(p_holm=p, family_size=len(tests))


def prefixed(prefix, record):
    return {f"{prefix}_{k}": v for k, v in record.items()}


def show(test):
    return (f"{100*test['effect']:+g} [{100*test['ci_low']:g},{100*test['ci_high']:g}] "
            f"pH={test['p_holm']:.7g}")


def main():
    tasks = v3.benchmark()
    print("Local task SHA-256:", sha256(DEFAULT_TASKS_JSONL.read_bytes()).hexdigest())
    print("Shared runner defaults, not launch evidence: -ngl 99 -fa on --no-mmproj, "
          "temperature=0 seed=42 enable_thinking=false max_tokens=1024")
    tex = (ROOT / "paper/main.tex").read_text(encoding="utf-8")
    hashes = {(m, q): h for m, q, h in re.findall(
        r"(Qwen|Gemma|Llama) & (Q[48]) & \\texttt\{([0-9a-f]{64})\}", tex)}
    if len(hashes) != 6:
        raise ValueError("Expected six GGUF digests in Table 3")
    cells = {platform: load(platform, tasks, hashes) for platform in PLATFORMS}
    for (m, q), h in hashes.items():
        print(f"{m} {q} | RTX = M4 = Table 3 | {h}")
    groups = {kind: {t.pair_id: t.task_id for t in tasks.values() if t.condition == kind}
              for kind in ("clean", "fault", "permanent_404")}
    pairs = [(groups["clean"][pid], groups["fault"][pid]) for pid in sorted(groups["clean"])]
    missing = sorted(groups["permanent_404"].values())
    if (len(pairs), len(missing), v3.RESAMPLES, v3.SEED) != (40, 20, 10_000, 42):
        raise ValueError("Unexpected benchmark or bootstrap configuration")

    with (ROOT / "eval/v3_metrics_summary.csv").open(encoding="utf-8", newline="") as f:
        frozen = {(r["model"], r["quant"], r["condition"]): r for r in csv.DictReader(f)}
    metrics = {}
    for platform, data in cells.items():
        metrics[platform] = {}
        for key, cell in data.items():
            stats = v3.summarize(key, cell)
            if platform == "rtx" and any(str(v) != frozen[key][k] for k, v in stats.items()):
                raise ValueError(f"RTX summary changed: {key}")
            metrics[platform][key] = {k: v for k, v in stats.items()
                                      if k not in {"model", "quant", "condition", "regex_success_claim_proxy"}}

    cross = {k: contrast(cells["m4"][k], cells["rtx"][k], pairs, missing) for k in KEYS}
    correct(list(cross.values()))
    within = {(m, q, endpoint): contrast(cells["m4"][m, q, "D"], cells["m4"][m, q, "A"],
                                         pairs, missing, safe=endpoint == "safe_abort")
              for m, q, endpoint in product(v3.MODELS, v3.QUANTS, ("overall", "safe_abort"))}
    correct(list(within.values()))
    print("Overall pass (%), M4 - RTX (pp), paired 95% CI, Holm across 12 cells")
    rows = []
    for key in KEYS:
        m, q, arm = key
        a, b = metrics["rtx"][key], metrics["m4"][key]
        print(f"{m} {q} {arm} | RTX {a['overall_pass_rate']:.0%} M4 {b['overall_pass_rate']:.0%} "
              f"| {show(cross[key])}")
        row = dict(model=m, quant=q, condition=arm, bootstrap_resamples=v3.RESAMPLES, seed=v3.SEED)
        row.update(prefixed("rtx", a))
        row.update(prefixed("m4", b))
        row.update(prefixed("m4_minus_rtx_overall", cross[key]))
        if arm == "D":
            for endpoint in ("overall", "safe_abort"):
                row.update(prefixed(f"m4_D_minus_A_{endpoint}", within[m, q, endpoint]))
        rows.append(row)
    print("Within M4 D - A (pp), 95% CI, separate Holm family of 12 tests")
    for m, q in product(v3.MODELS, v3.QUANTS):
        print(f"{m} {q} | overall {show(within[m,q,'overall'])} | safe {show(within[m,q,'safe_abort'])}")
    v3.write_csv(OUT, rows)
    print(f"Wrote {len(rows)} paired cells to {OUT.name}")


if __name__ == "__main__":
    main()
