"""Adapted single-turn BFCL v3 simple parameter matching. No tool execution or LLM judge."""

import argparse
from hashlib import sha256
import json
import math
from pathlib import Path
import re
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
if __package__ in (None, ""):
    sys.path.insert(0, str(ROOT))

from external.bfcl_setup import MANIFEST, SUBSET, load_subset
from runner.llm_client import AGENT_STEP_RESPONSE_FORMAT, LlamaClient
from runner.parsers import parse_agent_step
from runner.run_matrix import build_system_prompt
from runner.run_v3_parsers_batch import (
    CLIENT, DEFAULT_PORT, MODELS, POLICY, VERSION, _is_port_open, atomic_write,
    compute_sha256, find_llama_server, locate_model, stop_llama_server, timestamp, wait_for_health,
)
from runner.run_rtx3050_batch import get_llama_server_version

OUT = ROOT / "results/v3_rtx3050/external_bfcl"
MODELS_BY_NAME = {m.name: m for m in MODELS if m.name in ("qwen2.5-3b", "gemma-3-4b")}
ARMS = {"A": ("strict", False), "B": ("fence_tolerant", False), "D": ("strict", True)}
REFERENCE = ("https://github.com/ShishirPatil/gorilla/blob/6ea57973c7a6097fd7c5915698c54c17c5b1b6c8/"
             "berkeley-function-call-leaderboard/bfcl_eval/eval_checker/ast_eval/ast_checker.py")


def build_prompt(task):
    """Use only the user message and function documentation, never the references."""
    system = build_system_prompt(POLICY, task["function"])
    system += ("\n\nSingle-turn task: produce exactly one call_tool step for the user's request. "
               "Use the exact documented function name and a JSON object for arguments. "
               "Do not execute the function or provide a final answer.")
    return [{"role": "system", "content": system},
            {"role": "user", "content": task["question"][0][0]["content"]}]


def normalize(text):
    # BFCL string convention, applied only to argument values.
    return re.sub(r"[ ,./_*^-]", "", text).lower().replace("'", '"')


def matches(value, reference, schema):
    kind = schema["type"]
    if kind == "array":
        return (isinstance(value, list) and isinstance(reference, list)
                and len(value) == len(reference)
                and all(matches(v, r, schema["items"]) for v, r in zip(value, reference)))
    if kind == "string":
        return (isinstance(value, str) and isinstance(reference, str)
                and normalize(value) == normalize(reference))
    if kind == "boolean":
        return type(value) is bool and value is reference
    if kind == "integer":
        return type(value) is int and value == reference
    if kind == "float":
        return (type(value) in (int, float) and value == reference
                and (type(value) is int or math.isfinite(value)))
    raise ValueError(f"Unsupported BFCL argument type: {kind}")


def score_call(task, step):
    """Match the parsed call tree against the official per-parameter alternatives."""
    if not step.parse_valid:
        return "parse_failure"
    if step.action != "call_tool":
        return "wrong_action"
    fn = task["function"][0]
    if step.tool_name != fn["name"]:
        return "wrong_function"
    args = step.arguments
    params = fn["parameters"]
    refs = task["ground_truth"][0][fn["name"]]
    if not isinstance(args, dict) or args.keys() - refs.keys():
        return "invalid_arguments"
    for name, choices in refs.items():
        if name not in args:
            if name in params["required"] or "" not in choices:
                return "missing_argument"
        elif not any(matches(args[name], choice, params["properties"][name]) for choice in choices):
            return "wrong_value"
    return "pass"


def evaluate(client, task, arm):
    mode, grammar = ARMS[arm]
    messages = build_prompt(task)
    reply = client.chat_completion(messages, response_format=AGENT_STEP_RESPONSE_FORMAT if grammar else None)
    step = parse_agent_step(reply, strict_envelope=True, parser_mode=mode, reject_duplicate_keys=False)
    result = score_call(task, step)
    return dict(task_id=task["id"], condition=arm, parser_mode=mode, grammar_enabled=grammar,
                prompt_sha256=sha256(json.dumps(messages, sort_keys=True).encode()).hexdigest(),
                messages=messages, raw_reply=reply.content, finish_reason=reply.finish_reason,
                prompt_tokens=reply.prompt_tokens, completion_tokens=reply.completion_tokens,
                latency_ms=reply.latency_ms, parse_valid=step.parse_valid, parse_error=step.error,
                has_duplicate_keys=step.has_duplicate_keys, parsed=step.raw_parsed,
                score_reason=result, passed=result == "pass")


def completed(path, tasks, metadata):
    rows = {}
    if path.exists():
        with path.open("rb") as fh:
            for line in fh:
                row = json.loads(line)
                tid = row["task_id"]
                if (tid not in tasks or tid in rows or row["messages"] != build_prompt(tasks[tid])
                        or any(row[k] != v for k, v in metadata.items())
                        or row["passed"] != (row["score_reason"] == "pass")
                        or type(row["parse_valid"]) is not bool):
                    raise ValueError(f"Incompatible checkpoint: {path} {tid}")
                rows[tid] = row
    return rows


def run_model(out, model, tasks, selected, server, manifest, save):
    gguf, digest = locate_model(model, "Q8_0", f"{model.name}_Q8_0_structured_envelope_nogrammar.jsonl")
    cmd = [server, "-m", str(gguf), "-ngl", "99", "-fa", "on", "--no-mmproj", "--port", str(DEFAULT_PORT)]
    manifest["models"][model.name] = dict(gguf_sha256=digest, server_argv=cmd)
    save()
    client = LlamaClient(base_url=f"http://127.0.0.1:{DEFAULT_PORT}/v1/chat/completions",
                         model=model.name, **CLIENT)
    proc = None
    try:
        for arm, (mode, grammar) in ARMS.items():
            path = out / f"{model.name}_Q8_0_{arm}.jsonl"
            metadata = dict(model=model.name, quant="Q8_0", gguf_sha256=digest, condition=arm,
                            parser_mode=mode, grammar_enabled=grammar, llama_server_version=VERSION)
            results = completed(path, tasks, metadata)
            pending = [tid for tid in selected if tid not in results]
            if pending and proc is None:
                if _is_port_open("127.0.0.1", DEFAULT_PORT):
                    raise RuntimeError("Server port is occupied")
                with (out / "server.log").open("ab") as log:
                    proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT,
                                            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
                wait_for_health(proc, port=DEFAULT_PORT, timeout_s=180)
            for tid in pending:
                try:
                    if proc.poll() is not None:
                        raise RuntimeError(f"Server exited with {proc.returncode}")
                    row = {**metadata, **evaluate(client, tasks[tid], arm)}
                    data = path.read_bytes() if path.exists() else b""
                    atomic_write(path, data + (json.dumps(row, allow_nan=False) + "\n").encode())
                except Exception as exc:
                    with (out / "failures.ndjson").open("a", encoding="utf-8") as fh:
                        fh.write(json.dumps(dict(time=timestamp(), cell=path.name, task_id=tid, error=repr(exc))) + "\n")
                    raise
            results = completed(path, tasks, metadata)
            rows = [results[tid] for tid in selected]
            print(f"{model.name} Q8_0 {arm}: {len(rows)} replies, "
                  f"{sum(r['parse_valid'] for r in rows)} parsed, {sum(r['passed'] for r in rows)} matched, "
                  f"0 server errors", flush=True)
    finally:
        if proc is not None:
            stop_llama_server(proc, port=DEFAULT_PORT)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--models", nargs="+", choices=MODELS_BY_NAME, default=list(MODELS_BY_NAME))
    ap.add_argument("--quants", nargs="+", choices=["Q8_0"], default=["Q8_0"])
    ap.add_argument("--smoke-test", action="store_true")
    ap.add_argument("--limit", type=int)
    args = ap.parse_args()
    limit = args.limit if args.limit is not None else (2 if args.smoke_test else 50)
    if not 1 <= limit <= (2 if args.smoke_test else 50):
        ap.error("Limit must be 1-2 for smoke or 1-50 for production")
    tasks = {r["id"]: r for r in load_subset()}
    selected = list(tasks)[:limit]
    out = OUT / "smoke" if args.smoke_test else OUT
    out.mkdir(parents=True, exist_ok=True)
    server = find_llama_server()
    devices = subprocess.run([server, "--list-devices"], capture_output=True, text=True, check=True)
    if get_llama_server_version(server) != VERSION or not re.search(r"CUDA0:.*RTX 3050", devices.stdout + devices.stderr):
        raise RuntimeError("Expected CUDA0 RTX 3050 and llama-server build 13581")
    files = [Path(__file__), ROOT/"runner/llm_client.py", ROOT/"runner/parsers.py",
             ROOT/"runner/run_matrix.py", ROOT/"runner/run_v3_parsers_batch.py"]
    config = dict(dataset=json.loads(MANIFEST.read_bytes()), subset_sha256=compute_sha256(SUBSET),
                  server_version=VERSION, client=CLIENT, reject_duplicate_keys=False,
                  arms={a: dict(parser_mode=m, grammar_enabled=g) for a, (m, g) in ARMS.items()},
                  scoring="Adapted single-turn structured parameter match, BFCL simple, no execution",
                  scoring_reference=REFERENCE, response_format_D=AGENT_STEP_RESPONSE_FORMAT,
                  sources={p.name: compute_sha256(p) for p in files})
    path = out / "manifest.json"
    if path.exists():
        info = json.loads(path.read_bytes())
        if info["config"] != config:
            raise RuntimeError("Configuration changed; cannot mix results")
    else:
        if any(out.glob("*.jsonl")):
            raise RuntimeError("Missing manifest for existing results")
        info = dict(config=config, models={}, invocations=[])
    invocation = dict(started=timestamp(), argv=sys.argv, task_ids=selected,
                      git_commit=subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip())
    info["invocations"].append(invocation)

    def save():
        atomic_write(path, (json.dumps(info, indent=2) + "\n").encode())

    save()
    for name in dict.fromkeys(args.models):
        run_model(out, MODELS_BY_NAME[name], tasks, selected, server, info, save)
    invocation.update(finished=timestamp(), completed=len(set(args.models)) * len(ARMS) * limit)
    save()


if __name__ == "__main__":
    main()
