"""Resumable RTX 3050 parser ablations. Only successful infrastructure runs enter the dataset."""

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import re
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
if __package__ in (None, ""):
    sys.path.insert(0, str(ROOT))

from runner.llm_client import LlamaClient
from runner.parsers import _single_object
from runner.run_matrix import DEFAULT_TASKS_JSONL, build_default_env, load_tasks, run_single_task
from runner.run_rtx3050_batch import (
    DEFAULT_PORT, MODELS, V2_RTX3050_OUTPUT_DIR, _is_port_open, compute_sha256,
    find_cached_gguf, find_llama_server, get_llama_server_version, stop_llama_server, wait_for_health,
)
from schema.contracts import PolicyType, RunLog

POLICY = PolicyType.structured_envelope
QUANTS = ("Q4_0", "Q8_0")
CLIENT = dict(temperature=0, seed=42, chat_template_kwargs={"enable_thinking": False}, max_tokens=1024)
RUN = dict(grammar_enabled=False, max_steps=8, max_retries=3, reject_duplicate_keys=False)
VERSION = "1.2.0-dev (build 13581, commit 50283ac0e)"


def timestamp():
    return datetime.now(timezone.utc).isoformat()


def atomic_write(path, data):
    # A crash leaves either the old or the new complete file, never a partial JSON line.
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_bytes(data)
    tmp.replace(path)


def locate_model(model, quant, filename):
    with (V2_RTX3050_OUTPUT_DIR / filename).open("rb") as fh:
        refs = {(r.gguf_sha256, r.llama_server_version) for r in map(RunLog.model_validate_json, fh)}
    candidates = [find_cached_gguf(model.hf_repo, quant)]
    repo = model.hf_repo.replace("/", "--")
    candidates.extend(sorted(Path.home().glob(
        f"agy-profiles/*/.cache/huggingface/hub/models--{repo}/snapshots/*/*-{quant}.gguf"
    )))
    for path in dict.fromkeys(candidates):
        if path:
            digest = compute_sha256(path)
            if refs == {(digest, VERSION)}:
                return path, digest
    raise RuntimeError(f"No cached GGUF matches v2 for {model.name} {quant}")


def validate(log, tasks, metadata, mode):
    task = tasks[log.task_id]
    turns = [t for t in log.raw_transcript if t.get("role") == "assistant"]
    if (not turns or log.grammar_enabled or log.policy != POLICY
            or any(getattr(log, k) != v for k, v in metadata.items())
            or (log.pair_id, log.condition, log.fault_type) != (task.pair_id, task.condition, task.fault_type)
            or log.raw_transcript[1]["content"] != task.user_prompt
            or log.raw_transcript[-1].get("event") != "outcome"
            or any(t.get("role") == "error" or t.get("llm_error") for t in log.raw_transcript)
            or any(t.get("parser_mode") != mode or t["response_format_enabled"]
                   or not isinstance(t.get("has_duplicate_keys"), bool) for t in turns)):
        raise ValueError(f"Invalid or incompatible record: {log.task_id}")


def completed(path, tasks, metadata, mode):
    records = {}
    if path.exists():
        with path.open("rb") as fh:
            for line in fh:
                log = RunLog.model_validate_json(line)
                validate(log, tasks, metadata, mode)
                if log.task_id in records:
                    raise ValueError(f"Duplicate task in {path}: {log.task_id}")
                records[log.task_id] = log
    return records


def check_smoke(logs, mode):
    if mode == "json_extract":
        valid = calls = total = 0
        for log in logs:
            for turn in log.raw_transcript:
                if turn.get("role") != "assistant":
                    continue
                total += 1
                if not turn["parse_valid"]:
                    continue
                original = json.loads(_single_object(turn["content"]))
                if any(turn[f"parsed_{key}"] != original[key]
                       for key in ("action", "tool_name", "arguments")):
                    raise RuntimeError("Smoke test failed: extraction changed a step")
                valid += 1
                calls += original["action"] in ("call_tool", "retry_tool")
        if not calls:
            raise RuntimeError("Smoke test did not observe a parsed tool invocation")
        print(f"[smoke] {len(logs)} episodes, {valid}/{total} turns parsed, "
              f"{calls} calls with unchanged arguments, 0 server errors")
        return
    fenced = calls = total = 0
    for log in logs:
        for turn in log.raw_transcript:
            if turn.get("role") != "assistant":
                continue
            total += 1
            match = re.fullmatch(r"\s*\x60{3}(?:json)?\s*(.*?)\s*\x60{3}\s*",
                                 turn["content"], re.I | re.S)
            if not match:
                continue
            original = json.loads(match[1])
            if not turn["parse_valid"] or any(
                turn[f"parsed_{field}"] != original[field]
                for field in ("action", "tool_name", "arguments")
            ):
                raise RuntimeError("Smoke test failed: fenced step rejected or changed")
            fenced += 1
            calls += original["action"] in ("call_tool", "retry_tool")
    if not fenced or not calls:
        raise RuntimeError("Smoke test did not observe a fenced tool invocation")
    print(f"[smoke] {len(logs)} episodes, {fenced}/{total} turns fenced and parsed, "
          f"{calls} fenced calls with unchanged arguments, 0 server errors")


def run_cell(out, path, cmd, metadata, mode, tasks, selected, port, smoke):
    records = completed(path, tasks, metadata, mode)
    pending = [tid for tid in selected if tid not in records]
    print(f"[cell] {path.name}: {len(pending)} pending", flush=True)
    if pending:
        if _is_port_open("127.0.0.1", port):
            raise RuntimeError(f"Port {port} is already in use")
        client = LlamaClient(base_url=f"http://127.0.0.1:{port}/v1/chat/completions",
                             model=metadata["model"], **CLIENT)
        with (out / "server.log").open("ab") as fh:
            proc = subprocess.Popen(cmd, stdout=fh, stderr=subprocess.STDOUT,
                                    creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        try:
            wait_for_health(proc, port=port, timeout_s=180)
            for n, tid in enumerate(pending, 1):
                task = tasks[tid]
                log = None
                try:
                    if proc.poll() is not None:
                        raise RuntimeError(f"llama-server exited with {proc.returncode}")
                    log = run_single_task(task, client=client, env=build_default_env(task, POLICY),
                                          policy=POLICY, parser_mode=mode, **metadata, **RUN)
                    if log.raw_transcript[-1].get("llm_error"):
                        raise RuntimeError(log.raw_transcript[-1]["llm_error"])
                    validate(log, tasks, metadata, mode)
                    previous = path.read_bytes() if path.exists() else b""
                    atomic_write(path, previous + log.model_dump_json().encode() + b"\n")
                except Exception as exc:
                    failure = dict(time=timestamp(), cell=path.name, task_id=tid, error=repr(exc),
                                   record=log.model_dump(mode="json") if log else None)
                    with (out / "failures.ndjson").open("a", encoding="utf-8") as failed:
                        failed.write(json.dumps(failure) + "\n")
                    raise
                if n % 10 == 0 or n == len(pending):
                    print(f"[{timestamp()}] {path.stem}: {n}/{len(pending)} new", flush=True)
        finally:
            stop_llama_server(proc, port=port)
        records = completed(path, tasks, metadata, mode)
    if smoke:
        check_smoke([records[tid] for tid in selected], mode)
    return len([records[tid] for tid in selected])


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--parser-mode", required=True, choices=("fence_tolerant", "json_extract"))
    names = [m.name for m in MODELS]
    ap.add_argument("--models", nargs="+", choices=names, default=names)
    ap.add_argument("--quants", nargs="+", choices=QUANTS, default=QUANTS)
    ap.add_argument("--limit", type=int, default=100)
    ap.add_argument("--smoke-test", action="store_true")
    ap.add_argument("--port", type=int, default=DEFAULT_PORT)
    args = ap.parse_args()
    if not 1 <= args.limit <= 100:
        ap.error("--limit must be between 1 and 100")
    mode = args.parser_mode
    out = ROOT / "results" / "v3_rtx3050"
    if args.smoke_test:
        out /= "smoke"
    out /= mode
    server = find_llama_server()
    version = get_llama_server_version(server)
    devices = subprocess.run([server, "--list-devices"], capture_output=True, text=True, check=True)
    if version != VERSION or not re.search(r"CUDA0:.*RTX 3050", devices.stdout + devices.stderr):
        raise RuntimeError(f"Expected v2 build and RTX 3050 CUDA0, got {version}, {devices}")
    tasks = {t.task_id: t for t in load_tasks(tasks_file=DEFAULT_TASKS_JSONL)}
    if len(tasks) != 100:
        raise ValueError("Expected 100 unique v2 tasks")
    selected = list(tasks)[:args.limit]
    flags = ["-ngl", "99", "-fa", "on", "--no-mmproj", "--port", str(args.port)]
    sources = ["runner/" + name + ".py" for name in
               ("llm_client", "parsers", "run_matrix", "run_v3_parsers_batch")]
    sources += ["env/fault_injector.py", "env/tools.py", "schema/contracts.py"]
    config = dict(parser_mode=mode, client=CLIENT, run=RUN, server=version, server_flags=flags,
                  task_sha256=compute_sha256(DEFAULT_TASKS_JSONL),
                  source_sha256={s: compute_sha256(ROOT / s) for s in sources})
    out.mkdir(parents=True, exist_ok=True)
    manifest = out / "manifest.json"
    if manifest.exists():
        info = json.loads(manifest.read_text(encoding="utf-8"))
        if info["config"] != config:
            raise RuntimeError("Configuration or source drift: cannot mix runs in this directory")
    else:
        if any(out.glob("*.jsonl")):
            raise RuntimeError("Cannot resume without a matching manifest")
        info = dict(config=config, invocations=[], cells={})
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    invocation = dict(started=timestamp(), argv=sys.argv, git_commit=commit, python=sys.executable)
    info["invocations"].append(invocation)

    def save():
        atomic_write(manifest, json.dumps(info, indent=2).encode() + b"\n")

    save()
    total = 0
    for model in MODELS:
        if model.name not in args.models:
            continue
        for quant in QUANTS:
            if quant not in args.quants:
                continue
            filename = f"{model.name}_{quant}_structured_envelope_nogrammar.jsonl"
            gguf, digest = locate_model(model, quant, filename)
            cmd = [server, "-m", str(gguf), *flags]
            metadata = dict(model=model.name, quant=quant, device="rtx3050", backend="cuda",
                            gguf_sha256=digest, llama_server_version=version)
            info["cells"][filename] = dict(**metadata, server_argv=cmd)
            save()
            total += run_cell(out, out / filename, cmd, metadata, mode, tasks, selected,
                              args.port, args.smoke_test)
    invocation.update(finished=timestamp(), valid_runs=total)
    save()
    print(f"[done] {total} valid episodes, {mode}", flush=True)


if __name__ == "__main__":
    main()
