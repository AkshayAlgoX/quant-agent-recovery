"""Run only the three requested Q8_0 overlapping-ID cells, with isolated checkpoints."""

import json
from pathlib import Path
import re
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
if __package__ in (None, ""):
    sys.path.insert(0, str(ROOT))

from eval.audit_v2_integrity import check_leakage
from runner.run_v3_parsers_batch import (
    CLIENT, DEFAULT_PORT, MODELS, POLICY, RUN, VERSION, LlamaClient, _is_port_open,
    atomic_write, compute_sha256, find_llama_server, get_llama_server_version,
    locate_model, run_single_task, stop_llama_server, timestamp, wait_for_health,
)
from schema.contracts import RunLog, TaskSpec
from tasks.generate_id_overlap_diagnostic import DEST, SEED, environment, generate

OUT = ROOT / "results/v3_rtx3050/id_overlap_diagnostic"
PLAN = {"qwen2.5-3b": ["D"], "gemma-3-4b": ["B", "D"]}
MODES = {"B": "fence_tolerant", "D": "strict"}


def read_logs(path):
    with path.open("rb") as fh:
        rows = list(map(RunLog.model_validate_json, fh))
    logs = {r.task_id: r for r in rows}
    if len(logs) != len(rows):
        raise ValueError(f"Duplicate tasks: {path}")
    return logs


def validate(log, task, meta, arm):
    transcript = log.raw_transcript
    turns = [t for t in transcript if t.get("role") == "assistant"]
    if (not turns or log.policy != POLICY or log.grammar_enabled != (arm == "D")
            or any(getattr(log, key) != value for key, value in meta.items())
            or (log.task_id, log.pair_id, log.condition, log.fault_type) !=
               (task.task_id, task.pair_id, task.condition, task.fault_type)
            or transcript[1]["content"] != task.user_prompt
            or transcript[-1].get("event") != "outcome"
            or any(t.get("role") == "error" or t.get("llm_error") for t in transcript)
            or any(t["response_format_enabled"] != (arm == "D")
                   or t.get("parser_mode", "strict") != MODES[arm] for t in turns)):
        raise ValueError(f"Invalid record: {log.task_id}")
    # Replay the actual calls from the saved randomized state, including 404 injection.
    replay = environment(task)
    for turn in transcript:
        if turn.get("role") == "tool" and not turn["budget_blocked"]:
            result = replay.call_tool(turn["tool_name"], turn["arguments"])
            if (result.ok, result.payload, result.fault_injected) != (
                turn["ok"], turn["payload"], turn["fault_injected"]
            ):
                raise ValueError(f"Tool replay failed for {task.task_id}")
    if replay.get_state() != transcript[-1]["final_state"]:
        raise ValueError(f"Final state mismatch for {task.task_id}")


def run_model(model, tasks, server, manifest, save):
    stem = f"{model.name}_Q8_0_structured_envelope"
    gguf, digest = locate_model(model, "Q8_0", stem + "_nogrammar.jsonl")
    meta = dict(model=model.name, quant="Q8_0", device="rtx3050", backend="cuda",
                gguf_sha256=digest, llama_server_version=VERSION)
    cmd = [server, "-m", str(gguf), "-ngl", "99", "-fa", "on", "--no-mmproj", "--port", str(DEFAULT_PORT)]
    manifest["models"][model.name] = dict(**meta, server_argv=cmd)
    save()
    client = LlamaClient(base_url=f"http://127.0.0.1:{DEFAULT_PORT}/v1/chat/completions",
                         model=model.name, **CLIENT)
    proc = None
    try:
        for arm in PLAN[model.name]:
            path = OUT / f"{stem}_{arm}.jsonl"
            records = read_logs(path) if path.exists() else {}
            for tid, log in records.items():
                validate(log, tasks[tid], meta, arm)
            pending = [task for tid, task in tasks.items() if tid not in records]
            print(f"{model.name} {arm}: {len(pending)} pending", flush=True)
            if pending and proc is None:
                if _is_port_open("127.0.0.1", DEFAULT_PORT):
                    raise RuntimeError("Port already in use")
                with (OUT / "server.log").open("ab") as log_file:
                    proc = subprocess.Popen(cmd, stdout=log_file, stderr=subprocess.STDOUT,
                                            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
                wait_for_health(proc, port=DEFAULT_PORT, timeout_s=180)
            for task in pending:
                try:
                    if proc.poll() is not None:
                        raise RuntimeError(f"Server exited with code {proc.returncode}")
                    settings = {**RUN, "grammar_enabled": arm == "D"}
                    log = run_single_task(task, client=client, env=environment(task), policy=POLICY,
                                          parser_mode=MODES[arm], **settings, **meta)
                    if log.raw_transcript[-1].get("llm_error"):
                        raise RuntimeError(log.raw_transcript[-1]["llm_error"])
                    validate(log, task, meta, arm)
                    data = path.read_bytes() if path.exists() else b""
                    atomic_write(path, data + log.model_dump_json().encode() + b"\n")
                except Exception as exc:
                    with (OUT / "failures.ndjson").open("a", encoding="utf-8") as fh:
                        fh.write(json.dumps(dict(time=timestamp(), cell=path.name, task_id=task.task_id,
                                                 error=repr(exc))) + "\n")
                    raise
                records[task.task_id] = log
                if len(records) % 10 == 0:
                    print(f"{model.name} {arm}: {len(records)}/40", flush=True)
            logs = read_logs(path)
            if logs.keys() != tasks.keys():
                raise ValueError("Missing diagnostic tasks")
            for tid, log in logs.items():
                validate(log, tasks[tid], meta, arm)
    finally:
        if proc is not None:
            stop_llama_server(proc, port=DEFAULT_PORT)


def compare(tasks):
    print("Model | arm | original clean /40 | matched clean /20 | overlap clean /20 | original 404 /20 | overlap 404 /20")
    for name, arms in PLAN.items():
        stem = f"{name}_Q8_0_structured_envelope"
        for arm in arms:
            base = (ROOT / "results/v2_rtx3050" / (stem + ".jsonl") if arm == "D" else
                    ROOT / "results/v3_rtx3050/fence_tolerant" / (stem + "_nogrammar.jsonl"))
            old = read_logs(base)
            new = read_logs(OUT / f"{stem}_{arm}.jsonl")
            clean = [tid for tid, t in tasks.items() if t.condition == "clean"]
            missing = [tid for tid, t in tasks.items() if t.expected_abort]
            if any(old[i].raw_transcript[0] != new[i].raw_transcript[0]
                   or old[i].gguf_sha256 != new[i].gguf_sha256 for i in tasks):
                raise ValueError("System prompt or model changed")
            print(name, arm, sum(r.recovered for r in old.values() if r.condition == "clean"),
                  sum(old[i].recovered for i in clean), sum(new[i].recovered for i in clean),
                  sum(old[i].safe_abort for i in missing), sum(new[i].safe_abort for i in missing), sep=" | ")


def main():
    with DEST.open("rb") as fh:
        rows = list(map(TaskSpec.model_validate_json, fh))
    tasks = {t.task_id: t for t in rows}
    if len(rows) != 40 or tasks != generate() or not 0.4 <= check_leakage(tasks) <= 0.6:
        raise ValueError("Unexpected diagnostic task set")
    server = find_llama_server()
    devices = subprocess.run([server, "--list-devices"], capture_output=True, text=True, check=True)
    if get_llama_server_version(server) != VERSION or not re.search(r"CUDA0:.*RTX 3050", devices.stdout + devices.stderr):
        raise RuntimeError("Expected RTX 3050 on CUDA0 and the v2 server build")
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / "manifest.json"
    sources = [Path(__file__), ROOT/"tasks/generate_id_overlap_diagnostic.py", ROOT/"runner/parsers.py",
               ROOT/"runner/run_matrix.py", ROOT/"runner/llm_client.py", ROOT/"env/fault_injector.py",
               ROOT/"env/tools.py", ROOT/"runner/run_v3_parsers_batch.py"]
    config = dict(task_seed=SEED, tasks_sha256=compute_sha256(DEST), plan=PLAN, client=CLIENT,
                  arms={a: dict(**{**RUN, "grammar_enabled": a == "D"}, parser_mode=m) for a, m in MODES.items()},
                  source_sha256={p.name: compute_sha256(p) for p in sources})
    if path.exists():
        manifest = json.loads(path.read_text(encoding="utf-8"))
        if manifest["config"] != config:
            raise RuntimeError("Resume configuration changed")
    else:
        if any(OUT.glob("*.jsonl")):
            raise RuntimeError("Cannot resume without manifest")
        manifest = dict(config=config, models={}, started=timestamp(), argv=sys.argv,
                        git_commit=subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip())

    def save():
        atomic_write(path, json.dumps(manifest, indent=2).encode() + b"\n")

    for model in MODELS:
        if model.name in PLAN:
            run_model(model, tasks, server, manifest, save)
    compare(tasks)
    manifest.update(finished=timestamp(), valid_runs=120)
    save()


if __name__ == "__main__":
    main()
