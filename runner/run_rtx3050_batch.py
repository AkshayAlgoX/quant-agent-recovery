"""Automated, resumable v2 benchmark batch runner for RTX 3050 (6GB CUDA).

Matrix (1,200 runs total -> results/v2_rtx3050/):
    3 models (qwen2.5-3b, llama-3.2-3b, gemma-3-4b)
    x 2 quants (Q4_0, Q8_0)
    x structured_envelope
    x grammar on/off
    x 100 paired episodes (tasks/benchmark_v2_100.jsonl)

Usage:
    python runner/run_rtx3050_batch.py --dry-run
    python runner/run_rtx3050_batch.py
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import hashlib
import os
from pathlib import Path
import shutil
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from runner.run_matrix import (
    DEFAULT_TASKS_JSONL,
    build_output_path,
    run_matrix,
)
from schema.contracts import PolicyType, RunLog

DEFAULT_PORT = 8080
EXPECTED_TASK_COUNT = 100
V2_RTX3050_OUTPUT_DIR = REPO_ROOT / "results" / "v2_rtx3050"
HEALTH_POLL_INTERVAL_S = 2.0
HEALTH_TIMEOUT_S = 1800.0
SHUTDOWN_TIMEOUT_S = 15.0
PORT_RELEASE_TIMEOUT_S = 15.0


@dataclass(frozen=True)
class ModelSpec:
    name: str
    hf_repo: str


MODELS: tuple[ModelSpec, ...] = (
    ModelSpec(name="qwen2.5-3b", hf_repo="bartowski/Qwen2.5-3B-Instruct-GGUF"),
    ModelSpec(name="llama-3.2-3b", hf_repo="bartowski/Llama-3.2-3B-Instruct-GGUF"),
    ModelSpec(name="gemma-3-4b", hf_repo="bartowski/google_gemma-3-4b-it-GGUF"),
)


@dataclass(frozen=True)
class RunJob:
    model: ModelSpec
    quant: str
    policy: PolicyType = PolicyType.structured_envelope
    no_grammar: bool = False


DEFAULT_NGL = 99
NGL_OVERRIDES: dict[tuple[str, str], int] = {}


def build_rtx3050_jobs(*, dry_run: bool = False) -> list[RunJob]:
    if dry_run:
        return [
            RunJob(
                model=MODELS[0],
                quant="Q4_0",
                policy=PolicyType.structured_envelope,
                no_grammar=False,
            )
        ]
    jobs: list[RunJob] = []
    for quant in ("Q4_0", "Q8_0"):
        for model in MODELS:
            for no_grammar in (False, True):
                jobs.append(
                    RunJob(
                        model=model,
                        quant=quant,
                        policy=PolicyType.structured_envelope,
                        no_grammar=no_grammar,
                    )
                )
    return jobs


def _which_from_windows_registry(binary_name: str) -> str | None:
    if sys.platform != "win32":
        return None
    import winreg

    reg_paths = (
        (winreg.HKEY_CURRENT_USER, r"Environment"),
        (
            winreg.HKEY_LOCAL_MACHINE,
            r"SYSTEM\CurrentControlSet\Control\Session Manager\Environment",
        ),
    )
    entries: list[str] = []
    for root, subkey in reg_paths:
        try:
            with winreg.OpenKey(root, subkey) as key:
                value, _ = winreg.QueryValueEx(key, "Path")
                if isinstance(value, str):
                    entries.extend(os.path.expandvars(value).split(os.pathsep))
        except OSError:
            continue
    combined_path = os.pathsep.join(p for p in entries if p)
    return shutil.which(binary_name, path=combined_path) if combined_path else None


def find_llama_server(explicit_path: str | None = None) -> str:
    if explicit_path:
        path = Path(explicit_path)
        if not path.is_file():
            raise FileNotFoundError(f"llama-server binary not found at: {explicit_path}")
        return str(path)
    found = shutil.which("llama-server") or _which_from_windows_registry("llama-server")
    if found:
        return found
    fallback_candidates = (
        Path.home() / "tools" / "llama.cpp" / "llama-server.exe",
        Path.home() / "tools" / "llama.cpp" / "llama-server",
    )
    for candidate in fallback_candidates:
        if candidate.is_file():
            return str(candidate)
    raise FileNotFoundError(
        "Could not locate llama-server on PATH or in ~/tools/llama.cpp/. "
        "Install llama.cpp or pass --llama-server <path>."
    )


def get_llama_server_version(llama_server_bin: str) -> str:
    """Return llama-server version/build string via --version."""
    try:
        proc = subprocess.run(
            [llama_server_bin, "--version"],
            capture_output=True,
            text=True,
            timeout=15.0,
            check=False,
        )
        combined = "\n".join(part.strip() for part in (proc.stdout, proc.stderr) if part.strip())
        for line in combined.splitlines():
            if line.lower().startswith("version:"):
                return line.split(":", 1)[1].strip()
        return combined.splitlines()[0].strip() if combined else "unknown"
    except (OSError, subprocess.SubprocessError):
        return "unknown"


def detect_backend(llama_server_bin: str, device: str) -> str:
    """Detect active acceleration backend (cuda, metal, or cpu)."""
    try:
        proc = subprocess.run(
            [llama_server_bin, "--list-devices"],
            capture_output=True,
            text=True,
            timeout=15.0,
            check=False,
        )
        output = f"{proc.stdout}\n{proc.stderr}".lower()
        if "cuda" in output:
            return "cuda"
        if "metal" in output or "mtl" in output:
            return "metal"
    except (OSError, subprocess.SubprocessError):
        pass
    dev_lower = device.lower()
    if "rtx" in dev_lower or "cuda" in dev_lower:
        return "cuda"
    if "m4" in dev_lower or "metal" in dev_lower or "mac" in dev_lower:
        return "metal"
    return "cpu"


def _candidate_gguf_roots() -> list[Path]:
    roots: list[Path] = []
    hf_home = os.environ.get("HF_HOME")
    if hf_home:
        roots.append(Path(hf_home) / "hub")
    roots.append(Path.home() / ".cache" / "huggingface" / "hub")
    roots.append(Path.home() / ".cache" / "llama.cpp")
    roots.append(Path.home() / "Library" / "Caches" / "llama.cpp")
    local_app_data = os.environ.get("LOCALAPPDATA")
    if local_app_data:
        roots.append(Path(local_app_data) / "llama.cpp")
    return roots


def find_cached_gguf(hf_repo: str, quant: str) -> Path | None:
    """Locate the cached GGUF file matching (hf_repo, quant) with exact -<quant>.gguf suffix."""
    repo_folder = f"models--{hf_repo.replace('/', '--')}"
    suffix = f"-{quant}.gguf".lower()
    repo_tail = hf_repo.split("/")[-1].replace("-GGUF", "").lower()
    for root in _candidate_gguf_roots():
        if not root.is_dir():
            continue
        hf_repo_dir = root / repo_folder / "snapshots"
        if hf_repo_dir.is_dir():
            matches = sorted(
                p for p in hf_repo_dir.rglob("*.gguf") if p.name.lower().endswith(suffix)
            )
            if matches:
                return matches[-1]
        direct_matches = sorted(
            p
            for p in root.rglob("*.gguf")
            if p.name.lower().endswith(suffix) and repo_tail in p.name.lower()
        )
        if direct_matches:
            return direct_matches[-1]
    return None


def compute_sha256(path: Path) -> str:
    """Compute SHA-256 hex digest of a file using streaming 8 MiB reads."""
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(8 * 1024 * 1024)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def count_valid_run_logs(path: Path) -> int:
    """Return count of valid RunLog JSONL lines in path, or 0 if missing/corrupt."""
    if not path.is_file():
        return 0
    count = 0
    try:
        with path.open("r", encoding="utf-8") as fh:
            for line in fh:
                stripped = line.strip()
                if not stripped:
                    continue
                RunLog.model_validate_json(stripped)
                count += 1
    except (OSError, ValueError):
        return 0
    return count


def _is_port_open(host: str, port: int) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.settimeout(0.5)
        return sock.connect_ex((host, port)) == 0


def wait_for_health(
    proc: subprocess.Popen[bytes],
    *,
    port: int,
    timeout_s: float = HEALTH_TIMEOUT_S,
    poll_interval_s: float = HEALTH_POLL_INTERVAL_S,
) -> None:
    health_url = f"http://127.0.0.1:{port}/health"
    deadline = time.monotonic() + timeout_s
    last_error: str | None = None
    while time.monotonic() < deadline:
        exit_code = proc.poll()
        if exit_code is not None:
            raise RuntimeError(
                f"llama-server exited prematurely with code {exit_code} before becoming healthy."
            )
        try:
            with urllib.request.urlopen(health_url, timeout=5.0) as resp:
                if resp.status == 200:
                    body = resp.read().decode("utf-8", errors="replace").strip()
                    print(f"[health] ready at {health_url}: {body}", flush=True)
                    return
                last_error = f"HTTP {resp.status}"
        except urllib.error.HTTPError as exc:
            last_error = f"HTTP {exc.code}"
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            last_error = str(exc)
        time.sleep(poll_interval_s)
    raise TimeoutError(
        f"Timed out after {timeout_s:.0f}s waiting for {health_url} (last status: {last_error})."
    )


def start_llama_server(
    llama_server_bin: str,
    model: ModelSpec,
    quant: str,
    *,
    port: int,
    ngl: int = DEFAULT_NGL,
    extra_args: list[str] | None = None,
) -> subprocess.Popen[bytes]:
    if _is_port_open("127.0.0.1", port):
        raise RuntimeError(
            f"Port {port} is already in use; stop any existing llama-server before running this batch."
        )
    cmd = [
        llama_server_bin,
        "-hf",
        f"{model.hf_repo}:{quant}",
        "-ngl",
        str(ngl),
        "-fa",
        "on",
        "--no-mmproj",
        "--port",
        str(port),
    ]
    if extra_args:
        cmd.extend(extra_args)
    print(f"[server] starting: {' '.join(cmd)}", flush=True)
    return subprocess.Popen(cmd)


def stop_llama_server(proc: subprocess.Popen[bytes], *, port: int) -> None:
    if proc.poll() is None:
        print(f"[server] terminating PID {proc.pid}...", flush=True)
        proc.terminate()
        try:
            proc.wait(timeout=SHUTDOWN_TIMEOUT_S)
        except subprocess.TimeoutExpired:
            print(f"[server] force-killing PID {proc.pid}...", flush=True)
            proc.kill()
            proc.wait(timeout=10.0)
    deadline = time.monotonic() + PORT_RELEASE_TIMEOUT_S
    while time.monotonic() < deadline and _is_port_open("127.0.0.1", port):
        time.sleep(0.5)
    print(f"[server] stopped (exit={proc.returncode})", flush=True)


def run_batch(
    *,
    device: str,
    jobs: list[RunJob],
    output_dir: Path,
    flat_output: bool = True,
    port: int = DEFAULT_PORT,
    tasks_file: Path | None = None,
    expected_tasks: int = EXPECTED_TASK_COUNT,
    limit: int | None = None,
    llama_server_bin: str | None = None,
    health_timeout_s: float = HEALTH_TIMEOUT_S,
    extra_server_args: list[str] | None = None,
    backend: str | None = None,
    ngl_overrides: dict[tuple[str, str], int] | None = None,
) -> None:
    resolved_tasks_file = tasks_file if tasks_file is not None else DEFAULT_TASKS_JSONL
    base_url = f"http://127.0.0.1:{port}/v1/chat/completions"

    grouped: dict[tuple[ModelSpec, str], list[RunJob]] = {}
    for job in jobs:
        grouped.setdefault((job.model, job.quant), []).append(job)

    pending_groups: list[tuple[ModelSpec, str, list[RunJob]]] = []
    for (model, quant), group_jobs in grouped.items():
        todo: list[RunJob] = []
        for job in group_jobs:
            out_path = build_output_path(
                output_dir,
                device,
                job.model.name,
                job.quant,
                job.policy,
                no_grammar=job.no_grammar,
                flat_output=flat_output,
            )
            if limit is None:
                valid_lines = count_valid_run_logs(out_path)
                if valid_lines >= expected_tasks:
                    print(
                        f"[skip] {out_path} already has {valid_lines} valid RunLog lines.",
                        flush=True,
                    )
                    continue
                if valid_lines > 0:
                    print(
                        f"[rerun] {out_path} has only {valid_lines}/{expected_tasks} valid lines; rerunning.",
                        flush=True,
                    )
            todo.append(job)
        if todo:
            pending_groups.append((model, quant, todo))

    if not pending_groups:
        print(f"[done] All requested {device} v2 jobs are already complete.", flush=True)
        return

    server_bin = find_llama_server(llama_server_bin)
    server_version = get_llama_server_version(server_bin)
    resolved_backend = backend or detect_backend(server_bin, device)
    print(
        f"[batch] device={device} backend={resolved_backend} version='{server_version}' "
        f"output_dir={output_dir} groups={len(pending_groups)}",
        flush=True,
    )

    resolved_ngl_overrides = ngl_overrides if ngl_overrides is not None else {}
    sha_cache: dict[tuple[str, str], str | None] = {}
    for model, quant, todo in pending_groups:
        server_args = list(extra_server_args) if extra_server_args else []
        ngl = resolved_ngl_overrides.get((model.name, quant), DEFAULT_NGL)
        print(
            f"\n=== Loading {model.name} ({model.hf_repo}:{quant}, ngl={ngl}) for {len(todo)} job(s) ===",
            flush=True,
        )
        proc = start_llama_server(
            server_bin, model, quant, port=port, ngl=ngl, extra_args=server_args
        )
        try:
            wait_for_health(proc, port=port, timeout_s=health_timeout_s)
            cache_key = (model.hf_repo, quant)
            if cache_key not in sha_cache:
                gguf_path = find_cached_gguf(model.hf_repo, quant)
                if gguf_path is not None:
                    print(f"[meta] hashing {gguf_path}...", flush=True)
                    sha_cache[cache_key] = compute_sha256(gguf_path)
                    print(f"[meta] sha256={sha_cache[cache_key]}", flush=True)
                else:
                    print(
                        f"[meta] warning: cached GGUF not found for {model.hf_repo}:{quant}",
                        flush=True,
                    )
                    sha_cache[cache_key] = None
            gguf_sha256 = sha_cache[cache_key]

            for job in todo:
                tag = f"{job.model.name} {job.quant} {job.policy.value}"
                tag += " grammar=off" if job.no_grammar else " grammar=on"
                print(f"[run] {tag} (device={device}, limit={limit})", flush=True)
                started = time.monotonic()
                out_path, logs = run_matrix(
                    device=device,
                    model=job.model.name,
                    quant=job.quant,
                    policy=job.policy,
                    no_grammar=job.no_grammar,
                    limit=limit,
                    base_url=base_url,
                    tasks_file=resolved_tasks_file,
                    output_dir=output_dir,
                    flat_output=flat_output,
                    gguf_sha256=gguf_sha256,
                    llama_server_version=server_version,
                    backend=resolved_backend,
                )
                elapsed = time.monotonic() - started
                recovered = sum(1 for log in logs if log.recovered)
                invalid_final = sum(1 for log in logs if log.invalid_final_action)
                false_claim = sum(1 for log in logs if log.verified_false_claim)
                print(
                    f"[done] {out_path} ({len(logs)} tasks, {elapsed:.1f}s, "
                    f"recovered={recovered}/{len(logs)}, "
                    f"invalid_final={invalid_final}/{len(logs)}, "
                    f"verified_false_claim={false_claim}/{len(logs)})",
                    flush=True,
                )
        finally:
            stop_llama_server(proc, port=port)

    print(f"\n[batch] Finished {device} v2 batch cleanly.", flush=True)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run the resumable v2 RTX 3050 benchmark batch (600 runs) via llama-server."
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Run only qwen2.5-3b Q4_0 structured_envelope grammar=on with --limit 2.",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=DEFAULT_PORT,
        help=f"Port for llama-server (default: {DEFAULT_PORT}).",
    )
    parser.add_argument(
        "--llama-server",
        default=None,
        help="Optional explicit path to llama-server executable.",
    )
    parser.add_argument(
        "--health-timeout",
        type=float,
        default=HEALTH_TIMEOUT_S,
        help=f"Seconds to wait for /health (default: {HEALTH_TIMEOUT_S:.0f}).",
    )
    parser.add_argument(
        "--backend",
        default=None,
        help="Override detected backend metadata (default: auto-detect cuda/metal/cpu).",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    jobs = build_rtx3050_jobs(dry_run=args.dry_run)
    limit = 2 if args.dry_run else None
    run_batch(
        device="rtx3050",
        jobs=jobs,
        output_dir=V2_RTX3050_OUTPUT_DIR,
        flat_output=True,
        port=args.port,
        limit=limit,
        llama_server_bin=args.llama_server,
        health_timeout_s=args.health_timeout,
        backend=args.backend,
        ngl_overrides=NGL_OVERRIDES,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
