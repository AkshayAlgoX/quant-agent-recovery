"""Automated, resumable v2 benchmark batch runner for M4 MacBook Air (Metal).

Matrix (1,200 runs total -> results/v2_m4_air/):
    3 models (qwen2.5-3b, llama-3.2-3b, gemma-3-4b)
    x 2 quants (Q4_0, Q8_0)
    x structured_envelope
    x grammar on/off
    x 100 paired episodes (tasks/benchmark_v2_100.jsonl)

Usage:
    python runner/run_m4_batch.py --dry-run
    python runner/run_m4_batch.py
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from runner.run_rtx3050_batch import (
    DEFAULT_PORT,
    HEALTH_TIMEOUT_S,
    MODELS,
    RunJob,
    run_batch,
)
from schema.contracts import PolicyType

V2_M4_OUTPUT_DIR = REPO_ROOT / "results" / "v2_m4_air"


def build_m4_jobs(*, dry_run: bool = False) -> list[RunJob]:
    if dry_run:
        return [
            RunJob(
                model=MODELS[0],
                quant="Q8_0",
                policy=PolicyType.structured_envelope,
                no_grammar=False,
            )
        ]
    jobs: list[RunJob] = []
    for model in MODELS:
        for quant in ("Q4_0", "Q8_0"):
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


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run the resumable v2 M4 Air benchmark batch (1,200 runs) via llama-server."
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Run only qwen2.5-3b Q8_0 structured_envelope grammar=on with --limit 2.",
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
    jobs = build_m4_jobs(dry_run=args.dry_run)
    limit = 2 if args.dry_run else None
    run_batch(
        device="m4_air",
        jobs=jobs,
        output_dir=V2_M4_OUTPUT_DIR,
        flat_output=True,
        port=args.port,
        limit=limit,
        llama_server_bin=args.llama_server,
        health_timeout_s=args.health_timeout,
        backend=args.backend,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
