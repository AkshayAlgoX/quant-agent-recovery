"""Automated, resumable benchmark batch runner for M4 MacBook Air.

Runs Q8_0 across all 3 models and all 3 policies, plus the --no-grammar ablation
on Q4_0 and Q8_0 for structured_envelope, writing to results/m4_air/.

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
    ALL_POLICIES,
    DEFAULT_PORT,
    HEALTH_TIMEOUT_S,
    MODELS,
    RunJob,
    run_batch,
)
from schema.contracts import PolicyType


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
        # Full 3-policy matrix at Q8_0, plus --no-grammar ablation on structured_envelope.
        for policy in ALL_POLICIES:
            jobs.append(RunJob(model=model, quant="Q8_0", policy=policy, no_grammar=False))
        jobs.append(
            RunJob(
                model=model,
                quant="Q8_0",
                policy=PolicyType.structured_envelope,
                no_grammar=True,
            )
        )
        # --no-grammar ablation on Q4_0 for structured_envelope.
        jobs.append(
            RunJob(
                model=model,
                quant="Q4_0",
                policy=PolicyType.structured_envelope,
                no_grammar=True,
            )
        )
    return jobs


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run the full resumable M4 Air benchmark batch via llama-server."
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Run only qwen2.5-3b Q8_0 structured_envelope with --limit 2.",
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
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    jobs = build_m4_jobs(dry_run=args.dry_run)
    limit = 2 if args.dry_run else None
    run_batch(
        device="m4_air",
        jobs=jobs,
        port=args.port,
        limit=limit,
        llama_server_bin=args.llama_server,
        health_timeout_s=args.health_timeout,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
