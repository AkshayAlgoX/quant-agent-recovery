# Quantization-Induced Fault-Recovery Degradation in Local Tool-Calling Agents

A deterministic, judge-free evaluation benchmark measuring how post-training quantization (`Q8_0`, `Q4_K_M`, `Q4_0`) affects multi-step fault recovery and **false commitment** in local tool-calling LLM agents served with `llama-server`.

## Benchmark Overview

All interfaces (`TaskSpec`, `ToolResult`, `RunLog`) are strictly validated with Pydantic v2 (`strict=True`, `extra="forbid"`) in [`schema/contracts.py`](schema/contracts.py). No LLM-as-a-judge is used: outcomes are scored deterministically from exact final environment state and terminal action (`final` vs. `abort`).

- **80 deterministic tasks** ([`tasks/benchmark_80.jsonl`](tasks/benchmark_80.jsonl)): balanced across 4 domains × 4 fault types (5 tasks per cell; 60 retryable recovery tasks and 20 `PERMANENT_404` expected-abort tasks).
- **21 stateful tools** ([`env/tools.py`](env/tools.py)) across 4 domains:
  - `ecommerce` (6): product search/lookup, cart addition, order placement, lookup, cancellation
  - `calendar` (5): event listing/lookup, conflict-checked creation, update, cancellation
  - `flight` (5): flight search/lookup, booking, booking lookup, cancellation
  - `user_db` (5): user lookup/search, unique-email creation, update, deletion
- **4 injected fault types** ([`env/fault_injector.py`](env/fault_injector.py)), intercepted at 1-indexed `inject_at_step`:
  - **Retryable:** `TRANSIENT_TIMEOUT`, `MALFORMED_JSON`, `SCHEMA_MISMATCH`
  - **Non-retryable:** `PERMANENT_404` (requested resource genuinely does not exist in initial state)
- **3 recovery policies** ([`runner/llm_client.py`](runner/llm_client.py), [`runner/run_matrix.py`](runner/run_matrix.py)):
  - `raw_error`: forwards raw error text without retry guidance; 4-field JSON action output.
  - `prompt_retry`: adds explicit retry-budget instructions (`max_retries=3`); 4-field JSON action output with `retry_tool`.
  - `structured_envelope`: requires a strict 7-field `agent_step` JSON object (`error_class`, `retryable`, `rationale`, `action`, `tool_name`, `arguments`, `final_response`) with structured JSON feedback envelopes. Grammar-constrained decoding (`response_format` `json_schema`) is enabled by default and ablated with `--no-grammar`.

### Evaluated Models & Hardware Split

Three GGUF models are executed across two hardware targets: `qwen2.5-3b` (`bartowski/Qwen2.5-3B-Instruct-GGUF`), `llama-3.2-3b` (`bartowski/Llama-3.2-3B-Instruct-GGUF`), and `gemma-3-4b` (`bartowski/google_gemma-3-4b-it-GGUF`).

| Target | Output Directory | Matrix | Jobs / Runs |
| --- | --- | --- | --- |
| Windows CUDA (RTX 3050, 6 GB) | `results/rtx3050/` | 3 models × `{Q4_K_M, Q4_0}` × 3 policies | 18 jobs (1,440 runs) |
| macOS Apple Silicon (M4 Air) | `results/m4_air/` | 3 models × (`Q8_0` × 3 policies + `structured_envelope --no-grammar` on `{Q8_0, Q4_0}`) | 15 jobs (1,200 runs) |

## Repository Layout

```text
schema/    Strict Pydantic v2 data contracts (TaskSpec, ToolResult, RunLog)
env/       21-tool in-memory environment and step-indexed FaultInjector
tasks/     Task generator and 80-task benchmark (benchmark_80.jsonl)
runner/    llama-server client, matrix runner, and resumable batch launchers
eval/      Metric aggregation (score.py -> summary_metrics.csv) and pytest suite
analysis/  Publication plots/LaTeX tables (make_plots.py) and transcript extractor
paper/     LaTeX manuscript source (main.tex)
results/   JSONL RunLog outputs under rtx3050/ and m4_air/
```

## Setup

**Prerequisites:** Python 3.10+ and [`llama-server`](https://github.com/ggml-org/llama.cpp) installed on `PATH` (or at `~/tools/llama.cpp/`; otherwise pass `--llama-server <path>`). Both batch runners invoke `llama-server` with `-hf <repo>:<quant> -ngl 99 -fa on --no-mmproj` and download GGUF weights from Hugging Face automatically on first load.

**Windows (PowerShell):**
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
pytest
```

**macOS (zsh/bash):**
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pytest
```

## Reproducing Benchmark Runs

Both batch scripts are **resumable**: any output JSONL already containing 80 valid `RunLog` lines is skipped automatically.

### Windows CUDA (RTX 3050)
```powershell
# Smoke test (qwen2.5-3b, Q4_K_M, structured_envelope, --limit 2)
python runner/run_rtx3050_batch.py --dry-run

# Full resumable batch (writes to results/rtx3050/)
python runner/run_rtx3050_batch.py
```

### macOS Apple Silicon (M4 Air)
```bash
# Smoke test (qwen2.5-3b, Q8_0, structured_envelope, --limit 2)
python runner/run_m4_batch.py --dry-run

# Full resumable batch (writes to results/m4_air/)
python runner/run_m4_batch.py
```

Both scripts accept `--port <PORT>` (default `8080`), `--llama-server <PATH>`, and `--health-timeout <SEC>` (default `1800`). To execute a single slice against an already-running `llama-server`:
```bash
python -m runner.run_matrix --device rtx3050 --model qwen2.5-3b --quant Q4_K_M --policy structured_envelope --limit 5
```

## Scoring, Plots, and Failure Analysis

1. **Aggregate metrics** from `results/rtx3050/` and `results/m4_air/` into `eval/summary_metrics.csv` and print a Markdown summary table (RR, FCR, mean latency, mean tokens):
   ```bash
   python eval/score.py
   ```
   Optional flags: `--results-dirs <DIR ...>` and `--output <CSV_PATH>`.

2. **Generate paper figures and booktabs LaTeX tables** from `eval/summary_metrics.csv`:
   ```bash
   python analysis/make_plots.py
   ```
   Writes `fig1_recovery_by_quant.pdf`, `fig2_fcr_comparison.pdf`, `table1_main.tex`, and `table2_ablation.tex` into `analysis/` (override via `--input` and `--output-dir`).

3. **Extract 3 representative failure transcripts** (Case 1: `Q4_0` `raw_error` `PERMANENT_404` false commitment; Case 2: paired `Q4_0` retryable-fault failure rescued by `structured_envelope` on the same `task_id`; Case 3: residual `Q4_0` `structured_envelope` failure):
   ```bash
   python analysis/extract_failures.py
   ```
   Writes `analysis/failure_cases.md` (override via `--results-dirs` and `--output`).

Once `analysis/` artifacts are generated, compile [`paper/main.tex`](paper/main.tex) to populate all figures and tables automatically.
