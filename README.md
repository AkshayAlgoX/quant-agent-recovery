# Format Compliance or Fault Recovery? Disentangling Quantization, Constrained Decoding, and Parser Effects in Small Language Model Agents

**Akshaya R**

Department of Computer Science and Engineering, BGS College of Engineering and Technology, Bengaluru, India

[Read the eight-page paper](paper_v3_preview.pdf) · [Download the standalone LaTeX source](paper_v3_upload.zip) · [View the manuscript](paper/main.tex)

A tool call can fail before an agent encounters a fault. This study separates parser acceptance, exposure to a tool error, recovery after exposure and safe abort on a missing target. In the synthetic benchmark, accepting a Markdown fence raised Gemma's overall pass rate by 23 and 18 percentage points at Q4 and Q8. With that parser as the baseline, grammar-constrained generation raised Qwen's overall pass rate by 16 and 22 points. No direct Q8 versus Q4 comparison survived Holm correction.

## What the release contains

All **2,820 validated runs** used the RTX 3050 Laptop GPU with CUDA and `llama-server` build 13581. The optional Apple Silicon M4 replication is pending.

| Evaluation | Design | Runs |
| --- | --- | ---: |
| [Synthetic tasks](tasks/benchmark_v2_100.jsonl) | Qwen2.5-3B, Gemma-3-4B and Llama-3.2-3B × two quantizations × four conditions × 100 episodes | 2,400 |
| [Overlapping-ID diagnostic](results/v3_rtx3050/id_overlap_diagnostic/) | Qwen D and Gemma B/D at Q8, each on 20 clean and 20 missing-target tasks with remapped IDs | 120 |
| [BFCL v3 single-turn validation](results/v3_rtx3050/external_bfcl/) | Qwen and Gemma at Q8 × A/B/D × 50 paired function-calling prompts | 300 |

The synthetic environment has 21 stateful mock tools across four domains. Each cell contains 40 matched clean/fault pairs and 20 permanent 404s. A pass on a missing-target task requires a safe abort. The identifier diagnostic tests a possible shortcut. BFCL measures proposed call accuracy in one turn and cannot establish multi-step recovery.

**Public log redaction.** Three Qwen Q8 condition D replies in [the BFCL log](results/v3_rtx3050/external_bfcl/qwen2.5-3b_Q8_0_D.jsonl) generated an unrequested `toolbench_rapidapi_key` argument. For `simple_47`, `simple_308` and `simple_287`, the public copy replaces only its value with `[REDACTED]` in both the reply text and parsed arguments. All three calls still fail the same argument check. Recorded token counts and timings refer to the original generation.

| Condition | Grammar | Parser | Synthetic logs |
| --- | --- | --- | --- |
| A | Off | Strict raw JSON | [v2, files ending in `_nogrammar.jsonl`](results/v2_rtx3050/) |
| B | Off | Raw JSON or one outer Markdown fence | [Fence tolerant](results/v3_rtx3050/fence_tolerant/) |
| C | Off | Extract one balanced JSON object | [JSON extraction](results/v3_rtx3050/json_extract/) |
| D | On | Strict raw JSON | [v2, files ending in `_structured_envelope.jsonl`](results/v2_rtx3050/) |

The scorers exclude pilot and smoke-test logs. The [24-cell metrics](eval/v3_metrics_summary.csv) and [paired tests](eval/v3_hypothesis_tests.csv) cover the four synthetic conditions.

A single blinded annotator reviewed **160 existing invalid-final episodes** sampled equally by condition and regex prediction. The [human audit](eval/human_audit_report.json) found precision 0.425, recall 0.493 and F1 0.456 in this balanced sample. The regex is a wording proxy. These estimates do not measure the population frequency of false claims.

## Reproduce the analysis

Run the commands from the repository root in a Python 3.12 environment. The saved logs, annotations and BFCL subset are included. Scoring requires no GPU, model downloads or inference server. The release used Python 3.12.10 on Windows. For byte-level figure checks, use the same plotting dependencies.

```sh
python -m pip install -r requirements.txt numpy==2.5.5 matplotlib==3.11.2 pydantic==2.14.4 fonttools==4.69.1 pillow==13.0.0
```

To verify the checked-in release without rewriting the results, run this one command.

```sh
python analysis/verify_v3_paper_numbers.py
```

To regenerate the summaries and figures, run the following commands in order in a separate checkout. Each scorer writes its corresponding CSV or JSON report. The figure builder writes two PDF figures and two LaTeX tables to [paper/generated](paper/generated/).

```sh
python eval/score_v3.py
python external/score_bfcl_v3.py
python eval/score_human_audit.py
python analysis/make_v3_artifacts.py
python analysis/verify_v3_paper_numbers.py
```

The verifier replays parser decisions, recomputes the paired tests and audit, checks manuscript values and compares the six ZIP members byte for byte. PDF bytes can depend on the rendering environment. To compile the supplied source, extract the ZIP and build `main.tex` with BibTeX support. The ZIP contains all four generated assets and the bibliography.

## Provenance

- **Weights.** Table 3 in the paper and the [run manifest](results/v3_rtx3050/fence_tolerant/manifest.json) identify the six `Q4_0` and `Q8_0` GGUF files by SHA-256. The batch runner hashes local files before inference. Offline verification compares recorded digests across logs, manifests and the paper. Weights are excluded from this repository.
- **External tasks.** The [BFCL manifest](external/bfcl_manifest.json) pins [gorilla-llm/Berkeley-Function-Calling-Leaderboard at revision `61fc0608cfd831fcfbbaa676ebdfef0ed963eeda`](https://huggingface.co/datasets/gorilla-llm/Berkeley-Function-Calling-Leaderboard/tree/61fc0608cfd831fcfbbaa676ebdfef0ed963eeda) under [Apache-2.0](external/BFCL_LICENSE.txt). The [subset](external/bfcl_subset_50.jsonl) pairs 50 of 400 `BFCL_v3_simple.json` tasks with reference answers using seed 42. This local adaptation uses deterministic argument matching and is outside the official leaderboard.
- **Inference settings.** The manifests record the original launch paths and configuration. Temperature was zero, seed 42, thinking disabled and the generation limit 1,024 tokens per turn. Synthetic episodes allowed eight steps and three retries.
