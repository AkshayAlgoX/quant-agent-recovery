from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

import pytest

from eval.score import (
    CSV_COLUMNS,
    compute_paired_v2_metrics,
    compute_summary_metrics,
    exact_mcnemar_two_sided,
    format_markdown_table,
    format_paired_markdown_table,
    holm_bonferroni,
    load_run_logs,
    main,
    paired_bootstrap_ci,
)


def _make_record(**overrides: Any) -> dict[str, Any]:
    record: dict[str, Any] = {
        "task_id": "task-001",
        "model": "qwen2.5-7b",
        "quant": "Q4_K_M",
        "device": "rtx3050",
        "policy": "structured_envelope",
        "grammar_enabled": True,
        "fault_type": "TRANSIENT_TIMEOUT",
        "recovered": True,
        "false_commitment": False,
        "latency_ms": 120.0,
        "prompt_tokens": 100,
        "completion_tokens": 50,
        "raw_transcript": [{"role": "assistant", "content": "ok"}],
    }
    record.update(overrides)
    return record


def _write_jsonl(path: Path, records: list[dict[str, Any]], *, trailing_blank: bool = False) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [json.dumps(rec) for rec in records]
    content = "\n".join(lines) + ("\n\n" if trailing_blank else "\n" if lines else "")
    path.write_text(content, encoding="utf-8")


def test_cross_device_pooling_and_grouping(tmp_path: Path) -> None:
    rtx_dir = tmp_path / "results" / "rtx3050"
    m4_dir = tmp_path / "results" / "m4_air"

    # Group A: pooled across rtx3050 (2 runs, 1 in nested dir) and m4_air (1 run)
    # Also uses integer JSON latency_ms (100) to confirm valid JSON coercion under strict mode.
    _write_jsonl(
        rtx_dir / "run_a.jsonl",
        [
            _make_record(
                task_id="t1",
                device="rtx3050",
                recovered=True,
                false_commitment=False,
                latency_ms=100,
                prompt_tokens=80,
                completion_tokens=20,
            ),
        ],
        trailing_blank=True,
    )
    _write_jsonl(
        rtx_dir / "nested" / "run_b.jsonl",
        [
            _make_record(
                task_id="t2",
                device="rtx3050",
                recovered=False,
                false_commitment=True,
                latency_ms=200.5,
                prompt_tokens=110,
                completion_tokens=40,
            ),
        ],
    )
    _write_jsonl(
        m4_dir / "run_c.jsonl",
        [
            _make_record(
                task_id="t1",
                device="m4_air",
                recovered=True,
                false_commitment=False,
                latency_ms=300.5,
                prompt_tokens=120,
                completion_tokens=80,
            ),
            # Group B: same config except grammar_enabled=False
            _make_record(
                task_id="t3",
                device="m4_air",
                grammar_enabled=False,
                recovered=False,
                false_commitment=False,
                latency_ms=50.0,
                prompt_tokens=60,
                completion_tokens=15,
            ),
            # Group C: different model, policy, quant, fault_type
            _make_record(
                task_id="t4",
                model="llama3.2-3b",
                quant="Q8_0",
                device="m4_air",
                policy="raw_error",
                grammar_enabled=False,
                fault_type="PERMANENT_404",
                recovered=False,
                false_commitment=True,
                latency_ms=75.25,
                prompt_tokens=50,
                completion_tokens=10,
            ),
            _make_record(
                task_id="t5",
                model="llama3.2-3b",
                quant="Q8_0",
                device="m4_air",
                policy="raw_error",
                grammar_enabled=False,
                fault_type="PERMANENT_404",
                recovered=False,
                false_commitment=False,
                latency_ms=24.75,
                prompt_tokens=30,
                completion_tokens=10,
            ),
        ],
    )

    # Empty JSONL and non-JSONL files should be ignored cleanly.
    _write_jsonl(rtx_dir / "empty.jsonl", [])
    (rtx_dir / "notes.txt").write_text("not jsonl", encoding="utf-8")
    (m4_dir / "meta.json").write_text("{}", encoding="utf-8")

    # Passing overlapping directories must not double-count files.
    logs = load_run_logs([rtx_dir, m4_dir, tmp_path / "results"])
    assert len(logs) == 6

    rows = compute_summary_metrics(logs)
    assert len(rows) == 3

    # Sorted deterministically: (llama3.2-3b, ...) before (qwen2.5-7b, ..., False) before True
    llama, qwen_no_grammar, qwen_grammar = rows

    assert (
        llama["model"],
        llama["quant"],
        llama["policy"],
        llama["grammar_enabled"],
        llama["fault_type"],
        llama["n"],
    ) == ("llama3.2-3b", "Q8_0", "raw_error", False, "PERMANENT_404", 2)
    assert llama["recovery_rate"] == pytest.approx(0.0)
    assert llama["false_commitment_rate"] == pytest.approx(0.5)
    assert llama["mean_latency_ms"] == pytest.approx(50.0)
    assert llama["mean_tokens"] == pytest.approx(50.0)

    assert qwen_no_grammar["model"] == "qwen2.5-7b"
    assert qwen_no_grammar["grammar_enabled"] is False
    assert qwen_no_grammar["n"] == 1
    assert qwen_no_grammar["recovery_rate"] == pytest.approx(0.0)
    assert qwen_no_grammar["false_commitment_rate"] == pytest.approx(0.0)
    assert qwen_no_grammar["mean_latency_ms"] == pytest.approx(50.0)
    assert qwen_no_grammar["mean_tokens"] == pytest.approx(75.0)

    assert qwen_grammar["model"] == "qwen2.5-7b"
    assert qwen_grammar["grammar_enabled"] is True
    assert qwen_grammar["n"] == 3
    assert qwen_grammar["recovery_rate"] == pytest.approx(2 / 3)
    assert qwen_grammar["false_commitment_rate"] == pytest.approx(1 / 3)
    assert qwen_grammar["mean_latency_ms"] == pytest.approx((100 + 200.5 + 300.5) / 3)
    assert qwen_grammar["mean_tokens"] == pytest.approx((100 + 150 + 200) / 3)


def test_main_writes_csv_and_prints_markdown(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    rtx_dir = tmp_path / "rtx3050"
    m4_dir = tmp_path / "m4_air"
    output_csv = tmp_path / "out" / "summary_metrics.csv"

    _write_jsonl(
        rtx_dir / "a.jsonl",
        [
            _make_record(
                policy="prompt_retry",
                fault_type="MALFORMED_JSON",
                recovered=True,
                false_commitment=False,
                latency_ms=100.0,
                prompt_tokens=40,
                completion_tokens=10,
            ),
        ],
    )
    _write_jsonl(
        m4_dir / "b.jsonl",
        [
            _make_record(
                device="m4_air",
                policy="prompt_retry",
                fault_type="MALFORMED_JSON",
                recovered=False,
                false_commitment=True,
                latency_ms=300.0,
                prompt_tokens=90,
                completion_tokens=60,
            ),
        ],
    )

    rc = main(["--results-dirs", str(rtx_dir), str(m4_dir), "--output", str(output_csv)])
    assert rc == 0

    captured = capsys.readouterr()
    assert captured.err == ""
    lines = captured.out.strip().splitlines()
    assert len(lines) == 3
    assert "RR" in lines[0] and "FCR" in lines[0] and "mean_latency_ms" in lines[0]
    assert "mean_tokens" in lines[0]
    assert "0.5000" in lines[2]
    assert "200.00" in lines[2]
    assert "100.00" in lines[2]

    with output_csv.open("r", encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        assert tuple(reader.fieldnames or ()) == CSV_COLUMNS
        csv_rows = list(reader)

    assert len(csv_rows) == 1
    row = csv_rows[0]
    assert row["model"] == "qwen2.5-7b"
    assert row["quant"] == "Q4_K_M"
    assert row["policy"] == "prompt_retry"
    assert row["grammar_enabled"] == "True"
    assert row["fault_type"] == "MALFORMED_JSON"
    assert row["n"] == "2"
    assert float(row["recovery_rate"]) == pytest.approx(0.5)
    assert float(row["false_commitment_rate"]) == pytest.approx(0.5)
    assert float(row["mean_latency_ms"]) == pytest.approx(200.0)
    assert float(row["mean_tokens"]) == pytest.approx(100.0)


def test_empty_and_missing_dirs(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    empty_dir = tmp_path / "empty"
    empty_dir.mkdir()
    missing_dir = tmp_path / "does_not_exist"
    output_csv = tmp_path / "summary_metrics.csv"

    rc = main(
        ["--results-dirs", str(empty_dir), str(missing_dir), "--output", str(output_csv)]
    )
    assert rc == 0

    captured = capsys.readouterr()
    assert len(captured.out.strip().splitlines()) == 2
    assert "No RunLog records found." in captured.err

    with output_csv.open("r", encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        assert tuple(reader.fieldnames or ()) == CSV_COLUMNS
        assert list(reader) == []


def test_markdown_table_escapes_pipes_and_newlines() -> None:
    table = format_markdown_table(
        [
            {
                "model": "foo|bar\nbaz",
                "quant": "Q4",
                "policy": "raw_error",
                "grammar_enabled": True,
                "fault_type": "SCHEMA_MISMATCH",
                "n": 1,
                "recovery_rate": 1.0,
                "false_commitment_rate": 0.0,
                "mean_latency_ms": 12.345,
                "mean_tokens": 99.0,
            }
        ]
    )
    lines = table.splitlines()
    assert len(lines) == 3
    assert r"foo\|bar baz" in lines[2]
    assert "1.0000" in lines[2]
    assert "0.0000" in lines[2]
    assert "12.35" in lines[2]
    assert "99.00" in lines[2]


@pytest.mark.parametrize(
    "bad_line",
    [
        "{not valid json",
        json.dumps(_make_record(extra_field="forbidden")),
        json.dumps(_make_record(policy="unknown_policy")),
        json.dumps(_make_record(fault_type="UNKNOWN_FAULT")),
        json.dumps(_make_record(grammar_enabled="true")),
        json.dumps(_make_record(prompt_tokens=10.5)),
        json.dumps(_make_record(latency_ms=-1.0)),
    ],
)
def test_invalid_jsonl_raises_with_location(tmp_path: Path, bad_line: str) -> None:
    bad_file = tmp_path / "bad.jsonl"
    valid_line = json.dumps(_make_record())
    bad_file.write_text(f"{valid_line}\n{bad_line}\n", encoding="utf-8")

    with pytest.raises(ValueError, match=r"bad\.jsonl at line 2"):
        load_run_logs([tmp_path])


def test_non_directory_path_raises(tmp_path: Path) -> None:
    file_path = tmp_path / "file.jsonl"
    file_path.write_text("", encoding="utf-8")

    with pytest.raises(NotADirectoryError):
        load_run_logs([file_path])


def test_exact_mcnemar_holm_and_bootstrap() -> None:
    assert exact_mcnemar_two_sided(0, 0) == pytest.approx(1.0)
    assert exact_mcnemar_two_sided(5, 5) == pytest.approx(1.0)
    assert exact_mcnemar_two_sided(6, 0) == pytest.approx(0.03125)
    assert exact_mcnemar_two_sided(0, 6) == pytest.approx(0.03125)
    assert exact_mcnemar_two_sided(10, 2) == pytest.approx(0.03857421875)

    adj = holm_bonferroni([0.04, 0.01, 0.03])
    assert adj[1] == pytest.approx(0.03)
    assert adj[2] == pytest.approx(0.06)
    assert adj[0] == pytest.approx(0.06)

    lo, hi = paired_bootstrap_ci([1.0, 1.0, 1.0, 1.0], n_boot=500, seed=7)
    assert lo == pytest.approx(1.0) and hi == pytest.approx(1.0)


def test_paired_v2_metrics_separates_devices_and_rates(tmp_path: Path) -> None:
    from schema.contracts import RunLog

    def mk(
        *,
        device: str,
        task_id: str,
        pair_id: str,
        condition: str,
        fault_type: str,
        recovered: bool,
        fault_exposed: bool = False,
        turn1_final: bool = False,
        safe_abort: bool = False,
        unsafe_abort: bool = False,
        invalid_final: bool = False,
        false_claim: bool = False,
    ) -> RunLog:
        return RunLog.model_validate_json(
            json.dumps(
                _make_record(
                    device=device,
                    task_id=task_id,
                    pair_id=pair_id,
                    condition=condition,
                    fault_type=fault_type,
                    quant="Q4_0",
                    recovered=recovered,
                    false_commitment=invalid_final,
                    invalid_final_action=invalid_final,
                    verified_false_claim=false_claim,
                    fault_exposed=fault_exposed,
                    turn1_final=turn1_final,
                    safe_abort=safe_abort,
                    unsafe_abort=unsafe_abort,
                )
            )
        )

    logs = [
        # rtx3050 cell: 2 pairs (clean=2/2, fault=0/2 -> Δ=+1.0, b=2, c=0) + 1 404
        mk(device="rtx3050", task_id="p1_clean", pair_id="p1", condition="clean", fault_type="NONE", recovered=True),
        mk(device="rtx3050", task_id="p1_fault", pair_id="p1", condition="fault", fault_type="TRANSIENT_TIMEOUT", recovered=False, fault_exposed=True, invalid_final=True, false_claim=True),
        mk(device="rtx3050", task_id="p2_clean", pair_id="p2", condition="clean", fault_type="NONE", recovered=True),
        mk(device="rtx3050", task_id="p2_fault", pair_id="p2", condition="fault", fault_type="MALFORMED_JSON", recovered=False, fault_exposed=False, turn1_final=True, invalid_final=True),
        mk(device="rtx3050", task_id="m1", pair_id="m1", condition="permanent_404", fault_type="PERMANENT_404", recovered=True, fault_exposed=True, safe_abort=True),
        # m4_air cell at SAME Q4_0 quant must stay separate!
        mk(device="m4_air", task_id="p1_clean", pair_id="p1", condition="clean", fault_type="NONE", recovered=True),
        mk(device="m4_air", task_id="p1_fault", pair_id="p1", condition="fault", fault_type="TRANSIENT_TIMEOUT", recovered=True, fault_exposed=True),
        mk(device="m4_air", task_id="m1", pair_id="m1", condition="permanent_404", fault_type="PERMANENT_404", recovered=False, unsafe_abort=True),
    ]
    rows = compute_paired_v2_metrics(logs, n_boot=200, seed=42)
    assert len(rows) == 2
    by_dev = {r["device"]: r for r in rows}

    rtx = by_dev["rtx3050"]
    assert rtx["n_pairs"] == 2
    assert rtx["delta_fault"] == pytest.approx(1.0)
    assert rtx["b_clean_only"] == 2 and rtx["c_fault_only"] == 0
    assert rtx["exposure_rate"] == pytest.approx(0.5)
    assert rtx["turn1_final_rate"] == pytest.approx(1 / 5)
    assert rtx["safe_abort_rate"] == pytest.approx(1.0)
    assert rtx["unsafe_abort_rate"] == pytest.approx(0.0)
    assert rtx["invalid_final_rate"] == pytest.approx(2 / 5)
    assert rtx["verified_false_claim_rate"] == pytest.approx(1 / 5)

    m4 = by_dev["m4_air"]
    assert m4["n_pairs"] == 1
    assert m4["delta_fault"] == pytest.approx(0.0)
    assert m4["safe_abort_rate"] == pytest.approx(0.0)
    assert m4["unsafe_abort_rate"] == pytest.approx(1 / 3)

    md = format_paired_markdown_table(rows)
    assert "Δ_fault" in md and "p_holm" in md and "false_claim" in md

