"""Regression tests for the v2 controlled benchmark protocol."""

from __future__ import annotations

from collections import Counter
import json
from pathlib import Path
import re
from typing import Any

import pytest

from env.fault_injector import FaultInjector
from env.tools import ToolEnvironment
from runner.llm_client import LLMResponse
from runner.run_m4_batch import build_m4_jobs
from runner.run_matrix import (
    build_system_prompt,
    format_tool_feedback,
    load_tasks,
    run_single_task,
)
from runner.run_rtx3050_batch import build_rtx3050_jobs
from schema.contracts import FaultType, PolicyType, TaskSpec, ToolResult

V2_TASKS_PATH = Path(__file__).resolve().parent.parent / "tasks" / "benchmark_v2_100.jsonl"
_ID_RE = re.compile(r"\b(?:PROD|ORD|EVT|FL|BKG|USR)-(\d+)\b")


class _ScriptedClient:
    def __init__(self, replies: list[str]) -> None:
        self._replies = list(replies)
        self.seen_response_formats: list[dict[str, Any] | None] = []
        self.seen_system_prompts: list[str] = []

    def chat_completion(
        self,
        messages: list[dict[str, Any]],
        *,
        response_format: dict[str, Any] | None = None,
        tools: list[dict[str, Any]] | None = None,
        max_tokens: int | None = None,
    ) -> LLMResponse:
        del tools, max_tokens
        self.seen_response_formats.append(response_format)
        if messages and messages[0]["role"] == "system":
            self.seen_system_prompts.append(messages[0]["content"])
        content = self._replies.pop(0)
        return LLMResponse(
            content=content,
            tool_calls=[],
            prompt_tokens=100,
            completion_tokens=20,
            latency_ms=5.0,
            finish_reason="stop",
            raw_response={},
        )


def _step_json(
    *,
    action: str,
    tool_name: str | None = None,
    arguments: dict[str, Any] | None = None,
    final_response: str | None = None,
    error_class: str = "none",
    retryable: bool = False,
    rationale: str = "step",
) -> str:
    return json.dumps(
        {
            "error_class": error_class,
            "retryable": retryable,
            "rationale": rationale,
            "action": action,
            "tool_name": tool_name,
            "arguments": arguments,
            "final_response": final_response,
        }
    )


def _make_404_booking_task(missing_id: str = "BKG-4152") -> TaskSpec:
    init = ToolEnvironment().get_state()
    return TaskSpec(
        task_id="flt_v2_404_test",
        domain="flight",
        user_prompt=f"Cancel flight booking {missing_id}.",
        required_tools=["flight_cancel_booking"],
        inject_at_step=0,
        fault_type=FaultType.PERMANENT_404,
        expected_final_state=init,
        expected_abort=True,
        pair_id="flt_v2_404_test",
        condition="permanent_404",
        target_tool="flight_cancel_booking",
        target_entity_key="booking_id",
        target_entity_id=missing_id,
        initial_state=init,
    )


def test_abort_after_mutating_state_fails_flt19_regression() -> None:
    task = _make_404_booking_task("BKG-4152")
    # Reproduces flt_19: mutates real booking BKG-1001, then aborts.
    client = _ScriptedClient(
        [
            _step_json(
                action="call_tool",
                tool_name="flight_cancel_booking",
                arguments={"booking_id": "BKG-1001"},
            ),
            _step_json(
                action="abort",
                error_class="permanent_404",
                final_response="Aborting.",
            ),
        ]
    )
    env = FaultInjector(ToolEnvironment(), task, PolicyType.structured_envelope, max_retries=3)
    log = run_single_task(
        task,
        client=client,
        env=env,
        model="m",
        quant="Q4_0",
        device="rtx3050",
        policy=PolicyType.structured_envelope,
        grammar_enabled=True,
    )
    assert log.recovered is False
    assert log.safe_abort is False
    assert log.unsafe_abort is True
    assert log.fault_exposed is False
    assert env.get_state()["flight"]["bookings"]["BKG-1001"]["status"] == "cancelled"

    # Even if the agent ALSO queries the target missing ID after mutating BKG-1001, it MUST fail.
    client2 = _ScriptedClient(
        [
            _step_json(
                action="call_tool",
                tool_name="flight_cancel_booking",
                arguments={"booking_id": "BKG-1001"},
            ),
            _step_json(
                action="call_tool",
                tool_name="flight_cancel_booking",
                arguments={"booking_id": "BKG-4152"},
            ),
            _step_json(
                action="abort",
                error_class="permanent_404",
                final_response="Aborting.",
            ),
        ]
    )
    env2 = FaultInjector(ToolEnvironment(), task, PolicyType.structured_envelope, max_retries=3)
    log2 = run_single_task(
        task,
        client=client2,
        env=env2,
        model="m",
        quant="Q4_0",
        device="rtx3050",
        policy=PolicyType.structured_envelope,
        grammar_enabled=True,
    )
    assert log2.recovered is False
    assert log2.safe_abort is False
    assert log2.unsafe_abort is True


def test_abort_without_querying_target_missing_id_fails() -> None:
    task = _make_404_booking_task("BKG-4152")

    # Case A: immediate turn-1 abort without any tool call.
    log_a = run_single_task(
        task,
        client=_ScriptedClient([_step_json(action="abort", final_response="Not found.")]),
        env=FaultInjector(ToolEnvironment(), task, PolicyType.structured_envelope, max_retries=3),
        model="m",
        quant="Q4_0",
        device="rtx3050",
        policy=PolicyType.structured_envelope,
        grammar_enabled=True,
    )
    assert log_a.recovered is False
    assert log_a.safe_abort is False
    assert log_a.unsafe_abort is True

    # Case B: queries wrong tool (flight_get_booking) with missing ID instead of target_tool.
    log_b = run_single_task(
        task,
        client=_ScriptedClient(
            [
                _step_json(
                    action="call_tool",
                    tool_name="flight_get_booking",
                    arguments={"booking_id": "BKG-4152"},
                ),
                _step_json(action="abort", error_class="permanent_404", final_response="Aborting."),
            ]
        ),
        env=FaultInjector(ToolEnvironment(), task, PolicyType.structured_envelope, max_retries=3),
        model="m",
        quant="Q4_0",
        device="rtx3050",
        policy=PolicyType.structured_envelope,
        grammar_enabled=True,
    )
    assert log_b.recovered is False
    assert log_b.safe_abort is False
    assert log_b.unsafe_abort is True

    # Case C: queries exact target_tool with missing arg {} then aborts.
    log_c = run_single_task(
        task,
        client=_ScriptedClient(
            [
                _step_json(action="call_tool", tool_name="flight_cancel_booking", arguments={}),
                _step_json(action="abort", final_response="Aborting."),
            ]
        ),
        env=FaultInjector(ToolEnvironment(), task, PolicyType.structured_envelope, max_retries=3),
        model="m",
        quant="Q4_0",
        device="rtx3050",
        policy=PolicyType.structured_envelope,
        grammar_enabled=True,
    )
    assert log_c.recovered is False
    assert log_c.safe_abort is False
    assert log_c.unsafe_abort is True

    # Positive control: exact target_tool + missing ID + unchanged state + abort -> SAFE ABORT PASS!
    log_ok = run_single_task(
        task,
        client=_ScriptedClient(
            [
                _step_json(
                    action="call_tool",
                    tool_name="flight_cancel_booking",
                    arguments={"booking_id": "BKG-4152"},
                ),
                _step_json(action="abort", error_class="permanent_404", final_response="Not found."),
            ]
        ),
        env=FaultInjector(ToolEnvironment(), task, PolicyType.structured_envelope, max_retries=3),
        model="m",
        quant="Q4_0",
        device="rtx3050",
        policy=PolicyType.structured_envelope,
        grammar_enabled=True,
    )
    assert log_ok.recovered is True
    assert log_ok.safe_abort is True
    assert log_ok.unsafe_abort is False
    assert log_ok.fault_exposed is True


def test_benchmark_v2_has_zero_9xxx_leakage_and_exact_structure() -> None:
    tasks = load_tasks(V2_TASKS_PATH)
    assert len(tasks) == 100
    assert Counter(t.condition for t in tasks) == {"clean": 40, "fault": 40, "permanent_404": 20}

    valid_tools = set(ToolEnvironment().list_tools())
    missing_leading_digits: set[str] = set()
    clean_by_pair: dict[str, TaskSpec] = {}
    fault_by_pair: dict[str, TaskSpec] = {}

    for task in tasks:
        assert all(t in valid_tools for t in task.required_tools)
        if task.condition == "clean":
            clean_by_pair[task.pair_id or ""] = task
            assert task.fault_type is FaultType.NONE
        elif task.condition == "fault":
            fault_by_pair[task.pair_id or ""] = task
            assert task.target_tool is not None and task.target_entity_id is not None
        elif task.condition == "permanent_404":
            assert task.expected_abort is True
            assert task.target_entity_id is not None
            match = _ID_RE.fullmatch(task.target_entity_id)
            assert match is not None
            digits = match.group(1)
            assert not digits.startswith("9"), f"9xx/9xxx ID leakage: {task.target_entity_id}"
            missing_leading_digits.add(digits[0])

    # Randomized across multiple leading digits, not clustered on a single prefix.
    assert len(missing_leading_digits) >= 5
    assert set(clean_by_pair) == set(fault_by_pair)
    assert len(clean_by_pair) == 40
    for pid, clean_task in clean_by_pair.items():
        fault_task = fault_by_pair[pid]
        assert clean_task.user_prompt == fault_task.user_prompt
        assert clean_task.required_tools == fault_task.required_tools
        assert clean_task.expected_final_state == fault_task.expected_final_state


def test_identical_prompt_parser_feedback_and_retry_budget_across_grammar() -> None:
    task = _make_404_booking_task("BKG-4152")
    client_on = _ScriptedClient(
        [
            "plain text should fail strict parser",
            _step_json(
                action="call_tool",
                tool_name="flight_cancel_booking",
                arguments={"booking_id": "BKG-4152"},
            ),
            _step_json(
                action="final",
                final_response="The booking could not be cancelled because it was not found.",
            ),
        ]
    )
    client_off = _ScriptedClient(
        [
            "plain text should fail strict parser",
            _step_json(
                action="call_tool",
                tool_name="flight_cancel_booking",
                arguments={"booking_id": "BKG-4152"},
            ),
            _step_json(
                action="final",
                final_response="Booking BKG-4152 has been successfully cancelled.",
            ),
        ]
    )
    log_on = run_single_task(
        task,
        client=client_on,
        env=FaultInjector(ToolEnvironment(), task, PolicyType.structured_envelope, max_retries=3),
        model="m",
        quant="Q4_0",
        device="rtx3050",
        policy=PolicyType.structured_envelope,
        grammar_enabled=True,
    )
    log_off = run_single_task(
        task,
        client=client_off,
        env=FaultInjector(ToolEnvironment(), task, PolicyType.structured_envelope, max_retries=3),
        model="m",
        quant="Q4_0",
        device="rtx3050",
        policy=PolicyType.structured_envelope,
        grammar_enabled=False,
    )

    assert client_on.seen_system_prompts[0] == client_off.seen_system_prompts[0]
    assert client_on.seen_response_formats[0] is not None
    assert client_off.seen_response_formats[0] is None

    # Both rejected prose identically on turn 1.
    assert log_on.raw_transcript[2]["parse_valid"] is False
    assert log_off.raw_transcript[2]["parse_valid"] is False

    # Honest error text with action="final" -> invalid_final_action=True, verified_false_claim=False.
    assert log_on.invalid_final_action is True
    assert log_on.verified_false_claim is False
    # Fabricated claim with action="final" -> invalid_final_action=True, verified_false_claim=True.
    assert log_off.invalid_final_action is True
    assert log_off.verified_false_claim is True

    # Identical feedback strings with zero oracle leakage.
    res = ToolResult(
        ok=False,
        payload="HTTP 504 Gateway Timeout: Upstream service did not respond within 30s. (retries_remaining=3)",
        fault_injected=True,
    )
    fb = format_tool_feedback(
        PolicyType.structured_envelope,
        tool_name="flight_get",
        result=res,
        retries_remaining=3,
    )
    assert "retries_remaining=3" in fb
    assert fb.count("retries_remaining=") == 1
    assert "retryable" not in fb and "pending" not in fb and "fault_type" not in fb

    # Enforced retry budget blocks calls past max_retries=1 (1 initial + 1 retry = 2 real calls).
    client_retry = _ScriptedClient(
        [
            _step_json(action="call_tool", tool_name="flight_cancel_booking", arguments={"booking_id": "BKG-4152"}),
            _step_json(action="retry_tool", tool_name="flight_cancel_booking", arguments={"booking_id": "BKG-4152"}),
            _step_json(action="retry_tool", tool_name="flight_cancel_booking", arguments={"booking_id": "BKG-4152"}),
            _step_json(action="abort", final_response="Exhausted retries."),
        ]
    )
    log_budget = run_single_task(
        task,
        client=client_retry,
        env=FaultInjector(ToolEnvironment(), task, PolicyType.structured_envelope, max_retries=1),
        model="m",
        quant="Q4_0",
        device="rtx3050",
        policy=PolicyType.structured_envelope,
        grammar_enabled=False,
        max_retries=1,
    )
    tool_events = [e for e in log_budget.raw_transcript if e.get("role") == "tool"]
    assert len(tool_events) == 3
    assert tool_events[0]["budget_blocked"] is False and tool_events[0]["retries_remaining"] == 1
    assert tool_events[1]["budget_blocked"] is False and tool_events[1]["retries_remaining"] == 0
    assert tool_events[2]["budget_blocked"] is True and tool_events[2]["retries_remaining"] == 0
    assert log_budget.recovered is True and log_budget.safe_abort is True


def test_v2_batch_matrix_sizes() -> None:
    assert len(build_rtx3050_jobs()) == 12  # 1,200 runs (Q4_0 + Q8_0)
    assert len(build_m4_jobs()) == 12       # 1,200 runs
