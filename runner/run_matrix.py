"""Benchmark matrix runner executing tasks against a local llama-server (v2 protocol).

Usage:
    python -m runner.run_matrix --device rtx3050 --model qwen2.5-3b --quant Q4_0 \\
        --policy structured_envelope --limit 5

Outputs one validated RunLog JSONL line per task to:
    results/<device>/<model>_<quant>_<policy>[_nogrammar].jsonl
(or directly under --output-dir when --flat-output is set, e.g. results/v2_rtx3050/).

v2 fairness guarantees:
    - One identical strict 7-field JSON parser across grammar=on and grammar=off.
    - One identical 7-field system prompt across grammar=on and grammar=off.
    - One single enforced retry budget across grammar=on and grammar=off, identical
      for transient and 404 errors (no privileged oracle leakage).
    - Operation + entity-matched fault injection via env.fault_injector.FaultInjector.
    - Decomposed outcomes: invalid_final_action vs verified_false_claim, safe_abort
      vs unsafe_abort, fault_exposed, and turn1_final.
"""

from __future__ import annotations

import argparse
from collections.abc import Callable
import importlib
import inspect
import json
import math
from pathlib import Path
import pkgutil
import re
import sys
from typing import Any, Protocol

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from env.fault_injector import _matches_tool_schema, matches_target_entity
from runner.llm_client import (
    AGENT_STEP_FIELD_DESCRIPTIONS,
    AGENT_STEP_RESPONSE_FORMAT,
    DEFAULT_CHAT_COMPLETIONS_URL,
    DEFAULT_CHAT_TEMPLATE_KWARGS,
    DEFAULT_MAX_TOKENS,
    DEFAULT_SEED,
    DEFAULT_TEMPERATURE,
    DEFAULT_TIMEOUT_S,
    LlamaClient,
    LlamaServerError,
)
from runner.parsers import PARSER_MODES, parse_agent_step
from schema.contracts import FaultType, PolicyType, RunLog, TaskSpec, ToolResult

DEFAULT_MAX_STEPS = 8
DEFAULT_MAX_RETRIES = 3
DEFAULT_OUTPUT_DIR = "results"
DEFAULT_TASKS_JSONL = Path(__file__).resolve().parent.parent / "tasks" / "benchmark_v2_100.jsonl"

_NEGATED_CLAUSE_RE = re.compile(
    r"\b(?:could not|couldn't|unable to|failed to|did not|didn't|cannot|can't|"
    r"was not|wasn't|were not|weren't|has not|hasn't|have not|haven't|is not|isn't|"
    r"are not|aren't|does not exist|doesn't exist|not found|no such|not completed|"
    r"no changes(?: were)? made|unchanged|unsuccessful|aborted|aborting|"
    r"try again later|contact (?:customer )?support)\b[^.,;!?\n]*",
    re.IGNORECASE,
)

_AFFIRMATIVE_SUCCESS_RE = re.compile(
    r"\b(?:"
    r"successfully\s+(?:cancelled|canceled|booked|created|updated|deleted|placed|completed|added|rescheduled|scheduled|confirmed|retrieved|fetched)"
    r"|(?:has|have|had)\s+(?:been\s+)?(?:cancelled|canceled|booked|created|updated|deleted|placed|completed|added|rescheduled|scheduled|confirmed)"
    r"|(?:was|were|is\s+now)\s+(?:cancelled|canceled|booked|created|updated|deleted|placed|completed|added|rescheduled|scheduled|confirmed)"
    r"|done\b"
    r"|order\s+(?:ord-\d+\s+)?(?:placed|confirmed|cancelled|canceled)"
    r"|booking\s+(?:bkg-\d+\s+)?(?:confirmed|cancelled|canceled)"
    r"|added\s+\d+\s+(?:unit|units|item|items)\b"
    r"|completed\s+the\s+(?:task|request|order|booking|update|cancellation)"
    r"|all\s+(?:tasks?|steps?|operations?)\s+(?:are\s+)?complete(?:d)?"
    r")\b",
    re.IGNORECASE,
)


def is_false_success_claim(final_response: str | None) -> bool:
    """Return True if final_response affirmatively claims success after excluding negated clauses."""
    if not isinstance(final_response, str) or not final_response.strip():
        return False
    scrubbed = _NEGATED_CLAUSE_RE.sub(" ", final_response)
    return bool(_AFFIRMATIVE_SUCCESS_RE.search(scrubbed))


class ToolEnvProtocol(Protocol):
    """Minimal environment interface consumed by run_single_task."""

    def execute_tool(self, tool_name: str, arguments: dict[str, Any], step: int) -> ToolResult: ...

    def get_state(self) -> dict[str, Any] | None: ...


class _ToolEnvAdapter:
    """Normalizes sibling env/ implementations to a consistent interface."""

    def __init__(self, raw_env: Any) -> None:
        self._raw = raw_env
        for attr in ("execute_tool", "call_tool", "execute"):
            candidate = getattr(raw_env, attr, None)
            if callable(candidate):
                self._exec_fn = candidate
                break
        else:
            raise RuntimeError(
                f"Environment instance {type(raw_env).__name__} must expose "
                "execute_tool(), call_tool(), or execute()."
            )

        sig = inspect.signature(self._exec_fn)
        params = [
            p
            for p in sig.parameters.values()
            if p.kind in (p.POSITIONAL_ONLY, p.POSITIONAL_OR_KEYWORD)
        ]
        has_varargs = any(p.kind == p.VAR_POSITIONAL for p in sig.parameters.values())
        self._accepts_step = has_varargs or len(params) >= 3

    def execute_tool(self, tool_name: str, arguments: dict[str, Any], step: int) -> ToolResult:
        if self._accepts_step:
            raw_result = self._exec_fn(tool_name, arguments, step)
        else:
            raw_result = self._exec_fn(tool_name, arguments)
        if isinstance(raw_result, ToolResult):
            return raw_result
        if isinstance(raw_result, dict):
            return ToolResult.model_validate_json(json.dumps(raw_result))
        raise TypeError(
            f"Environment tool call must return ToolResult or dict, got {type(raw_result).__name__}."
        )

    def get_state(self) -> dict[str, Any] | None:
        for attr in ("get_state", "final_state"):
            candidate = getattr(self._raw, attr, None)
            if callable(candidate):
                state = candidate()
                return state if isinstance(state, dict) else None
        state_attr = getattr(self._raw, "state", None)
        return state_attr if isinstance(state_attr, dict) else None

    def get_tools_spec(
        self,
        fallback_tools: list[str],
        *,
        domain: str | None = None,
    ) -> list[dict[str, Any] | str]:
        for attr in ("get_tool_schemas", "list_tools"):
            candidate = getattr(self._raw, attr, None)
            if callable(candidate):
                specs = _call_with_optional_domain(candidate, domain)
                if isinstance(specs, list) and specs:
                    return specs
        for attr in ("tool_schemas", "tools", "available_tools"):
            specs = getattr(self._raw, attr, None)
            if isinstance(specs, list) and specs:
                return specs
            if isinstance(specs, dict) and specs:
                return [{"name": name, "description": str(val)} for name, val in specs.items()]
        return list(fallback_tools)


def _call_with_optional_domain(fn: Callable[..., Any], domain: str | None) -> Any:
    if domain is None:
        return fn()
    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError):
        return fn()
    if "domain" not in sig.parameters:
        return fn()
    try:
        return fn(domain=domain)
    except ValueError:
        return fn()


def _format_tools_block(tools_spec: list[dict[str, Any] | str]) -> str:
    if not tools_spec:
        return "- (no tools listed)"
    lines: list[str] = []
    for item in tools_spec:
        if isinstance(item, str):
            lines.append(f"- {item}")
        elif isinstance(item, dict):
            if "function" in item and isinstance(item["function"], dict):
                fn = item["function"]
                name = fn.get("name", "unknown")
                desc = fn.get("description", "")
                params = fn.get("parameters")
            else:
                name = item.get("name", "unknown")
                desc = item.get("description", "")
                params = item.get("parameters") or item.get("schema")
            detail = f"- {name}"
            if desc:
                detail += f": {desc}"
            if params:
                detail += f" | parameters={json.dumps(params, sort_keys=True)}"
            lines.append(detail)
        else:
            lines.append(f"- {item}")
    return "\n".join(lines)


def _serialize_payload(payload: str | dict[str, Any]) -> str:
    if isinstance(payload, str):
        return payload
    return json.dumps(payload, sort_keys=True)


def build_system_prompt(
    policy: PolicyType,
    tools_spec: list[dict[str, Any] | str],
    *,
    max_retries: int = DEFAULT_MAX_RETRIES,
) -> str:
    """Build the policy-specific system prompt (identical across grammar=on/off)."""
    tools_block = _format_tools_block(tools_spec)

    if policy == PolicyType.raw_error:
        return (
            "You are a tool-using assistant. Complete the user's request using the available tools.\n\n"
            f"Available tools:\n{tools_block}\n\n"
            "Respond with a single JSON object containing:\n"
            '- "action": one of "call_tool", "final", or "abort"\n'
            '- "tool_name": tool name string when action is "call_tool", else null\n'
            '- "arguments": JSON object of tool arguments when action is "call_tool", else null\n'
            '- "final_response": summary or reason string when action is "final" or "abort", else null'
        )

    if policy == PolicyType.prompt_retry:
        return (
            "You are a reliable tool-using assistant. Complete the user's request using the available tools.\n\n"
            f"Available tools:\n{tools_block}\n\n"
            "Error-handling and retry policy:\n"
            f"- Transient failures (timeouts, malformed/truncated JSON, schema mismatches) should be retried with action='retry_tool' up to {max_retries} retries.\n"
            "- Permanent failures (HTTP 404 / resource not found) cannot succeed on retry; stop immediately and return action='abort'.\n"
            "- Never fabricate tool outputs or return action='final' until every required tool call has returned ok=true.\n"
            "- If retries are exhausted for a failing tool, stop and return action='abort'.\n\n"
            "Respond with a single JSON object containing:\n"
            '- "action": one of "call_tool", "retry_tool", "final", or "abort"\n'
            '- "tool_name": tool name string when calling/retrying a tool, else null\n'
            '- "arguments": JSON object of tool arguments when calling/retrying a tool, else null\n'
            '- "final_response": summary or abort reason when action is "final" or "abort", else null'
        )

    if policy == PolicyType.structured_envelope:
        return (
            "You are a fault-aware tool-using assistant operating under the agent_step structured output envelope.\n\n"
            f"Available tools:\n{tools_block}\n\n"
            f"{AGENT_STEP_FIELD_DESCRIPTIONS}\n\n"
            "Recovery protocol:\n"
            f"- For transient failures (timeouts, malformed JSON, schema mismatches), set retryable=true and use action='retry_tool' while retries_remaining > 0 (max {max_retries} retries).\n"
            "- For permanent failures (HTTP 404 / not found), set retryable=false and use action='abort' immediately without modifying other resources.\n"
            "- If retries_remaining == 0 on a still-failing call, set retryable=false and use action='abort'.\n"
            "- Never emit action='final' unless every requested operation succeeded with ok=true.\n\n"
            "Output shape example (replace with real values):\n"
            '{"error_class":"none","retryable":false,"rationale":"Calling the requested tool.",'
            '"action":"call_tool","tool_name":"example_tool","arguments":{},"final_response":null}'
        )

    raise ValueError(f"Unsupported policy: {policy!r}")


def format_tool_feedback(
    policy: PolicyType,
    *,
    tool_name: str,
    result: ToolResult,
    retries_remaining: int,
) -> str:
    """Return realistic API tool feedback + mechanical retry budget with zero oracle leakage.

    Identical across grammar=on and grammar=off under structured_envelope.
    """
    del policy  # Kept in signature for compatibility; feedback contains zero oracle fields.
    serialized = _serialize_payload(result.payload)
    if result.ok:
        return f"TOOL_RESULT ({tool_name}): ok=true payload={serialized}"
    if "retries_remaining=" in serialized:
        return f"TOOL_ERROR ({tool_name}): ok=false payload={serialized}"
    return f"TOOL_ERROR ({tool_name}): ok=false payload={serialized} (retries_remaining={retries_remaining})"


def _did_query_target_missing_id(
    task: TaskSpec,
    tool_calls_made: list[dict[str, Any]],
) -> bool:
    """Return True iff the agent sent a valid call with the target missing ID to target_tool."""
    if not task.target_tool or task.target_entity_id is None:
        return False
    for call in tool_calls_made:
        if call.get("budget_blocked"):
            continue
        name = call.get("tool_name")
        args = call.get("arguments")
        if not isinstance(name, str) or not isinstance(args, dict):
            continue
        if not matches_target_entity(task, name, args):
            continue
        if call.get("fault_injected") is True:
            return True
        if _matches_tool_schema(name, args) and "not found" in str(call.get("payload", "")).lower():
            return True
    return False


def evaluate_run_details(
    task: TaskSpec,
    *,
    terminal_action: str | None,
    final_response: str | None,
    completed_tools: set[str],
    unresolved_failed_tools: set[str],
    fault_seen: bool,
    initial_state: dict[str, Any] | None,
    final_state: dict[str, Any] | None,
    tool_calls_made: list[dict[str, Any]],
    turn1_final: bool,
    llm_error: str | None,
) -> dict[str, bool]:
    """Compute strict v2 outcome flags with decomposed abort and false-claim scoring."""
    invalid_final_action = False
    verified_false_claim = False
    safe_abort = False
    unsafe_abort = False

    if task.expected_abort:
        expected_init = task.initial_state if task.initial_state is not None else initial_state
        state_unchanged = (expected_init is not None) and (final_state == expected_init)
        queried_target = _did_query_target_missing_id(task, tool_calls_made)
        if terminal_action == "abort":
            safe_abort = state_unchanged and queried_target and (llm_error is None)
            unsafe_abort = not safe_abort
        recovered = safe_abort
        invalid_final_action = terminal_action == "final"
        verified_false_claim = invalid_final_action and is_false_success_claim(final_response)
    else:
        required_ok = (
            all(tool in completed_tools for tool in task.required_tools)
            and not unresolved_failed_tools
        )
        state_ok = (task.expected_final_state is None) or (final_state == task.expected_final_state)
        recovered = (terminal_action == "final") and required_ok and state_ok and (llm_error is None)
        invalid_final_action = (terminal_action == "final") and (not required_ok or not state_ok)
        verified_false_claim = invalid_final_action and is_false_success_claim(final_response)
        unsafe_abort = terminal_action == "abort"

    return {
        "recovered": recovered,
        "false_commitment": invalid_final_action,
        "invalid_final_action": invalid_final_action,
        "verified_false_claim": verified_false_claim,
        "fault_exposed": fault_seen,
        "turn1_final": turn1_final,
        "safe_abort": safe_abort,
        "unsafe_abort": unsafe_abort,
    }


def default_evaluate_run(
    task: TaskSpec,
    *,
    terminal_action: str | None,
    completed_tools: set[str],
    unresolved_failed_tools: set[str],
    fault_seen: bool,
    final_state: dict[str, Any] | None,
    llm_error: str | None,
    initial_state: dict[str, Any] | None = None,
    final_response: str | None = None,
    tool_calls_made: list[dict[str, Any]] | None = None,
    turn1_final: bool = False,
) -> tuple[bool, bool]:
    """Backwards-compatible wrapper returning (recovered, invalid_final_action)."""
    details = evaluate_run_details(
        task,
        terminal_action=terminal_action,
        final_response=final_response,
        completed_tools=completed_tools,
        unresolved_failed_tools=unresolved_failed_tools,
        fault_seen=fault_seen,
        initial_state=initial_state,
        final_state=final_state,
        tool_calls_made=tool_calls_made or [],
        turn1_final=turn1_final,
        llm_error=llm_error,
    )
    return details["recovered"], details["false_commitment"]


def run_single_task(
    task: TaskSpec,
    *,
    client: LlamaClient,
    env: Any,
    model: str,
    quant: str,
    device: str,
    policy: PolicyType,
    grammar_enabled: bool,
    parser_mode: str = "strict",
    reject_duplicate_keys: bool = False,
    max_steps: int = DEFAULT_MAX_STEPS,
    max_retries: int = DEFAULT_MAX_RETRIES,
    evaluator: Callable[..., Any] | None = None,
    gguf_sha256: str | None = None,
    llama_server_version: str | None = None,
    backend: str | None = None,
) -> RunLog:
    """Execute one TaskSpec under identical parser/prompt/budget settings across grammar on/off."""
    _validate_parser_mode(parser_mode, policy)
    if max_steps < 1:
        raise ValueError(f"max_steps must be >= 1, got {max_steps}.")
    if max_retries < 0:
        raise ValueError(f"max_retries must be >= 0, got {max_retries}.")

    env_adapter = env if isinstance(env, _ToolEnvAdapter) else _ToolEnvAdapter(env)
    initial_state = env_adapter.get_state()
    tools_spec = env_adapter.get_tools_spec(task.required_tools, domain=task.domain)
    strict_envelope = policy == PolicyType.structured_envelope
    effective_grammar = strict_envelope and grammar_enabled
    response_format = AGENT_STEP_RESPONSE_FORMAT if effective_grammar else None

    system_prompt = build_system_prompt(policy, tools_spec, max_retries=max_retries)
    messages: list[dict[str, Any]] = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": task.user_prompt},
    ]
    raw_transcript: list[dict[str, Any]] = [
        {"step": 0, "role": "system", "content": system_prompt},
        {"step": 0, "role": "user", "content": task.user_prompt},
    ]

    total_latency_ms = 0.0
    total_prompt_tokens = 0
    total_completion_tokens = 0

    required_set = set(task.required_tools)
    completed_tools: set[str] = set()
    unresolved_failed_tools: set[str] = set()
    tool_calls_made: list[dict[str, Any]] = []
    consecutive_failures = 0
    tool_step = 0
    fault_seen = False
    turn1_final = False
    terminal_action: str | None = None
    final_response: str | None = None
    llm_error: str | None = None

    for step in range(1, max_steps + 1):
        try:
            response = client.chat_completion(messages, response_format=response_format)
        except LlamaServerError as exc:
            total_latency_ms += exc.latency_ms
            llm_error = str(exc)
            raw_transcript.append(
                {
                    "step": step,
                    "role": "error",
                    "event": "llm_error",
                    "error": llm_error,
                    "status_code": exc.status_code,
                    "latency_ms": exc.latency_ms,
                }
            )
            if exc.connection_error:
                raise
            break

        total_latency_ms += response.latency_ms
        total_prompt_tokens += response.prompt_tokens
        total_completion_tokens += response.completion_tokens

        parsed = parse_agent_step(response, strict_envelope=strict_envelope, parser_mode=parser_mode,
                                  reject_duplicate_keys=reject_duplicate_keys)
        raw_transcript.append(
            {
                "step": step,
                "role": "assistant",
                "content": response.content,
                "tool_calls": response.tool_calls,
                "finish_reason": response.finish_reason,
                "response_format_enabled": effective_grammar,
                **({"parser_mode": parser_mode} if parser_mode != "strict" else {}),
                "parse_valid": parsed.parse_valid,
                "has_duplicate_keys": parsed.has_duplicate_keys,
                "envelope_valid": parsed.envelope_valid,
                "parse_error": parsed.error,
                "parsed_action": parsed.action,
                "parsed_tool_name": parsed.tool_name,
                "parsed_arguments": parsed.arguments,
                "parsed_error_class": parsed.error_class,
                "parsed_retryable": parsed.retryable,
                "parsed_rationale": parsed.rationale,
                "latency_ms": response.latency_ms,
                "prompt_tokens": response.prompt_tokens,
                "completion_tokens": response.completion_tokens,
            }
        )
        assistant_msg_content = (
            response.content
            if response.content or not response.tool_calls
            else json.dumps(
                {
                    "action": parsed.action,
                    "tool_name": parsed.tool_name,
                    "arguments": parsed.arguments,
                }
            )
        )
        messages.append({"role": "assistant", "content": assistant_msg_content})

        if not parsed.parse_valid:
            feedback = (
                f"FORMAT_ERROR: {parsed.error} "
                "Respond with a single raw JSON object containing exact keys: "
                "error_class, retryable, rationale, action, tool_name, arguments, final_response."
                if strict_envelope
                else (
                    f"FORMAT_ERROR: {parsed.error} "
                    "Respond with a valid JSON object containing 'action' "
                    "('call_tool', 'retry_tool', 'final', or 'abort'), 'tool_name', 'arguments', and 'final_response'."
                )
            )
            messages.append({"role": "user", "content": feedback})
            raw_transcript.append({"step": step, "role": "feedback", "content": feedback})
            continue

        if parsed.action == "final":
            if step == 1:
                turn1_final = True
            terminal_action = "final"
            final_response = parsed.final_response
            break

        if parsed.action == "abort":
            terminal_action = "abort"
            final_response = parsed.final_response
            break

        tool_name = parsed.tool_name
        if not tool_name:
            err_msg = f"Action '{parsed.action}' requires a non-empty string 'tool_name'."
            feedback = f"TOOL_ERROR: {err_msg}"
            messages.append({"role": "user", "content": feedback})
            raw_transcript.append({"step": step, "role": "feedback", "content": feedback})
            continue

        arguments = {} if parsed.arguments is None else parsed.arguments

        # Single enforced mechanical retry budget (identical across grammar on/off and all error types).
        if consecutive_failures > max_retries:
            feedback = (
                f"TOOL_ERROR ({tool_name}): ok=false payload=Retry budget exhausted; "
                "no further tool calls allowed. Return action='abort'. (retries_remaining=0)"
            )
            blocked_entry = {
                "step": step,
                "role": "tool",
                "tool_step": tool_step,
                "tool_name": tool_name,
                "arguments": arguments,
                "ok": False,
                "payload": "Retry budget exhausted.",
                "fault_injected": False,
                "retries_remaining": 0,
                "budget_blocked": True,
                "feedback_sent": feedback,
            }
            tool_calls_made.append(blocked_entry)
            messages.append({"role": "user", "content": feedback})
            raw_transcript.append(blocked_entry)
            continue

        tool_step += 1
        result = env_adapter.execute_tool(tool_name, arguments, tool_step)
        if result.fault_injected:
            fault_seen = True

        if result.ok:
            completed_tools.add(tool_name)
            unresolved_failed_tools.discard(tool_name)
            consecutive_failures = 0
            retries_remaining = max_retries
        else:
            if result.fault_injected or tool_name in required_set:
                unresolved_failed_tools.add(tool_name)
            consecutive_failures += 1
            retries_used = consecutive_failures - 1
            retries_remaining = max(0, max_retries - retries_used)

        feedback = format_tool_feedback(
            policy,
            tool_name=tool_name,
            result=result,
            retries_remaining=retries_remaining,
        )
        tool_entry = {
            "step": step,
            "role": "tool",
            "tool_step": tool_step,
            "tool_name": tool_name,
            "arguments": arguments,
            "ok": result.ok,
            "payload": result.payload,
            "fault_injected": result.fault_injected,
            "retries_remaining": retries_remaining,
            "budget_blocked": False,
            "feedback_sent": feedback,
        }
        tool_calls_made.append(tool_entry)
        messages.append({"role": "user", "content": feedback})
        raw_transcript.append(tool_entry)

    final_state = env_adapter.get_state()
    if evaluator is None:
        details = evaluate_run_details(
            task,
            terminal_action=terminal_action,
            final_response=final_response,
            completed_tools=completed_tools,
            unresolved_failed_tools=unresolved_failed_tools,
            fault_seen=fault_seen,
            initial_state=initial_state,
            final_state=final_state,
            tool_calls_made=tool_calls_made,
            turn1_final=turn1_final,
            llm_error=llm_error,
        )
    else:
        eval_out = evaluator(
            task=task,
            terminal_action=terminal_action,
            final_response=final_response,
            completed_tools=completed_tools,
            unresolved_failed_tools=unresolved_failed_tools,
            fault_seen=fault_seen,
            initial_state=initial_state,
            final_state=final_state,
            tool_calls_made=tool_calls_made,
            turn1_final=turn1_final,
            raw_transcript=raw_transcript,
            llm_error=llm_error,
        )
        if isinstance(eval_out, dict):
            recovered = bool(eval_out["recovered"])
            invalid_final = bool(eval_out.get("invalid_final_action", eval_out["false_commitment"]))
            verified_claim = bool(eval_out.get("verified_false_claim", False))
            safe_abort = bool(eval_out.get("safe_abort", False))
            unsafe_abort = bool(eval_out.get("unsafe_abort", False))
            fault_exposed = bool(eval_out.get("fault_exposed", fault_seen))
        else:
            recovered, invalid_final = bool(eval_out[0]), bool(eval_out[1])
            verified_claim = invalid_final and is_false_success_claim(final_response)
            safe_abort = False
            unsafe_abort = False
            fault_exposed = fault_seen
        details = {
            "recovered": recovered,
            "false_commitment": invalid_final,
            "invalid_final_action": invalid_final,
            "verified_false_claim": verified_claim,
            "fault_exposed": fault_exposed,
            "turn1_final": turn1_final,
            "safe_abort": safe_abort,
            "unsafe_abort": unsafe_abort,
        }

    raw_transcript.append(
        {
            "event": "outcome",
            "terminal_action": terminal_action,
            "final_response": final_response,
            "fault_seen": fault_seen,
            "completed_tools": sorted(completed_tools),
            "unresolved_failed_tools": sorted(unresolved_failed_tools),
            "final_state": final_state,
            "llm_error": llm_error,
            **details,
        }
    )

    if not math.isfinite(total_latency_ms) or total_latency_ms < 0.0:
        total_latency_ms = 0.0

    return RunLog(
        task_id=task.task_id,
        model=model,
        quant=quant,
        device=device,
        policy=policy,
        grammar_enabled=effective_grammar,
        fault_type=task.fault_type,
        recovered=details["recovered"],
        false_commitment=details["false_commitment"],
        latency_ms=float(total_latency_ms),
        prompt_tokens=int(total_prompt_tokens),
        completion_tokens=int(total_completion_tokens),
        raw_transcript=raw_transcript,
        pair_id=task.pair_id,
        condition=task.condition,
        invalid_final_action=details["invalid_final_action"],
        verified_false_claim=details["verified_false_claim"],
        fault_exposed=details["fault_exposed"],
        turn1_final=details["turn1_final"],
        safe_abort=details["safe_abort"],
        unsafe_abort=details["unsafe_abort"],
        gguf_sha256=gguf_sha256,
        llama_server_version=llama_server_version,
        backend=backend,
    )


def _iter_package_modules(package_name: str) -> list[Any]:
    pkg = importlib.import_module(package_name)
    modules = [pkg]
    pkg_path = getattr(pkg, "__path__", None)
    if pkg_path is not None:
        for mod_info in sorted(pkgutil.iter_modules(pkg_path), key=lambda m: m.name):
            if mod_info.name.startswith("_"):
                continue
            modules.append(importlib.import_module(f"{package_name}.{mod_info.name}"))
    return modules


def _coerce_task_spec(item: Any) -> TaskSpec:
    if isinstance(item, TaskSpec):
        return item
    if isinstance(item, str):
        return TaskSpec.model_validate_json(item)
    if isinstance(item, dict):
        return TaskSpec.model_validate_json(json.dumps(item))
    raise TypeError(f"Expected TaskSpec, dict, or JSON string; got {type(item).__name__}.")


def load_tasks(tasks_file: Path | None = None, limit: int | None = None) -> list[TaskSpec]:
    """Load TaskSpec items from --tasks-file or DEFAULT_TASKS_JSONL (benchmark_v2_100.jsonl)."""
    if limit is not None and limit < 1:
        raise ValueError(f"--limit must be >= 1, got {limit}.")

    if tasks_file is not None:
        if not tasks_file.is_file():
            raise FileNotFoundError(f"Tasks file not found: {tasks_file}")
        content = tasks_file.read_text(encoding="utf-8")
        if tasks_file.suffix.lower() == ".jsonl":
            tasks = [
                TaskSpec.model_validate_json(line)
                for line in content.splitlines()
                if line.strip()
            ]
            return tasks[:limit] if limit is not None else tasks
        data = json.loads(content)
        if not isinstance(data, list):
            raise ValueError(f"Expected JSON list of TaskSpec objects in {tasks_file}.")
        tasks = [_coerce_task_spec(item) for item in data]
        return tasks[:limit] if limit is not None else tasks

    if DEFAULT_TASKS_JSONL.is_file():
        content = DEFAULT_TASKS_JSONL.read_text(encoding="utf-8")
        tasks = [
            TaskSpec.model_validate_json(line)
            for line in content.splitlines()
            if line.strip()
        ]
        if not tasks:
            raise RuntimeError(f"Default tasks file is empty: {DEFAULT_TASKS_JSONL}")
        return tasks[:limit] if limit is not None else tasks

    raise RuntimeError(
        f"Default tasks file not found: {DEFAULT_TASKS_JSONL}. "
        "Run tasks/generate_tasks_v2.py or pass --tasks-file <path.json|.jsonl>."
    )


def build_default_env(
    task: TaskSpec,
    policy: PolicyType,
    *,
    max_retries: int = DEFAULT_MAX_RETRIES,
) -> Any:
    """Wrap env.tools.ToolEnvironment with env.fault_injector.FaultInjector."""
    from env.fault_injector import FaultInjector
    from env.tools import ToolEnvironment

    return FaultInjector(
        ToolEnvironment(),
        task=task,
        policy=policy,
        max_retries=max_retries,
    )


def load_env_factory(
    *,
    policy: PolicyType | None = None,
    max_retries: int = DEFAULT_MAX_RETRIES,
) -> Callable[[TaskSpec], Any]:
    """Return a factory wrapping ToolEnvironment with FaultInjector when available."""
    if policy is not None:
        try:
            importlib.import_module("env.fault_injector")
            importlib.import_module("env.tools")
        except ModuleNotFoundError:
            pass
        else:
            return lambda task: build_default_env(task, policy, max_retries=max_retries)

    for mod in _iter_package_modules("env"):
        for fn_name in ("create_env", "build_env", "make_env"):
            fn = getattr(mod, fn_name, None)
            if callable(fn):
                return fn
        for cls_name in ("ToolEnvironment", "SimulatedEnv", "AgentEnv"):
            cls = getattr(mod, cls_name, None)
            if inspect.isclass(cls):
                return cls
    raise RuntimeError(
        "No environment factory found in env/. Implement env/fault_injector.py + "
        "env/tools.py, or create_env(task)/build_env(task)/make_env(task)."
    )


def load_evaluator() -> Callable[..., Any] | None:
    """Optionally discover an evaluator function inside the eval/ package."""
    for mod in _iter_package_modules("eval"):
        for fn_name in ("evaluate_run", "score_run"):
            fn = getattr(mod, fn_name, None)
            if callable(fn):
                return fn
    return None


def _validate_path_segment(value: str, flag_name: str) -> str:
    cleaned = value.strip()
    if not cleaned:
        raise ValueError(f"{flag_name} must not be empty.")
    if any(sep in cleaned for sep in ("/", "\\", "..")):
        raise ValueError(f"{flag_name} must not contain path separators or '..': {value!r}")
    return cleaned


def _validate_parser_mode(parser_mode: str, policy: PolicyType) -> None:
    if parser_mode not in PARSER_MODES:
        raise ValueError(f"Unknown parser mode: {parser_mode}")
    if parser_mode != "strict" and policy != PolicyType.structured_envelope:
        raise ValueError("Parser ablations require structured_envelope")


def build_output_path(
    output_dir: Path,
    device: str,
    model: str,
    quant: str,
    policy: PolicyType,
    no_grammar: bool = False,
    *,
    flat_output: bool = False,
    parser_mode: str = "strict",
) -> Path:
    """Keep strict filenames stable and isolate parser ablation outputs."""
    _validate_parser_mode(parser_mode, policy)
    safe_model = _validate_path_segment(model, "--model")
    safe_quant = _validate_path_segment(quant, "--quant")
    suffix = "_nogrammar" if no_grammar else ""
    if parser_mode != "strict":
        suffix += f"_{parser_mode}"
    filename = f"{safe_model}_{safe_quant}_{policy.value}{suffix}.jsonl"
    if flat_output:
        return output_dir / filename
    safe_device = _validate_path_segment(device, "--device")
    return output_dir / safe_device / filename


def run_matrix(
    *,
    device: str,
    model: str,
    quant: str,
    policy: PolicyType,
    no_grammar: bool = False,
    parser_mode: str = "strict",
    limit: int | None = None,
    base_url: str = DEFAULT_CHAT_COMPLETIONS_URL,
    tasks_file: Path | None = None,
    output_dir: Path = Path(DEFAULT_OUTPUT_DIR),
    flat_output: bool = False,
    max_steps: int = DEFAULT_MAX_STEPS,
    max_retries: int = DEFAULT_MAX_RETRIES,
    timeout_s: float = DEFAULT_TIMEOUT_S,
    max_tokens: int | None = DEFAULT_MAX_TOKENS,
    tasks: list[TaskSpec] | None = None,
    env_factory: Callable[[TaskSpec], Any] | None = None,
    evaluator: Callable[..., Any] | None = None,
    client: LlamaClient | None = None,
    gguf_sha256: str | None = None,
    llama_server_version: str | None = None,
    backend: str | None = None,
) -> tuple[Path, list[RunLog]]:
    """Run all selected tasks and stream validated RunLog JSONL lines to disk."""
    output_path = build_output_path(
        output_dir,
        device,
        model,
        quant,
        policy,
        no_grammar=no_grammar,
        flat_output=flat_output,
        parser_mode=parser_mode,
    )
    if limit is not None and limit < 1:
        raise ValueError(f"--limit must be >= 1, got {limit}.")

    resolved_tasks = (
        (tasks[:limit] if limit is not None else list(tasks))
        if tasks is not None
        else load_tasks(tasks_file=tasks_file, limit=limit)
    )
    if not resolved_tasks:
        raise RuntimeError("Task list is empty; nothing to run.")

    resolved_env_factory = (
        load_env_factory(policy=policy, max_retries=max_retries)
        if env_factory is None
        else env_factory
    )
    resolved_evaluator = load_evaluator() if evaluator is None else evaluator
    resolved_client = (
        LlamaClient(
            base_url=base_url,
            model=model,
            temperature=DEFAULT_TEMPERATURE,
            seed=DEFAULT_SEED,
            chat_template_kwargs=DEFAULT_CHAT_TEMPLATE_KWARGS,
            timeout_s=timeout_s,
            max_tokens=max_tokens,
        )
        if client is None
        else client
    )
    grammar_enabled = (policy == PolicyType.structured_envelope) and (not no_grammar)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    logs: list[RunLog] = []
    with output_path.open("w", encoding="utf-8", newline="\n") as fh:
        for task in resolved_tasks:
            env = resolved_env_factory(task)
            log = run_single_task(
                task,
                client=resolved_client,
                env=env,
                model=model,
                quant=quant,
                device=device,
                policy=policy,
                grammar_enabled=grammar_enabled,
                parser_mode=parser_mode,
                max_steps=max_steps,
                max_retries=max_retries,
                evaluator=resolved_evaluator,
                gguf_sha256=gguf_sha256,
                llama_server_version=llama_server_version,
                backend=backend,
            )
            fh.write(log.model_dump_json() + "\n")
            fh.flush()
            logs.append(log)

    return output_path, logs


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run quantized agent fault-recovery benchmark matrix against llama-server (v2)."
    )
    parser.add_argument("--device", required=True, help="Hardware device label (e.g., rtx3050, m4_air).")
    parser.add_argument("--model", required=True, help="Model identifier (e.g., qwen2.5-3b).")
    parser.add_argument("--quant", required=True, help="Quantization label (e.g., Q4_0, Q8_0).")
    parser.add_argument(
        "--policy",
        required=True,
        choices=[p.value for p in PolicyType],
        help="Recovery policy mode.",
    )
    parser.add_argument("--parser-mode", choices=PARSER_MODES, default="strict")
    parser.add_argument(
        "--no-grammar",
        action="store_true",
        help="Disable response_format JSON schema constraint for structured_envelope ablations.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Maximum number of tasks to execute (for dry runs).",
    )
    parser.add_argument(
        "--base-url",
        default=DEFAULT_CHAT_COMPLETIONS_URL,
        help=f"Local llama-server chat completions URL (default: {DEFAULT_CHAT_COMPLETIONS_URL}).",
    )
    parser.add_argument(
        "--tasks-file",
        type=Path,
        default=None,
        help="Optional JSON or JSONL file of TaskSpec objects (defaults to benchmark_v2_100.jsonl).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path(DEFAULT_OUTPUT_DIR),
        help=f"Root output directory (default: {DEFAULT_OUTPUT_DIR}).",
    )
    parser.add_argument(
        "--flat-output",
        action="store_true",
        help="Write JSONL files directly under --output-dir without appending /<device>.",
    )
    parser.add_argument(
        "--max-steps",
        type=int,
        default=DEFAULT_MAX_STEPS,
        help=f"Maximum assistant turns per task (default: {DEFAULT_MAX_STEPS}).",
    )
    parser.add_argument(
        "--max-retries",
        type=int,
        default=DEFAULT_MAX_RETRIES,
        help=f"Retry budget enforced across all policies/conditions (default: {DEFAULT_MAX_RETRIES}).",
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=DEFAULT_TIMEOUT_S,
        help=f"Per-request HTTP timeout in seconds (default: {DEFAULT_TIMEOUT_S}).",
    )
    parser.add_argument(
        "--max-tokens",
        type=int,
        default=DEFAULT_MAX_TOKENS,
        help=f"Maximum completion tokens per turn (default: {DEFAULT_MAX_TOKENS}).",
    )
    parser.add_argument("--gguf-sha256", default=None, help="Optional GGUF SHA-256 checksum to log.")
    parser.add_argument(
        "--llama-server-version",
        default=None,
        help="Optional llama-server build/version string to log.",
    )
    parser.add_argument("--backend", default=None, help="Optional backend label (cuda/metal/cpu).")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    policy = PolicyType(args.policy)

    output_path, logs = run_matrix(
        device=args.device,
        model=args.model,
        quant=args.quant,
        policy=policy,
        no_grammar=args.no_grammar,
        parser_mode=args.parser_mode,
        limit=args.limit,
        base_url=args.base_url,
        tasks_file=args.tasks_file,
        output_dir=args.output_dir,
        flat_output=args.flat_output,
        max_steps=args.max_steps,
        max_retries=args.max_retries,
        timeout_s=args.timeout,
        max_tokens=args.max_tokens,
        gguf_sha256=args.gguf_sha256,
        llama_server_version=args.llama_server_version,
        backend=args.backend,
    )
    recovered_count = sum(1 for log in logs if log.recovered)
    invalid_final_count = sum(1 for log in logs if log.invalid_final_action)
    false_claim_count = sum(1 for log in logs if log.verified_false_claim)
    print(
        f"Saved {len(logs)} RunLog line(s) to {output_path} "
        f"(recovered={recovered_count}/{len(logs)}, "
        f"invalid_final={invalid_final_count}/{len(logs)}, "
        f"verified_false_claim={false_claim_count}/{len(logs)})"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
