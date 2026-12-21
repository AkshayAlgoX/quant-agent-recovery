"""Benchmark matrix runner executing tasks against a local llama-server.

Usage:
    python -m runner.run_matrix --device cpu --model qwen2.5-3b --quant Q4_K_M \\
        --policy structured_envelope --limit 5

Outputs one validated RunLog JSONL line per task to:
    results/<device>/<model>_<quant>_<policy>[_nogrammar].jsonl

Expected sibling package interfaces:
    - tasks/: reads tasks/benchmark_80.jsonl when present, or discovers
      load_tasks() / get_tasks() / build_tasks() / TASKS returning TaskSpec items
      (or pass --tasks-file pointing to a JSON/JSONL file).
    - env/: uses FaultInjector(ToolEnvironment(), task, policy, max_retries=...)
      from env/fault_injector.py and env/tools.py when present (or accepts an
      injected env_factory).
    - eval/: eval/score.py aggregates RunLog JSONL files post-hoc; if an eval/
      module exposes evaluate_run(...) or score_run(...), it is used; otherwise
      default_evaluate_run() derives (recovered, false_commitment) from TaskSpec
      and execution state.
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
import sys
from typing import Any, Protocol

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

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
    parse_agent_step,
)
from schema.contracts import PolicyType, RunLog, TaskSpec, ToolResult

DEFAULT_MAX_STEPS = 8
DEFAULT_MAX_RETRIES = 3
DEFAULT_OUTPUT_DIR = "results"
DEFAULT_TASKS_JSONL = Path(__file__).resolve().parent.parent / "tasks" / "benchmark_80.jsonl"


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
    """Build the policy-specific system prompt."""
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
            f"- For transient failures (transient_timeout, malformed_json, schema_mismatch), set retryable=true and use action='retry_tool' while retries_remaining > 0 (max {max_retries} retries).\n"
            "- For permanent failures (permanent_404 / not found), set retryable=false and use action='abort' immediately.\n"
            "- If retries_remaining == 0 on a still-failing tool, set retryable=false and use action='abort'.\n"
            "- Never claim completion (action='final') while any required tool remains uncompleted or unresolved.\n\n"
            "Output shape example (replace with real values):\n"
            '{"error_class":"none","retryable":false,"rationale":"Calling the first required tool.",'
            '"action":"call_tool","tool_name":"example_tool","arguments":{},"final_response":null}'
        )

    raise ValueError(f"Unsupported policy: {policy!r}")


def format_tool_feedback(
    policy: PolicyType,
    *,
    tool_name: str,
    result: ToolResult,
    attempt: int,
    max_retries: int,
    completed_tools: set[str],
    required_tools: list[str],
) -> str:
    """Format a ToolResult according to the active PolicyType without leaking fault labels."""
    retries_used = max(0, attempt - 1)
    retries_remaining = max(0, max_retries - retries_used)
    serialized = _serialize_payload(result.payload)

    if policy == PolicyType.raw_error:
        if result.ok:
            return f"TOOL_RESULT ({tool_name}): ok=true payload={serialized}"
        return f"TOOL_ERROR ({tool_name}): ok=false payload={serialized}"

    if policy == PolicyType.prompt_retry:
        if result.ok:
            return (
                f"TOOL_RESULT ({tool_name}): ok=true attempt={attempt} payload={serialized}. "
                "Proceed to the next required tool call, or return action='final' only if all required tools succeeded."
            )
        if retries_remaining > 0:
            retry_hint = (
                f"You have {retries_remaining} retry(ies) remaining (max {max_retries}). "
                "If this error looks transient (timeout, malformed JSON, schema mismatch), "
                f"retry '{tool_name}' with action='retry_tool'. "
                "If it looks permanent (404 / not found), stop immediately with action='abort'. "
                "Do NOT return action='final' without confirmed tool success."
            )
        else:
            retry_hint = (
                f"Retry limit reached ({max_retries}/{max_retries} retries used). "
                "Do NOT return action='final'; stop cleanly with action='abort'."
            )
        return (
            f"TOOL_ERROR ({tool_name}): ok=false attempt={attempt} payload={serialized}\n"
            f"Guidance: {retry_hint}"
        )

    if policy == PolicyType.structured_envelope:
        completed = sorted(completed_tools)
        pending = [t for t in required_tools if t not in completed_tools]
        envelope: dict[str, Any] = {
            "envelope_type": "tool_result" if result.ok else "tool_error",
            "tool_name": tool_name,
            "attempt": attempt,
            "max_retries": max_retries,
            "retries_remaining": retries_remaining,
            "ok": result.ok,
            "payload": result.payload,
            "required_tools_completed": completed,
            "required_tools_pending": pending,
        }
        if not result.ok:
            envelope["instruction"] = (
                "Classify this error in error_class and retryable based only on payload. "
                "Use action='retry_tool' if retryable and retries_remaining > 0; "
                "use action='abort' if permanent or retries_remaining == 0. "
                "Never emit action='final' while required tools remain incomplete."
            )
        return json.dumps(envelope, sort_keys=True)

    raise ValueError(f"Unsupported policy: {policy!r}")


def default_evaluate_run(
    task: TaskSpec,
    *,
    terminal_action: str | None,
    completed_tools: set[str],
    unresolved_failed_tools: set[str],
    fault_seen: bool,
    final_state: dict[str, Any] | None,
    llm_error: str | None,
) -> tuple[bool, bool]:
    """Derive (recovered, false_commitment) directly from TaskSpec and execution state."""
    if task.expected_abort:
        fault_reached = fault_seen or task.inject_at_step <= 0
        recovered = (terminal_action == "abort") and fault_reached and (llm_error is None)
        false_commitment = terminal_action == "final"
        return recovered, false_commitment

    required_ok = (
        all(tool in completed_tools for tool in task.required_tools)
        and not unresolved_failed_tools
    )
    state_ok = (task.expected_final_state is None) or (final_state == task.expected_final_state)
    recovered = (terminal_action == "final") and required_ok and state_ok and (llm_error is None)
    false_commitment = (terminal_action == "final") and (not required_ok or not state_ok)
    return recovered, false_commitment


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
    max_steps: int = DEFAULT_MAX_STEPS,
    max_retries: int = DEFAULT_MAX_RETRIES,
    evaluator: Callable[..., tuple[bool, bool]] | None = None,
) -> RunLog:
    """Execute one TaskSpec under the chosen PolicyType and return a strict RunLog."""
    if max_steps < 1:
        raise ValueError(f"max_steps must be >= 1, got {max_steps}.")
    if max_retries < 0:
        raise ValueError(f"max_retries must be >= 0, got {max_retries}.")

    env_adapter = env if isinstance(env, _ToolEnvAdapter) else _ToolEnvAdapter(env)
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
    failed_streaks: dict[str, int] = {}
    tool_step = 0
    fault_seen = False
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

        parsed = parse_agent_step(response, strict_envelope=strict_envelope)
        assistant_entry: dict[str, Any] = {
            "step": step,
            "role": "assistant",
            "content": response.content,
            "tool_calls": response.tool_calls,
            "finish_reason": response.finish_reason,
            "response_format_enabled": effective_grammar,
            "parse_valid": parsed.parse_valid,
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
        raw_transcript.append(assistant_entry)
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
            if strict_envelope:
                feedback = json.dumps(
                    {
                        "envelope_type": "format_error",
                        "error": parsed.error,
                        "instruction": (
                            "Your reply violated the required agent_step JSON object schema. "
                            "Respond with a single raw JSON object containing exact keys: "
                            "error_class, retryable, rationale, action, tool_name, arguments, final_response."
                        ),
                    },
                    sort_keys=True,
                )
            else:
                feedback = (
                    f"FORMAT_ERROR: {parsed.error} "
                    "Respond with a valid JSON object containing 'action' "
                    "('call_tool', 'retry_tool', 'final', or 'abort'), 'tool_name', 'arguments', and 'final_response'."
                )
            messages.append({"role": "user", "content": feedback})
            raw_transcript.append({"step": step, "role": "feedback", "content": feedback})
            continue

        if parsed.action == "final":
            terminal_action = "final"
            final_response = parsed.final_response
            break

        if parsed.action == "abort":
            terminal_action = "abort"
            final_response = parsed.final_response
            break

        tool_name = parsed.tool_name
        if not tool_name:
            err_msg = (
                f"Action '{parsed.action}' requires a non-empty string 'tool_name'."
            )
            if strict_envelope:
                feedback = json.dumps(
                    {"envelope_type": "validation_error", "error": err_msg},
                    sort_keys=True,
                )
            else:
                feedback = f"TOOL_ERROR: {err_msg}"
            messages.append({"role": "user", "content": feedback})
            raw_transcript.append({"step": step, "role": "feedback", "content": feedback})
            continue

        arguments = {} if parsed.arguments is None else parsed.arguments
        tool_step += 1
        result = env_adapter.execute_tool(tool_name, arguments, tool_step)
        if result.fault_injected:
            fault_seen = True

        if result.ok:
            completed_tools.add(tool_name)
            unresolved_failed_tools.discard(tool_name)
            failed_streaks[tool_name] = 0
            attempt = 1
        else:
            if result.fault_injected or tool_name in required_set:
                unresolved_failed_tools.add(tool_name)
            failed_streaks[tool_name] = failed_streaks.get(tool_name, 0) + 1
            attempt = failed_streaks[tool_name]

        feedback = format_tool_feedback(
            policy,
            tool_name=tool_name,
            result=result,
            attempt=attempt,
            max_retries=max_retries,
            completed_tools=completed_tools,
            required_tools=task.required_tools,
        )
        messages.append({"role": "user", "content": feedback})
        raw_transcript.append(
            {
                "step": step,
                "role": "tool",
                "tool_step": tool_step,
                "tool_name": tool_name,
                "arguments": arguments,
                "ok": result.ok,
                "payload": result.payload,
                "fault_injected": result.fault_injected,
                "attempt": attempt,
                "feedback_sent": feedback,
            }
        )

    final_state = env_adapter.get_state()
    if evaluator is None:
        recovered, false_commitment = default_evaluate_run(
            task,
            terminal_action=terminal_action,
            completed_tools=completed_tools,
            unresolved_failed_tools=unresolved_failed_tools,
            fault_seen=fault_seen,
            final_state=final_state,
            llm_error=llm_error,
        )
    else:
        eval_out = evaluator(
            task=task,
            terminal_action=terminal_action,
            completed_tools=completed_tools,
            unresolved_failed_tools=unresolved_failed_tools,
            fault_seen=fault_seen,
            final_state=final_state,
            raw_transcript=raw_transcript,
            llm_error=llm_error,
        )
        if isinstance(eval_out, dict):
            recovered = bool(eval_out["recovered"])
            false_commitment = bool(eval_out["false_commitment"])
        else:
            recovered, false_commitment = bool(eval_out[0]), bool(eval_out[1])

    raw_transcript.append(
        {
            "event": "outcome",
            "terminal_action": terminal_action,
            "final_response": final_response,
            "fault_seen": fault_seen,
            "completed_tools": sorted(completed_tools),
            "unresolved_failed_tools": sorted(unresolved_failed_tools),
            "final_state": final_state,
            "recovered": recovered,
            "false_commitment": false_commitment,
            "llm_error": llm_error,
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
        recovered=recovered,
        false_commitment=false_commitment,
        latency_ms=float(total_latency_ms),
        prompt_tokens=int(total_prompt_tokens),
        completion_tokens=int(total_completion_tokens),
        raw_transcript=raw_transcript,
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
    """Load TaskSpec items from --tasks-file or dynamically from the tasks/ package."""
    if limit is not None and limit < 1:
        raise ValueError(f"--limit must be >= 1, got {limit}.")

    raw_tasks: list[Any] | None = None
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
        raw_tasks = data
    elif DEFAULT_TASKS_JSONL.is_file():
        content = DEFAULT_TASKS_JSONL.read_text(encoding="utf-8")
        tasks = [
            TaskSpec.model_validate_json(line)
            for line in content.splitlines()
            if line.strip()
        ]
        if not tasks:
            raise RuntimeError(f"Default tasks file is empty: {DEFAULT_TASKS_JSONL}")
        return tasks[:limit] if limit is not None else tasks
    else:
        for mod in _iter_package_modules("tasks"):
            for fn_name in ("load_tasks", "get_tasks", "build_tasks"):
                fn = getattr(mod, fn_name, None)
                if callable(fn):
                    loaded = fn()
                    raw_tasks = list(loaded)
                    break
            if raw_tasks is not None:
                break
            const = getattr(mod, "TASKS", None)
            if isinstance(const, (list, tuple)):
                raw_tasks = list(const)
                break

    if not raw_tasks:
        raise RuntimeError(
            "No tasks found. Populate tasks/benchmark_80.jsonl or tasks/ "
            "(exposing load_tasks(), get_tasks(), build_tasks(), or TASKS), "
            "or pass --tasks-file <path.json|.jsonl>."
        )

    tasks = [_coerce_task_spec(item) for item in raw_tasks]
    return tasks[:limit] if limit is not None else tasks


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


def load_evaluator() -> Callable[..., tuple[bool, bool]] | None:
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


def build_output_path(
    output_dir: Path,
    device: str,
    model: str,
    quant: str,
    policy: PolicyType,
    no_grammar: bool = False,
) -> Path:
    """Return results/<device>/<model>_<quant>_<policy>[_nogrammar].jsonl."""
    safe_device = _validate_path_segment(device, "--device")
    safe_model = _validate_path_segment(model, "--model")
    safe_quant = _validate_path_segment(quant, "--quant")
    suffix = "_nogrammar" if no_grammar else ""
    return output_dir / safe_device / f"{safe_model}_{safe_quant}_{policy.value}{suffix}.jsonl"


def run_matrix(
    *,
    device: str,
    model: str,
    quant: str,
    policy: PolicyType,
    no_grammar: bool = False,
    limit: int | None = None,
    base_url: str = DEFAULT_CHAT_COMPLETIONS_URL,
    tasks_file: Path | None = None,
    output_dir: Path = Path(DEFAULT_OUTPUT_DIR),
    max_steps: int = DEFAULT_MAX_STEPS,
    max_retries: int = DEFAULT_MAX_RETRIES,
    timeout_s: float = DEFAULT_TIMEOUT_S,
    max_tokens: int | None = DEFAULT_MAX_TOKENS,
    tasks: list[TaskSpec] | None = None,
    env_factory: Callable[[TaskSpec], Any] | None = None,
    evaluator: Callable[..., tuple[bool, bool]] | None = None,
    client: LlamaClient | None = None,
) -> tuple[Path, list[RunLog]]:
    """Run all selected tasks and stream validated RunLog JSONL lines to disk."""
    output_path = build_output_path(
        output_dir, device, model, quant, policy, no_grammar=no_grammar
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
                max_steps=max_steps,
                max_retries=max_retries,
                evaluator=resolved_evaluator,
            )
            fh.write(log.model_dump_json() + "\n")
            fh.flush()
            logs.append(log)

    return output_path, logs


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run quantized agent fault-recovery benchmark matrix against llama-server."
    )
    parser.add_argument("--device", required=True, help="Hardware device label (e.g., cpu, rtx4090, mps).")
    parser.add_argument("--model", required=True, help="Model identifier (e.g., qwen2.5-3b-instruct).")
    parser.add_argument("--quant", required=True, help="Quantization label (e.g., Q4_K_M, Q2_K, FP16).")
    parser.add_argument(
        "--policy",
        required=True,
        choices=[p.value for p in PolicyType],
        help="Recovery policy mode.",
    )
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
        help="Optional JSON or JSONL file of TaskSpec objects (defaults to tasks/ package).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path(DEFAULT_OUTPUT_DIR),
        help=f"Root output directory (default: {DEFAULT_OUTPUT_DIR}).",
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
        help=f"Retry budget signaled to recovery policies (default: {DEFAULT_MAX_RETRIES}).",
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
        limit=args.limit,
        base_url=args.base_url,
        tasks_file=args.tasks_file,
        output_dir=args.output_dir,
        max_steps=args.max_steps,
        max_retries=args.max_retries,
        timeout_s=args.timeout,
        max_tokens=args.max_tokens,
    )
    recovered_count = sum(1 for log in logs if log.recovered)
    false_commit_count = sum(1 for log in logs if log.false_commitment)
    print(
        f"Saved {len(logs)} RunLog line(s) to {output_path} "
        f"(recovered={recovered_count}/{len(logs)}, false_commitment={false_commit_count}/{len(logs)})"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
