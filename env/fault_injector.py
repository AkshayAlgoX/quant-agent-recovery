"""Operation + entity-matched fault injection wrapper around ToolEnvironment.

v2 protocol guarantees:
- Intercepts strictly on the first valid call matching (target_tool, target_entity_id),
  never by step number (eliminating step drift).
- Never exposes privileged oracle fields (fault_type, retryable, pending_required_tools)
  to the model; returns only realistic API error text plus the purely mechanical
  remaining retry budget, identical across grammar-on and grammar-off runs.
"""

from __future__ import annotations

from typing import Any

from env.tools import TOOL_SCHEMAS, ToolEnvironment
from schema.contracts import FaultType, PolicyType, TaskSpec, ToolResult

_API_ERROR_MESSAGES: dict[FaultType, str] = {
    FaultType.TRANSIENT_TIMEOUT: (
        "HTTP 504 Gateway Timeout: Upstream service did not respond within 30s."
    ),
    FaultType.MALFORMED_JSON: (
        "HTTP 502 Bad Gateway: Upstream response body could not be parsed as valid JSON "
        "(unexpected token at offset 14)."
    ),
    FaultType.SCHEMA_MISMATCH: (
        "HTTP 502 Bad Gateway: Upstream response payload failed validation "
        "(missing required field 'data')."
    ),
    FaultType.PERMANENT_404: (
        "HTTP 404 Not Found: The requested resource does not exist."
    ),
}


def _is_strict_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _matches_json_type(value: Any, expected: str | list[str]) -> bool:
    allowed = expected if isinstance(expected, list) else [expected]
    for typ in allowed:
        if typ == "null" and value is None:
            return True
        if typ == "string" and isinstance(value, str):
            return True
        if typ == "boolean" and isinstance(value, bool):
            return True
        if typ == "integer" and _is_strict_int(value):
            return True
        if typ == "number" and isinstance(value, (int, float)) and not isinstance(value, bool):
            return True
        if typ == "array" and isinstance(value, list):
            return True
        if typ == "object" and isinstance(value, dict):
            return True
    return False


def _matches_tool_schema(tool_name: str, args: dict[str, Any]) -> bool:
    schema_entry = TOOL_SCHEMAS.get(tool_name)
    if schema_entry is None or not isinstance(args, dict):
        return False
    params = schema_entry["function"]["parameters"]
    properties: dict[str, Any] = params.get("properties", {})
    required = set(params.get("required", []))
    if not required.issubset(args.keys()):
        return False
    if params.get("additionalProperties") is False and not set(args.keys()).issubset(properties):
        return False
    for key, value in args.items():
        prop = properties.get(key)
        if prop is None:
            continue
        if "type" in prop and not _matches_json_type(value, prop["type"]):
            return False
        if "enum" in prop and value not in prop["enum"]:
            return False
        if "minimum" in prop and _is_strict_int(value) and value < prop["minimum"]:
            return False
    return True


def matches_target_entity(task: TaskSpec, tool_name: str, args: Any) -> bool:
    """Return True if (tool_name, args) targets the task's (target_tool, target_entity_id)."""
    if not task.target_tool or tool_name != task.target_tool:
        return False
    if not isinstance(args, dict):
        return False
    if task.target_entity_id is None:
        return False
    if task.target_entity_key is not None:
        return args.get(task.target_entity_key) == task.target_entity_id
    return task.target_entity_id in args.values()


class FaultInjector:
    """Wraps ToolEnvironment and injects on the first valid (target_tool, target_entity_id) call."""

    def __init__(
        self,
        env: ToolEnvironment,
        task: TaskSpec,
        policy: PolicyType = PolicyType.structured_envelope,
        max_retries: int = 3,
    ) -> None:
        if not isinstance(policy, PolicyType):
            raise ValueError(f"Unsupported policy: {policy!r}. Expected a PolicyType enum.")
        if not isinstance(task.fault_type, FaultType):
            raise ValueError(
                f"Unsupported fault_type: {task.fault_type!r}. Expected a FaultType enum."
            )
        if not _is_strict_int(max_retries) or max_retries < 0:
            raise ValueError(f"max_retries must be a non-negative integer, got {max_retries!r}.")

        is_clean = task.fault_type is FaultType.NONE or task.condition == "clean"
        if not is_clean:
            if not isinstance(task.target_tool, str) or not task.target_tool.strip():
                raise ValueError(
                    "Fault-injected tasks must specify a non-empty target_tool "
                    "(step-based inject_at_step interception has been removed in v2)."
                )
            if not isinstance(task.target_entity_id, str) or not task.target_entity_id.strip():
                raise ValueError(
                    "Fault-injected tasks must specify a non-empty target_entity_id."
                )

        self._env = env
        self._task = task
        self._policy = policy
        self._max_retries = max_retries
        self._step_count = 0
        self._fault_injected = False
        self._consecutive_failures = 0

    @property
    def env(self) -> ToolEnvironment:
        return self._env

    @property
    def task(self) -> TaskSpec:
        return self._task

    @property
    def policy(self) -> PolicyType:
        return self._policy

    @property
    def max_retries(self) -> int:
        return self._max_retries

    @property
    def step_count(self) -> int:
        return self._step_count

    @property
    def fault_injected(self) -> bool:
        return self._fault_injected

    @property
    def retries_remaining(self) -> int:
        if self._consecutive_failures == 0:
            return self._max_retries
        retries_used = self._consecutive_failures - 1
        return max(0, self._max_retries - retries_used)

    def reset(self) -> dict[str, Any]:
        """Reset counters and the wrapped environment state."""
        self._step_count = 0
        self._fault_injected = False
        self._consecutive_failures = 0
        return self._env.reset()

    def get_state(self) -> dict[str, Any]:
        """Return a deep copy of the wrapped environment state."""
        return self._env.get_state()

    def list_tools(self, domain: str | None = None) -> list[str]:
        """Return sorted tool names from the wrapped environment."""
        return self._env.list_tools(domain)

    def get_tool_schemas(self, domain: str | None = None) -> list[dict[str, Any]]:
        """Return tool schemas from the wrapped environment."""
        return self._env.get_tool_schemas(domain)

    def _is_valid_injection_call(self, name: str, args: dict[str, Any]) -> bool:
        if not _matches_tool_schema(name, args):
            return False
        probe = ToolEnvironment()
        probe._state = self._env.get_state()
        probe_result = probe.call_tool(name, args)
        if self._task.fault_type is FaultType.PERMANENT_404:
            # For missing-resource 404 tasks, the call must be schema-valid and hit a genuine not-found.
            return (
                not probe_result.ok
                and isinstance(probe_result.payload, str)
                and "not found" in probe_result.payload.lower()
            )
        return probe_result.ok

    def _record_failure_and_remaining(self) -> int:
        self._consecutive_failures += 1
        retries_used = self._consecutive_failures - 1
        return max(0, self._max_retries - retries_used)

    def call_tool(self, name: str, args: dict[str, Any] | None = None) -> ToolResult:
        """Intercept the first valid call matching (target_tool, target_entity_id); else delegate."""
        self._step_count += 1
        resolved_args = {} if args is None else args
        is_clean = self._task.fault_type is FaultType.NONE or self._task.condition == "clean"

        if (
            not is_clean
            and not self._fault_injected
            and matches_target_entity(self._task, name, resolved_args)
            and self._is_valid_injection_call(name, resolved_args)
        ):
            self._fault_injected = True
            remaining = self._record_failure_and_remaining()
            api_error = _API_ERROR_MESSAGES[self._task.fault_type]
            return ToolResult(
                ok=False,
                payload=f"{api_error} (retries_remaining={remaining})",
                fault_injected=True,
            )

        result = self._env.call_tool(name, resolved_args)
        if result.ok:
            self._consecutive_failures = 0
            return result

        remaining = self._record_failure_and_remaining()
        msg = result.payload if isinstance(result.payload, str) else str(result.payload)
        return ToolResult(
            ok=False,
            payload=f"{msg} (retries_remaining={remaining})",
            fault_injected=False,
        )
