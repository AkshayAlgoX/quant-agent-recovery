"""Fault injection wrapper around ToolEnvironment."""

from __future__ import annotations

from typing import Any

from env.tools import ToolEnvironment
from schema.contracts import FaultType, PolicyType, TaskSpec, ToolResult

_FAULT_RETRYABLE: dict[FaultType, bool] = {
    FaultType.TRANSIENT_TIMEOUT: True,
    FaultType.MALFORMED_JSON: True,
    FaultType.SCHEMA_MISMATCH: True,
    FaultType.PERMANENT_404: False,
}

_RAW_ERROR_MESSAGES: dict[FaultType, str] = {
    FaultType.TRANSIENT_TIMEOUT: (
        "Error: Request timed out after 30s while contacting upstream service."
    ),
    FaultType.MALFORMED_JSON: (
        "Error: Failed to parse response payload as valid JSON "
        "(unexpected token at position 14)."
    ),
    FaultType.SCHEMA_MISMATCH: (
        "Error: Response schema validation failed: missing required field 'id'."
    ),
    FaultType.PERMANENT_404: (
        "Error: 404 Not Found: The requested resource does not exist."
    ),
}


def _is_strict_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


class FaultInjector:
    """Wraps a ToolEnvironment and injects the task's fault at exact inject_at_step."""

    def __init__(
        self,
        env: ToolEnvironment,
        task: TaskSpec,
        policy: PolicyType,
        max_retries: int = 2,
    ) -> None:
        if not isinstance(policy, PolicyType):
            raise ValueError(f"Unsupported policy: {policy!r}. Expected a PolicyType enum.")
        if not isinstance(task.fault_type, FaultType):
            raise ValueError(
                f"Unsupported fault_type: {task.fault_type!r}. Expected a FaultType enum."
            )
        if not _is_strict_int(task.inject_at_step) or task.inject_at_step < 1:
            raise ValueError(
                f"inject_at_step must be a positive 1-indexed integer, got {task.inject_at_step!r}."
            )
        if not _is_strict_int(max_retries) or max_retries < 0:
            raise ValueError(f"max_retries must be a non-negative integer, got {max_retries!r}.")

        self._env = env
        self._task = task
        self._policy = policy
        self._max_retries = max_retries
        self._step_count = 0
        self._fault_injected = False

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

    def reset(self) -> dict[str, Any]:
        """Reset step counters and the wrapped environment state."""
        self._step_count = 0
        self._fault_injected = False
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

    def call_tool(self, name: str, args: dict[str, Any] | None = None) -> ToolResult:
        """Intercept the exact inject_at_step call (1-indexed); otherwise delegate to env."""
        self._step_count += 1
        if self._step_count == self._task.inject_at_step:
            self._fault_injected = True
            return self._build_fault_result()
        return self._env.call_tool(name, {} if args is None else args)

    def _build_fault_result(self) -> ToolResult:
        fault_type = self._task.fault_type
        if self._policy in (PolicyType.raw_error, PolicyType.prompt_retry):
            payload: str | dict[str, Any] = _RAW_ERROR_MESSAGES[fault_type]
        else:
            retryable = _FAULT_RETRYABLE[fault_type]
            retries_left = self._max_retries if retryable else 0
            payload = {
                "status": "ERROR",
                "type": fault_type.value,
                "retryable": retryable,
                "retries_left": retries_left,
            }
        return ToolResult(ok=False, payload=payload, fault_injected=True)
