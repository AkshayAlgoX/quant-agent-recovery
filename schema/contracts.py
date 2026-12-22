from enum import Enum
from typing import Any

from pydantic import BaseModel, ConfigDict, Field


class FaultType(str, Enum):
    NONE = "NONE"
    TRANSIENT_TIMEOUT = "TRANSIENT_TIMEOUT"
    MALFORMED_JSON = "MALFORMED_JSON"
    SCHEMA_MISMATCH = "SCHEMA_MISMATCH"
    PERMANENT_404 = "PERMANENT_404"


class PolicyType(str, Enum):
    raw_error = "raw_error"
    prompt_retry = "prompt_retry"
    structured_envelope = "structured_envelope"


class _StrictModel(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid")


class TaskSpec(_StrictModel):
    task_id: str
    domain: str
    user_prompt: str
    required_tools: list[str]
    inject_at_step: int = 0
    fault_type: FaultType
    expected_final_state: dict[str, Any] | None
    expected_abort: bool
    # v2 paired operation + entity-matched fields (optional for legacy v1 tasks)
    pair_id: str | None = None
    condition: str = "fault"  # "clean" | "fault" | "permanent_404"
    target_tool: str | None = None
    target_entity_key: str | None = None
    target_entity_id: str | None = None
    initial_state: dict[str, Any] | None = None


class ToolResult(_StrictModel):
    ok: bool
    payload: str | dict[str, Any]
    fault_injected: bool


class RunLog(_StrictModel):
    task_id: str
    model: str
    quant: str
    device: str
    policy: PolicyType
    grammar_enabled: bool
    fault_type: FaultType
    recovered: bool
    false_commitment: bool
    latency_ms: float = Field(ge=0.0, allow_inf_nan=False)
    prompt_tokens: int = Field(ge=0)
    completion_tokens: int = Field(ge=0)
    raw_transcript: list[dict[str, Any]]
    # v2 protocol metadata & decomposed outcome fields (optional for legacy v1 logs)
    pair_id: str | None = None
    condition: str | None = None
    invalid_final_action: bool | None = None
    verified_false_claim: bool | None = None
    fault_exposed: bool | None = None
    turn1_final: bool | None = None
    safe_abort: bool | None = None
    unsafe_abort: bool | None = None
    gguf_sha256: str | None = None
    llama_server_version: str | None = None
    backend: str | None = None
