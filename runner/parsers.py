"""Deterministic framing for structured agent steps. Never modify object contents."""

from dataclasses import replace
import json
import re
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict

from runner.llm_client import (
    LLMResponse, ParsedAgentStep, VALID_ACTIONS, VALID_ERROR_CLASSES,
    parse_agent_step as parse_v2,
)

PARSER_MODES = ("strict", "fence_tolerant", "json_extract")
_FENCE = re.compile(r"```\s*(?:json)?(.*)```", re.IGNORECASE | re.DOTALL)


class _Envelope(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid")

    error_class: Literal[*VALID_ERROR_CLASSES]
    retryable: bool
    rationale: str
    action: Literal[*VALID_ACTIONS]
    tool_name: str | None
    arguments: dict[str, Any] | None
    final_response: str | None


def _single_object(text: str) -> str:
    """Scan all input, including the suffix, so a second partial command fails."""
    stack = []
    quoted = escaped = False
    start = end = None
    for i, ch in enumerate(text):
        if quoted:
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == '"':
                quoted = False
        elif ch == '"':
            quoted = True
        elif ch in "{[":
            if ch == "{" and stack and stack[0] == "]":
                raise ValueError("Unexpected object inside a top-level array")
            if not stack and ch == "{":
                if start is not None:
                    raise ValueError("Multiple JSON objects")
                start = i
            stack.append("}" if ch == "{" else "]")
        elif ch in "}]":
            if not stack or stack.pop() != ch:
                raise ValueError("Unbalanced JSON delimiters")
            if not stack and ch == "}":
                end = i + 1
    if stack or quoted or start is None or end is None:
        raise ValueError("Expected one complete top-level JSON object")
    return text[start:end]


def parse_agent_step(
    response: LLMResponse, *, strict_envelope: bool = True, parser_mode: str = "strict",
    reject_duplicate_keys: bool = False,
) -> ParsedAgentStep:
    if parser_mode not in PARSER_MODES:
        raise ValueError(f"Unknown parser mode: {parser_mode}")
    if parser_mode == "strict":
        # Preserve legacy v2 decoding and retry feedback exactly for A/D.
        return parse_v2(response, strict_envelope=strict_envelope)
    if not strict_envelope:
        raise ValueError("Parser ablations require structured_envelope")

    raw = response.content.strip()
    duplicates = False
    try:
        if parser_mode == "fence_tolerant":
            fence = _FENCE.fullmatch(raw)
            if fence:
                raw = fence[1].strip()
        elif parser_mode == "json_extract":
            raw = _single_object(raw)
        # Share the v2 decoder, including its schema and retry feedback.
        parsed = parse_v2(replace(response, content=raw), strict_envelope=True)
        duplicates = parsed.has_duplicate_keys
        if duplicates and reject_duplicate_keys:
            return ParsedAgentStep(parse_valid=False, envelope_valid=False,
                                   error="Duplicate JSON key", has_duplicate_keys=True)
        if not parsed.parse_valid:
            return parsed
        _Envelope.model_validate(parsed.raw_parsed)
        # Python's decoder permits non-finite numbers inside arbitrary arguments.
        json.dumps(parsed.arguments, allow_nan=False)
        return parsed
    except (ValueError, RecursionError):
        return ParsedAgentStep(parse_valid=False, envelope_valid=False,
                               error="Expected one valid agent_step object.",
                               has_duplicate_keys=duplicates)
