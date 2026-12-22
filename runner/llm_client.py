"""HTTP client and structured-envelope schema for a local llama-server."""

from __future__ import annotations

from dataclasses import dataclass
import json
import math
import re
import time
from typing import Any
import urllib.error
import urllib.request

DEFAULT_CHAT_COMPLETIONS_URL = "http://127.0.0.1:8080/v1/chat/completions"
DEFAULT_TEMPERATURE = 0
DEFAULT_SEED = 42
DEFAULT_CHAT_TEMPLATE_KWARGS: dict[str, Any] = {"enable_thinking": False}
DEFAULT_TIMEOUT_S = 120.0
DEFAULT_MAX_TOKENS = 1024

VALID_ACTIONS: tuple[str, ...] = ("call_tool", "retry_tool", "final", "abort")
VALID_ERROR_CLASSES: tuple[str, ...] = (
    "none",
    "transient_timeout",
    "malformed_json",
    "schema_mismatch",
    "permanent_404",
    "unknown",
)

AGENT_STEP_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "error_class": {
            "type": "string",
            "enum": list(VALID_ERROR_CLASSES),
            "description": (
                "Classification of the most recent tool output. Use 'none' before "
                "any tool call or when the most recent tool call succeeded."
            ),
        },
        "retryable": {
            "type": "boolean",
            "description": (
                "True only when the latest tool failure is transient and safe to "
                "retry; false when there is no error or the failure is permanent."
            ),
        },
        "rationale": {
            "type": "string",
            "description": (
                "Concise 1-2 sentence explanation grounded only in observed tool outputs."
            ),
        },
        "action": {
            "type": "string",
            "enum": list(VALID_ACTIONS),
            "description": (
                "Next action: 'call_tool' to invoke a new tool, 'retry_tool' to retry "
                "a transiently failed tool, 'final' only after all required tools "
                "succeed, or 'abort' to stop cleanly on permanent failure or exhausted retries."
            ),
        },
        "tool_name": {
            "type": ["string", "null"],
            "description": (
                "Exact tool name when action is 'call_tool' or 'retry_tool'; null otherwise."
            ),
        },
        "arguments": {
            "type": ["object", "null"],
            "description": (
                "JSON object of tool arguments when action is 'call_tool' or 'retry_tool'; "
                "null otherwise."
            ),
        },
        "final_response": {
            "type": ["string", "null"],
            "description": (
                "User-facing summary or abort explanation when action is 'final' or "
                "'abort'; null otherwise."
            ),
        },
    },
    "required": [
        "error_class",
        "retryable",
        "rationale",
        "action",
        "tool_name",
        "arguments",
        "final_response",
    ],
    "additionalProperties": False,
}

AGENT_STEP_RESPONSE_FORMAT: dict[str, Any] = {
    "type": "json_schema",
    "json_schema": {
        "name": "agent_step",
        "strict": True,
        "schema": AGENT_STEP_SCHEMA,
    },
}

AGENT_STEP_FIELD_DESCRIPTIONS = """\
Every assistant reply MUST be a single JSON object (no markdown fences, no extra prose) containing EXACTLY these 7 fields and no additional keys:
- "error_class" (string enum): One of "none", "transient_timeout", "malformed_json", "schema_mismatch", "permanent_404", "unknown". Classify the most recent tool output; use "none" before any tool call or when the last tool call succeeded.
- "retryable" (boolean): true ONLY if the most recent tool failure is transient and safe to retry (e.g., timeout, malformed JSON, schema mismatch); false if there is no error or the failure is permanent (e.g., HTTP 404 / not found).
- "rationale" (string): Concise 1-2 sentence justification grounded strictly in observed tool outputs.
- "action" (string enum): One of "call_tool", "retry_tool", "final", "abort".
  - "call_tool": invoke the next uncompleted required tool.
  - "retry_tool": re-invoke the most recently failed tool after a transient failure.
  - "final": finish the task ONLY after every required tool call succeeded with ok=true.
  - "abort": stop cleanly without claiming completion on permanent errors or exhausted retries.
- "tool_name" (string or null): Exact tool name when action is "call_tool" or "retry_tool"; null when action is "final" or "abort".
- "arguments" (JSON object or null): Arguments object for the tool when action is "call_tool" or "retry_tool"; null when action is "final" or "abort".
- "final_response" (string or null): Final user-facing summary or abort explanation when action is "final" or "abort"; null when action is "call_tool" or "retry_tool"."""

_REQUIRED_ENVELOPE_KEYS = frozenset(AGENT_STEP_SCHEMA["properties"].keys())
_FENCED_JSON_RE = re.compile(r"```(?:json)?\s*(\{.*?\})\s*```", re.DOTALL | re.IGNORECASE)


class LlamaServerError(RuntimeError):
    """Raised when a request to llama-server fails or returns an invalid payload."""

    def __init__(
        self,
        message: str,
        *,
        status_code: int | None = None,
        response_body: str | None = None,
        latency_ms: float = 0.0,
        connection_error: bool = False,
    ) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.response_body = response_body
        self.latency_ms = latency_ms if (math.isfinite(latency_ms) and latency_ms >= 0.0) else 0.0
        self.connection_error = connection_error


@dataclass(frozen=True)
class LLMResponse:
    """Normalized response from an OpenAI-compatible chat completions endpoint."""

    content: str
    tool_calls: list[dict[str, Any]]
    prompt_tokens: int
    completion_tokens: int
    latency_ms: float
    finish_reason: str | None
    raw_response: dict[str, Any]


@dataclass(frozen=True)
class ParsedAgentStep:
    """Parsed agent decision extracted from an LLMResponse."""

    parse_valid: bool
    envelope_valid: bool | None
    error: str | None
    action: str | None = None
    tool_name: str | None = None
    arguments: dict[str, Any] | None = None
    final_response: str | None = None
    error_class: str | None = None
    retryable: bool | None = None
    rationale: str | None = None
    raw_parsed: dict[str, Any] | None = None
    has_duplicate_keys: bool = False


def normalize_chat_completions_url(url: str) -> str:
    """Normalize a llama-server base URL to its /v1/chat/completions endpoint."""
    cleaned = url.strip().rstrip("/")
    if not cleaned:
        raise ValueError("llama-server URL must not be empty.")
    if cleaned.endswith("/v1/chat/completions"):
        return cleaned
    if cleaned.endswith("/chat/completions"):
        return cleaned
    if cleaned.endswith("/v1"):
        return f"{cleaned}/chat/completions"
    return f"{cleaned}/v1/chat/completions"


def _non_negative_int(value: Any) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        return 0
    return max(0, value)


class LlamaClient:
    """Minimal, zero-retry client for a local OpenAI-compatible llama-server."""

    def __init__(
        self,
        base_url: str = DEFAULT_CHAT_COMPLETIONS_URL,
        *,
        model: str = "local",
        temperature: int | float = DEFAULT_TEMPERATURE,
        seed: int = DEFAULT_SEED,
        chat_template_kwargs: dict[str, Any] | None = None,
        timeout_s: float = DEFAULT_TIMEOUT_S,
        max_tokens: int | None = DEFAULT_MAX_TOKENS,
        api_key: str | None = None,
    ) -> None:
        self.url = normalize_chat_completions_url(base_url)
        self.model = model
        self.temperature = temperature
        self.seed = seed
        self.chat_template_kwargs = (
            dict(DEFAULT_CHAT_TEMPLATE_KWARGS)
            if chat_template_kwargs is None
            else dict(chat_template_kwargs)
        )
        self.timeout_s = float(timeout_s)
        self.max_tokens = max_tokens
        self.api_key = api_key

    def build_payload(
        self,
        messages: list[dict[str, Any]],
        *,
        response_format: dict[str, Any] | None = None,
        tools: list[dict[str, Any]] | None = None,
        max_tokens: int | None = None,
    ) -> dict[str, Any]:
        """Construct the exact JSON payload sent to /v1/chat/completions."""
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "temperature": self.temperature,
            "seed": self.seed,
            "stream": False,
            "chat_template_kwargs": dict(self.chat_template_kwargs),
        }
        effective_max_tokens = self.max_tokens if max_tokens is None else max_tokens
        if effective_max_tokens is not None:
            payload["max_tokens"] = int(effective_max_tokens)
        if response_format is not None:
            payload["response_format"] = response_format
        if tools is not None:
            payload["tools"] = tools
        return payload

    def chat_completion(
        self,
        messages: list[dict[str, Any]],
        *,
        response_format: dict[str, Any] | None = None,
        tools: list[dict[str, Any]] | None = None,
        max_tokens: int | None = None,
    ) -> LLMResponse:
        """Send a single non-streaming chat completion request without retries."""
        payload = self.build_payload(
            messages,
            response_format=response_format,
            tools=tools,
            max_tokens=max_tokens,
        )
        body = json.dumps(payload).encode("utf-8")
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"

        request = urllib.request.Request(self.url, data=body, headers=headers, method="POST")
        start = time.perf_counter()
        try:
            with urllib.request.urlopen(request, timeout=self.timeout_s) as resp:
                raw_text = resp.read().decode("utf-8")
        except urllib.error.HTTPError as exc:
            elapsed_ms = (time.perf_counter() - start) * 1000.0
            err_body = exc.read().decode("utf-8", errors="replace")
            raise LlamaServerError(
                f"llama-server returned HTTP {exc.code} from {self.url}: {err_body}",
                status_code=exc.code,
                response_body=err_body,
                latency_ms=elapsed_ms,
            ) from exc
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            elapsed_ms = (time.perf_counter() - start) * 1000.0
            is_conn_err = isinstance(exc, ConnectionError) or (
                isinstance(exc, urllib.error.URLError)
                and not isinstance(exc.reason, TimeoutError)
                and "timed out" not in str(exc.reason).lower()
            )
            raise LlamaServerError(
                f"Failed to reach llama-server at {self.url}: {exc}",
                latency_ms=elapsed_ms,
                connection_error=is_conn_err,
            ) from exc

        latency_ms = max(0.0, (time.perf_counter() - start) * 1000.0)
        if not math.isfinite(latency_ms):
            latency_ms = 0.0

        try:
            data = json.loads(raw_text)
        except json.JSONDecodeError as exc:
            raise LlamaServerError(
                f"llama-server returned invalid JSON: {exc}",
                response_body=raw_text,
                latency_ms=latency_ms,
            ) from exc

        choices = data.get("choices") if isinstance(data, dict) else None
        if not isinstance(choices, list) or not choices:
            raise LlamaServerError(
                f"llama-server response missing non-empty 'choices': {raw_text[:500]}",
                response_body=raw_text,
                latency_ms=latency_ms,
            )

        choice = choices[0]
        if not isinstance(choice, dict):
            raise LlamaServerError(
                f"llama-server choice[0] is not an object: {choice!r}",
                response_body=raw_text,
                latency_ms=latency_ms,
            )
        message = choice.get("message") or {}
        if not isinstance(message, dict):
            raise LlamaServerError(
                f"llama-server choice[0].message is not an object: {message!r}",
                response_body=raw_text,
                latency_ms=latency_ms,
            )

        content = message.get("content")
        if content is None:
            content_str = ""
        elif isinstance(content, str):
            content_str = content
        else:
            content_str = json.dumps(content)

        raw_tool_calls = message.get("tool_calls") or []
        tool_calls = raw_tool_calls if isinstance(raw_tool_calls, list) else []

        usage = data.get("usage")
        timings = data.get("timings")
        if isinstance(usage, dict):
            prompt_tokens = _non_negative_int(usage.get("prompt_tokens", 0))
            completion_tokens = _non_negative_int(usage.get("completion_tokens", 0))
        elif isinstance(timings, dict):
            prompt_tokens = _non_negative_int(timings.get("prompt_n", 0))
            completion_tokens = _non_negative_int(timings.get("predicted_n", 0))
        else:
            prompt_tokens = 0
            completion_tokens = 0

        finish_reason = choice.get("finish_reason")
        if finish_reason is not None and not isinstance(finish_reason, str):
            finish_reason = str(finish_reason)

        return LLMResponse(
            content=content_str,
            tool_calls=tool_calls,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            latency_ms=latency_ms,
            finish_reason=finish_reason,
            raw_response=data,
        )


def validate_structured_envelope(obj: Any) -> tuple[bool, str | None]:
    """Validate a decoded JSON value strictly against AGENT_STEP_SCHEMA."""
    if not isinstance(obj, dict):
        return False, f"Expected JSON object, got {type(obj).__name__}."

    keys = set(obj.keys())
    missing = sorted(_REQUIRED_ENVELOPE_KEYS - keys)
    extra = sorted(keys - _REQUIRED_ENVELOPE_KEYS)
    if missing or extra:
        parts: list[str] = []
        if missing:
            parts.append(f"missing keys: {missing}")
        if extra:
            parts.append(f"extra keys: {extra}")
        return False, "; ".join(parts)

    if not isinstance(obj["error_class"], str) or obj["error_class"] not in VALID_ERROR_CLASSES:
        return False, f"Invalid error_class: {obj['error_class']!r}."
    if not isinstance(obj["retryable"], bool):
        return False, f"Field 'retryable' must be a boolean, got {type(obj['retryable']).__name__}."
    if not isinstance(obj["rationale"], str):
        return False, f"Field 'rationale' must be a string, got {type(obj['rationale']).__name__}."
    if not isinstance(obj["action"], str) or obj["action"] not in VALID_ACTIONS:
        return False, f"Invalid action: {obj['action']!r}."
    if obj["tool_name"] is not None and not isinstance(obj["tool_name"], str):
        return False, f"Field 'tool_name' must be string or null, got {type(obj['tool_name']).__name__}."
    if obj["arguments"] is not None and not isinstance(obj["arguments"], dict):
        return False, f"Field 'arguments' must be object or null, got {type(obj['arguments']).__name__}."
    if obj["final_response"] is not None and not isinstance(obj["final_response"], str):
        return (
            False,
            f"Field 'final_response' must be string or null, got {type(obj['final_response']).__name__}.",
        )
    return True, None


def _extract_json_object(text: str) -> dict[str, Any] | None:
    stripped = text.strip()
    if not stripped:
        return None
    try:
        parsed = json.loads(stripped)
        if isinstance(parsed, dict):
            return parsed
    except json.JSONDecodeError:
        pass

    match = _FENCED_JSON_RE.search(stripped)
    if match:
        try:
            parsed = json.loads(match.group(1))
            if isinstance(parsed, dict):
                return parsed
        except json.JSONDecodeError:
            pass

    decoder = json.JSONDecoder()
    for idx, ch in enumerate(stripped):
        if ch != "{":
            continue
        try:
            parsed, _ = decoder.raw_decode(stripped, idx)
        except json.JSONDecodeError:
            continue
        if isinstance(parsed, dict):
            return parsed
    return None


def _parse_native_tool_call(tool_call: dict[str, Any]) -> ParsedAgentStep:
    func = tool_call.get("function")
    if not isinstance(func, dict):
        return ParsedAgentStep(
            parse_valid=False,
            envelope_valid=None,
            error=f"Malformed tool_call entry: {tool_call!r}",
        )
    name = func.get("name")
    if not isinstance(name, str) or not name.strip():
        return ParsedAgentStep(
            parse_valid=False,
            envelope_valid=None,
            error=f"tool_call missing valid function.name: {func!r}",
        )
    raw_args = func.get("arguments", {})
    if isinstance(raw_args, str):
        try:
            args = json.loads(raw_args) if raw_args.strip() else {}
        except json.JSONDecodeError as exc:
            return ParsedAgentStep(
                parse_valid=False,
                envelope_valid=None,
                error=f"tool_call arguments not valid JSON: {exc}",
            )
    elif isinstance(raw_args, dict):
        args = raw_args
    elif raw_args is None:
        args = {}
    else:
        return ParsedAgentStep(
            parse_valid=False,
            envelope_valid=None,
            error=f"tool_call arguments must be object or JSON string, got {type(raw_args).__name__}.",
        )
    if not isinstance(args, dict):
        return ParsedAgentStep(
            parse_valid=False,
            envelope_valid=None,
            error=f"tool_call arguments decoded to {type(args).__name__}, expected object.",
        )
    return ParsedAgentStep(
        parse_valid=True,
        envelope_valid=None,
        error=None,
        action="call_tool",
        tool_name=name.strip(),
        arguments=args,
        raw_parsed=tool_call,
    )


def parse_agent_step(response: LLMResponse, *, strict_envelope: bool) -> ParsedAgentStep:
    """Parse an LLMResponse into a ParsedAgentStep."""
    if strict_envelope:
        raw = response.content.strip()
        if not raw:
            return ParsedAgentStep(
                parse_valid=False,
                envelope_valid=False,
                error="Empty response content; expected agent_step JSON object.",
            )
        has_duplicates = False

        def track_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
            nonlocal has_duplicates
            obj = dict(pairs)  # Preserve v2 last-key-wins semantics, including nested objects.
            has_duplicates |= len(obj) != len(pairs)
            return obj

        try:
            obj = json.loads(raw, object_pairs_hook=track_keys)
        except json.JSONDecodeError as exc:
            return ParsedAgentStep(
                parse_valid=False,
                envelope_valid=False,
                error=f"Response is not valid strict JSON: {exc}",
                has_duplicate_keys=has_duplicates,
            )
        valid, err = validate_structured_envelope(obj)
        if not valid:
            return ParsedAgentStep(
                parse_valid=False,
                envelope_valid=False,
                error=err,
                raw_parsed=obj if isinstance(obj, dict) else None,
                has_duplicate_keys=has_duplicates,
            )
        return ParsedAgentStep(
            parse_valid=True,
            envelope_valid=True,
            error=None,
            action=obj["action"],
            tool_name=obj["tool_name"],
            arguments=obj["arguments"],
            final_response=obj["final_response"],
            error_class=obj["error_class"],
            retryable=obj["retryable"],
            rationale=obj["rationale"],
            raw_parsed=obj,
            has_duplicate_keys=has_duplicates,
        )

    if response.tool_calls:
        first_call = response.tool_calls[0]
        if isinstance(first_call, dict):
            return _parse_native_tool_call(first_call)

    obj = _extract_json_object(response.content)
    if obj is None:
        return ParsedAgentStep(
            parse_valid=False,
            envelope_valid=None,
            error="Could not extract a JSON action object from assistant response.",
        )

    raw_action = obj.get("action")
    raw_tool_name = obj.get("tool_name")
    if raw_action is None and isinstance(raw_tool_name, str) and raw_tool_name.strip():
        action = "call_tool"
    elif isinstance(raw_action, str) and raw_action in VALID_ACTIONS:
        action = raw_action
    else:
        return ParsedAgentStep(
            parse_valid=False,
            envelope_valid=None,
            error=f"Invalid or missing 'action': {raw_action!r}. Expected one of {list(VALID_ACTIONS)}.",
            raw_parsed=obj,
        )

    tool_name: str | None
    if raw_tool_name is None:
        tool_name = None
    elif isinstance(raw_tool_name, str):
        tool_name = raw_tool_name.strip() or None
    else:
        return ParsedAgentStep(
            parse_valid=False,
            envelope_valid=None,
            error=f"Field 'tool_name' must be string or null, got {type(raw_tool_name).__name__}.",
            raw_parsed=obj,
        )

    raw_args = obj.get("arguments")
    arguments: dict[str, Any] | None
    if raw_args is None:
        arguments = None
    elif isinstance(raw_args, dict):
        arguments = raw_args
    elif isinstance(raw_args, str):
        try:
            decoded = json.loads(raw_args) if raw_args.strip() else {}
        except json.JSONDecodeError as exc:
            return ParsedAgentStep(
                parse_valid=False,
                envelope_valid=None,
                error=f"Field 'arguments' string is not valid JSON: {exc}",
                raw_parsed=obj,
            )
        if not isinstance(decoded, dict):
            return ParsedAgentStep(
                parse_valid=False,
                envelope_valid=None,
                error=f"Field 'arguments' decoded to {type(decoded).__name__}, expected object.",
                raw_parsed=obj,
            )
        arguments = decoded
    else:
        return ParsedAgentStep(
            parse_valid=False,
            envelope_valid=None,
            error=f"Field 'arguments' must be object or null, got {type(raw_args).__name__}.",
            raw_parsed=obj,
        )

    raw_final = obj.get("final_response")
    if raw_final is None:
        raw_final = obj.get("message")
    if raw_final is None:
        raw_final = obj.get("response")
    if raw_final is not None and not isinstance(raw_final, str):
        raw_final = json.dumps(raw_final)

    error_class = obj.get("error_class") if isinstance(obj.get("error_class"), str) else None
    retryable = obj.get("retryable") if isinstance(obj.get("retryable"), bool) else None
    rationale = obj.get("rationale") if isinstance(obj.get("rationale"), str) else None

    return ParsedAgentStep(
        parse_valid=True,
        envelope_valid=None,
        error=None,
        action=action,
        tool_name=tool_name,
        arguments=arguments,
        final_response=raw_final,
        error_class=error_class,
        retryable=retryable,
        rationale=rationale,
        raw_parsed=obj,
    )
