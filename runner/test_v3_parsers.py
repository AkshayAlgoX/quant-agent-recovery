"""Offline parser and runner regression tests for the v3 ablations."""

import json

import pytest

from runner.llm_client import LLMResponse, parse_agent_step as parse_v2
from runner.parsers import PARSER_MODES, parse_agent_step
from runner.run_matrix import load_tasks, run_matrix
from schema.contracts import PolicyType

ABLATIONS = ("fence_tolerant", "json_extract")
FENCE = "```"
STEP = {
    "error_class": "none",
    "retryable": False,
    "rationale": 'Quoted "}" and a backslash \\ then {',
    "action": "call_tool",
    "tool_name": "ecommerce_get_product",
    "arguments": {"product_id": "PROD-101", "nested": [{"text": "} {"}]},
    "final_response": None,
}
RAW = json.dumps(STEP)
FENCED = f"{FENCE}json\n{RAW}\n{FENCE}"
DUPLICATE = '{"action":"abort",' + RAW[1:]


def response(content: str) -> LLMResponse:
    return LLMResponse(content=content, tool_calls=[], prompt_tokens=1, completion_tokens=1,
                       latency_ms=1.0, finish_reason="stop", raw_response={})


@pytest.mark.parametrize("mode", PARSER_MODES)
@pytest.mark.parametrize("content,accepted", [
    (RAW, PARSER_MODES),
    (FENCED, ABLATIONS),
    (f" \n{FENCE} \r\n{RAW}\n{FENCE}  ", ABLATIONS),
    (f"Answer: {RAW} End.", ("json_extract",)),
    (f'Ignore "{{}}" and use {FENCED} please.', ("json_extract",)),
])
def test_framing(mode, content, accepted):
    result = parse_agent_step(response(content), strict_envelope=True, parser_mode=mode)
    assert result.parse_valid == result.envelope_valid == (mode in accepted)
    assert result.has_duplicate_keys is False
    if result.parse_valid:
        assert result.raw_parsed == STEP
        assert result.arguments == STEP["arguments"]
        assert result.rationale == STEP["rationale"]


@pytest.mark.parametrize("mode", ABLATIONS)
@pytest.mark.parametrize("content", [
    f"First {RAW} or second {RAW}",
    FENCED + "\n" + FENCED,
    RAW[:-1],
    RAW + ' {"action":',
    '{"outer":' + RAW,
    "[" + RAW + "]",
    RAW + " or [" + RAW + "]",
    json.dumps(RAW),
    json.dumps(dict(STEP, extra=True)),
    json.dumps({k: v for k, v in STEP.items() if k != "retryable"}),
    json.dumps(dict(STEP, retryable=1)),
    json.dumps(dict(STEP, error_class="unexpected")),
    json.dumps(dict(STEP, action="invented")),
    json.dumps(dict(STEP, arguments='{"product_id":"PROD-101"}')),
    RAW.replace('"PROD-101"', "NaN"),
    RAW.replace('"PROD-101"', "1e9999"),
    RAW.replace('"PROD-101"', "'PROD-101'"),
    RAW[:-1] + ",}",
    "",
])
def test_reject_ambiguous_invalid_or_repaired_commands(mode, content):
    result = parse_agent_step(response(content), parser_mode=mode)
    assert not result.parse_valid and not result.envelope_valid
    assert result.error and result.action is None and result.arguments is None


@pytest.mark.parametrize("content", [RAW, FENCED, "Answer: " + RAW, RAW[:-1], DUPLICATE])
def test_strict_is_exact_v2_behavior(content):
    reply = response(content)
    assert parse_agent_step(reply, strict_envelope=True) == parse_v2(reply, strict_envelope=True)


@pytest.mark.parametrize("mode", ABLATIONS)
@pytest.mark.parametrize("content", [
    DUPLICATE,
    RAW.replace('"product_id":', r'"product\u005fid": "OTHER", "product_id":'),
])
def test_duplicate_policy_and_observability(mode, content):
    reply = response(f"{FENCE}json\n{content}\n{FENCE}")
    baseline = parse_v2(response(content), strict_envelope=True)
    assert baseline.has_duplicate_keys and baseline.raw_parsed == STEP
    assert parse_agent_step(reply, parser_mode=mode) == baseline
    accepted = parse_agent_step(reply, parser_mode=mode, reject_duplicate_keys=False)
    assert accepted.parse_valid and accepted.has_duplicate_keys
    assert accepted == baseline
    rejected = parse_agent_step(reply, parser_mode=mode, reject_duplicate_keys=True)
    assert not rejected.parse_valid and rejected.has_duplicate_keys
    assert rejected.action is None and rejected.arguments is None


@pytest.mark.parametrize("mode", ABLATIONS)
def test_duplicate_flag_survives_schema_failure(mode):
    result = parse_agent_step(response(DUPLICATE[:-1] + ', "extra":1}'), parser_mode=mode)
    assert not result.parse_valid and result.has_duplicate_keys


@pytest.mark.parametrize("content", [
    FENCED + " explanation", FENCE + FENCED + FENCE, FENCED[:-1],
    f"{FENCE}python\n{RAW}\n{FENCE}",
])
def test_fence_tolerant_requires_one_complete_outer_fence(content):
    assert not parse_agent_step(response(content), parser_mode="fence_tolerant").parse_valid


def test_configuration_errors():
    with pytest.raises(ValueError):
        parse_agent_step(response(RAW), parser_mode="typo")
    with pytest.raises(ValueError):
        parse_agent_step(response(RAW), strict_envelope=False, parser_mode="json_extract")


@pytest.mark.parametrize("mode", PARSER_MODES)
def test_runner_keeps_raw_reply_and_separates_outputs(tmp_path, mode):
    class Client:
        def chat_completion(self, messages, *, response_format):
            assert response_format is None
            return response(FENCED)

    path, logs = run_matrix(
        device="mock", model="mock", quant="Q4_0", policy=PolicyType.structured_envelope,
        no_grammar=True, tasks=load_tasks(limit=1), client=Client(), output_dir=tmp_path,
        max_steps=1, parser_mode=mode,
    )
    suffix = "" if mode == "strict" else "_" + mode
    assert path.name == f"mock_Q4_0_structured_envelope_nogrammar{suffix}.jsonl"
    turn = logs[0].raw_transcript[2]
    assert turn["content"] == FENCED
    assert turn["has_duplicate_keys"] is False
    assert turn.get("parser_mode", "strict") == mode
    assert turn["parse_valid"] == (mode != "strict")
