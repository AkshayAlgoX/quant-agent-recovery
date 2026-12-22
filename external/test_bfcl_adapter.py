"""Offline BFCL adapter checks. No model calls or tool execution."""

import json
from unittest.mock import Mock

import pytest

from external.run_bfcl_v3 import (
    AGENT_STEP_RESPONSE_FORMAT, build_prompt, completed, evaluate, load_subset, score_call,
)
from runner.llm_client import LLMResponse
from runner.parsers import parse_agent_step

TASKS = load_subset()
FENCE = chr(96) * 3
BASE = dict(team_name="Manchester United", num_of_games=6, league="Premier League")


def response(raw):
    return LLMResponse(content=raw, tool_calls=[], prompt_tokens=1, completion_tokens=1,
                       latency_ms=1.0, finish_reason="stop", raw_response={})


def step(name="sports_team.get_schedule", args=BASE, action="call_tool"):
    return json.dumps(dict(error_class="none", retryable=False, rationale="Call",
                           action=action, tool_name=name, arguments=args, final_response=None))


def test_blind_prompt_and_pinned_sample():
    assert [t["id"] for t in TASKS[:2]] == ["simple_327", "simple_57"]
    for task in TASKS:
        messages = build_prompt(task)
        assert messages[1] == task["question"][0][0]
        assert task["function"][0]["name"] in messages[0]["content"]
        assert messages == build_prompt(dict(task, ground_truth="hidden", id="hidden"))
        assert "ground_truth" not in str(messages)


@pytest.mark.parametrize("task", TASKS, ids=lambda t: t["id"])
def test_reference_round_trip(task):
    fn = task["function"][0]
    truth = task["ground_truth"][0][fn["name"]]
    args = {k: choices[0] for k, choices in truth.items()
            if "" not in choices or k in fn["parameters"]["required"]}
    parsed = parse_agent_step(response(step(fn["name"], args)))
    assert score_call(task, parsed) == "pass"


@pytest.mark.parametrize("wrapper,expected", [
    ("{}", [True, True, True]),
    (FENCE + "json\n{}\n" + FENCE, [False, True, False]),
    (FENCE + "\n{}\n" + FENCE, [False, True, False]),
    ("Answer: {}", [False, False, False]),
    ("{} {}", [False, False, False]),
])
def test_arms(wrapper, expected):
    client = Mock()
    client.chat_completion.return_value = response(wrapper.replace("{}", step()))
    runs = [evaluate(client, TASKS[0], arm) for arm in "ABD"]
    assert [r["passed"] for r in runs] == expected
    assert len({r["prompt_sha256"] for r in runs}) == 1
    assert [c.kwargs["response_format"] for c in client.chat_completion.call_args_list] == [
        None, None, AGENT_STEP_RESPONSE_FORMAT,
    ]


@pytest.mark.parametrize("raw,reason", [
    (step(args=dict(BASE, team_name="mufc")), "pass"),
    (step(args=dict(BASE, league="Other")), "wrong_value"),
    (step(args=dict(BASE, num_of_games="6")), "wrong_value"),
    (step(args=dict(BASE, random=1)), "invalid_arguments"),
    (step(args=dict(team_name="MUFC")), "missing_argument"),
    (step(args=None), "invalid_arguments"),
    (step(action="final"), "wrong_action"),
    (step(name="get_schedule"), "wrong_function"),
    (step()[:-1], "parse_failure"),
])
def test_score_errors(raw, reason):
    assert score_call(TASKS[0], parse_agent_step(response(raw))) == reason


def test_optional_argument_requested_by_question():
    task = next(t for t in TASKS if t["id"] == "simple_81")
    args = {"start_location": "SF", "end_location": "LA"}
    for value, reason in [(None, "missing_argument"), (1, "wrong_value"), (True, "pass")]:
        if value is not None:
            args["avoid_tolls"] = value
        reply = response(step("map_routing.fastest_route", args))
        assert score_call(task, parse_agent_step(reply)) == reason


def test_array_length_and_order():
    task = next(t for t in TASKS if t["id"] == "simple_13")
    for bounds, reason in [([1, 3], "pass"), ([3, 1], "wrong_value"), ([1], "wrong_value")]:
        raw = step("calculate_area_under_curve", {"function": "x**2", "interval": bounds})
        assert score_call(task, parse_agent_step(response(raw))) == reason


def test_resume_keeps_completed_misses_and_rejects_duplicates(tmp_path):
    path = tmp_path / "checkpoint.jsonl"
    tasks = {t["id"]: t for t in TASKS}
    client = Mock()
    client.chat_completion.return_value = response("bad json")
    row = evaluate(client, TASKS[0], "A")
    line = json.dumps(row) + "\n"
    path.write_text(line)
    assert completed(path, tasks, {"condition": "A"}) == {row["task_id"]: row}
    with pytest.raises(ValueError):
        completed(path, tasks, {"condition": "B"})
    path.write_text(line * 2)
    with pytest.raises(ValueError):
        completed(path, tasks, {"condition": "A"})
