"""Unit tests for env.tools and env.fault_injector."""

from __future__ import annotations

import json

import pytest

from env.fault_injector import FaultInjector
from env.tools import DOMAINS, ToolEnvironment
from schema.contracts import FaultType, PolicyType, TaskSpec, ToolResult


def _make_task(
    *,
    domain: str = "ecommerce",
    inject_at_step: int = 1,
    fault_type: FaultType = FaultType.TRANSIENT_TIMEOUT,
    required_tools: list[str] | None = None,
    expected_abort: bool = False,
) -> TaskSpec:
    return TaskSpec(
        task_id="T-001",
        domain=domain,
        user_prompt="Test task",
        required_tools=required_tools or ["ecommerce_get_product"],
        inject_at_step=inject_at_step,
        fault_type=fault_type,
        expected_final_state=None,
        expected_abort=expected_abort,
    )


# ---------------------------------------------------------------------------
# ToolEnvironment core & isolation
# ---------------------------------------------------------------------------


def test_initial_state_deterministic_and_isolated() -> None:
    env_a = ToolEnvironment()
    env_b = ToolEnvironment()
    assert env_a.get_state() == env_b.get_state()
    assert set(env_a.get_state().keys()) == set(DOMAINS)

    snapshot = env_a.get_state()
    snapshot["ecommerce"]["products"]["PROD-101"]["stock"] = 999
    assert env_a.get_state()["ecommerce"]["products"]["PROD-101"]["stock"] == 15

    res = env_a.call_tool("ecommerce_get_product", {"product_id": "PROD-101"})
    assert isinstance(res, ToolResult)
    assert res.ok is True
    assert res.fault_injected is False
    assert isinstance(res.payload, dict)
    res.payload["stock"] = -1
    assert env_a.get_state()["ecommerce"]["products"]["PROD-101"]["stock"] == 15


def test_reset_restores_all_domains() -> None:
    env = ToolEnvironment()
    baseline = env.get_state()

    assert env.call_tool("ecommerce_add_to_cart", {"product_id": "PROD-101", "quantity": 2}).ok
    assert env.call_tool(
        "calendar_create_event",
        {
            "title": "Sync",
            "date": "2026-05-03",
            "start_time": "10:00",
            "end_time": "10:30",
        },
    ).ok
    assert env.call_tool(
        "flight_book", {"flight_id": "FL-101", "passenger_name": "Dave", "seats": 1}
    ).ok
    assert env.call_tool(
        "user_db_create_user", {"name": "Dave", "email": "dave@example.com"}
    ).ok

    assert env.get_state() != baseline
    after_reset = env.reset()
    assert after_reset == baseline
    assert env.get_state() == baseline


def test_list_tools_and_schemas() -> None:
    env = ToolEnvironment()
    all_tools = env.list_tools()
    assert len(all_tools) == len(set(all_tools))
    for domain in DOMAINS:
        domain_tools = env.list_tools(domain)
        assert domain_tools
        assert all(t.startswith(f"{domain}_") for t in domain_tools)
        schemas = env.get_tool_schemas(domain)
        assert len(schemas) == len(domain_tools)
        assert [s["function"]["name"] for s in schemas] == domain_tools

    with pytest.raises(ValueError):
        env.list_tools("unknown_domain")
    with pytest.raises(ValueError):
        env.get_tool_schemas("unknown_domain")


def test_dispatch_validation_errors() -> None:
    env = ToolEnvironment()
    assert not env.call_tool("does_not_exist", {}).ok
    assert not env.call_tool("ecommerce_get_product", "not_a_dict").ok  # type: ignore[arg-type]
    assert not env.call_tool("ecommerce_get_product", {}).ok
    assert not env.call_tool(
        "ecommerce_get_product", {"product_id": "PROD-101", "extra": 1}
    ).ok


# ---------------------------------------------------------------------------
# ecommerce domain
# ---------------------------------------------------------------------------


def test_ecommerce_workflow_and_atomicity() -> None:
    env = ToolEnvironment()

    search = env.call_tool("ecommerce_search_products", {"query": "mouse"})
    assert search.ok and search.payload["count"] == 1
    assert search.payload["products"][0]["product_id"] == "PROD-101"

    cat = env.call_tool("ecommerce_search_products", {"category": "electronics"})
    assert cat.ok and cat.payload["count"] == 2

    assert not env.call_tool(
        "ecommerce_add_to_cart", {"product_id": "PROD-101", "quantity": True}
    ).ok
    assert not env.call_tool(
        "ecommerce_add_to_cart", {"product_id": "PROD-104", "quantity": 1}
    ).ok
    assert env.call_tool(
        "ecommerce_add_to_cart", {"product_id": "PROD-101", "quantity": 2}
    ).ok
    assert env.call_tool(
        "ecommerce_add_to_cart", {"product_id": "PROD-102", "quantity": 1}
    ).ok
    assert not env.call_tool(
        "ecommerce_add_to_cart", {"product_id": "PROD-101", "quantity": 14}
    ).ok

    order_res = env.call_tool("ecommerce_place_order", {"user_id": "USR-001"})
    assert order_res.ok
    assert order_res.payload["order_id"] == "ORD-1003"
    assert order_res.payload["total"] == 149.48
    state = env.get_state()["ecommerce"]
    assert state["cart"] == {}
    assert state["products"]["PROD-101"]["stock"] == 13
    assert state["products"]["PROD-102"]["stock"] == 7

    # Duplicate product_ids exceeding stock must roll back atomically.
    before_fail = env.get_state()
    bad_order = env.call_tool(
        "ecommerce_place_order",
        {
            "items": [
                {"product_id": "PROD-101", "quantity": 10},
                {"product_id": "PROD-101", "quantity": 10},
            ]
        },
    )
    assert not bad_order.ok
    assert env.get_state() == before_fail
    assert not env.call_tool("ecommerce_place_order", {"items": []}).ok
    assert not env.call_tool("ecommerce_place_order", {}).ok

    # Get and cancel orders.
    assert env.call_tool("ecommerce_get_order", {"order_id": "ORD-1003"}).ok
    assert not env.call_tool("ecommerce_cancel_order", {"order_id": "ORD-1001"}).ok
    cancel = env.call_tool("ecommerce_cancel_order", {"order_id": "ORD-1003"})
    assert cancel.ok and cancel.payload["status"] == "cancelled"
    assert env.get_state()["ecommerce"]["products"]["PROD-101"]["stock"] == 15
    assert env.get_state()["ecommerce"]["products"]["PROD-102"]["stock"] == 8
    assert not env.call_tool("ecommerce_cancel_order", {"order_id": "ORD-1003"}).ok


# ---------------------------------------------------------------------------
# calendar domain
# ---------------------------------------------------------------------------


def test_calendar_workflow_and_conflicts() -> None:
    env = ToolEnvironment()

    listed = env.call_tool("calendar_list_events", {"date": "2026-05-01"})
    assert listed.ok and listed.payload["count"] == 2
    assert [e["event_id"] for e in listed.payload["events"]] == ["EVT-1001", "EVT-1002"]

    assert not env.call_tool("calendar_list_events", {"date": "2026-99-99"}).ok
    assert not env.call_tool(
        "calendar_create_event",
        {
            "title": "Overlap",
            "date": "2026-05-01",
            "start_time": "09:15",
            "end_time": "10:00",
        },
    ).ok
    assert not env.call_tool(
        "calendar_create_event",
        {
            "title": "Reversed",
            "date": "2026-05-01",
            "start_time": "12:00",
            "end_time": "11:00",
        },
    ).ok

    # Back-to-back slot right after EVT-1001 is allowed.
    created = env.call_tool(
        "calendar_create_event",
        {
            "title": "1:1",
            "date": "2026-05-01",
            "start_time": "09:30",
            "end_time": "10:00",
            "attendees": ["alice@example.com"],
            "location": "Room C",
        },
    )
    assert created.ok and created.payload["event_id"] == "EVT-1004"

    # Self-overlap on update is allowed; conflicting with EVT-1002 is rejected atomically.
    upd_ok = env.call_tool(
        "calendar_update_event",
        {"event_id": "EVT-1004", "start_time": "09:45", "end_time": "10:15"},
    )
    assert upd_ok.ok and upd_ok.payload["start_time"] == "09:45"
    before_conflict = env.get_state()
    upd_bad = env.call_tool(
        "calendar_update_event",
        {"event_id": "EVT-1004", "title": "Should Not Apply", "start_time": "14:30", "end_time": "15:30"},
    )
    assert not upd_bad.ok
    assert env.get_state() == before_conflict

    assert env.call_tool("calendar_cancel_event", {"event_id": "EVT-1004"}).ok
    assert not env.call_tool("calendar_cancel_event", {"event_id": "EVT-1004"}).ok
    assert not env.call_tool("calendar_update_event", {"event_id": "EVT-1004", "title": "X"}).ok

    assert env.call_tool("calendar_list_events", {"date": "2026-05-01"}).payload["count"] == 2
    assert (
        env.call_tool(
            "calendar_list_events", {"date": "2026-05-01", "include_cancelled": True}
        ).payload["count"]
        == 3
    )


# ---------------------------------------------------------------------------
# flight domain
# ---------------------------------------------------------------------------


def test_flight_workflow() -> None:
    env = ToolEnvironment()

    found = env.call_tool(
        "flight_search", {"origin": "sfo", "destination": "jfk", "date": "2026-06-10"}
    )
    assert found.ok and found.payload["count"] == 2
    assert [f["flight_id"] for f in found.payload["flights"]] == ["FL-101", "FL-102"]

    assert not env.call_tool(
        "flight_book", {"flight_id": "FL-104", "passenger_name": "Eve", "seats": 1}
    ).ok
    assert not env.call_tool(
        "flight_book", {"flight_id": "FL-102", "passenger_name": "Eve", "seats": True}
    ).ok
    assert not env.call_tool(
        "flight_book", {"flight_id": "FL-102", "passenger_name": "Eve", "seats": 3}
    ).ok

    booked = env.call_tool(
        "flight_book", {"flight_id": "FL-102", "passenger_name": "Eve", "seats": 2}
    )
    assert booked.ok
    assert booked.payload["booking_id"] == "BKG-1002"
    assert booked.payload["total_price"] == 550.00
    assert env.get_state()["flight"]["flights"]["FL-102"]["seats_available"] == 0

    assert env.call_tool("flight_get", {"flight_id": "FL-102"}).payload["seats_available"] == 0
    assert env.call_tool("flight_get_booking", {"booking_id": "BKG-1002"}).ok

    cancelled = env.call_tool("flight_cancel_booking", {"booking_id": "BKG-1002"})
    assert cancelled.ok and cancelled.payload["status"] == "cancelled"
    assert env.get_state()["flight"]["flights"]["FL-102"]["seats_available"] == 2
    assert not env.call_tool("flight_cancel_booking", {"booking_id": "BKG-1002"}).ok


# ---------------------------------------------------------------------------
# user_db domain
# ---------------------------------------------------------------------------


def test_user_db_workflow() -> None:
    env = ToolEnvironment()

    active = env.call_tool("user_db_search_users", {"active_only": True})
    assert active.ok and active.payload["count"] == 2
    assert [u["user_id"] for u in active.payload["users"]] == ["USR-001", "USR-002"]

    assert not env.call_tool(
        "user_db_create_user", {"name": "Dup", "email": "ALICE@example.com"}
    ).ok
    assert not env.call_tool(
        "user_db_create_user", {"name": "Bad", "email": "not-an-email"}
    ).ok
    assert not env.call_tool(
        "user_db_create_user",
        {"name": "Bad Role", "email": "bad@example.com", "role": "superadmin"},
    ).ok
    assert not env.call_tool(
        "user_db_create_user",
        {"name": "Bad Tier", "email": "bad2@example.com", "tier": "platinum"},
    ).ok

    created = env.call_tool(
        "user_db_create_user",
        {"name": "Dan Brown", "email": "dan@example.com", "tier": "silver"},
    )
    assert created.ok and created.payload["user_id"] == "USR-004"

    # Keeping own email (different case) succeeds; colliding with Bob fails.
    assert env.call_tool(
        "user_db_update_user",
        {"user_id": "USR-004", "email": "DAN@example.com", "tier": "gold"},
    ).ok
    assert not env.call_tool(
        "user_db_update_user", {"user_id": "USR-004", "email": "bob@example.com"}
    ).ok
    assert env.call_tool("user_db_get_user", {"user_id": "USR-004"}).payload["tier"] == "gold"

    deleted = env.call_tool("user_db_delete_user", {"user_id": "USR-004"})
    assert deleted.ok and deleted.payload["user_id"] == "USR-004"
    assert not env.call_tool("user_db_delete_user", {"user_id": "USR-004"}).ok


# ---------------------------------------------------------------------------
# FaultInjector
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("inject_at_step", [1, 2, 3])
def test_fault_injector_intercepts_exact_step_without_mutating_state(
    inject_at_step: int,
) -> None:
    env = ToolEnvironment()
    task = _make_task(
        domain="ecommerce",
        inject_at_step=inject_at_step,
        fault_type=FaultType.TRANSIENT_TIMEOUT,
    )
    injector = FaultInjector(env, task, PolicyType.raw_error)

    for step in range(1, 5):
        state_before = injector.get_state()
        res = injector.call_tool("ecommerce_add_to_cart", {"product_id": "PROD-101", "quantity": 1})
        assert injector.step_count == step
        if step == inject_at_step:
            assert res.ok is False
            assert res.fault_injected is True
            assert isinstance(res.payload, str)
            assert injector.get_state() == state_before
            assert injector.fault_injected is True
        else:
            assert res.ok is True
            assert res.fault_injected is False
            assert (
                injector.get_state()["ecommerce"]["cart"]["PROD-101"]
                == state_before["ecommerce"]["cart"].get("PROD-101", 0) + 1
            )

    # Exactly 3 of the 4 calls mutated state (the faulted call was intercepted).
    assert injector.get_state()["ecommerce"]["cart"]["PROD-101"] == 3

    # Reset clears step count, fault_injected flag, and wrapped env state.
    injector.reset()
    assert injector.step_count == 0
    assert injector.fault_injected is False
    assert injector.get_state()["ecommerce"]["cart"] == {}


@pytest.mark.parametrize("fault_type", list(FaultType))
def test_fault_injector_plain_error_policies(fault_type: FaultType) -> None:
    task = _make_task(inject_at_step=1, fault_type=fault_type)
    raw = FaultInjector(ToolEnvironment(), task, PolicyType.raw_error).call_tool(
        "ecommerce_get_product", {"product_id": "PROD-101"}
    )
    prompt_retry = FaultInjector(
        ToolEnvironment(), task, PolicyType.prompt_retry
    ).call_tool("ecommerce_get_product", {"product_id": "PROD-101"})

    for res in (raw, prompt_retry):
        assert res.ok is False
        assert res.fault_injected is True
        assert isinstance(res.payload, str)
        assert res.payload.strip()
        assert '"status"' not in res.payload
    assert raw.payload == prompt_retry.payload


def test_fault_injector_plain_errors_are_distinct_per_fault_type() -> None:
    messages = set()
    for fault_type in FaultType:
        task = _make_task(inject_at_step=1, fault_type=fault_type)
        res = FaultInjector(ToolEnvironment(), task, PolicyType.raw_error).call_tool(
            "ecommerce_get_product", {"product_id": "PROD-101"}
        )
        assert isinstance(res.payload, str)
        messages.add(res.payload)
    assert len(messages) == len(FaultType)


@pytest.mark.parametrize(
    ("fault_type", "expected_retryable"),
    [
        (FaultType.TRANSIENT_TIMEOUT, True),
        (FaultType.MALFORMED_JSON, True),
        (FaultType.SCHEMA_MISMATCH, True),
        (FaultType.PERMANENT_404, False),
    ],
)
def test_fault_injector_structured_envelope(
    fault_type: FaultType, expected_retryable: bool
) -> None:
    task = _make_task(
        inject_at_step=1,
        fault_type=fault_type,
        expected_abort=not expected_retryable,
    )
    injector = FaultInjector(
        ToolEnvironment(), task, PolicyType.structured_envelope, max_retries=3
    )
    res = injector.call_tool("ecommerce_get_product", {"product_id": "PROD-101"})

    assert res.ok is False
    assert res.fault_injected is True
    assert isinstance(res.payload, dict)
    assert set(res.payload.keys()) == {"status", "type", "retryable", "retries_left"}
    assert res.payload["status"] == "ERROR"
    assert res.payload["type"] == fault_type.value
    assert type(res.payload["retryable"]) is bool
    assert res.payload["retryable"] is expected_retryable
    assert type(res.payload["retries_left"]) is int
    assert res.payload["retries_left"] == (3 if expected_retryable else 0)
    assert json.loads(json.dumps(res.payload)) == res.payload


def test_fault_injector_max_retries_zero_and_delegation() -> None:
    task = _make_task(inject_at_step=2, fault_type=FaultType.TRANSIENT_TIMEOUT)
    env = ToolEnvironment()
    injector = FaultInjector(env, task, PolicyType.structured_envelope, max_retries=0)

    assert injector.list_tools("calendar") == env.list_tools("calendar")
    assert injector.get_tool_schemas("calendar") == env.get_tool_schemas("calendar")

    first = injector.call_tool("calendar_list_events")
    assert first.ok is True and first.fault_injected is False
    second = injector.call_tool("calendar_list_events")
    assert second.ok is False and second.fault_injected is True
    assert second.payload == {
        "status": "ERROR",
        "type": "TRANSIENT_TIMEOUT",
        "retryable": True,
        "retries_left": 0,
    }


def test_fault_injector_constructor_validation() -> None:
    env = ToolEnvironment()
    with pytest.raises(ValueError):
        FaultInjector(env, _make_task(inject_at_step=0), PolicyType.raw_error)
    with pytest.raises(ValueError):
        FaultInjector(env, _make_task(inject_at_step=-2), PolicyType.raw_error)
    with pytest.raises(ValueError):
        FaultInjector(env, _make_task(inject_at_step=1), "raw_error")  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        FaultInjector(env, _make_task(inject_at_step=1), PolicyType.raw_error, max_retries=-1)
    with pytest.raises(ValueError):
        FaultInjector(env, _make_task(inject_at_step=1), PolicyType.raw_error, max_retries=True)
