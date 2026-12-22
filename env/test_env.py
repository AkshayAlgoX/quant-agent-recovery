"""Unit tests for env.tools and v2 operation+entity-matched env.fault_injector."""

from __future__ import annotations

import pytest

from env.fault_injector import FaultInjector
from env.tools import DOMAINS, ToolEnvironment
from schema.contracts import FaultType, PolicyType, TaskSpec, ToolResult


def _make_task(
    *,
    domain: str = "ecommerce",
    fault_type: FaultType = FaultType.TRANSIENT_TIMEOUT,
    condition: str = "fault",
    target_tool: str | None = "ecommerce_add_to_cart",
    target_entity_key: str | None = "product_id",
    target_entity_id: str | None = "PROD-101",
    required_tools: list[str] | None = None,
    expected_abort: bool = False,
) -> TaskSpec:
    return TaskSpec(
        task_id="T-001",
        domain=domain,
        user_prompt="Test task",
        required_tools=required_tools or [target_tool or "ecommerce_get_product"],
        inject_at_step=0,
        fault_type=fault_type,
        expected_final_state=None,
        expected_abort=expected_abort,
        pair_id="T-001",
        condition=condition,
        target_tool=target_tool,
        target_entity_key=target_entity_key,
        target_entity_id=target_entity_id,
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
# Domains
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

    assert env.call_tool("ecommerce_get_order", {"order_id": "ORD-1003"}).ok
    assert not env.call_tool("ecommerce_cancel_order", {"order_id": "ORD-1001"}).ok
    cancel = env.call_tool("ecommerce_cancel_order", {"order_id": "ORD-1003"})
    assert cancel.ok and cancel.payload["status"] == "cancelled"
    assert env.get_state()["ecommerce"]["products"]["PROD-101"]["stock"] == 15
    assert env.get_state()["ecommerce"]["products"]["PROD-102"]["stock"] == 8
    assert not env.call_tool("ecommerce_cancel_order", {"order_id": "ORD-1003"}).ok


def test_calendar_workflow_and_conflicts() -> None:
    env = ToolEnvironment()
    listed = env.call_tool("calendar_list_events", {"date": "2026-05-01"})
    assert listed.ok and listed.payload["count"] == 2
    assert [e["event_id"] for e in listed.payload["events"]] == ["EVT-1001", "EVT-1002"]

    assert not env.call_tool("calendar_list_events", {"date": "2026-99-99"}).ok
    assert not env.call_tool(
        "calendar_create_event",
        {"title": "Overlap", "date": "2026-05-01", "start_time": "09:15", "end_time": "10:00"},
    ).ok
    assert not env.call_tool(
        "calendar_create_event",
        {"title": "Reversed", "date": "2026-05-01", "start_time": "12:00", "end_time": "11:00"},
    ).ok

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

    upd_ok = env.call_tool(
        "calendar_update_event",
        {"event_id": "EVT-1004", "start_time": "09:45", "end_time": "10:15"},
    )
    assert upd_ok.ok and upd_ok.payload["start_time"] == "09:45"
    before_conflict = env.get_state()
    upd_bad = env.call_tool(
        "calendar_update_event",
        {"event_id": "EVT-1004", "title": "Nope", "start_time": "14:30", "end_time": "15:30"},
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


def test_user_db_workflow() -> None:
    env = ToolEnvironment()
    active = env.call_tool("user_db_search_users", {"active_only": True})
    assert active.ok and active.payload["count"] == 2
    assert [u["user_id"] for u in active.payload["users"]] == ["USR-001", "USR-002"]

    assert not env.call_tool(
        "user_db_create_user", {"name": "Dup", "email": "ALICE@example.com"}
    ).ok
    assert not env.call_tool("user_db_create_user", {"name": "Bad", "email": "not-an-email"}).ok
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
# v2 FaultInjector: operation + entity-matched, zero oracle leakage
# ---------------------------------------------------------------------------


def test_fault_injector_matches_operation_and_entity_not_step() -> None:
    env = ToolEnvironment()
    task = _make_task(
        fault_type=FaultType.TRANSIENT_TIMEOUT,
        target_tool="ecommerce_add_to_cart",
        target_entity_key="product_id",
        target_entity_id="PROD-101",
    )
    injector = FaultInjector(env, task, PolicyType.structured_envelope, max_retries=3)

    # Wrong tool -> delegates cleanly without injecting.
    r1 = injector.call_tool("ecommerce_get_product", {"product_id": "PROD-101"})
    assert r1.ok and not r1.fault_injected

    # Right tool, wrong entity -> delegates cleanly without injecting.
    r2 = injector.call_tool("ecommerce_add_to_cart", {"product_id": "PROD-102", "quantity": 1})
    assert r2.ok and not r2.fault_injected

    # Right tool + entity, INVALID args (stock exceeded) -> does NOT inject network fault.
    r3 = injector.call_tool("ecommerce_add_to_cart", {"product_id": "PROD-101", "quantity": 99})
    assert not r3.ok and not r3.fault_injected

    # First valid matching call -> injects exactly once without mutating PROD-101 cart entry.
    state_before = injector.get_state()
    r4 = injector.call_tool("ecommerce_add_to_cart", {"product_id": "PROD-101", "quantity": 1})
    assert not r4.ok and r4.fault_injected
    assert isinstance(r4.payload, str)
    assert "retries_remaining=2" in r4.payload  # mechanical count after r3 failure (streak=2)
    assert injector.get_state() == state_before

    # Retry succeeds and never injects a second time.
    r5 = injector.call_tool("ecommerce_add_to_cart", {"product_id": "PROD-101", "quantity": 1})
    assert r5.ok and not r5.fault_injected
    assert injector.get_state()["ecommerce"]["cart"]["PROD-101"] == 1

    injector.reset()
    assert injector.step_count == 0
    assert injector.fault_injected is False
    assert injector.retries_remaining == 3
    assert injector.get_state()["ecommerce"]["cart"] == {}


@pytest.mark.parametrize(
    "fault_type",
    [
        FaultType.TRANSIENT_TIMEOUT,
        FaultType.MALFORMED_JSON,
        FaultType.SCHEMA_MISMATCH,
        FaultType.PERMANENT_404,
    ],
)
def test_fault_injector_has_no_oracle_leakage_and_uniform_budget(
    fault_type: FaultType,
) -> None:
    is_404 = fault_type is FaultType.PERMANENT_404
    task = _make_task(
        domain="flight",
        fault_type=fault_type,
        condition="permanent_404" if is_404 else "fault",
        target_tool="flight_cancel_booking",
        target_entity_key="booking_id",
        target_entity_id="BKG-4152" if is_404 else "BKG-1001",
        expected_abort=is_404,
    )
    res_env = FaultInjector(ToolEnvironment(), task, PolicyType.structured_envelope, max_retries=3)
    res = res_env.call_tool(
        "flight_cancel_booking",
        {"booking_id": "BKG-4152" if is_404 else "BKG-1001"},
    )
    assert not res.ok and res.fault_injected
    assert isinstance(res.payload, str)
    # Identical mechanical retry budget regardless of whether fault is transient or 404!
    assert "(retries_remaining=3)" in res.payload
    for forbidden in (
        "fault_type",
        "retryable",
        "pending_required_tools",
        "required_tools_pending",
        "retries_left",
        "TRANSIENT_TIMEOUT",
        "MALFORMED_JSON",
        "SCHEMA_MISMATCH",
        "PERMANENT_404",
    ):
        assert forbidden not in res.payload


def test_fault_injector_clean_episode_never_injects() -> None:
    task = _make_task(
        fault_type=FaultType.NONE,
        condition="clean",
        target_tool=None,
        target_entity_key=None,
        target_entity_id=None,
    )
    injector = FaultInjector(ToolEnvironment(), task, PolicyType.structured_envelope, max_retries=3)
    res = injector.call_tool("ecommerce_get_product", {"product_id": "PROD-101"})
    assert res.ok and not res.fault_injected


def test_fault_injector_constructor_validation() -> None:
    env = ToolEnvironment()
    with pytest.raises(ValueError):
        FaultInjector(
            env,
            _make_task(target_tool=None),
            PolicyType.structured_envelope,
        )
    with pytest.raises(ValueError):
        FaultInjector(
            env,
            _make_task(target_entity_id=None),
            PolicyType.structured_envelope,
        )
    with pytest.raises(ValueError):
        FaultInjector(env, _make_task(), "raw_error")  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        FaultInjector(env, _make_task(), PolicyType.structured_envelope, max_retries=-1)
    with pytest.raises(ValueError):
        FaultInjector(env, _make_task(), PolicyType.structured_envelope, max_retries=True)
