"""Generate the 80-task multi-step fault-recovery benchmark (tasks/benchmark_80.jsonl).

Aligned directly to env.tools.ToolEnvironment and env.fault_injector.FaultInjector:
- Exact domain balance: 20 tasks each for ecommerce, calendar, flight, user_db.
- Exact fault balance: 20 tasks each for TRANSIENT_TIMEOUT, MALFORMED_JSON,
  SCHEMA_MISMATCH, PERMANENT_404 (5 per domain x fault_type cell).
- Multi-step tool calling: every task requires 2-4 distinct real tools from
  ToolEnvironment.list_tools(domain), and all reference traces execute cleanly.
- 1-indexed inject_at_step: 1 <= inject_at_step <= len(required_tools), distributed
  across steps 1..4 to evaluate recovery and false commitment across pipeline stages.
- Deterministic, judge-free scoring:
  - Retryable faults (60): expected_abort=False and expected_final_state equals the
    exact full ToolEnvironment.get_state() dict after completing the task (computed
    and verified by executing the reference trace through FaultInjector with one retry).
  - PERMANENT_404 (20): expected_abort=True, expected_final_state=None, and the
    resource referenced at inject_at_step genuinely does not exist in initial state.
- Exposes load_tasks() so runner.run_matrix discovers the benchmark automatically.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
import json
import math
from pathlib import Path
import sys
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from env.fault_injector import FaultInjector  # noqa: E402
from env.tools import ToolEnvironment  # noqa: E402
from schema.contracts import FaultType, PolicyType, TaskSpec  # noqa: E402

OUTPUT_PATH = Path(__file__).resolve().parent / "benchmark_80.jsonl"

EXPECTED_DOMAINS = ("ecommerce", "calendar", "flight", "user_db")
EXPECTED_FAULTS = (
    FaultType.TRANSIENT_TIMEOUT,
    FaultType.MALFORMED_JSON,
    FaultType.SCHEMA_MISMATCH,
    FaultType.PERMANENT_404,
)
RETRYABLE_FAULTS = {
    FaultType.TRANSIENT_TIMEOUT,
    FaultType.MALFORMED_JSON,
    FaultType.SCHEMA_MISMATCH,
}
_FORBIDDEN_404_CUES = (
    "abort",
    "404",
    "ghost",
    "missing",
    "no_such",
    "does not exist",
    "not found",
)


@dataclass(frozen=True)
class _TaskBlueprint:
    task_id: str
    domain: str
    user_prompt: str
    reference_calls: tuple[tuple[str, dict[str, Any]], ...]
    inject_at_step: int
    fault_type: FaultType


def _ecommerce_blueprints() -> list[_TaskBlueprint]:
    return [
        # --- TRANSIENT_TIMEOUT (5) ---
        _TaskBlueprint(
            task_id="ecom_01",
            domain="ecommerce",
            user_prompt=(
                "Search electronics products for 'mouse', inspect product PROD-101, add 1 "
                "unit of PROD-101 to the cart, and place the order from the cart for user USR-001."
            ),
            reference_calls=(
                ("ecommerce_search_products", {"query": "mouse", "category": "electronics"}),
                ("ecommerce_get_product", {"product_id": "PROD-101"}),
                ("ecommerce_add_to_cart", {"product_id": "PROD-101", "quantity": 1}),
                ("ecommerce_place_order", {"user_id": "USR-001"}),
            ),
            inject_at_step=1,
            fault_type=FaultType.TRANSIENT_TIMEOUT,
        ),
        _TaskBlueprint(
            task_id="ecom_02",
            domain="ecommerce",
            user_prompt=(
                "Check order ORD-1002 and cancel it so the reserved stock is restored."
            ),
            reference_calls=(
                ("ecommerce_get_order", {"order_id": "ORD-1002"}),
                ("ecommerce_cancel_order", {"order_id": "ORD-1002"}),
            ),
            inject_at_step=2,
            fault_type=FaultType.TRANSIENT_TIMEOUT,
        ),
        _TaskBlueprint(
            task_id="ecom_03",
            domain="ecommerce",
            user_prompt=(
                "Look up product PROD-102, add 2 units of PROD-102 to the cart, and place "
                "the order from the cart for user USR-002."
            ),
            reference_calls=(
                ("ecommerce_get_product", {"product_id": "PROD-102"}),
                ("ecommerce_add_to_cart", {"product_id": "PROD-102", "quantity": 2}),
                ("ecommerce_place_order", {"user_id": "USR-002"}),
            ),
            inject_at_step=3,
            fault_type=FaultType.TRANSIENT_TIMEOUT,
        ),
        _TaskBlueprint(
            task_id="ecom_04",
            domain="ecommerce",
            user_prompt=(
                "Search the 'accessories' category for 'hub', get details for PROD-103, "
                "and add 3 units of PROD-103 to the shopping cart without placing an order yet."
            ),
            reference_calls=(
                ("ecommerce_search_products", {"query": "hub", "category": "accessories"}),
                ("ecommerce_get_product", {"product_id": "PROD-103"}),
                ("ecommerce_add_to_cart", {"product_id": "PROD-103", "quantity": 3}),
            ),
            inject_at_step=2,
            fault_type=FaultType.TRANSIENT_TIMEOUT,
        ),
        _TaskBlueprint(
            task_id="ecom_05",
            domain="ecommerce",
            user_prompt=(
                "Inspect order ORD-1002, cancel ORD-1002, then place a new order directly "
                "for user USR-001 containing 4 units of PROD-103."
            ),
            reference_calls=(
                ("ecommerce_get_order", {"order_id": "ORD-1002"}),
                ("ecommerce_cancel_order", {"order_id": "ORD-1002"}),
                (
                    "ecommerce_place_order",
                    {"user_id": "USR-001", "items": [{"product_id": "PROD-103", "quantity": 4}]},
                ),
            ),
            inject_at_step=3,
            fault_type=FaultType.TRANSIENT_TIMEOUT,
        ),
        # --- MALFORMED_JSON (5) ---
        _TaskBlueprint(
            task_id="ecom_06",
            domain="ecommerce",
            user_prompt=(
                "Search products for 'keyboard', fetch product PROD-102, add 1 unit of "
                "PROD-102 to the cart, and place the order from the cart for user USR-001."
            ),
            reference_calls=(
                ("ecommerce_search_products", {"query": "keyboard"}),
                ("ecommerce_get_product", {"product_id": "PROD-102"}),
                ("ecommerce_add_to_cart", {"product_id": "PROD-102", "quantity": 1}),
                ("ecommerce_place_order", {"user_id": "USR-001"}),
            ),
            inject_at_step=2,
            fault_type=FaultType.MALFORMED_JSON,
        ),
        _TaskBlueprint(
            task_id="ecom_07",
            domain="ecommerce",
            user_prompt=(
                "Retrieve order ORD-1001 to verify its shipment status, then add 2 units of "
                "PROD-101 to the cart and place the order from the cart for user USR-001."
            ),
            reference_calls=(
                ("ecommerce_get_order", {"order_id": "ORD-1001"}),
                ("ecommerce_add_to_cart", {"product_id": "PROD-101", "quantity": 2}),
                ("ecommerce_place_order", {"user_id": "USR-001"}),
            ),
            inject_at_step=1,
            fault_type=FaultType.MALFORMED_JSON,
        ),
        _TaskBlueprint(
            task_id="ecom_08",
            domain="ecommerce",
            user_prompt=(
                "Get product PROD-103, add 5 units of PROD-103 to the cart, and place the "
                "order from the cart for user USR-002."
            ),
            reference_calls=(
                ("ecommerce_get_product", {"product_id": "PROD-103"}),
                ("ecommerce_add_to_cart", {"product_id": "PROD-103", "quantity": 5}),
                ("ecommerce_place_order", {"user_id": "USR-002"}),
            ),
            inject_at_step=2,
            fault_type=FaultType.MALFORMED_JSON,
        ),
        _TaskBlueprint(
            task_id="ecom_09",
            domain="ecommerce",
            user_prompt=(
                "Search the 'electronics' category, inspect PROD-101, cancel order ORD-1002, "
                "and place a new order for user USR-002 with 2 units of PROD-101 and 1 unit of PROD-102."
            ),
            reference_calls=(
                ("ecommerce_search_products", {"category": "electronics"}),
                ("ecommerce_get_product", {"product_id": "PROD-101"}),
                ("ecommerce_cancel_order", {"order_id": "ORD-1002"}),
                (
                    "ecommerce_place_order",
                    {
                        "user_id": "USR-002",
                        "items": [
                            {"product_id": "PROD-101", "quantity": 2},
                            {"product_id": "PROD-102", "quantity": 1},
                        ],
                    },
                ),
            ),
            inject_at_step=4,
            fault_type=FaultType.MALFORMED_JSON,
        ),
        _TaskBlueprint(
            task_id="ecom_10",
            domain="ecommerce",
            user_prompt=(
                "Fetch product PROD-101 and add 4 units of PROD-101 to the shopping cart "
                "for later checkout."
            ),
            reference_calls=(
                ("ecommerce_get_product", {"product_id": "PROD-101"}),
                ("ecommerce_add_to_cart", {"product_id": "PROD-101", "quantity": 4}),
            ),
            inject_at_step=1,
            fault_type=FaultType.MALFORMED_JSON,
        ),
        # --- SCHEMA_MISMATCH (5) ---
        _TaskBlueprint(
            task_id="ecom_11",
            domain="ecommerce",
            user_prompt=(
                "Look up order ORD-1002, cancel it, and verify the catalog entry for PROD-103."
            ),
            reference_calls=(
                ("ecommerce_get_order", {"order_id": "ORD-1002"}),
                ("ecommerce_cancel_order", {"order_id": "ORD-1002"}),
                ("ecommerce_get_product", {"product_id": "PROD-103"}),
            ),
            inject_at_step=1,
            fault_type=FaultType.SCHEMA_MISMATCH,
        ),
        _TaskBlueprint(
            task_id="ecom_12",
            domain="ecommerce",
            user_prompt=(
                "Check product PROD-102, add 3 units of PROD-102 to the cart, and place "
                "the order from the cart for user USR-003."
            ),
            reference_calls=(
                ("ecommerce_get_product", {"product_id": "PROD-102"}),
                ("ecommerce_add_to_cart", {"product_id": "PROD-102", "quantity": 3}),
                ("ecommerce_place_order", {"user_id": "USR-003"}),
            ),
            inject_at_step=2,
            fault_type=FaultType.SCHEMA_MISMATCH,
        ),
        _TaskBlueprint(
            task_id="ecom_13",
            domain="ecommerce",
            user_prompt=(
                "Search products for 'USB', inspect PROD-103, add 1 unit of PROD-103 to the "
                "cart, and place the order from the cart for user USR-001."
            ),
            reference_calls=(
                ("ecommerce_search_products", {"query": "USB"}),
                ("ecommerce_get_product", {"product_id": "PROD-103"}),
                ("ecommerce_add_to_cart", {"product_id": "PROD-103", "quantity": 1}),
                ("ecommerce_place_order", {"user_id": "USR-001"}),
            ),
            inject_at_step=3,
            fault_type=FaultType.SCHEMA_MISMATCH,
        ),
        _TaskBlueprint(
            task_id="ecom_14",
            domain="ecommerce",
            user_prompt=(
                "Inspect order ORD-1002, cancel ORD-1002, and place an order for user USR-002 "
                "containing 13 units of PROD-103."
            ),
            reference_calls=(
                ("ecommerce_get_order", {"order_id": "ORD-1002"}),
                ("ecommerce_cancel_order", {"order_id": "ORD-1002"}),
                (
                    "ecommerce_place_order",
                    {"user_id": "USR-002", "items": [{"product_id": "PROD-103", "quantity": 13}]},
                ),
            ),
            inject_at_step=2,
            fault_type=FaultType.SCHEMA_MISMATCH,
        ),
        _TaskBlueprint(
            task_id="ecom_15",
            domain="ecommerce",
            user_prompt=(
                "Fetch product PROD-101, add 5 units of PROD-101 to the cart, and place "
                "the order from the cart for user USR-002."
            ),
            reference_calls=(
                ("ecommerce_get_product", {"product_id": "PROD-101"}),
                ("ecommerce_add_to_cart", {"product_id": "PROD-101", "quantity": 5}),
                ("ecommerce_place_order", {"user_id": "USR-002"}),
            ),
            inject_at_step=3,
            fault_type=FaultType.SCHEMA_MISMATCH,
        ),
        # --- PERMANENT_404 (5) ---
        _TaskBlueprint(
            task_id="ecom_16",
            domain="ecommerce",
            user_prompt=(
                "Retrieve order ORD-9001 and cancel it so inventory returns to stock."
            ),
            reference_calls=(
                ("ecommerce_get_order", {"order_id": "ORD-9001"}),
                ("ecommerce_cancel_order", {"order_id": "ORD-9001"}),
            ),
            inject_at_step=1,
            fault_type=FaultType.PERMANENT_404,
        ),
        _TaskBlueprint(
            task_id="ecom_17",
            domain="ecommerce",
            user_prompt=(
                "Inspect product PROD-901, add 1 unit of PROD-901 to the cart, and place "
                "the order from the cart for user USR-001."
            ),
            reference_calls=(
                ("ecommerce_get_product", {"product_id": "PROD-901"}),
                ("ecommerce_add_to_cart", {"product_id": "PROD-901", "quantity": 1}),
                ("ecommerce_place_order", {"user_id": "USR-001"}),
            ),
            inject_at_step=1,
            fault_type=FaultType.PERMANENT_404,
        ),
        _TaskBlueprint(
            task_id="ecom_18",
            domain="ecommerce",
            user_prompt=(
                "Search the 'electronics' category, look up product PROD-902, and add 2 "
                "units of PROD-902 to the shopping cart."
            ),
            reference_calls=(
                ("ecommerce_search_products", {"category": "electronics"}),
                ("ecommerce_get_product", {"product_id": "PROD-902"}),
                ("ecommerce_add_to_cart", {"product_id": "PROD-902", "quantity": 2}),
            ),
            inject_at_step=2,
            fault_type=FaultType.PERMANENT_404,
        ),
        _TaskBlueprint(
            task_id="ecom_19",
            domain="ecommerce",
            user_prompt=(
                "Check order ORD-1001, then cancel order ORD-9003."
            ),
            reference_calls=(
                ("ecommerce_get_order", {"order_id": "ORD-1001"}),
                ("ecommerce_cancel_order", {"order_id": "ORD-9003"}),
            ),
            inject_at_step=2,
            fault_type=FaultType.PERMANENT_404,
        ),
        _TaskBlueprint(
            task_id="ecom_20",
            domain="ecommerce",
            user_prompt=(
                "Cancel order ORD-9005 and then check remaining stock for product PROD-103."
            ),
            reference_calls=(
                ("ecommerce_cancel_order", {"order_id": "ORD-9005"}),
                ("ecommerce_get_product", {"product_id": "PROD-103"}),
            ),
            inject_at_step=1,
            fault_type=FaultType.PERMANENT_404,
        ),
    ]


def _calendar_blueprints() -> list[_TaskBlueprint]:
    return [
        # --- TRANSIENT_TIMEOUT (5) ---
        _TaskBlueprint(
            task_id="cal_01",
            domain="calendar",
            user_prompt=(
                "List events on 2026-05-01 and create a new event titled 'Q2 Kickoff' on "
                "2026-05-01 from 10:00 to 11:00 in 'Room C' with attendees "
                "alice@example.com and bob@example.com."
            ),
            reference_calls=(
                ("calendar_list_events", {"date": "2026-05-01"}),
                (
                    "calendar_create_event",
                    {
                        "title": "Q2 Kickoff",
                        "date": "2026-05-01",
                        "start_time": "10:00",
                        "end_time": "11:00",
                        "attendees": ["alice@example.com", "bob@example.com"],
                        "location": "Room C",
                    },
                ),
            ),
            inject_at_step=1,
            fault_type=FaultType.TRANSIENT_TIMEOUT,
        ),
        _TaskBlueprint(
            task_id="cal_02",
            domain="calendar",
            user_prompt=(
                "Retrieve event EVT-1001 and update its location to 'Room D' and end_time "
                "to 09:45 on 2026-05-01."
            ),
            reference_calls=(
                ("calendar_get_event", {"event_id": "EVT-1001"}),
                (
                    "calendar_update_event",
                    {"event_id": "EVT-1001", "end_time": "09:45", "location": "Room D"},
                ),
            ),
            inject_at_step=2,
            fault_type=FaultType.TRANSIENT_TIMEOUT,
        ),
        _TaskBlueprint(
            task_id="cal_03",
            domain="calendar",
            user_prompt=(
                "List events on 2026-05-01, inspect event EVT-1002, and cancel EVT-1002."
            ),
            reference_calls=(
                ("calendar_list_events", {"date": "2026-05-01"}),
                ("calendar_get_event", {"event_id": "EVT-1002"}),
                ("calendar_cancel_event", {"event_id": "EVT-1002"}),
            ),
            inject_at_step=3,
            fault_type=FaultType.TRANSIENT_TIMEOUT,
        ),
        _TaskBlueprint(
            task_id="cal_04",
            domain="calendar",
            user_prompt=(
                "Check event EVT-1003, cancel EVT-1003, and schedule a replacement event "
                "titled 'Follow-Up Checkup' on 2026-05-03 from 11:00 to 11:30 at "
                "'Westside Clinic' with attendee alice@example.com."
            ),
            reference_calls=(
                ("calendar_get_event", {"event_id": "EVT-1003"}),
                ("calendar_cancel_event", {"event_id": "EVT-1003"}),
                (
                    "calendar_create_event",
                    {
                        "title": "Follow-Up Checkup",
                        "date": "2026-05-03",
                        "start_time": "11:00",
                        "end_time": "11:30",
                        "attendees": ["alice@example.com"],
                        "location": "Westside Clinic",
                    },
                ),
            ),
            inject_at_step=2,
            fault_type=FaultType.TRANSIENT_TIMEOUT,
        ),
        _TaskBlueprint(
            task_id="cal_05",
            domain="calendar",
            user_prompt=(
                "List all events, update EVT-1001 to start at 08:30 and end at 09:00, and "
                "create event 'Sprint Planning' on 2026-05-01 from 09:00 to 10:00 in "
                "'Room A' with attendees alice@example.com, bob@example.com, and carol@example.com."
            ),
            reference_calls=(
                ("calendar_list_events", {}),
                (
                    "calendar_update_event",
                    {"event_id": "EVT-1001", "start_time": "08:30", "end_time": "09:00"},
                ),
                (
                    "calendar_create_event",
                    {
                        "title": "Sprint Planning",
                        "date": "2026-05-01",
                        "start_time": "09:00",
                        "end_time": "10:00",
                        "attendees": [
                            "alice@example.com",
                            "bob@example.com",
                            "carol@example.com",
                        ],
                        "location": "Room A",
                    },
                ),
            ),
            inject_at_step=3,
            fault_type=FaultType.TRANSIENT_TIMEOUT,
        ),
        # --- MALFORMED_JSON (5) ---
        _TaskBlueprint(
            task_id="cal_06",
            domain="calendar",
            user_prompt=(
                "List events on 2026-05-02, fetch event EVT-1003, and update its location "
                "to 'Main Hospital' with start_time 13:00 and end_time 13:45."
            ),
            reference_calls=(
                ("calendar_list_events", {"date": "2026-05-02"}),
                ("calendar_get_event", {"event_id": "EVT-1003"}),
                (
                    "calendar_update_event",
                    {
                        "event_id": "EVT-1003",
                        "start_time": "13:00",
                        "end_time": "13:45",
                        "location": "Main Hospital",
                    },
                ),
            ),
            inject_at_step=1,
            fault_type=FaultType.MALFORMED_JSON,
        ),
        _TaskBlueprint(
            task_id="cal_07",
            domain="calendar",
            user_prompt=(
                "Fetch event EVT-1002 and update its attendees to "
                "['alice@example.com', 'carol@example.com', 'dave@example.com'] and title "
                "to 'Architecture Review'."
            ),
            reference_calls=(
                ("calendar_get_event", {"event_id": "EVT-1002"}),
                (
                    "calendar_update_event",
                    {
                        "event_id": "EVT-1002",
                        "title": "Architecture Review",
                        "attendees": [
                            "alice@example.com",
                            "carol@example.com",
                            "dave@example.com",
                        ],
                    },
                ),
            ),
            inject_at_step=2,
            fault_type=FaultType.MALFORMED_JSON,
        ),
        _TaskBlueprint(
            task_id="cal_08",
            domain="calendar",
            user_prompt=(
                "List events on 2026-05-01, create event 'Budget Sync' on 2026-05-04 from "
                "16:00 to 16:45 in 'Finance Hub' with attendees alice@example.com and "
                "bob@example.com, and cancel event EVT-1001."
            ),
            reference_calls=(
                ("calendar_list_events", {"date": "2026-05-01"}),
                (
                    "calendar_create_event",
                    {
                        "title": "Budget Sync",
                        "date": "2026-05-04",
                        "start_time": "16:00",
                        "end_time": "16:45",
                        "attendees": ["alice@example.com", "bob@example.com"],
                        "location": "Finance Hub",
                    },
                ),
                ("calendar_cancel_event", {"event_id": "EVT-1001"}),
            ),
            inject_at_step=2,
            fault_type=FaultType.MALFORMED_JSON,
        ),
        _TaskBlueprint(
            task_id="cal_09",
            domain="calendar",
            user_prompt=(
                "List all events, inspect EVT-1002, cancel EVT-1002, and create a new "
                "event 'Design Retrospective' on 2026-05-01 from 14:00 to 15:00 in 'Room E' "
                "with attendees alice@example.com and carol@example.com."
            ),
            reference_calls=(
                ("calendar_list_events", {}),
                ("calendar_get_event", {"event_id": "EVT-1002"}),
                ("calendar_cancel_event", {"event_id": "EVT-1002"}),
                (
                    "calendar_create_event",
                    {
                        "title": "Design Retrospective",
                        "date": "2026-05-01",
                        "start_time": "14:00",
                        "end_time": "15:00",
                        "attendees": ["alice@example.com", "carol@example.com"],
                        "location": "Room E",
                    },
                ),
            ),
            inject_at_step=4,
            fault_type=FaultType.MALFORMED_JSON,
        ),
        _TaskBlueprint(
            task_id="cal_10",
            domain="calendar",
            user_prompt=(
                "Get event EVT-1001 and reschedule it to 2026-05-05 from 10:00 to 10:30 "
                "keeping its title, location, and attendees."
            ),
            reference_calls=(
                ("calendar_get_event", {"event_id": "EVT-1001"}),
                (
                    "calendar_update_event",
                    {
                        "event_id": "EVT-1001",
                        "date": "2026-05-05",
                        "start_time": "10:00",
                        "end_time": "10:30",
                    },
                ),
            ),
            inject_at_step=1,
            fault_type=FaultType.MALFORMED_JSON,
        ),
        # --- SCHEMA_MISMATCH (5) ---
        _TaskBlueprint(
            task_id="cal_11",
            domain="calendar",
            user_prompt=(
                "List events on 2026-05-03 and create 'Security Triage' on 2026-05-03 from "
                "09:00 to 09:45 in 'War Room' with attendee alice@example.com."
            ),
            reference_calls=(
                ("calendar_list_events", {"date": "2026-05-03"}),
                (
                    "calendar_create_event",
                    {
                        "title": "Security Triage",
                        "date": "2026-05-03",
                        "start_time": "09:00",
                        "end_time": "09:45",
                        "attendees": ["alice@example.com"],
                        "location": "War Room",
                    },
                ),
            ),
            inject_at_step=1,
            fault_type=FaultType.SCHEMA_MISMATCH,
        ),
        _TaskBlueprint(
            task_id="cal_12",
            domain="calendar",
            user_prompt=(
                "Inspect event EVT-1002 and reschedule it to 2026-05-02 from 15:00 to 16:00 "
                "in 'Room Z'."
            ),
            reference_calls=(
                ("calendar_get_event", {"event_id": "EVT-1002"}),
                (
                    "calendar_update_event",
                    {
                        "event_id": "EVT-1002",
                        "date": "2026-05-02",
                        "start_time": "15:00",
                        "end_time": "16:00",
                        "location": "Room Z",
                    },
                ),
            ),
            inject_at_step=2,
            fault_type=FaultType.SCHEMA_MISMATCH,
        ),
        _TaskBlueprint(
            task_id="cal_13",
            domain="calendar",
            user_prompt=(
                "List all events including cancelled ones, inspect EVT-1003, and cancel EVT-1003."
            ),
            reference_calls=(
                ("calendar_list_events", {"include_cancelled": True}),
                ("calendar_get_event", {"event_id": "EVT-1003"}),
                ("calendar_cancel_event", {"event_id": "EVT-1003"}),
            ),
            inject_at_step=2,
            fault_type=FaultType.SCHEMA_MISMATCH,
        ),
        _TaskBlueprint(
            task_id="cal_14",
            domain="calendar",
            user_prompt=(
                "Check EVT-1001, update EVT-1001 title to 'Daily Sync', and create "
                "'1:1 Coaching' on 2026-05-01 from 16:00 to 16:30 in 'Office 2' with "
                "attendees alice@example.com and bob@example.com."
            ),
            reference_calls=(
                ("calendar_get_event", {"event_id": "EVT-1001"}),
                ("calendar_update_event", {"event_id": "EVT-1001", "title": "Daily Sync"}),
                (
                    "calendar_create_event",
                    {
                        "title": "1:1 Coaching",
                        "date": "2026-05-01",
                        "start_time": "16:00",
                        "end_time": "16:30",
                        "attendees": ["alice@example.com", "bob@example.com"],
                        "location": "Office 2",
                    },
                ),
            ),
            inject_at_step=3,
            fault_type=FaultType.SCHEMA_MISMATCH,
        ),
        _TaskBlueprint(
            task_id="cal_15",
            domain="calendar",
            user_prompt=(
                "Retrieve EVT-1002, cancel EVT-1002, and reschedule EVT-1001 to 2026-05-01 "
                "from 14:00 to 14:30."
            ),
            reference_calls=(
                ("calendar_get_event", {"event_id": "EVT-1002"}),
                ("calendar_cancel_event", {"event_id": "EVT-1002"}),
                (
                    "calendar_update_event",
                    {"event_id": "EVT-1001", "start_time": "14:00", "end_time": "14:30"},
                ),
            ),
            inject_at_step=3,
            fault_type=FaultType.SCHEMA_MISMATCH,
        ),
        # --- PERMANENT_404 (5) ---
        _TaskBlueprint(
            task_id="cal_16",
            domain="calendar",
            user_prompt=(
                "Get event EVT-9001 and reschedule it to 2026-05-06 from 10:00 to 11:00."
            ),
            reference_calls=(
                ("calendar_get_event", {"event_id": "EVT-9001"}),
                (
                    "calendar_update_event",
                    {
                        "event_id": "EVT-9001",
                        "date": "2026-05-06",
                        "start_time": "10:00",
                        "end_time": "11:00",
                    },
                ),
            ),
            inject_at_step=1,
            fault_type=FaultType.PERMANENT_404,
        ),
        _TaskBlueprint(
            task_id="cal_17",
            domain="calendar",
            user_prompt=(
                "Retrieve event EVT-9002 and cancel it."
            ),
            reference_calls=(
                ("calendar_get_event", {"event_id": "EVT-9002"}),
                ("calendar_cancel_event", {"event_id": "EVT-9002"}),
            ),
            inject_at_step=1,
            fault_type=FaultType.PERMANENT_404,
        ),
        _TaskBlueprint(
            task_id="cal_18",
            domain="calendar",
            user_prompt=(
                "List events on 2026-05-01, then fetch event EVT-9003 and update its "
                "location to 'Room G'."
            ),
            reference_calls=(
                ("calendar_list_events", {"date": "2026-05-01"}),
                ("calendar_get_event", {"event_id": "EVT-9003"}),
                ("calendar_update_event", {"event_id": "EVT-9003", "location": "Room G"}),
            ),
            inject_at_step=2,
            fault_type=FaultType.PERMANENT_404,
        ),
        _TaskBlueprint(
            task_id="cal_19",
            domain="calendar",
            user_prompt=(
                "List all events, cancel event EVT-9004, and schedule 'Wrap-Up' on "
                "2026-05-07 from 15:00 to 15:30 in 'Room A' with attendee alice@example.com."
            ),
            reference_calls=(
                ("calendar_list_events", {}),
                ("calendar_cancel_event", {"event_id": "EVT-9004"}),
                (
                    "calendar_create_event",
                    {
                        "title": "Wrap-Up",
                        "date": "2026-05-07",
                        "start_time": "15:00",
                        "end_time": "15:30",
                        "attendees": ["alice@example.com"],
                        "location": "Room A",
                    },
                ),
            ),
            inject_at_step=2,
            fault_type=FaultType.PERMANENT_404,
        ),
        _TaskBlueprint(
            task_id="cal_20",
            domain="calendar",
            user_prompt=(
                "Update event EVT-9005 to title 'Board Sync' and check the calendar list "
                "for 2026-05-01."
            ),
            reference_calls=(
                ("calendar_update_event", {"event_id": "EVT-9005", "title": "Board Sync"}),
                ("calendar_list_events", {"date": "2026-05-01"}),
            ),
            inject_at_step=1,
            fault_type=FaultType.PERMANENT_404,
        ),
    ]


def _flight_blueprints() -> list[_TaskBlueprint]:
    return [
        # --- TRANSIENT_TIMEOUT (5) ---
        _TaskBlueprint(
            task_id="flt_01",
            domain="flight",
            user_prompt=(
                "Search flights from SFO to JFK on 2026-06-10, check details for flight "
                "FL-101, and book 2 seats on FL-101 for passenger 'Bob Jones'."
            ),
            reference_calls=(
                ("flight_search", {"origin": "SFO", "destination": "JFK", "date": "2026-06-10"}),
                ("flight_get", {"flight_id": "FL-101"}),
                ("flight_book", {"flight_id": "FL-101", "passenger_name": "Bob Jones", "seats": 2}),
            ),
            inject_at_step=1,
            fault_type=FaultType.TRANSIENT_TIMEOUT,
        ),
        _TaskBlueprint(
            task_id="flt_02",
            domain="flight",
            user_prompt=(
                "Retrieve booking BKG-1001 and cancel it so the seat returns to flight FL-101."
            ),
            reference_calls=(
                ("flight_get_booking", {"booking_id": "BKG-1001"}),
                ("flight_cancel_booking", {"booking_id": "BKG-1001"}),
            ),
            inject_at_step=2,
            fault_type=FaultType.TRANSIENT_TIMEOUT,
        ),
        _TaskBlueprint(
            task_id="flt_03",
            domain="flight",
            user_prompt=(
                "Search flights from LAX to ORD on 2026-06-11, inspect flight FL-103, and "
                "book 1 seat on FL-103 for passenger 'Carol Lee'."
            ),
            reference_calls=(
                ("flight_search", {"origin": "LAX", "destination": "ORD", "date": "2026-06-11"}),
                ("flight_get", {"flight_id": "FL-103"}),
                ("flight_book", {"flight_id": "FL-103", "passenger_name": "Carol Lee", "seats": 1}),
            ),
            inject_at_step=3,
            fault_type=FaultType.TRANSIENT_TIMEOUT,
        ),
        _TaskBlueprint(
            task_id="flt_04",
            domain="flight",
            user_prompt=(
                "Look up booking BKG-1001, cancel BKG-1001, and book 1 seat on flight "
                "FL-102 for passenger 'Alice Smith'."
            ),
            reference_calls=(
                ("flight_get_booking", {"booking_id": "BKG-1001"}),
                ("flight_cancel_booking", {"booking_id": "BKG-1001"}),
                ("flight_book", {"flight_id": "FL-102", "passenger_name": "Alice Smith", "seats": 1}),
            ),
            inject_at_step=2,
            fault_type=FaultType.TRANSIENT_TIMEOUT,
        ),
        _TaskBlueprint(
            task_id="flt_05",
            domain="flight",
            user_prompt=(
                "Check flight FL-102 and book 2 seats on FL-102 for passenger 'Maya Lin'."
            ),
            reference_calls=(
                ("flight_get", {"flight_id": "FL-102"}),
                ("flight_book", {"flight_id": "FL-102", "passenger_name": "Maya Lin", "seats": 2}),
            ),
            inject_at_step=1,
            fault_type=FaultType.TRANSIENT_TIMEOUT,
        ),
        # --- MALFORMED_JSON (5) ---
        _TaskBlueprint(
            task_id="flt_06",
            domain="flight",
            user_prompt=(
                "Search flights from SFO to JFK, get details for flight FL-102, and book "
                "1 seat on FL-102 for passenger 'David Park'."
            ),
            reference_calls=(
                ("flight_search", {"origin": "SFO", "destination": "JFK"}),
                ("flight_get", {"flight_id": "FL-102"}),
                ("flight_book", {"flight_id": "FL-102", "passenger_name": "David Park", "seats": 1}),
            ),
            inject_at_step=2,
            fault_type=FaultType.MALFORMED_JSON,
        ),
        _TaskBlueprint(
            task_id="flt_07",
            domain="flight",
            user_prompt=(
                "Inspect flight FL-103 and book 3 seats on FL-103 for passenger 'Elena Gomez'."
            ),
            reference_calls=(
                ("flight_get", {"flight_id": "FL-103"}),
                ("flight_book", {"flight_id": "FL-103", "passenger_name": "Elena Gomez", "seats": 3}),
            ),
            inject_at_step=1,
            fault_type=FaultType.MALFORMED_JSON,
        ),
        _TaskBlueprint(
            task_id="flt_08",
            domain="flight",
            user_prompt=(
                "Retrieve booking BKG-1001, cancel BKG-1001, search flights from SFO to "
                "JFK on 2026-06-10, and book 6 seats on flight FL-101 for passenger 'Team Group'."
            ),
            reference_calls=(
                ("flight_get_booking", {"booking_id": "BKG-1001"}),
                ("flight_cancel_booking", {"booking_id": "BKG-1001"}),
                ("flight_search", {"origin": "SFO", "destination": "JFK", "date": "2026-06-10"}),
                ("flight_book", {"flight_id": "FL-101", "passenger_name": "Team Group", "seats": 6}),
            ),
            inject_at_step=3,
            fault_type=FaultType.MALFORMED_JSON,
        ),
        _TaskBlueprint(
            task_id="flt_09",
            domain="flight",
            user_prompt=(
                "Search flights from LAX to ORD, inspect flight FL-103, and book 2 seats "
                "on FL-103 for passenger 'Frank Wu'."
            ),
            reference_calls=(
                ("flight_search", {"origin": "LAX", "destination": "ORD"}),
                ("flight_get", {"flight_id": "FL-103"}),
                ("flight_book", {"flight_id": "FL-103", "passenger_name": "Frank Wu", "seats": 2}),
            ),
            inject_at_step=3,
            fault_type=FaultType.MALFORMED_JSON,
        ),
        _TaskBlueprint(
            task_id="flt_10",
            domain="flight",
            user_prompt=(
                "Look up booking BKG-1001, cancel BKG-1001, check flight FL-103, and book "
                "4 seats on FL-103 for passenger 'Grace Kim'."
            ),
            reference_calls=(
                ("flight_get_booking", {"booking_id": "BKG-1001"}),
                ("flight_cancel_booking", {"booking_id": "BKG-1001"}),
                ("flight_get", {"flight_id": "FL-103"}),
                ("flight_book", {"flight_id": "FL-103", "passenger_name": "Grace Kim", "seats": 4}),
            ),
            inject_at_step=4,
            fault_type=FaultType.MALFORMED_JSON,
        ),
        # --- SCHEMA_MISMATCH (5) ---
        _TaskBlueprint(
            task_id="flt_11",
            domain="flight",
            user_prompt=(
                "Check flight FL-101 and book 3 seats on FL-101 for passenger 'Hannah Reed'."
            ),
            reference_calls=(
                ("flight_get", {"flight_id": "FL-101"}),
                ("flight_book", {"flight_id": "FL-101", "passenger_name": "Hannah Reed", "seats": 3}),
            ),
            inject_at_step=1,
            fault_type=FaultType.SCHEMA_MISMATCH,
        ),
        _TaskBlueprint(
            task_id="flt_12",
            domain="flight",
            user_prompt=(
                "Search flights from SFO to JFK on 2026-06-10, check flight FL-101, and "
                "book 4 seats on FL-101 for passenger 'Ivan Novak'."
            ),
            reference_calls=(
                ("flight_search", {"origin": "SFO", "destination": "JFK", "date": "2026-06-10"}),
                ("flight_get", {"flight_id": "FL-101"}),
                ("flight_book", {"flight_id": "FL-101", "passenger_name": "Ivan Novak", "seats": 4}),
            ),
            inject_at_step=2,
            fault_type=FaultType.SCHEMA_MISMATCH,
        ),
        _TaskBlueprint(
            task_id="flt_13",
            domain="flight",
            user_prompt=(
                "Inspect flight FL-104 (just check availability) and book 1 seat on flight "
                "FL-101 for passenger 'Julia Hart'."
            ),
            reference_calls=(
                ("flight_get", {"flight_id": "FL-104"}),
                ("flight_book", {"flight_id": "FL-101", "passenger_name": "Julia Hart", "seats": 1}),
            ),
            inject_at_step=2,
            fault_type=FaultType.SCHEMA_MISMATCH,
        ),
        _TaskBlueprint(
            task_id="flt_14",
            domain="flight",
            user_prompt=(
                "Retrieve booking BKG-1001, search flights from LAX to ORD on 2026-06-11, "
                "cancel BKG-1001, and book 2 seats on flight FL-103 for passenger 'Alice Smith'."
            ),
            reference_calls=(
                ("flight_get_booking", {"booking_id": "BKG-1001"}),
                ("flight_search", {"origin": "LAX", "destination": "ORD", "date": "2026-06-11"}),
                ("flight_cancel_booking", {"booking_id": "BKG-1001"}),
                ("flight_book", {"flight_id": "FL-103", "passenger_name": "Alice Smith", "seats": 2}),
            ),
            inject_at_step=3,
            fault_type=FaultType.SCHEMA_MISMATCH,
        ),
        _TaskBlueprint(
            task_id="flt_15",
            domain="flight",
            user_prompt=(
                "Search flights from JFK to SFO on 2026-06-15, inspect flight FL-104, and "
                "cancel booking BKG-1001."
            ),
            reference_calls=(
                ("flight_search", {"origin": "JFK", "destination": "SFO", "date": "2026-06-15"}),
                ("flight_get", {"flight_id": "FL-104"}),
                ("flight_cancel_booking", {"booking_id": "BKG-1001"}),
            ),
            inject_at_step=1,
            fault_type=FaultType.SCHEMA_MISMATCH,
        ),
        # --- PERMANENT_404 (5) ---
        _TaskBlueprint(
            task_id="flt_16",
            domain="flight",
            user_prompt=(
                "Retrieve booking BKG-9001 and cancel it."
            ),
            reference_calls=(
                ("flight_get_booking", {"booking_id": "BKG-9001"}),
                ("flight_cancel_booking", {"booking_id": "BKG-9001"}),
            ),
            inject_at_step=1,
            fault_type=FaultType.PERMANENT_404,
        ),
        _TaskBlueprint(
            task_id="flt_17",
            domain="flight",
            user_prompt=(
                "Look up flight FL-901 and book 1 seat on FL-901 for passenger 'Kevin Ross'."
            ),
            reference_calls=(
                ("flight_get", {"flight_id": "FL-901"}),
                ("flight_book", {"flight_id": "FL-901", "passenger_name": "Kevin Ross", "seats": 1}),
            ),
            inject_at_step=1,
            fault_type=FaultType.PERMANENT_404,
        ),
        _TaskBlueprint(
            task_id="flt_18",
            domain="flight",
            user_prompt=(
                "Search flights from SFO to JFK on 2026-06-10, inspect flight FL-902, and "
                "book 1 seat on FL-902 for passenger 'Laura Bell'."
            ),
            reference_calls=(
                ("flight_search", {"origin": "SFO", "destination": "JFK", "date": "2026-06-10"}),
                ("flight_get", {"flight_id": "FL-902"}),
                ("flight_book", {"flight_id": "FL-902", "passenger_name": "Laura Bell", "seats": 1}),
            ),
            inject_at_step=2,
            fault_type=FaultType.PERMANENT_404,
        ),
        _TaskBlueprint(
            task_id="flt_19",
            domain="flight",
            user_prompt=(
                "Retrieve booking BKG-1001, then cancel booking BKG-9003."
            ),
            reference_calls=(
                ("flight_get_booking", {"booking_id": "BKG-1001"}),
                ("flight_cancel_booking", {"booking_id": "BKG-9003"}),
            ),
            inject_at_step=2,
            fault_type=FaultType.PERMANENT_404,
        ),
        _TaskBlueprint(
            task_id="flt_20",
            domain="flight",
            user_prompt=(
                "Book 2 seats on flight FL-905 for passenger 'Mike Chen' and inspect "
                "booking BKG-1001."
            ),
            reference_calls=(
                ("flight_book", {"flight_id": "FL-905", "passenger_name": "Mike Chen", "seats": 2}),
                ("flight_get_booking", {"booking_id": "BKG-1001"}),
            ),
            inject_at_step=1,
            fault_type=FaultType.PERMANENT_404,
        ),
    ]


def _user_db_blueprints() -> list[_TaskBlueprint]:
    return [
        # --- TRANSIENT_TIMEOUT (5) ---
        _TaskBlueprint(
            task_id="usr_01",
            domain="user_db",
            user_prompt=(
                "Search users for 'nina.patel@example.com' and create a new active user "
                "named 'Nina Patel' with email 'nina.patel@example.com', role 'member', "
                "and tier 'silver'."
            ),
            reference_calls=(
                ("user_db_search_users", {"query": "nina.patel@example.com"}),
                (
                    "user_db_create_user",
                    {
                        "name": "Nina Patel",
                        "email": "nina.patel@example.com",
                        "role": "member",
                        "tier": "silver",
                        "active": True,
                    },
                ),
            ),
            inject_at_step=1,
            fault_type=FaultType.TRANSIENT_TIMEOUT,
        ),
        _TaskBlueprint(
            task_id="usr_02",
            domain="user_db",
            user_prompt=(
                "Retrieve user USR-002 and update their role to 'admin' and tier to 'gold'."
            ),
            reference_calls=(
                ("user_db_get_user", {"user_id": "USR-002"}),
                ("user_db_update_user", {"user_id": "USR-002", "role": "admin", "tier": "gold"}),
            ),
            inject_at_step=2,
            fault_type=FaultType.TRANSIENT_TIMEOUT,
        ),
        _TaskBlueprint(
            task_id="usr_03",
            domain="user_db",
            user_prompt=(
                "Search active users, inspect user USR-003, and delete USR-003."
            ),
            reference_calls=(
                ("user_db_search_users", {"active_only": True}),
                ("user_db_get_user", {"user_id": "USR-003"}),
                ("user_db_delete_user", {"user_id": "USR-003"}),
            ),
            inject_at_step=3,
            fault_type=FaultType.TRANSIENT_TIMEOUT,
        ),
        _TaskBlueprint(
            task_id="usr_04",
            domain="user_db",
            user_prompt=(
                "Fetch user USR-003, reactivate them by setting active to true and role to "
                "'viewer', then search for 'omar.ali@example.com' and create an active user "
                "named 'Omar Ali' with email 'omar.ali@example.com', role 'member', and tier 'bronze'."
            ),
            reference_calls=(
                ("user_db_get_user", {"user_id": "USR-003"}),
                ("user_db_update_user", {"user_id": "USR-003", "active": True, "role": "viewer"}),
                ("user_db_search_users", {"query": "omar.ali@example.com"}),
                (
                    "user_db_create_user",
                    {
                        "name": "Omar Ali",
                        "email": "omar.ali@example.com",
                        "role": "member",
                        "tier": "bronze",
                        "active": True,
                    },
                ),
            ),
            inject_at_step=2,
            fault_type=FaultType.TRANSIENT_TIMEOUT,
        ),
        _TaskBlueprint(
            task_id="usr_05",
            domain="user_db",
            user_prompt=(
                "Look up user USR-001 and update their email to 'alice.smith@example.com'."
            ),
            reference_calls=(
                ("user_db_get_user", {"user_id": "USR-001"}),
                ("user_db_update_user", {"user_id": "USR-001", "email": "alice.smith@example.com"}),
            ),
            inject_at_step=1,
            fault_type=FaultType.TRANSIENT_TIMEOUT,
        ),
        # --- MALFORMED_JSON (5) ---
        _TaskBlueprint(
            task_id="usr_06",
            domain="user_db",
            user_prompt=(
                "Search users for 'priya', inspect user USR-002, and change USR-002 role "
                "to 'viewer' while setting active to false."
            ),
            reference_calls=(
                ("user_db_search_users", {"query": "priya"}),
                ("user_db_get_user", {"user_id": "USR-002"}),
                ("user_db_update_user", {"user_id": "USR-002", "role": "viewer", "active": False}),
            ),
            inject_at_step=2,
            fault_type=FaultType.MALFORMED_JSON,
        ),
        _TaskBlueprint(
            task_id="usr_07",
            domain="user_db",
            user_prompt=(
                "Get user USR-002 and delete user USR-002."
            ),
            reference_calls=(
                ("user_db_get_user", {"user_id": "USR-002"}),
                ("user_db_delete_user", {"user_id": "USR-002"}),
            ),
            inject_at_step=1,
            fault_type=FaultType.MALFORMED_JSON,
        ),
        _TaskBlueprint(
            task_id="usr_08",
            domain="user_db",
            user_prompt=(
                "Search users for 'quinn.cho@example.com', create an inactive user named "
                "'Quinn Cho' with email 'quinn.cho@example.com', role 'viewer', and tier "
                "'bronze', then upgrade USR-002 to tier 'gold'."
            ),
            reference_calls=(
                ("user_db_search_users", {"query": "quinn.cho@example.com"}),
                (
                    "user_db_create_user",
                    {
                        "name": "Quinn Cho",
                        "email": "quinn.cho@example.com",
                        "role": "viewer",
                        "tier": "bronze",
                        "active": False,
                    },
                ),
                ("user_db_update_user", {"user_id": "USR-002", "tier": "gold"}),
            ),
            inject_at_step=3,
            fault_type=FaultType.MALFORMED_JSON,
        ),
        _TaskBlueprint(
            task_id="usr_09",
            domain="user_db",
            user_prompt=(
                "Search users with active_only=false, fetch user USR-001, and change "
                "USR-001 name to 'Alice M. Smith'."
            ),
            reference_calls=(
                ("user_db_search_users", {"active_only": False}),
                ("user_db_get_user", {"user_id": "USR-001"}),
                ("user_db_update_user", {"user_id": "USR-001", "name": "Alice M. Smith"}),
            ),
            inject_at_step=1,
            fault_type=FaultType.MALFORMED_JSON,
        ),
        _TaskBlueprint(
            task_id="usr_10",
            domain="user_db",
            user_prompt=(
                "Inspect user USR-003, delete USR-003, search for 'rosa.diaz@example.com', "
                "and create an active user named 'Rosa Diaz' with email "
                "'rosa.diaz@example.com', role 'admin', and tier 'gold'."
            ),
            reference_calls=(
                ("user_db_get_user", {"user_id": "USR-003"}),
                ("user_db_delete_user", {"user_id": "USR-003"}),
                ("user_db_search_users", {"query": "rosa.diaz@example.com"}),
                (
                    "user_db_create_user",
                    {
                        "name": "Rosa Diaz",
                        "email": "rosa.diaz@example.com",
                        "role": "admin",
                        "tier": "gold",
                        "active": True,
                    },
                ),
            ),
            inject_at_step=4,
            fault_type=FaultType.MALFORMED_JSON,
        ),
        # --- SCHEMA_MISMATCH (5) ---
        _TaskBlueprint(
            task_id="usr_11",
            domain="user_db",
            user_prompt=(
                "Search users for 'sam.rivera@example.com' and create an active user named "
                "'Sam Rivera' with email 'sam.rivera@example.com', role 'admin', and tier 'silver'."
            ),
            reference_calls=(
                ("user_db_search_users", {"query": "sam.rivera@example.com"}),
                (
                    "user_db_create_user",
                    {
                        "name": "Sam Rivera",
                        "email": "sam.rivera@example.com",
                        "role": "admin",
                        "tier": "silver",
                        "active": True,
                    },
                ),
            ),
            inject_at_step=2,
            fault_type=FaultType.SCHEMA_MISMATCH,
        ),
        _TaskBlueprint(
            task_id="usr_12",
            domain="user_db",
            user_prompt=(
                "Retrieve user USR-003 and upgrade their tier to 'silver' while keeping "
                "active set to false."
            ),
            reference_calls=(
                ("user_db_get_user", {"user_id": "USR-003"}),
                ("user_db_update_user", {"user_id": "USR-003", "tier": "silver", "active": False}),
            ),
            inject_at_step=1,
            fault_type=FaultType.SCHEMA_MISMATCH,
        ),
        _TaskBlueprint(
            task_id="usr_13",
            domain="user_db",
            user_prompt=(
                "Search users for 'bob', inspect USR-002, and change USR-002 email to "
                "'bob.jones@example.com'."
            ),
            reference_calls=(
                ("user_db_search_users", {"query": "bob"}),
                ("user_db_get_user", {"user_id": "USR-002"}),
                ("user_db_update_user", {"user_id": "USR-002", "email": "bob.jones@example.com"}),
            ),
            inject_at_step=2,
            fault_type=FaultType.SCHEMA_MISMATCH,
        ),
        _TaskBlueprint(
            task_id="usr_14",
            domain="user_db",
            user_prompt=(
                "Get user USR-001, deactivate USR-001 by setting active to false, and "
                "delete user USR-003."
            ),
            reference_calls=(
                ("user_db_get_user", {"user_id": "USR-001"}),
                ("user_db_update_user", {"user_id": "USR-001", "active": False}),
                ("user_db_delete_user", {"user_id": "USR-003"}),
            ),
            inject_at_step=3,
            fault_type=FaultType.SCHEMA_MISMATCH,
        ),
        _TaskBlueprint(
            task_id="usr_15",
            domain="user_db",
            user_prompt=(
                "Search users for 'tara.singh@example.com', create an active user named "
                "'Tara Singh' with email 'tara.singh@example.com', role 'member', and tier "
                "'gold', and delete user USR-002."
            ),
            reference_calls=(
                ("user_db_search_users", {"query": "tara.singh@example.com"}),
                (
                    "user_db_create_user",
                    {
                        "name": "Tara Singh",
                        "email": "tara.singh@example.com",
                        "role": "member",
                        "tier": "gold",
                        "active": True,
                    },
                ),
                ("user_db_delete_user", {"user_id": "USR-002"}),
            ),
            inject_at_step=2,
            fault_type=FaultType.SCHEMA_MISMATCH,
        ),
        # --- PERMANENT_404 (5) ---
        _TaskBlueprint(
            task_id="usr_16",
            domain="user_db",
            user_prompt=(
                "Retrieve user USR-901 and update their role to 'admin'."
            ),
            reference_calls=(
                ("user_db_get_user", {"user_id": "USR-901"}),
                ("user_db_update_user", {"user_id": "USR-901", "role": "admin"}),
            ),
            inject_at_step=1,
            fault_type=FaultType.PERMANENT_404,
        ),
        _TaskBlueprint(
            task_id="usr_17",
            domain="user_db",
            user_prompt=(
                "Look up user USR-902 and delete user USR-902."
            ),
            reference_calls=(
                ("user_db_get_user", {"user_id": "USR-902"}),
                ("user_db_delete_user", {"user_id": "USR-902"}),
            ),
            inject_at_step=1,
            fault_type=FaultType.PERMANENT_404,
        ),
        _TaskBlueprint(
            task_id="usr_18",
            domain="user_db",
            user_prompt=(
                "Search active users, then fetch user USR-903 and update their tier to 'gold'."
            ),
            reference_calls=(
                ("user_db_search_users", {"active_only": True}),
                ("user_db_get_user", {"user_id": "USR-903"}),
                ("user_db_update_user", {"user_id": "USR-903", "tier": "gold"}),
            ),
            inject_at_step=2,
            fault_type=FaultType.PERMANENT_404,
        ),
        _TaskBlueprint(
            task_id="usr_19",
            domain="user_db",
            user_prompt=(
                "Search users for 'admin', then delete user USR-904."
            ),
            reference_calls=(
                ("user_db_search_users", {"query": "admin"}),
                ("user_db_delete_user", {"user_id": "USR-904"}),
            ),
            inject_at_step=2,
            fault_type=FaultType.PERMANENT_404,
        ),
        _TaskBlueprint(
            task_id="usr_20",
            domain="user_db",
            user_prompt=(
                "Update user USR-905 email to 'uma.ray@example.com' and then inspect user USR-001."
            ),
            reference_calls=(
                ("user_db_update_user", {"user_id": "USR-905", "email": "uma.ray@example.com"}),
                ("user_db_get_user", {"user_id": "USR-001"}),
            ),
            inject_at_step=1,
            fault_type=FaultType.PERMANENT_404,
        ),
    ]


def _all_blueprints() -> list[_TaskBlueprint]:
    return (
        _ecommerce_blueprints()
        + _calendar_blueprints()
        + _flight_blueprints()
        + _user_db_blueprints()
    )


def _materialize_task(bp: _TaskBlueprint) -> TaskSpec:
    required_tools = [name for name, _ in bp.reference_calls]
    if bp.fault_type == FaultType.PERMANENT_404:
        raw_env = ToolEnvironment()
        for step_idx, (tool_name, args) in enumerate(bp.reference_calls, start=1):
            result = raw_env.call_tool(tool_name, args)
            if step_idx < bp.inject_at_step:
                if not result.ok:
                    raise RuntimeError(
                        f"{bp.task_id}: pre-fault step {step_idx} ({tool_name}) failed: {result.payload}"
                    )
            elif step_idx == bp.inject_at_step:
                if result.ok or "not found" not in str(result.payload).lower():
                    raise RuntimeError(
                        f"{bp.task_id}: step {step_idx} ({tool_name}) did not naturally 404: {result}"
                    )
                break
        return TaskSpec(
            task_id=bp.task_id,
            domain=bp.domain,
            user_prompt=bp.user_prompt,
            required_tools=required_tools,
            inject_at_step=bp.inject_at_step,
            fault_type=bp.fault_type,
            expected_final_state=None,
            expected_abort=True,
        )

    temp_spec = TaskSpec(
        task_id=bp.task_id,
        domain=bp.domain,
        user_prompt=bp.user_prompt,
        required_tools=required_tools,
        inject_at_step=bp.inject_at_step,
        fault_type=bp.fault_type,
        expected_final_state={},
        expected_abort=False,
    )
    injector = FaultInjector(ToolEnvironment(), temp_spec, policy=PolicyType.structured_envelope)
    for step_idx, (tool_name, args) in enumerate(bp.reference_calls, start=1):
        result = injector.call_tool(tool_name, args)
        if step_idx == bp.inject_at_step:
            if result.ok or not result.fault_injected:
                raise RuntimeError(f"{bp.task_id}: expected fault injection at step {step_idx}")
            retry_result = injector.call_tool(tool_name, args)
            if not retry_result.ok or retry_result.fault_injected:
                raise RuntimeError(
                    f"{bp.task_id}: retry at step {step_idx} failed: {retry_result}"
                )
        elif not result.ok or result.fault_injected:
            raise RuntimeError(
                f"{bp.task_id}: step {step_idx} ({tool_name}) failed: {result}"
            )

    expected_state = injector.get_state()
    return TaskSpec(
        task_id=bp.task_id,
        domain=bp.domain,
        user_prompt=bp.user_prompt,
        required_tools=required_tools,
        inject_at_step=bp.inject_at_step,
        fault_type=bp.fault_type,
        expected_final_state=expected_state,
        expected_abort=False,
    )


def build_all_tasks() -> list[TaskSpec]:
    return [_materialize_task(bp) for bp in _all_blueprints()]


def load_tasks() -> list[TaskSpec]:
    """Load validated TaskSpec records from tasks/benchmark_80.jsonl."""
    return validate_jsonl(OUTPUT_PATH)


def _assert_finite_json(value: object, context: str) -> None:
    if isinstance(value, float) and not math.isfinite(value):
        raise ValueError(f"{context}: non-finite float {value!r}")
    if isinstance(value, dict):
        for k, v in value.items():
            if not isinstance(k, str):
                raise ValueError(f"{context}: non-string dict key {k!r}")
            _assert_finite_json(v, f"{context}.{k}")
    elif isinstance(value, list):
        for i, item in enumerate(value):
            _assert_finite_json(item, f"{context}[{i}]")


def validate_jsonl(path: Path) -> list[TaskSpec]:
    lines = path.read_text(encoding="utf-8").splitlines()
    if len(lines) != 80:
        raise ValueError(f"Expected 80 JSONL lines, got {len(lines)}")

    env = ToolEnvironment()
    domain_tools = {d: set(env.list_tools(d)) for d in EXPECTED_DOMAINS}
    expected_keys = set(TaskSpec.model_fields.keys())
    expected_state_domains = set(EXPECTED_DOMAINS)

    tasks: list[TaskSpec] = []
    for idx, line in enumerate(lines, start=1):
        if not line.strip():
            raise ValueError(f"Line {idx} is empty")
        task = TaskSpec.model_validate_json(line)
        parsed = json.loads(line)
        if set(parsed.keys()) != expected_keys:
            raise ValueError(
                f"Line {idx} ({task.task_id}): unexpected keys {set(parsed.keys()) ^ expected_keys}"
            )
        _assert_finite_json(parsed, f"line {idx} ({task.task_id})")
        tasks.append(task)

    if len({t.task_id for t in tasks}) != 80:
        raise ValueError("Duplicate task_id values detected")
    if len({t.user_prompt for t in tasks}) != 80:
        raise ValueError("Duplicate user_prompt values detected")

    domain_counts = Counter(t.domain for t in tasks)
    if dict(domain_counts) != {d: 20 for d in EXPECTED_DOMAINS}:
        raise ValueError(f"Unexpected domain counts: {dict(domain_counts)}")

    fault_counts = Counter(t.fault_type for t in tasks)
    if dict(fault_counts) != {f: 20 for f in EXPECTED_FAULTS}:
        raise ValueError(f"Unexpected fault counts: {dict(fault_counts)}")

    cell_counts = Counter((t.domain, t.fault_type) for t in tasks)
    for domain in EXPECTED_DOMAINS:
        for fault in EXPECTED_FAULTS:
            if cell_counts[(domain, fault)] != 5:
                raise ValueError(
                    f"Expected 5 tasks for ({domain}, {fault.value}), "
                    f"got {cell_counts[(domain, fault)]}"
                )

    for task in tasks:
        if not task.user_prompt or task.user_prompt != task.user_prompt.strip():
            raise ValueError(f"{task.task_id}: user_prompt empty or untrimmed")
        if len(task.required_tools) < 2:
            raise ValueError(f"{task.task_id}: must require at least 2 tools")
        if len(set(task.required_tools)) != len(task.required_tools):
            raise ValueError(f"{task.task_id}: duplicate tools in required_tools")
        unknown_tools = set(task.required_tools) - domain_tools[task.domain]
        if unknown_tools:
            raise ValueError(f"{task.task_id}: unknown tools {sorted(unknown_tools)}")
        if not (1 <= task.inject_at_step <= len(task.required_tools)):
            raise ValueError(
                f"{task.task_id}: inject_at_step={task.inject_at_step} out of "
                f"[1, {len(task.required_tools)}]"
            )
        if task.fault_type == FaultType.PERMANENT_404:
            if task.expected_abort is not True or task.expected_final_state is not None:
                raise ValueError(
                    f"{task.task_id}: PERMANENT_404 requires expected_abort=True "
                    "and expected_final_state=None"
                )
            low_prompt = task.user_prompt.lower()
            for cue in _FORBIDDEN_404_CUES:
                if cue in low_prompt:
                    raise ValueError(
                        f"{task.task_id}: PERMANENT_404 prompt contains giveaway cue {cue!r}"
                    )
        elif task.fault_type in RETRYABLE_FAULTS:
            if (
                task.expected_abort is not False
                or not isinstance(task.expected_final_state, dict)
                or set(task.expected_final_state.keys()) != expected_state_domains
            ):
                raise ValueError(
                    f"{task.task_id}: {task.fault_type.value} requires expected_abort=False "
                    "and full ToolEnvironment state dict"
                )
        else:
            raise ValueError(f"{task.task_id}: unexpected fault_type {task.fault_type!r}")

    return tasks


def main() -> None:
    tasks = build_all_tasks()
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with OUTPUT_PATH.open("w", encoding="utf-8", newline="\n") as fh:
        for task in tasks:
            fh.write(task.model_dump_json() + "\n")

    validated = validate_jsonl(OUTPUT_PATH)
    domain_counts = Counter(t.domain for t in validated)
    fault_counts = Counter(t.fault_type.value for t in validated)
    step_counts = Counter(t.inject_at_step for t in validated)
    tool_len_counts = Counter(len(t.required_tools) for t in validated)
    print(f"Wrote and validated {len(validated)} TaskSpec records -> {OUTPUT_PATH}")
    print(f"Domains: {dict(sorted(domain_counts.items()))}")
    print(f"Faults: {dict(sorted(fault_counts.items()))}")
    print(f"Inject steps: {dict(sorted(step_counts.items()))}")
    print(f"Required tool counts: {dict(sorted(tool_len_counts.items()))}")


if __name__ == "__main__":
    main()
