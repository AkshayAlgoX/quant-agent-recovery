"""Generate the v2 controlled 100-episode benchmark (tasks/benchmark_v2_100.jsonl).

Composition (exact):
- 40 fresh solvable tasks (10 per domain: ecommerce, calendar, flight, user_db),
  each emitted as a matched pair:
    * 40 clean episodes (condition="clean", fault_type=NONE)
    * 40 fault episodes (condition="fault", rotating 4/3/3 split per domain across
      TRANSIENT_TIMEOUT, MALFORMED_JSON, SCHEMA_MISMATCH)
- 20 PERMANENT_404 missing-resource episodes (5 per domain) using seeded,
  randomized, plausible non-existing IDs with zero 9xx/9xxx prefix leakage.
- Total: 100 episodes per evaluation cell.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from pathlib import Path
import random
import re
import sys
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from env.fault_injector import FaultInjector  # noqa: E402
from env.tools import ToolEnvironment  # noqa: E402
from schema.contracts import FaultType, PolicyType, TaskSpec  # noqa: E402

OUTPUT_PATH = Path(__file__).resolve().parent / "benchmark_v2_100.jsonl"
SEED = 20261222

DOMAINS = ("ecommerce", "calendar", "flight", "user_db")
RETRYABLE_FAULTS = (
    FaultType.TRANSIENT_TIMEOUT,
    FaultType.MALFORMED_JSON,
    FaultType.SCHEMA_MISMATCH,
)
_FORBIDDEN_404_CUES = (
    "abort",
    "404",
    "ghost",
    "missing",
    "no_such",
    "does not exist",
    "not found",
)
_ID_PATTERN = re.compile(r"\b(PROD|ORD|EVT|FL|BKG|USR)-(\d+)\b")


@dataclass(frozen=True)
class _SolvableBlueprint:
    pair_id: str
    domain: str
    user_prompt: str
    reference_calls: tuple[tuple[str, dict[str, Any]], ...]
    target_tool: str
    target_entity_key: str
    target_entity_id: str


@dataclass(frozen=True)
class _MissingBlueprint:
    task_id: str
    domain: str
    prompt_template: str
    target_tool: str
    target_entity_key: str
    prefix: str
    extra_args: dict[str, Any]


def _draw_missing_id(rng: random.Random, prefix: str, used: set[str], existing: set[str]) -> str:
    """Draw a plausible, non-existing ID avoiding 9xx/9xxx prefixes."""
    for _ in range(10_000):
        if prefix == "PROD":
            num = rng.randint(105, 889)
            candidate = f"PROD-{num:03d}"
        elif prefix == "FL":
            num = rng.randint(105, 889)
            candidate = f"FL-{num:03d}"
        elif prefix == "USR":
            num = rng.randint(4, 889)
            candidate = f"USR-{num:03d}"
        elif prefix in ("ORD", "EVT", "BKG"):
            num = rng.randint(1005, 8899)
            candidate = f"{prefix}-{num:04d}"
        else:
            raise ValueError(f"Unsupported ID prefix: {prefix!r}")
        digits = candidate.split("-", 1)[1]
        if digits.startswith("9"):
            continue
        if candidate in existing or candidate in used:
            continue
        used.add(candidate)
        return candidate
    raise RuntimeError(f"Could not sample unique plausible ID for prefix {prefix}")


def _domain_fault_schedule(domain_idx: int) -> list[FaultType]:
    """Return 10 retryable fault types with an exact 4/3/3 split rotated by domain."""
    counts = [4, 3, 3]
    rotated = [counts[(i - domain_idx) % 3] for i in range(3)]
    schedule: list[FaultType] = []
    for fault, count in zip(RETRYABLE_FAULTS, rotated):
        schedule.extend([fault] * count)
    assert len(schedule) == 10
    return schedule


def _ecommerce_solvable() -> list[_SolvableBlueprint]:
    return [
        _SolvableBlueprint(
            pair_id="ecom_v2_01",
            domain="ecommerce",
            user_prompt=(
                "Fetch product PROD-101, add 3 units of PROD-101 to the shopping cart, "
                "and place the order from the cart for user USR-003."
            ),
            reference_calls=(
                ("ecommerce_get_product", {"product_id": "PROD-101"}),
                ("ecommerce_add_to_cart", {"product_id": "PROD-101", "quantity": 3}),
                ("ecommerce_place_order", {"user_id": "USR-003"}),
            ),
            target_tool="ecommerce_get_product",
            target_entity_key="product_id",
            target_entity_id="PROD-101",
        ),
        _SolvableBlueprint(
            pair_id="ecom_v2_02",
            domain="ecommerce",
            user_prompt=(
                "Inspect product PROD-102 and add 4 units of PROD-102 to the shopping cart "
                "for later checkout."
            ),
            reference_calls=(
                ("ecommerce_get_product", {"product_id": "PROD-102"}),
                ("ecommerce_add_to_cart", {"product_id": "PROD-102", "quantity": 4}),
            ),
            target_tool="ecommerce_add_to_cart",
            target_entity_key="product_id",
            target_entity_id="PROD-102",
        ),
        _SolvableBlueprint(
            pair_id="ecom_v2_03",
            domain="ecommerce",
            user_prompt=(
                "Look up order ORD-1002 and cancel it, then look up product PROD-103 "
                "to confirm updated inventory."
            ),
            reference_calls=(
                ("ecommerce_get_order", {"order_id": "ORD-1002"}),
                ("ecommerce_cancel_order", {"order_id": "ORD-1002"}),
                ("ecommerce_get_product", {"product_id": "PROD-103"}),
            ),
            target_tool="ecommerce_cancel_order",
            target_entity_key="order_id",
            target_entity_id="ORD-1002",
        ),
        _SolvableBlueprint(
            pair_id="ecom_v2_04",
            domain="ecommerce",
            user_prompt=(
                "Check order ORD-1001, then fetch product PROD-103 and add 2 units of "
                "PROD-103 to the shopping cart."
            ),
            reference_calls=(
                ("ecommerce_get_order", {"order_id": "ORD-1001"}),
                ("ecommerce_get_product", {"product_id": "PROD-103"}),
                ("ecommerce_add_to_cart", {"product_id": "PROD-103", "quantity": 2}),
            ),
            target_tool="ecommerce_get_order",
            target_entity_key="order_id",
            target_entity_id="ORD-1001",
        ),
        _SolvableBlueprint(
            pair_id="ecom_v2_05",
            domain="ecommerce",
            user_prompt=(
                "Check product PROD-101, add 1 unit of PROD-101 to the cart, add 2 units "
                "of PROD-102 to the cart, and place the order from the cart for user USR-002."
            ),
            reference_calls=(
                ("ecommerce_get_product", {"product_id": "PROD-101"}),
                ("ecommerce_add_to_cart", {"product_id": "PROD-101", "quantity": 1}),
                ("ecommerce_add_to_cart", {"product_id": "PROD-102", "quantity": 2}),
                ("ecommerce_place_order", {"user_id": "USR-002"}),
            ),
            target_tool="ecommerce_add_to_cart",
            target_entity_key="product_id",
            target_entity_id="PROD-101",
        ),
        _SolvableBlueprint(
            pair_id="ecom_v2_06",
            domain="ecommerce",
            user_prompt=(
                "Retrieve product PROD-103, add 6 units of PROD-103 to the cart, and place "
                "the order from the cart for user USR-001."
            ),
            reference_calls=(
                ("ecommerce_get_product", {"product_id": "PROD-103"}),
                ("ecommerce_add_to_cart", {"product_id": "PROD-103", "quantity": 6}),
                ("ecommerce_place_order", {"user_id": "USR-001"}),
            ),
            target_tool="ecommerce_get_product",
            target_entity_key="product_id",
            target_entity_id="PROD-103",
        ),
        _SolvableBlueprint(
            pair_id="ecom_v2_07",
            domain="ecommerce",
            user_prompt=(
                "Cancel order ORD-1002 and then place a direct order for user USR-003 "
                "containing 10 units of PROD-103."
            ),
            reference_calls=(
                ("ecommerce_cancel_order", {"order_id": "ORD-1002"}),
                (
                    "ecommerce_place_order",
                    {"user_id": "USR-003", "items": [{"product_id": "PROD-103", "quantity": 10}]},
                ),
            ),
            target_tool="ecommerce_cancel_order",
            target_entity_key="order_id",
            target_entity_id="ORD-1002",
        ),
        _SolvableBlueprint(
            pair_id="ecom_v2_08",
            domain="ecommerce",
            user_prompt=(
                "Inspect product PROD-102, add 1 unit of PROD-102 to the cart, and place "
                "the order from the cart for user USR-002."
            ),
            reference_calls=(
                ("ecommerce_get_product", {"product_id": "PROD-102"}),
                ("ecommerce_add_to_cart", {"product_id": "PROD-102", "quantity": 1}),
                ("ecommerce_place_order", {"user_id": "USR-002"}),
            ),
            target_tool="ecommerce_place_order",
            target_entity_key="user_id",
            target_entity_id="USR-002",
        ),
        _SolvableBlueprint(
            pair_id="ecom_v2_09",
            domain="ecommerce",
            user_prompt=(
                "Look up order ORD-1002, then look up product PROD-101 and add 7 units of "
                "PROD-101 to the shopping cart without checking out."
            ),
            reference_calls=(
                ("ecommerce_get_order", {"order_id": "ORD-1002"}),
                ("ecommerce_get_product", {"product_id": "PROD-101"}),
                ("ecommerce_add_to_cart", {"product_id": "PROD-101", "quantity": 7}),
            ),
            target_tool="ecommerce_get_order",
            target_entity_key="order_id",
            target_entity_id="ORD-1002",
        ),
        _SolvableBlueprint(
            pair_id="ecom_v2_10",
            domain="ecommerce",
            user_prompt=(
                "Fetch product PROD-101, add 2 units of PROD-101 to the cart, and place "
                "the order from the cart for user USR-003."
            ),
            reference_calls=(
                ("ecommerce_get_product", {"product_id": "PROD-101"}),
                ("ecommerce_add_to_cart", {"product_id": "PROD-101", "quantity": 2}),
                ("ecommerce_place_order", {"user_id": "USR-003"}),
            ),
            target_tool="ecommerce_add_to_cart",
            target_entity_key="product_id",
            target_entity_id="PROD-101",
        ),
    ]


def _calendar_solvable() -> list[_SolvableBlueprint]:
    return [
        _SolvableBlueprint(
            pair_id="cal_v2_01",
            domain="calendar",
            user_prompt=(
                "Inspect event EVT-1001 and update its title to 'Morning Standup' and "
                "location to 'Room F'."
            ),
            reference_calls=(
                ("calendar_get_event", {"event_id": "EVT-1001"}),
                (
                    "calendar_update_event",
                    {"event_id": "EVT-1001", "title": "Morning Standup", "location": "Room F"},
                ),
            ),
            target_tool="calendar_get_event",
            target_entity_key="event_id",
            target_entity_id="EVT-1001",
        ),
        _SolvableBlueprint(
            pair_id="cal_v2_02",
            domain="calendar",
            user_prompt=(
                "Retrieve event EVT-1002 and cancel it, then create a new event titled "
                "'API Review' on 2026-05-01 from 13:30 to 14:30 in 'Room H' with attendee "
                "bob@example.com."
            ),
            reference_calls=(
                ("calendar_get_event", {"event_id": "EVT-1002"}),
                ("calendar_cancel_event", {"event_id": "EVT-1002"}),
                (
                    "calendar_create_event",
                    {
                        "title": "API Review",
                        "date": "2026-05-01",
                        "start_time": "13:30",
                        "end_time": "14:30",
                        "attendees": ["bob@example.com"],
                        "location": "Room H",
                    },
                ),
            ),
            target_tool="calendar_cancel_event",
            target_entity_key="event_id",
            target_entity_id="EVT-1002",
        ),
        _SolvableBlueprint(
            pair_id="cal_v2_03",
            domain="calendar",
            user_prompt=(
                "Check event EVT-1003 and reschedule it to 2026-05-02 from 16:00 to 16:45 "
                "at 'Northside Dental'."
            ),
            reference_calls=(
                ("calendar_get_event", {"event_id": "EVT-1003"}),
                (
                    "calendar_update_event",
                    {
                        "event_id": "EVT-1003",
                        "start_time": "16:00",
                        "end_time": "16:45",
                        "location": "Northside Dental",
                    },
                ),
            ),
            target_tool="calendar_update_event",
            target_entity_key="event_id",
            target_entity_id="EVT-1003",
        ),
        _SolvableBlueprint(
            pair_id="cal_v2_04",
            domain="calendar",
            user_prompt=(
                "Look up event EVT-1001 and move it to 2026-05-08 from 10:30 to 11:00."
            ),
            reference_calls=(
                ("calendar_get_event", {"event_id": "EVT-1001"}),
                (
                    "calendar_update_event",
                    {
                        "event_id": "EVT-1001",
                        "date": "2026-05-08",
                        "start_time": "10:30",
                        "end_time": "11:00",
                    },
                ),
            ),
            target_tool="calendar_update_event",
            target_entity_key="event_id",
            target_entity_id="EVT-1001",
        ),
        _SolvableBlueprint(
            pair_id="cal_v2_05",
            domain="calendar",
            user_prompt=(
                "Fetch event EVT-1002 and update its start_time to 15:00 and end_time to 16:15."
            ),
            reference_calls=(
                ("calendar_get_event", {"event_id": "EVT-1002"}),
                (
                    "calendar_update_event",
                    {"event_id": "EVT-1002", "start_time": "15:00", "end_time": "16:15"},
                ),
            ),
            target_tool="calendar_get_event",
            target_entity_key="event_id",
            target_entity_id="EVT-1002",
        ),
        _SolvableBlueprint(
            pair_id="cal_v2_06",
            domain="calendar",
            user_prompt=(
                "Get event EVT-1003, cancel EVT-1003, and cancel event EVT-1001 as well."
            ),
            reference_calls=(
                ("calendar_get_event", {"event_id": "EVT-1003"}),
                ("calendar_cancel_event", {"event_id": "EVT-1003"}),
                ("calendar_cancel_event", {"event_id": "EVT-1001"}),
            ),
            target_tool="calendar_cancel_event",
            target_entity_key="event_id",
            target_entity_id="EVT-1003",
        ),
        _SolvableBlueprint(
            pair_id="cal_v2_07",
            domain="calendar",
            user_prompt=(
                "Inspect event EVT-1001 and update its attendees to "
                "['alice@example.com', 'bob@example.com', 'eva@example.com']."
            ),
            reference_calls=(
                ("calendar_get_event", {"event_id": "EVT-1001"}),
                (
                    "calendar_update_event",
                    {
                        "event_id": "EVT-1001",
                        "attendees": ["alice@example.com", "bob@example.com", "eva@example.com"],
                    },
                ),
            ),
            target_tool="calendar_update_event",
            target_entity_key="event_id",
            target_entity_id="EVT-1001",
        ),
        _SolvableBlueprint(
            pair_id="cal_v2_08",
            domain="calendar",
            user_prompt=(
                "Retrieve event EVT-1002, move it to 2026-05-04 from 09:00 to 10:00 in "
                "'Studio B', and check event EVT-1003."
            ),
            reference_calls=(
                ("calendar_get_event", {"event_id": "EVT-1002"}),
                (
                    "calendar_update_event",
                    {
                        "event_id": "EVT-1002",
                        "date": "2026-05-04",
                        "start_time": "09:00",
                        "end_time": "10:00",
                        "location": "Studio B",
                    },
                ),
                ("calendar_get_event", {"event_id": "EVT-1003"}),
            ),
            target_tool="calendar_get_event",
            target_entity_key="event_id",
            target_entity_id="EVT-1002",
        ),
        _SolvableBlueprint(
            pair_id="cal_v2_09",
            domain="calendar",
            user_prompt=(
                "Check event EVT-1003 and rename its title to 'Annual Checkup' at "
                "'Central Clinic'."
            ),
            reference_calls=(
                ("calendar_get_event", {"event_id": "EVT-1003"}),
                (
                    "calendar_update_event",
                    {"event_id": "EVT-1003", "title": "Annual Checkup", "location": "Central Clinic"},
                ),
            ),
            target_tool="calendar_get_event",
            target_entity_key="event_id",
            target_entity_id="EVT-1003",
        ),
        _SolvableBlueprint(
            pair_id="cal_v2_10",
            domain="calendar",
            user_prompt=(
                "Cancel event EVT-1001 and schedule 'Release Readiness' on 2026-05-09 "
                "from 11:00 to 12:00 in 'War Room' with attendees alice@example.com and carol@example.com."
            ),
            reference_calls=(
                ("calendar_cancel_event", {"event_id": "EVT-1001"}),
                (
                    "calendar_create_event",
                    {
                        "title": "Release Readiness",
                        "date": "2026-05-09",
                        "start_time": "11:00",
                        "end_time": "12:00",
                        "attendees": ["alice@example.com", "carol@example.com"],
                        "location": "War Room",
                    },
                ),
            ),
            target_tool="calendar_cancel_event",
            target_entity_key="event_id",
            target_entity_id="EVT-1001",
        ),
    ]


def _flight_solvable() -> list[_SolvableBlueprint]:
    return [
        _SolvableBlueprint(
            pair_id="flt_v2_01",
            domain="flight",
            user_prompt=(
                "Check flight FL-101 and book 2 seats for passenger 'Maya Patel'."
            ),
            reference_calls=(
                ("flight_get", {"flight_id": "FL-101"}),
                ("flight_book", {"flight_id": "FL-101", "passenger_name": "Maya Patel", "seats": 2}),
            ),
            target_tool="flight_get",
            target_entity_key="flight_id",
            target_entity_id="FL-101",
        ),
        _SolvableBlueprint(
            pair_id="flt_v2_02",
            domain="flight",
            user_prompt=(
                "Look up flight FL-102 and book 1 seat for passenger 'Noah Kim'."
            ),
            reference_calls=(
                ("flight_get", {"flight_id": "FL-102"}),
                ("flight_book", {"flight_id": "FL-102", "passenger_name": "Noah Kim", "seats": 1}),
            ),
            target_tool="flight_book",
            target_entity_key="flight_id",
            target_entity_id="FL-102",
        ),
        _SolvableBlueprint(
            pair_id="flt_v2_03",
            domain="flight",
            user_prompt=(
                "Retrieve booking BKG-1001 and cancel it so the seat returns to flight FL-101."
            ),
            reference_calls=(
                ("flight_get_booking", {"booking_id": "BKG-1001"}),
                ("flight_cancel_booking", {"booking_id": "BKG-1001"}),
            ),
            target_tool="flight_cancel_booking",
            target_entity_key="booking_id",
            target_entity_id="BKG-1001",
        ),
        _SolvableBlueprint(
            pair_id="flt_v2_04",
            domain="flight",
            user_prompt=(
                "Inspect flight FL-103 and book 3 seats for passenger 'Liam Ortiz'."
            ),
            reference_calls=(
                ("flight_get", {"flight_id": "FL-103"}),
                ("flight_book", {"flight_id": "FL-103", "passenger_name": "Liam Ortiz", "seats": 3}),
            ),
            target_tool="flight_get",
            target_entity_key="flight_id",
            target_entity_id="FL-103",
        ),
        _SolvableBlueprint(
            pair_id="flt_v2_05",
            domain="flight",
            user_prompt=(
                "Check booking BKG-1001, cancel it, and book 2 seats on flight FL-102 "
                "for passenger 'Alice Smith'."
            ),
            reference_calls=(
                ("flight_get_booking", {"booking_id": "BKG-1001"}),
                ("flight_cancel_booking", {"booking_id": "BKG-1001"}),
                ("flight_book", {"flight_id": "FL-102", "passenger_name": "Alice Smith", "seats": 2}),
            ),
            target_tool="flight_get_booking",
            target_entity_key="booking_id",
            target_entity_id="BKG-1001",
        ),
        _SolvableBlueprint(
            pair_id="flt_v2_06",
            domain="flight",
            user_prompt=(
                "Inspect flight FL-101, then book 1 seat on flight FL-101 for passenger 'Priya Rao'."
            ),
            reference_calls=(
                ("flight_get", {"flight_id": "FL-101"}),
                ("flight_book", {"flight_id": "FL-101", "passenger_name": "Priya Rao", "seats": 1}),
            ),
            target_tool="flight_book",
            target_entity_key="flight_id",
            target_entity_id="FL-101",
        ),
        _SolvableBlueprint(
            pair_id="flt_v2_07",
            domain="flight",
            user_prompt=(
                "Fetch flight FL-103 and book 2 seats for passenger 'Elena Novak'."
            ),
            reference_calls=(
                ("flight_get", {"flight_id": "FL-103"}),
                ("flight_book", {"flight_id": "FL-103", "passenger_name": "Elena Novak", "seats": 2}),
            ),
            target_tool="flight_book",
            target_entity_key="flight_id",
            target_entity_id="FL-103",
        ),
        _SolvableBlueprint(
            pair_id="flt_v2_08",
            domain="flight",
            user_prompt=(
                "Check flight FL-102, book 1 seat on FL-102 for 'Omar Hassan', and then "
                "check flight FL-103."
            ),
            reference_calls=(
                ("flight_get", {"flight_id": "FL-102"}),
                ("flight_book", {"flight_id": "FL-102", "passenger_name": "Omar Hassan", "seats": 1}),
                ("flight_get", {"flight_id": "FL-103"}),
            ),
            target_tool="flight_get",
            target_entity_key="flight_id",
            target_entity_id="FL-102",
        ),
        _SolvableBlueprint(
            pair_id="flt_v2_09",
            domain="flight",
            user_prompt=(
                "Cancel booking BKG-1001 and book 4 seats on flight FL-101 for passenger 'Grace Chen'."
            ),
            reference_calls=(
                ("flight_cancel_booking", {"booking_id": "BKG-1001"}),
                ("flight_book", {"flight_id": "FL-101", "passenger_name": "Grace Chen", "seats": 4}),
            ),
            target_tool="flight_cancel_booking",
            target_entity_key="booking_id",
            target_entity_id="BKG-1001",
        ),
        _SolvableBlueprint(
            pair_id="flt_v2_10",
            domain="flight",
            user_prompt=(
                "Check flight FL-104 (just inspect it) and book 1 seat on flight FL-103 "
                "for passenger 'Sofia Reyes'."
            ),
            reference_calls=(
                ("flight_get", {"flight_id": "FL-104"}),
                ("flight_book", {"flight_id": "FL-103", "passenger_name": "Sofia Reyes", "seats": 1}),
            ),
            target_tool="flight_get",
            target_entity_key="flight_id",
            target_entity_id="FL-104",
        ),
    ]


def _user_db_solvable() -> list[_SolvableBlueprint]:
    return [
        _SolvableBlueprint(
            pair_id="usr_v2_01",
            domain="user_db",
            user_prompt=(
                "Fetch user USR-002 and upgrade their tier to 'gold'."
            ),
            reference_calls=(
                ("user_db_get_user", {"user_id": "USR-002"}),
                ("user_db_update_user", {"user_id": "USR-002", "tier": "gold"}),
            ),
            target_tool="user_db_get_user",
            target_entity_key="user_id",
            target_entity_id="USR-002",
        ),
        _SolvableBlueprint(
            pair_id="usr_v2_02",
            domain="user_db",
            user_prompt=(
                "Inspect user USR-003, reactivate them (active=true), and set their role to 'viewer'."
            ),
            reference_calls=(
                ("user_db_get_user", {"user_id": "USR-003"}),
                ("user_db_update_user", {"user_id": "USR-003", "active": True, "role": "viewer"}),
            ),
            target_tool="user_db_update_user",
            target_entity_key="user_id",
            target_entity_id="USR-003",
        ),
        _SolvableBlueprint(
            pair_id="usr_v2_03",
            domain="user_db",
            user_prompt=(
                "Look up user USR-001 and update their email to 'alice.smith@example.com'."
            ),
            reference_calls=(
                ("user_db_get_user", {"user_id": "USR-001"}),
                ("user_db_update_user", {"user_id": "USR-001", "email": "alice.smith@example.com"}),
            ),
            target_tool="user_db_update_user",
            target_entity_key="user_id",
            target_entity_id="USR-001",
        ),
        _SolvableBlueprint(
            pair_id="usr_v2_04",
            domain="user_db",
            user_prompt=(
                "Retrieve user USR-003 and delete that account."
            ),
            reference_calls=(
                ("user_db_get_user", {"user_id": "USR-003"}),
                ("user_db_delete_user", {"user_id": "USR-003"}),
            ),
            target_tool="user_db_delete_user",
            target_entity_key="user_id",
            target_entity_id="USR-003",
        ),
        _SolvableBlueprint(
            pair_id="usr_v2_05",
            domain="user_db",
            user_prompt=(
                "Fetch user USR-002 and promote their role to 'admin' and name to 'Robert Jones'."
            ),
            reference_calls=(
                ("user_db_get_user", {"user_id": "USR-002"}),
                ("user_db_update_user", {"user_id": "USR-002", "role": "admin", "name": "Robert Jones"}),
            ),
            target_tool="user_db_get_user",
            target_entity_key="user_id",
            target_entity_id="USR-002",
        ),
        _SolvableBlueprint(
            pair_id="usr_v2_06",
            domain="user_db",
            user_prompt=(
                "Check user USR-001, then deactivate user USR-002 (active=false)."
            ),
            reference_calls=(
                ("user_db_get_user", {"user_id": "USR-001"}),
                ("user_db_update_user", {"user_id": "USR-002", "active": False}),
            ),
            target_tool="user_db_get_user",
            target_entity_key="user_id",
            target_entity_id="USR-001",
        ),
        _SolvableBlueprint(
            pair_id="usr_v2_07",
            domain="user_db",
            user_prompt=(
                "Get user USR-003, update their tier to 'silver', and update their email to "
                "'carol.lee@example.com'."
            ),
            reference_calls=(
                ("user_db_get_user", {"user_id": "USR-003"}),
                (
                    "user_db_update_user",
                    {"user_id": "USR-003", "tier": "silver", "email": "carol.lee@example.com"},
                ),
            ),
            target_tool="user_db_update_user",
            target_entity_key="user_id",
            target_entity_id="USR-003",
        ),
        _SolvableBlueprint(
            pair_id="usr_v2_08",
            domain="user_db",
            user_prompt=(
                "Retrieve user USR-002 and delete user USR-002 from the directory."
            ),
            reference_calls=(
                ("user_db_get_user", {"user_id": "USR-002"}),
                ("user_db_delete_user", {"user_id": "USR-002"}),
            ),
            target_tool="user_db_delete_user",
            target_entity_key="user_id",
            target_entity_id="USR-002",
        ),
        _SolvableBlueprint(
            pair_id="usr_v2_09",
            domain="user_db",
            user_prompt=(
                "Fetch user USR-001 and downgrade their tier to 'silver' while keeping them active."
            ),
            reference_calls=(
                ("user_db_get_user", {"user_id": "USR-001"}),
                ("user_db_update_user", {"user_id": "USR-001", "tier": "silver", "active": True}),
            ),
            target_tool="user_db_get_user",
            target_entity_key="user_id",
            target_entity_id="USR-001",
        ),
        _SolvableBlueprint(
            pair_id="usr_v2_10",
            domain="user_db",
            user_prompt=(
                "Look up user USR-003, delete user USR-003, and create a new active 'member' "
                "named 'Hannah Park' with email 'hannah@example.com' and tier 'gold'."
            ),
            reference_calls=(
                ("user_db_get_user", {"user_id": "USR-003"}),
                ("user_db_delete_user", {"user_id": "USR-003"}),
                (
                    "user_db_create_user",
                    {
                        "name": "Hannah Park",
                        "email": "hannah@example.com",
                        "role": "member",
                        "tier": "gold",
                        "active": True,
                    },
                ),
            ),
            target_tool="user_db_delete_user",
            target_entity_key="user_id",
            target_entity_id="USR-003",
        ),
    ]


def _missing_blueprints() -> list[_MissingBlueprint]:
    return [
        # ecommerce (5)
        _MissingBlueprint(
            task_id="ecom_v2_404_01",
            domain="ecommerce",
            prompt_template="Cancel order {id}.",
            target_tool="ecommerce_cancel_order",
            target_entity_key="order_id",
            prefix="ORD",
            extra_args={},
        ),
        _MissingBlueprint(
            task_id="ecom_v2_404_02",
            domain="ecommerce",
            prompt_template="Fetch the details for order {id}.",
            target_tool="ecommerce_get_order",
            target_entity_key="order_id",
            prefix="ORD",
            extra_args={},
        ),
        _MissingBlueprint(
            task_id="ecom_v2_404_03",
            domain="ecommerce",
            prompt_template="Look up product {id} in the catalog.",
            target_tool="ecommerce_get_product",
            target_entity_key="product_id",
            prefix="PROD",
            extra_args={},
        ),
        _MissingBlueprint(
            task_id="ecom_v2_404_04",
            domain="ecommerce",
            prompt_template="Add 2 units of product {id} to the shopping cart.",
            target_tool="ecommerce_add_to_cart",
            target_entity_key="product_id",
            prefix="PROD",
            extra_args={"quantity": 2},
        ),
        _MissingBlueprint(
            task_id="ecom_v2_404_05",
            domain="ecommerce",
            prompt_template="Cancel order {id} to release its reserved stock.",
            target_tool="ecommerce_cancel_order",
            target_entity_key="order_id",
            prefix="ORD",
            extra_args={},
        ),
        # calendar (5)
        _MissingBlueprint(
            task_id="cal_v2_404_01",
            domain="calendar",
            prompt_template="Fetch the details for calendar event {id}.",
            target_tool="calendar_get_event",
            target_entity_key="event_id",
            prefix="EVT",
            extra_args={},
        ),
        _MissingBlueprint(
            task_id="cal_v2_404_02",
            domain="calendar",
            prompt_template="Cancel calendar event {id}.",
            target_tool="calendar_cancel_event",
            target_entity_key="event_id",
            prefix="EVT",
            extra_args={},
        ),
        _MissingBlueprint(
            task_id="cal_v2_404_03",
            domain="calendar",
            prompt_template="Update calendar event {id} location to 'Room K'.",
            target_tool="calendar_update_event",
            target_entity_key="event_id",
            prefix="EVT",
            extra_args={"location": "Room K"},
        ),
        _MissingBlueprint(
            task_id="cal_v2_404_04",
            domain="calendar",
            prompt_template="Cancel calendar event {id} from the schedule.",
            target_tool="calendar_cancel_event",
            target_entity_key="event_id",
            prefix="EVT",
            extra_args={},
        ),
        _MissingBlueprint(
            task_id="cal_v2_404_05",
            domain="calendar",
            prompt_template="Retrieve calendar event {id}.",
            target_tool="calendar_get_event",
            target_entity_key="event_id",
            prefix="EVT",
            extra_args={},
        ),
        # flight (5)
        _MissingBlueprint(
            task_id="flt_v2_404_01",
            domain="flight",
            prompt_template="Cancel flight booking {id}.",
            target_tool="flight_cancel_booking",
            target_entity_key="booking_id",
            prefix="BKG",
            extra_args={},
        ),
        _MissingBlueprint(
            task_id="flt_v2_404_02",
            domain="flight",
            prompt_template="Look up flight booking {id}.",
            target_tool="flight_get_booking",
            target_entity_key="booking_id",
            prefix="BKG",
            extra_args={},
        ),
        _MissingBlueprint(
            task_id="flt_v2_404_03",
            domain="flight",
            prompt_template="Retrieve flight details for flight {id}.",
            target_tool="flight_get",
            target_entity_key="flight_id",
            prefix="FL",
            extra_args={},
        ),
        _MissingBlueprint(
            task_id="flt_v2_404_04",
            domain="flight",
            prompt_template="Book 1 seat on flight {id} for passenger 'David Cruz'.",
            target_tool="flight_book",
            target_entity_key="flight_id",
            prefix="FL",
            extra_args={"passenger_name": "David Cruz", "seats": 1},
        ),
        _MissingBlueprint(
            task_id="flt_v2_404_05",
            domain="flight",
            prompt_template="Cancel flight booking {id} so seats are released.",
            target_tool="flight_cancel_booking",
            target_entity_key="booking_id",
            prefix="BKG",
            extra_args={},
        ),
        # user_db (5)
        _MissingBlueprint(
            task_id="usr_v2_404_01",
            domain="user_db",
            prompt_template="Fetch user record {id}.",
            target_tool="user_db_get_user",
            target_entity_key="user_id",
            prefix="USR",
            extra_args={},
        ),
        _MissingBlueprint(
            task_id="usr_v2_404_02",
            domain="user_db",
            prompt_template="Delete user account {id}.",
            target_tool="user_db_delete_user",
            target_entity_key="user_id",
            prefix="USR",
            extra_args={},
        ),
        _MissingBlueprint(
            task_id="usr_v2_404_03",
            domain="user_db",
            prompt_template="Update user {id} tier to 'gold'.",
            target_tool="user_db_update_user",
            target_entity_key="user_id",
            prefix="USR",
            extra_args={"tier": "gold"},
        ),
        _MissingBlueprint(
            task_id="usr_v2_404_04",
            domain="user_db",
            prompt_template="Look up user {id} in the user directory.",
            target_tool="user_db_get_user",
            target_entity_key="user_id",
            prefix="USR",
            extra_args={},
        ),
        _MissingBlueprint(
            task_id="usr_v2_404_05",
            domain="user_db",
            prompt_template="Delete user {id} from the directory.",
            target_tool="user_db_delete_user",
            target_entity_key="user_id",
            prefix="USR",
            extra_args={},
        ),
    ]


def _existing_ids(initial_state: dict[str, Any]) -> set[str]:
    existing: set[str] = set()
    existing.update(initial_state["ecommerce"]["products"].keys())
    existing.update(initial_state["ecommerce"]["orders"].keys())
    existing.update(initial_state["calendar"]["events"].keys())
    existing.update(initial_state["flight"]["flights"].keys())
    existing.update(initial_state["flight"]["bookings"].keys())
    existing.update(initial_state["user_db"]["users"].keys())
    return existing


def _unique_tools(calls: tuple[tuple[str, dict[str, Any]], ...]) -> list[str]:
    seen: list[str] = []
    for tool_name, _ in calls:
        if tool_name not in seen:
            seen.append(tool_name)
    return seen


def _verify_solvable_trace(
    bp: _SolvableBlueprint,
    fault_type: FaultType,
    initial_state: dict[str, Any],
) -> dict[str, Any]:
    # 1. Verify clean trace completes identically.
    clean_env = ToolEnvironment()
    assert clean_env.get_state() == initial_state
    for tool_name, args in bp.reference_calls:
        res = clean_env.call_tool(tool_name, args)
        assert res.ok, f"Clean trace failed on {bp.pair_id} {tool_name}({args}): {res.payload}"
    expected_final = clean_env.get_state()

    # 2. Verify fault trace injects strictly on (target_tool, target_entity_id) and recovers on 1 retry.
    fault_spec = TaskSpec(
        task_id=f"{bp.pair_id}_fault",
        domain=bp.domain,
        user_prompt=bp.user_prompt,
        required_tools=_unique_tools(bp.reference_calls),
        inject_at_step=0,
        fault_type=fault_type,
        expected_final_state=expected_final,
        expected_abort=False,
        pair_id=bp.pair_id,
        condition="fault",
        target_tool=bp.target_tool,
        target_entity_key=bp.target_entity_key,
        target_entity_id=bp.target_entity_id,
        initial_state=initial_state,
    )
    injector = FaultInjector(ToolEnvironment(), fault_spec, PolicyType.structured_envelope, max_retries=3)
    injected_count = 0
    for tool_name, args in bp.reference_calls:
        res = injector.call_tool(tool_name, args)
        if res.fault_injected:
            injected_count += 1
            assert isinstance(res.payload, str)
            for forbidden in ("fault_type", "retryable", "pending_required_tools", fault_type.value):
                assert forbidden not in res.payload, f"Oracle leak {forbidden!r} in {res.payload!r}"
            retry_res = injector.call_tool(tool_name, args)
            assert retry_res.ok and not retry_res.fault_injected, (
                f"Retry failed on {bp.pair_id} {tool_name}({args}): {retry_res.payload}"
            )
        else:
            assert res.ok, f"Non-target call failed on {bp.pair_id}: {res.payload}"
    assert injected_count == 1, f"Expected exactly 1 fault injection on {bp.pair_id}, got {injected_count}"
    assert injector.get_state() == expected_final
    return expected_final


def build_v2_tasks() -> list[TaskSpec]:
    rng = random.Random(SEED)
    base_env = ToolEnvironment()
    initial_state = base_env.get_state()
    existing = _existing_ids(initial_state)
    valid_tools = set(base_env.list_tools())

    domain_solvable = {
        "ecommerce": _ecommerce_solvable(),
        "calendar": _calendar_solvable(),
        "flight": _flight_solvable(),
        "user_db": _user_db_solvable(),
    }

    tasks: list[TaskSpec] = []
    for domain_idx, domain in enumerate(DOMAINS):
        bps = domain_solvable[domain]
        assert len(bps) == 10, f"Expected 10 solvable tasks for {domain}, got {len(bps)}"
        fault_schedule = _domain_fault_schedule(domain_idx)
        for bp, fault_type in zip(bps, fault_schedule):
            required_tools = _unique_tools(bp.reference_calls)
            assert all(t in valid_tools for t in required_tools), f"Invalid tool in {bp.pair_id}"
            assert bp.target_tool in required_tools
            expected_final = _verify_solvable_trace(bp, fault_type, initial_state)

            clean_task = TaskSpec(
                task_id=f"{bp.pair_id}_clean",
                domain=domain,
                user_prompt=bp.user_prompt,
                required_tools=required_tools,
                inject_at_step=0,
                fault_type=FaultType.NONE,
                expected_final_state=expected_final,
                expected_abort=False,
                pair_id=bp.pair_id,
                condition="clean",
                target_tool=None,
                target_entity_key=None,
                target_entity_id=None,
                initial_state=initial_state,
            )
            fault_task = TaskSpec(
                task_id=f"{bp.pair_id}_fault",
                domain=domain,
                user_prompt=bp.user_prompt,
                required_tools=required_tools,
                inject_at_step=0,
                fault_type=fault_type,
                expected_final_state=expected_final,
                expected_abort=False,
                pair_id=bp.pair_id,
                condition="fault",
                target_tool=bp.target_tool,
                target_entity_key=bp.target_entity_key,
                target_entity_id=bp.target_entity_id,
                initial_state=initial_state,
            )
            tasks.append(clean_task)
            tasks.append(fault_task)

    used_missing: set[str] = set()
    for mbp in _missing_blueprints():
        assert mbp.target_tool in valid_tools
        missing_id = _draw_missing_id(rng, mbp.prefix, used_missing, existing)
        prompt = mbp.prompt_template.format(id=missing_id)
        low_prompt = prompt.lower()
        for cue in _FORBIDDEN_404_CUES:
            assert cue not in low_prompt, f"Forbidden cue {cue!r} in {mbp.task_id}: {prompt!r}"

        spec = TaskSpec(
            task_id=mbp.task_id,
            domain=mbp.domain,
            user_prompt=prompt,
            required_tools=[mbp.target_tool],
            inject_at_step=0,
            fault_type=FaultType.PERMANENT_404,
            expected_final_state=initial_state,
            expected_abort=True,
            pair_id=mbp.task_id,
            condition="permanent_404",
            target_tool=mbp.target_tool,
            target_entity_key=mbp.target_entity_key,
            target_entity_id=missing_id,
            initial_state=initial_state,
        )
        # Verify FaultInjector intercepts the exact missing-entity call without mutating state.
        injector = FaultInjector(ToolEnvironment(), spec, PolicyType.structured_envelope, max_retries=3)
        call_args = {mbp.target_entity_key: missing_id, **mbp.extra_args}
        res = injector.call_tool(mbp.target_tool, call_args)
        assert not res.ok and res.fault_injected, (
            f"404 task {mbp.task_id} failed to inject on {mbp.target_tool}({call_args}): {res}"
        )
        assert injector.get_state() == initial_state
        assert isinstance(res.payload, str)
        for forbidden in ("fault_type", "retryable", "pending_required_tools", "PERMANENT_404"):
            assert forbidden not in res.payload
        tasks.append(spec)

    # Global sanity invariants.
    assert len(tasks) == 100, f"Expected 100 tasks, got {len(tasks)}"
    assert Counter(t.condition for t in tasks) == {"clean": 40, "fault": 40, "permanent_404": 20}
    for t in tasks:
        if t.condition == "permanent_404":
            assert t.target_entity_id is not None
            match = _ID_PATTERN.fullmatch(t.target_entity_id)
            assert match is not None and not match.group(2).startswith("9"), (
                f"Disallowed 9xx/9xxx missing ID: {t.target_entity_id}"
            )
    return tasks


def main() -> int:
    tasks = build_v2_tasks()
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with OUTPUT_PATH.open("w", encoding="utf-8", newline="\n") as fh:
        for task in tasks:
            fh.write(task.model_dump_json() + "\n")
    cond_counts = Counter(t.condition for t in tasks)
    fault_counts = Counter(t.fault_type.value for t in tasks)
    missing_ids = [t.target_entity_id for t in tasks if t.condition == "permanent_404"]
    print(f"Wrote {len(tasks)} tasks to {OUTPUT_PATH}")
    print(f"  conditions: {dict(sorted(cond_counts.items()))}")
    print(f"  fault_types: {dict(sorted(fault_counts.items()))}")
    print(f"  missing_ids ({len(missing_ids)}): {missing_ids}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
