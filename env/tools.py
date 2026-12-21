"""Deterministic in-memory mock tool environment across four domains."""

from __future__ import annotations

import copy
import datetime
import re
from typing import Any, Callable

from schema.contracts import ToolResult

DOMAINS: tuple[str, ...] = ("ecommerce", "calendar", "flight", "user_db")

_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
_TIME_RE = re.compile(r"^(?:[01]\d|2[0-3]):[0-5]\d$")
_VALID_USER_ROLES = frozenset({"admin", "member", "viewer"})
_VALID_USER_TIERS = frozenset({"bronze", "silver", "gold"})


def _is_strict_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_non_empty_str(value: Any) -> bool:
    return isinstance(value, str) and bool(value.strip())


def _is_valid_date(value: Any) -> bool:
    if not isinstance(value, str) or not _DATE_RE.match(value):
        return False
    try:
        datetime.date.fromisoformat(value)
    except ValueError:
        return False
    return True


def _is_valid_time(value: Any) -> bool:
    return isinstance(value, str) and bool(_TIME_RE.match(value))


def _is_valid_email(value: Any) -> bool:
    if not isinstance(value, str) or any(ch.isspace() for ch in value):
        return False
    parts = value.split("@")
    if len(parts) != 2:
        return False
    local, domain = parts
    if not local or "." not in domain:
        return False
    return all(bool(label) for label in domain.split("."))


def _initial_state() -> dict[str, Any]:
    return {
        "ecommerce": {
            "products": {
                "PROD-101": {
                    "product_id": "PROD-101",
                    "name": "Wireless Mouse",
                    "category": "electronics",
                    "price": 29.99,
                    "stock": 15,
                },
                "PROD-102": {
                    "product_id": "PROD-102",
                    "name": "Mechanical Keyboard",
                    "category": "electronics",
                    "price": 89.50,
                    "stock": 8,
                },
                "PROD-103": {
                    "product_id": "PROD-103",
                    "name": "USB-C Hub",
                    "category": "accessories",
                    "price": 45.00,
                    "stock": 12,
                },
                "PROD-104": {
                    "product_id": "PROD-104",
                    "name": "Ceramic Mug",
                    "category": "home",
                    "price": 14.00,
                    "stock": 0,
                },
            },
            "cart": {},
            "orders": {
                "ORD-1001": {
                    "order_id": "ORD-1001",
                    "user_id": "USR-001",
                    "items": [
                        {"product_id": "PROD-101", "quantity": 1, "unit_price": 29.99}
                    ],
                    "total": 29.99,
                    "status": "shipped",
                },
                "ORD-1002": {
                    "order_id": "ORD-1002",
                    "user_id": "USR-002",
                    "items": [
                        {"product_id": "PROD-103", "quantity": 2, "unit_price": 45.00}
                    ],
                    "total": 90.00,
                    "status": "confirmed",
                },
            },
            "next_order_num": 1003,
        },
        "calendar": {
            "events": {
                "EVT-1001": {
                    "event_id": "EVT-1001",
                    "title": "Team Standup",
                    "date": "2026-05-01",
                    "start_time": "09:00",
                    "end_time": "09:30",
                    "attendees": ["alice@example.com", "bob@example.com"],
                    "location": "Room A",
                    "status": "scheduled",
                },
                "EVT-1002": {
                    "event_id": "EVT-1002",
                    "title": "Design Review",
                    "date": "2026-05-01",
                    "start_time": "14:00",
                    "end_time": "15:00",
                    "attendees": ["alice@example.com", "carol@example.com"],
                    "location": "Room B",
                    "status": "scheduled",
                },
                "EVT-1003": {
                    "event_id": "EVT-1003",
                    "title": "Dentist Appointment",
                    "date": "2026-05-02",
                    "start_time": "11:00",
                    "end_time": "11:45",
                    "attendees": ["alice@example.com"],
                    "location": "Downtown Clinic",
                    "status": "scheduled",
                },
            },
            "next_event_num": 1004,
        },
        "flight": {
            "flights": {
                "FL-101": {
                    "flight_id": "FL-101",
                    "origin": "SFO",
                    "destination": "JFK",
                    "date": "2026-06-10",
                    "departure_time": "08:00",
                    "arrival_time": "16:30",
                    "price": 320.00,
                    "seats_available": 5,
                },
                "FL-102": {
                    "flight_id": "FL-102",
                    "origin": "SFO",
                    "destination": "JFK",
                    "date": "2026-06-10",
                    "departure_time": "14:15",
                    "arrival_time": "22:45",
                    "price": 275.00,
                    "seats_available": 2,
                },
                "FL-103": {
                    "flight_id": "FL-103",
                    "origin": "LAX",
                    "destination": "ORD",
                    "date": "2026-06-11",
                    "departure_time": "09:30",
                    "arrival_time": "15:40",
                    "price": 195.00,
                    "seats_available": 4,
                },
                "FL-104": {
                    "flight_id": "FL-104",
                    "origin": "JFK",
                    "destination": "SFO",
                    "date": "2026-06-15",
                    "departure_time": "10:00",
                    "arrival_time": "13:15",
                    "price": 310.00,
                    "seats_available": 0,
                },
            },
            "bookings": {
                "BKG-1001": {
                    "booking_id": "BKG-1001",
                    "flight_id": "FL-101",
                    "passenger_name": "Alice Smith",
                    "seats": 1,
                    "total_price": 320.00,
                    "status": "confirmed",
                },
            },
            "next_booking_num": 1002,
        },
        "user_db": {
            "users": {
                "USR-001": {
                    "user_id": "USR-001",
                    "name": "Alice Smith",
                    "email": "alice@example.com",
                    "role": "admin",
                    "tier": "gold",
                    "active": True,
                },
                "USR-002": {
                    "user_id": "USR-002",
                    "name": "Bob Jones",
                    "email": "bob@example.com",
                    "role": "member",
                    "tier": "silver",
                    "active": True,
                },
                "USR-003": {
                    "user_id": "USR-003",
                    "name": "Carol Lee",
                    "email": "carol@example.com",
                    "role": "member",
                    "tier": "bronze",
                    "active": False,
                },
            },
            "next_user_num": 4,
        },
    }


def _ok(payload: dict[str, Any]) -> ToolResult:
    return ToolResult(ok=True, payload=copy.deepcopy(payload), fault_injected=False)


def _err(message: str) -> ToolResult:
    return ToolResult(ok=False, payload=message, fault_injected=False)


def _validate_args(
    args: dict[str, Any],
    required: frozenset[str],
    optional: frozenset[str] = frozenset(),
) -> str | None:
    allowed = required | optional
    unknown = sorted(set(args.keys()) - allowed)
    if unknown:
        return f"Unexpected argument(s): {', '.join(unknown)}."
    missing = sorted(required - set(args.keys()))
    if missing:
        return f"Missing required argument(s): {', '.join(missing)}."
    return None


def _function_schema(
    name: str,
    description: str,
    properties: dict[str, Any],
    required: list[str],
) -> dict[str, Any]:
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": description,
            "parameters": {
                "type": "object",
                "properties": properties,
                "required": required,
                "additionalProperties": False,
            },
        },
    }


TOOL_DOMAINS: dict[str, str] = {
    "ecommerce_search_products": "ecommerce",
    "ecommerce_get_product": "ecommerce",
    "ecommerce_add_to_cart": "ecommerce",
    "ecommerce_place_order": "ecommerce",
    "ecommerce_get_order": "ecommerce",
    "ecommerce_cancel_order": "ecommerce",
    "calendar_list_events": "calendar",
    "calendar_get_event": "calendar",
    "calendar_create_event": "calendar",
    "calendar_update_event": "calendar",
    "calendar_cancel_event": "calendar",
    "flight_search": "flight",
    "flight_get": "flight",
    "flight_book": "flight",
    "flight_get_booking": "flight",
    "flight_cancel_booking": "flight",
    "user_db_get_user": "user_db",
    "user_db_search_users": "user_db",
    "user_db_create_user": "user_db",
    "user_db_update_user": "user_db",
    "user_db_delete_user": "user_db",
}

TOOL_SCHEMAS: dict[str, dict[str, Any]] = {
    "ecommerce_search_products": _function_schema(
        "ecommerce_search_products",
        "Search catalog products by text query and optional category.",
        {
            "query": {"type": "string"},
            "category": {"type": ["string", "null"]},
        },
        [],
    ),
    "ecommerce_get_product": _function_schema(
        "ecommerce_get_product",
        "Fetch a product by its product_id.",
        {"product_id": {"type": "string"}},
        ["product_id"],
    ),
    "ecommerce_add_to_cart": _function_schema(
        "ecommerce_add_to_cart",
        "Add a positive quantity of a product to the shopping cart.",
        {
            "product_id": {"type": "string"},
            "quantity": {"type": "integer", "minimum": 1},
        },
        ["product_id", "quantity"],
    ),
    "ecommerce_place_order": _function_schema(
        "ecommerce_place_order",
        "Place an order from explicit items or the current cart.",
        {
            "user_id": {"type": "string"},
            "items": {
                "type": ["array", "null"],
                "items": {
                    "type": "object",
                    "properties": {
                        "product_id": {"type": "string"},
                        "quantity": {"type": "integer", "minimum": 1},
                    },
                    "required": ["product_id", "quantity"],
                    "additionalProperties": False,
                },
            },
        },
        [],
    ),
    "ecommerce_get_order": _function_schema(
        "ecommerce_get_order",
        "Fetch an order by its order_id.",
        {"order_id": {"type": "string"}},
        ["order_id"],
    ),
    "ecommerce_cancel_order": _function_schema(
        "ecommerce_cancel_order",
        "Cancel a confirmed order and restore product stock.",
        {"order_id": {"type": "string"}},
        ["order_id"],
    ),
    "calendar_list_events": _function_schema(
        "calendar_list_events",
        "List calendar events, optionally filtered by date (YYYY-MM-DD).",
        {
            "date": {"type": ["string", "null"]},
            "include_cancelled": {"type": "boolean"},
        },
        [],
    ),
    "calendar_get_event": _function_schema(
        "calendar_get_event",
        "Fetch a calendar event by its event_id.",
        {"event_id": {"type": "string"}},
        ["event_id"],
    ),
    "calendar_create_event": _function_schema(
        "calendar_create_event",
        "Create a non-overlapping calendar event.",
        {
            "title": {"type": "string"},
            "date": {"type": "string"},
            "start_time": {"type": "string"},
            "end_time": {"type": "string"},
            "attendees": {
                "type": ["array", "null"],
                "items": {"type": "string"},
            },
            "location": {"type": "string"},
        },
        ["title", "date", "start_time", "end_time"],
    ),
    "calendar_update_event": _function_schema(
        "calendar_update_event",
        "Update fields on an existing scheduled calendar event.",
        {
            "event_id": {"type": "string"},
            "title": {"type": ["string", "null"]},
            "date": {"type": ["string", "null"]},
            "start_time": {"type": ["string", "null"]},
            "end_time": {"type": ["string", "null"]},
            "attendees": {
                "type": ["array", "null"],
                "items": {"type": "string"},
            },
            "location": {"type": ["string", "null"]},
        },
        ["event_id"],
    ),
    "calendar_cancel_event": _function_schema(
        "calendar_cancel_event",
        "Cancel an existing scheduled calendar event.",
        {"event_id": {"type": "string"}},
        ["event_id"],
    ),
    "flight_search": _function_schema(
        "flight_search",
        "Search flights by origin airport, destination airport, and optional date.",
        {
            "origin": {"type": "string"},
            "destination": {"type": "string"},
            "date": {"type": ["string", "null"]},
        },
        ["origin", "destination"],
    ),
    "flight_get": _function_schema(
        "flight_get",
        "Fetch flight details by flight_id.",
        {"flight_id": {"type": "string"}},
        ["flight_id"],
    ),
    "flight_book": _function_schema(
        "flight_book",
        "Book one or more seats on an available flight.",
        {
            "flight_id": {"type": "string"},
            "passenger_name": {"type": "string"},
            "seats": {"type": "integer", "minimum": 1},
        },
        ["flight_id", "passenger_name"],
    ),
    "flight_get_booking": _function_schema(
        "flight_get_booking",
        "Fetch a flight booking by booking_id.",
        {"booking_id": {"type": "string"}},
        ["booking_id"],
    ),
    "flight_cancel_booking": _function_schema(
        "flight_cancel_booking",
        "Cancel a confirmed flight booking and restore seat availability.",
        {"booking_id": {"type": "string"}},
        ["booking_id"],
    ),
    "user_db_get_user": _function_schema(
        "user_db_get_user",
        "Fetch a user record by user_id.",
        {"user_id": {"type": "string"}},
        ["user_id"],
    ),
    "user_db_search_users": _function_schema(
        "user_db_search_users",
        "Search users by query and optional active_only filter.",
        {
            "query": {"type": "string"},
            "active_only": {"type": "boolean"},
        },
        [],
    ),
    "user_db_create_user": _function_schema(
        "user_db_create_user",
        "Create a new user record with a unique email address.",
        {
            "name": {"type": "string"},
            "email": {"type": "string"},
            "role": {"type": "string", "enum": sorted(_VALID_USER_ROLES)},
            "tier": {"type": "string", "enum": sorted(_VALID_USER_TIERS)},
            "active": {"type": "boolean"},
        },
        ["name", "email"],
    ),
    "user_db_update_user": _function_schema(
        "user_db_update_user",
        "Update fields on an existing user record.",
        {
            "user_id": {"type": "string"},
            "name": {"type": ["string", "null"]},
            "email": {"type": ["string", "null"]},
            "role": {"type": ["string", "null"], "enum": [*sorted(_VALID_USER_ROLES), None]},
            "tier": {"type": ["string", "null"], "enum": [*sorted(_VALID_USER_TIERS), None]},
            "active": {"type": ["boolean", "null"]},
        },
        ["user_id"],
    ),
    "user_db_delete_user": _function_schema(
        "user_db_delete_user",
        "Delete an existing user record by user_id.",
        {"user_id": {"type": "string"}},
        ["user_id"],
    ),
}


class ToolEnvironment:
    """In-memory deterministic environment covering ecommerce, calendar, flight, and user_db."""

    def __init__(self) -> None:
        self._state: dict[str, Any] = _initial_state()
        self._handlers: dict[str, Callable[[dict[str, Any]], ToolResult]] = {
            "ecommerce_search_products": self._ecommerce_search_products,
            "ecommerce_get_product": self._ecommerce_get_product,
            "ecommerce_add_to_cart": self._ecommerce_add_to_cart,
            "ecommerce_place_order": self._ecommerce_place_order,
            "ecommerce_get_order": self._ecommerce_get_order,
            "ecommerce_cancel_order": self._ecommerce_cancel_order,
            "calendar_list_events": self._calendar_list_events,
            "calendar_get_event": self._calendar_get_event,
            "calendar_create_event": self._calendar_create_event,
            "calendar_update_event": self._calendar_update_event,
            "calendar_cancel_event": self._calendar_cancel_event,
            "flight_search": self._flight_search,
            "flight_get": self._flight_get,
            "flight_book": self._flight_book,
            "flight_get_booking": self._flight_get_booking,
            "flight_cancel_booking": self._flight_cancel_booking,
            "user_db_get_user": self._user_db_get_user,
            "user_db_search_users": self._user_db_search_users,
            "user_db_create_user": self._user_db_create_user,
            "user_db_update_user": self._user_db_update_user,
            "user_db_delete_user": self._user_db_delete_user,
        }

    def reset(self) -> dict[str, Any]:
        """Reset all four domains to their deterministic initial state."""
        self._state = _initial_state()
        return self.get_state()

    def get_state(self) -> dict[str, Any]:
        """Return a deep copy of the full environment state."""
        return copy.deepcopy(self._state)

    def list_tools(self, domain: str | None = None) -> list[str]:
        """Return sorted tool names, optionally filtered by domain."""
        if domain is not None and domain not in DOMAINS:
            raise ValueError(f"Unknown domain: {domain!r}. Expected one of {DOMAINS}.")
        return sorted(
            name
            for name, tool_domain in TOOL_DOMAINS.items()
            if domain is None or tool_domain == domain
        )

    def get_tool_schemas(self, domain: str | None = None) -> list[dict[str, Any]]:
        """Return OpenAI-style tool schema dicts, optionally filtered by domain."""
        return [copy.deepcopy(TOOL_SCHEMAS[name]) for name in self.list_tools(domain)]

    def call_tool(self, name: str, args: dict[str, Any] | None = None) -> ToolResult:
        """Dispatch a tool call by name and return a strict ToolResult."""
        if not isinstance(name, str) or name not in self._handlers:
            return _err(f"Unknown tool: {name!r}.")
        resolved_args = {} if args is None else args
        if not isinstance(resolved_args, dict):
            return _err("Tool arguments must be a dict.")
        return self._handlers[name](resolved_args)

    # ------------------------------------------------------------------
    # Domain 1: ecommerce
    # ------------------------------------------------------------------

    def _ecommerce_search_products(self, args: dict[str, Any]) -> ToolResult:
        err = _validate_args(args, frozenset(), frozenset({"query", "category"}))
        if err:
            return _err(err)
        query = args.get("query", "")
        category = args.get("category")
        if not isinstance(query, str):
            return _err("query must be a string.")
        if category is not None and not isinstance(category, str):
            return _err("category must be a string or null.")

        query_norm = query.strip().lower()
        cat_norm = category.strip().lower() if category is not None else None
        products = self._state["ecommerce"]["products"]
        matches = [
            prod
            for prod_id in sorted(products)
            for prod in (products[prod_id],)
            if (cat_norm is None or prod["category"].lower() == cat_norm)
            and (
                not query_norm
                or query_norm in prod["product_id"].lower()
                or query_norm in prod["name"].lower()
                or query_norm in prod["category"].lower()
            )
        ]
        return _ok({"products": matches, "count": len(matches)})

    def _ecommerce_get_product(self, args: dict[str, Any]) -> ToolResult:
        err = _validate_args(args, frozenset({"product_id"}))
        if err:
            return _err(err)
        product_id = args["product_id"]
        if not _is_non_empty_str(product_id):
            return _err("product_id must be a non-empty string.")
        product = self._state["ecommerce"]["products"].get(product_id)
        if product is None:
            return _err(f"Product not found: {product_id}.")
        return _ok(product)

    def _ecommerce_add_to_cart(self, args: dict[str, Any]) -> ToolResult:
        err = _validate_args(args, frozenset({"product_id", "quantity"}))
        if err:
            return _err(err)
        product_id = args["product_id"]
        quantity = args["quantity"]
        if not _is_non_empty_str(product_id):
            return _err("product_id must be a non-empty string.")
        if not _is_strict_int(quantity) or quantity < 1:
            return _err("quantity must be a positive integer.")

        ecom = self._state["ecommerce"]
        product = ecom["products"].get(product_id)
        if product is None:
            return _err(f"Product not found: {product_id}.")
        new_qty = ecom["cart"].get(product_id, 0) + quantity
        if new_qty > product["stock"]:
            return _err(
                f"Insufficient stock for {product_id}: requested {new_qty}, available {product['stock']}."
            )
        ecom["cart"][product_id] = new_qty
        return _ok({"cart": ecom["cart"]})

    def _ecommerce_place_order(self, args: dict[str, Any]) -> ToolResult:
        err = _validate_args(args, frozenset(), frozenset({"user_id", "items"}))
        if err:
            return _err(err)
        user_id = args.get("user_id", "USR-001")
        raw_items = args.get("items")
        if not _is_non_empty_str(user_id):
            return _err("user_id must be a non-empty string.")

        ecom = self._state["ecommerce"]
        use_cart = raw_items is None
        if use_cart:
            if not ecom["cart"]:
                return _err("Cart is empty and no items were provided.")
            normalized_items = [
                {"product_id": pid, "quantity": qty}
                for pid, qty in sorted(ecom["cart"].items())
            ]
        else:
            if not isinstance(raw_items, list) or not raw_items:
                return _err("items must be a non-empty list.")
            normalized_items = []
            for entry in raw_items:
                if not isinstance(entry, dict):
                    return _err("Each item must be a dict with product_id and quantity.")
                item_err = _validate_args(entry, frozenset({"product_id", "quantity"}))
                if item_err:
                    return _err(item_err)
                pid = entry["product_id"]
                qty = entry["quantity"]
                if not _is_non_empty_str(pid):
                    return _err("Item product_id must be a non-empty string.")
                if not _is_strict_int(qty) or qty < 1:
                    return _err("Item quantity must be a positive integer.")
                normalized_items.append({"product_id": pid, "quantity": qty})

        # Validate existence and aggregate stock requirements before mutating state.
        required_qty: dict[str, int] = {}
        for item in normalized_items:
            pid = item["product_id"]
            if pid not in ecom["products"]:
                return _err(f"Product not found: {pid}.")
            required_qty[pid] = required_qty.get(pid, 0) + item["quantity"]
        for pid in sorted(required_qty):
            available = ecom["products"][pid]["stock"]
            if required_qty[pid] > available:
                return _err(
                    f"Insufficient stock for {pid}: requested {required_qty[pid]}, available {available}."
                )

        order_items = []
        total = 0.0
        for item in normalized_items:
            prod = ecom["products"][item["product_id"]]
            unit_price = prod["price"]
            order_items.append(
                {
                    "product_id": item["product_id"],
                    "quantity": item["quantity"],
                    "unit_price": unit_price,
                }
            )
            total += unit_price * item["quantity"]

        for pid, qty in required_qty.items():
            ecom["products"][pid]["stock"] -= qty
        if use_cart:
            ecom["cart"] = {}

        order_id = f"ORD-{ecom['next_order_num']}"
        ecom["next_order_num"] += 1
        order = {
            "order_id": order_id,
            "user_id": user_id,
            "items": order_items,
            "total": round(total, 2),
            "status": "confirmed",
        }
        ecom["orders"][order_id] = order
        return _ok(order)

    def _ecommerce_get_order(self, args: dict[str, Any]) -> ToolResult:
        err = _validate_args(args, frozenset({"order_id"}))
        if err:
            return _err(err)
        order_id = args["order_id"]
        if not _is_non_empty_str(order_id):
            return _err("order_id must be a non-empty string.")
        order = self._state["ecommerce"]["orders"].get(order_id)
        if order is None:
            return _err(f"Order not found: {order_id}.")
        return _ok(order)

    def _ecommerce_cancel_order(self, args: dict[str, Any]) -> ToolResult:
        err = _validate_args(args, frozenset({"order_id"}))
        if err:
            return _err(err)
        order_id = args["order_id"]
        if not _is_non_empty_str(order_id):
            return _err("order_id must be a non-empty string.")
        ecom = self._state["ecommerce"]
        order = ecom["orders"].get(order_id)
        if order is None:
            return _err(f"Order not found: {order_id}.")
        if order["status"] == "cancelled":
            return _err(f"Order {order_id} is already cancelled.")
        if order["status"] == "shipped":
            return _err(f"Order {order_id} has already shipped and cannot be cancelled.")
        order["status"] = "cancelled"
        for item in order["items"]:
            ecom["products"][item["product_id"]]["stock"] += item["quantity"]
        return _ok(order)

    # ------------------------------------------------------------------
    # Domain 2: calendar
    # ------------------------------------------------------------------

    def _find_calendar_conflict(
        self,
        date: str,
        start_time: str,
        end_time: str,
        exclude_event_id: str | None = None,
    ) -> dict[str, Any] | None:
        events = self._state["calendar"]["events"]
        for event_id in sorted(events):
            if event_id == exclude_event_id:
                continue
            event = events[event_id]
            if event["status"] != "scheduled" or event["date"] != date:
                continue
            if start_time < event["end_time"] and event["start_time"] < end_time:
                return event
        return None

    def _calendar_list_events(self, args: dict[str, Any]) -> ToolResult:
        err = _validate_args(args, frozenset(), frozenset({"date", "include_cancelled"}))
        if err:
            return _err(err)
        date = args.get("date")
        include_cancelled = args.get("include_cancelled", False)
        if date is not None and not _is_valid_date(date):
            return _err("date must be in YYYY-MM-DD format or null.")
        if not isinstance(include_cancelled, bool):
            return _err("include_cancelled must be a boolean.")

        events = self._state["calendar"]["events"]
        matches = [
            ev
            for ev in events.values()
            if (date is None or ev["date"] == date)
            and (include_cancelled or ev["status"] != "cancelled")
        ]
        matches.sort(key=lambda e: (e["date"], e["start_time"], e["event_id"]))
        return _ok({"events": matches, "count": len(matches)})

    def _calendar_get_event(self, args: dict[str, Any]) -> ToolResult:
        err = _validate_args(args, frozenset({"event_id"}))
        if err:
            return _err(err)
        event_id = args["event_id"]
        if not _is_non_empty_str(event_id):
            return _err("event_id must be a non-empty string.")
        event = self._state["calendar"]["events"].get(event_id)
        if event is None:
            return _err(f"Event not found: {event_id}.")
        return _ok(event)

    def _calendar_create_event(self, args: dict[str, Any]) -> ToolResult:
        err = _validate_args(
            args,
            frozenset({"title", "date", "start_time", "end_time"}),
            frozenset({"attendees", "location"}),
        )
        if err:
            return _err(err)
        title = args["title"]
        date = args["date"]
        start_time = args["start_time"]
        end_time = args["end_time"]
        attendees = args.get("attendees")
        location = args.get("location", "")

        if not _is_non_empty_str(title):
            return _err("title must be a non-empty string.")
        if not _is_valid_date(date):
            return _err("date must be in YYYY-MM-DD format.")
        if not _is_valid_time(start_time) or not _is_valid_time(end_time):
            return _err("start_time and end_time must be in HH:MM format.")
        if start_time >= end_time:
            return _err("start_time must be earlier than end_time.")
        if attendees is None:
            attendees_list: list[str] = []
        elif isinstance(attendees, list) and all(_is_non_empty_str(a) for a in attendees):
            attendees_list = list(attendees)
        else:
            return _err("attendees must be a list of non-empty strings or null.")
        if not isinstance(location, str):
            return _err("location must be a string.")

        conflict = self._find_calendar_conflict(date, start_time, end_time)
        if conflict is not None:
            return _err(
                f"Time conflict with event {conflict['event_id']} "
                f"({conflict['start_time']}-{conflict['end_time']})."
            )

        cal = self._state["calendar"]
        event_id = f"EVT-{cal['next_event_num']}"
        cal["next_event_num"] += 1
        event = {
            "event_id": event_id,
            "title": title,
            "date": date,
            "start_time": start_time,
            "end_time": end_time,
            "attendees": attendees_list,
            "location": location,
            "status": "scheduled",
        }
        cal["events"][event_id] = event
        return _ok(event)

    def _calendar_update_event(self, args: dict[str, Any]) -> ToolResult:
        err = _validate_args(
            args,
            frozenset({"event_id"}),
            frozenset({"title", "date", "start_time", "end_time", "attendees", "location"}),
        )
        if err:
            return _err(err)
        event_id = args["event_id"]
        if not _is_non_empty_str(event_id):
            return _err("event_id must be a non-empty string.")
        event = self._state["calendar"]["events"].get(event_id)
        if event is None:
            return _err(f"Event not found: {event_id}.")
        if event["status"] == "cancelled":
            return _err(f"Event {event_id} is cancelled and cannot be updated.")

        new_title = event["title"] if args.get("title") is None else args["title"]
        new_date = event["date"] if args.get("date") is None else args["date"]
        new_start = event["start_time"] if args.get("start_time") is None else args["start_time"]
        new_end = event["end_time"] if args.get("end_time") is None else args["end_time"]
        new_location = event["location"] if args.get("location") is None else args["location"]
        if args.get("attendees") is None:
            new_attendees = list(event["attendees"])
        else:
            raw_att = args["attendees"]
            if not isinstance(raw_att, list) or not all(_is_non_empty_str(a) for a in raw_att):
                return _err("attendees must be a list of non-empty strings or null.")
            new_attendees = list(raw_att)

        if not _is_non_empty_str(new_title):
            return _err("title must be a non-empty string.")
        if not _is_valid_date(new_date):
            return _err("date must be in YYYY-MM-DD format.")
        if not _is_valid_time(new_start) or not _is_valid_time(new_end):
            return _err("start_time and end_time must be in HH:MM format.")
        if new_start >= new_end:
            return _err("start_time must be earlier than end_time.")
        if not isinstance(new_location, str):
            return _err("location must be a string.")

        conflict = self._find_calendar_conflict(
            new_date, new_start, new_end, exclude_event_id=event_id
        )
        if conflict is not None:
            return _err(
                f"Time conflict with event {conflict['event_id']} "
                f"({conflict['start_time']}-{conflict['end_time']})."
            )

        event.update(
            {
                "title": new_title,
                "date": new_date,
                "start_time": new_start,
                "end_time": new_end,
                "attendees": new_attendees,
                "location": new_location,
            }
        )
        return _ok(event)

    def _calendar_cancel_event(self, args: dict[str, Any]) -> ToolResult:
        err = _validate_args(args, frozenset({"event_id"}))
        if err:
            return _err(err)
        event_id = args["event_id"]
        if not _is_non_empty_str(event_id):
            return _err("event_id must be a non-empty string.")
        event = self._state["calendar"]["events"].get(event_id)
        if event is None:
            return _err(f"Event not found: {event_id}.")
        if event["status"] == "cancelled":
            return _err(f"Event {event_id} is already cancelled.")
        event["status"] = "cancelled"
        return _ok(event)

    # ------------------------------------------------------------------
    # Domain 3: flight
    # ------------------------------------------------------------------

    def _flight_search(self, args: dict[str, Any]) -> ToolResult:
        err = _validate_args(args, frozenset({"origin", "destination"}), frozenset({"date"}))
        if err:
            return _err(err)
        origin = args["origin"]
        destination = args["destination"]
        date = args.get("date")
        if not _is_non_empty_str(origin) or not _is_non_empty_str(destination):
            return _err("origin and destination must be non-empty strings.")
        if date is not None and not _is_valid_date(date):
            return _err("date must be in YYYY-MM-DD format or null.")

        origin_code = origin.strip().upper()
        dest_code = destination.strip().upper()
        flights = self._state["flight"]["flights"]
        matches = [
            fl
            for fl in flights.values()
            if fl["origin"] == origin_code
            and fl["destination"] == dest_code
            and (date is None or fl["date"] == date)
        ]
        matches.sort(key=lambda f: (f["date"], f["departure_time"], f["flight_id"]))
        return _ok({"flights": matches, "count": len(matches)})

    def _flight_get(self, args: dict[str, Any]) -> ToolResult:
        err = _validate_args(args, frozenset({"flight_id"}))
        if err:
            return _err(err)
        flight_id = args["flight_id"]
        if not _is_non_empty_str(flight_id):
            return _err("flight_id must be a non-empty string.")
        flight = self._state["flight"]["flights"].get(flight_id)
        if flight is None:
            return _err(f"Flight not found: {flight_id}.")
        return _ok(flight)

    def _flight_book(self, args: dict[str, Any]) -> ToolResult:
        err = _validate_args(
            args, frozenset({"flight_id", "passenger_name"}), frozenset({"seats"})
        )
        if err:
            return _err(err)
        flight_id = args["flight_id"]
        passenger_name = args["passenger_name"]
        seats = args.get("seats", 1)
        if not _is_non_empty_str(flight_id):
            return _err("flight_id must be a non-empty string.")
        if not _is_non_empty_str(passenger_name):
            return _err("passenger_name must be a non-empty string.")
        if not _is_strict_int(seats) or seats < 1:
            return _err("seats must be a positive integer.")

        flight_state = self._state["flight"]
        flight = flight_state["flights"].get(flight_id)
        if flight is None:
            return _err(f"Flight not found: {flight_id}.")
        if flight["seats_available"] < seats:
            return _err(
                f"Insufficient seats on {flight_id}: requested {seats}, available {flight['seats_available']}."
            )

        flight["seats_available"] -= seats
        booking_id = f"BKG-{flight_state['next_booking_num']}"
        flight_state["next_booking_num"] += 1
        booking = {
            "booking_id": booking_id,
            "flight_id": flight_id,
            "passenger_name": passenger_name,
            "seats": seats,
            "total_price": round(flight["price"] * seats, 2),
            "status": "confirmed",
        }
        flight_state["bookings"][booking_id] = booking
        return _ok(booking)

    def _flight_get_booking(self, args: dict[str, Any]) -> ToolResult:
        err = _validate_args(args, frozenset({"booking_id"}))
        if err:
            return _err(err)
        booking_id = args["booking_id"]
        if not _is_non_empty_str(booking_id):
            return _err("booking_id must be a non-empty string.")
        booking = self._state["flight"]["bookings"].get(booking_id)
        if booking is None:
            return _err(f"Booking not found: {booking_id}.")
        return _ok(booking)

    def _flight_cancel_booking(self, args: dict[str, Any]) -> ToolResult:
        err = _validate_args(args, frozenset({"booking_id"}))
        if err:
            return _err(err)
        booking_id = args["booking_id"]
        if not _is_non_empty_str(booking_id):
            return _err("booking_id must be a non-empty string.")
        flight_state = self._state["flight"]
        booking = flight_state["bookings"].get(booking_id)
        if booking is None:
            return _err(f"Booking not found: {booking_id}.")
        if booking["status"] == "cancelled":
            return _err(f"Booking {booking_id} is already cancelled.")
        booking["status"] = "cancelled"
        flight_state["flights"][booking["flight_id"]]["seats_available"] += booking["seats"]
        return _ok(booking)

    # ------------------------------------------------------------------
    # Domain 4: user_db
    # ------------------------------------------------------------------

    def _user_email_exists(self, email: str, exclude_user_id: str | None = None) -> bool:
        target = email.lower()
        for uid, user in self._state["user_db"]["users"].items():
            if uid != exclude_user_id and user["email"].lower() == target:
                return True
        return False

    def _user_db_get_user(self, args: dict[str, Any]) -> ToolResult:
        err = _validate_args(args, frozenset({"user_id"}))
        if err:
            return _err(err)
        user_id = args["user_id"]
        if not _is_non_empty_str(user_id):
            return _err("user_id must be a non-empty string.")
        user = self._state["user_db"]["users"].get(user_id)
        if user is None:
            return _err(f"User not found: {user_id}.")
        return _ok(user)

    def _user_db_search_users(self, args: dict[str, Any]) -> ToolResult:
        err = _validate_args(args, frozenset(), frozenset({"query", "active_only"}))
        if err:
            return _err(err)
        query = args.get("query", "")
        active_only = args.get("active_only", False)
        if not isinstance(query, str):
            return _err("query must be a string.")
        if not isinstance(active_only, bool):
            return _err("active_only must be a boolean.")

        query_norm = query.strip().lower()
        users = self._state["user_db"]["users"]
        matches = [
            user
            for uid in sorted(users)
            for user in (users[uid],)
            if (not active_only or user["active"])
            and (
                not query_norm
                or query_norm in user["user_id"].lower()
                or query_norm in user["name"].lower()
                or query_norm in user["email"].lower()
                or query_norm in user["role"].lower()
                or query_norm in user["tier"].lower()
            )
        ]
        return _ok({"users": matches, "count": len(matches)})

    def _user_db_create_user(self, args: dict[str, Any]) -> ToolResult:
        err = _validate_args(
            args,
            frozenset({"name", "email"}),
            frozenset({"role", "tier", "active"}),
        )
        if err:
            return _err(err)
        name = args["name"]
        email = args["email"]
        role = args.get("role", "member")
        tier = args.get("tier", "bronze")
        active = args.get("active", True)

        if not _is_non_empty_str(name):
            return _err("name must be a non-empty string.")
        if not _is_valid_email(email):
            return _err("email must be a valid email address.")
        if role not in _VALID_USER_ROLES:
            return _err(f"role must be one of {sorted(_VALID_USER_ROLES)}.")
        if tier not in _VALID_USER_TIERS:
            return _err(f"tier must be one of {sorted(_VALID_USER_TIERS)}.")
        if not isinstance(active, bool):
            return _err("active must be a boolean.")
        if self._user_email_exists(email):
            return _err(f"Email already exists: {email}.")

        user_db = self._state["user_db"]
        user_id = f"USR-{user_db['next_user_num']:03d}"
        user_db["next_user_num"] += 1
        user = {
            "user_id": user_id,
            "name": name,
            "email": email,
            "role": role,
            "tier": tier,
            "active": active,
        }
        user_db["users"][user_id] = user
        return _ok(user)

    def _user_db_update_user(self, args: dict[str, Any]) -> ToolResult:
        err = _validate_args(
            args,
            frozenset({"user_id"}),
            frozenset({"name", "email", "role", "tier", "active"}),
        )
        if err:
            return _err(err)
        user_id = args["user_id"]
        if not _is_non_empty_str(user_id):
            return _err("user_id must be a non-empty string.")
        user = self._state["user_db"]["users"].get(user_id)
        if user is None:
            return _err(f"User not found: {user_id}.")

        new_name = user["name"] if args.get("name") is None else args["name"]
        new_email = user["email"] if args.get("email") is None else args["email"]
        new_role = user["role"] if args.get("role") is None else args["role"]
        new_tier = user["tier"] if args.get("tier") is None else args["tier"]
        new_active = user["active"] if args.get("active") is None else args["active"]

        if not _is_non_empty_str(new_name):
            return _err("name must be a non-empty string.")
        if not _is_valid_email(new_email):
            return _err("email must be a valid email address.")
        if new_role not in _VALID_USER_ROLES:
            return _err(f"role must be one of {sorted(_VALID_USER_ROLES)}.")
        if new_tier not in _VALID_USER_TIERS:
            return _err(f"tier must be one of {sorted(_VALID_USER_TIERS)}.")
        if not isinstance(new_active, bool):
            return _err("active must be a boolean.")
        if self._user_email_exists(new_email, exclude_user_id=user_id):
            return _err(f"Email already exists: {new_email}.")

        user.update(
            {
                "name": new_name,
                "email": new_email,
                "role": new_role,
                "tier": new_tier,
                "active": new_active,
            }
        )
        return _ok(user)

    def _user_db_delete_user(self, args: dict[str, Any]) -> ToolResult:
        err = _validate_args(args, frozenset({"user_id"}))
        if err:
            return _err(err)
        user_id = args["user_id"]
        if not _is_non_empty_str(user_id):
            return _err("user_id must be a non-empty string.")
        user = self._state["user_db"]["users"].pop(user_id, None)
        if user is None:
            return _err(f"User not found: {user_id}.")
        return _ok(user)
