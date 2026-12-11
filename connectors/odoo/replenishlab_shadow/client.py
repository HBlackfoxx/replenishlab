"""What the add-on says to the policy server, and what it does with the answer.

Nothing here imports Odoo: the models gather figures from the database and
hand them to these functions, which makes this file testable on its own
against a real server.

Two rules are kept here. A problem with the server never reaches the planner:
``fallback_values`` gives the columns Odoo's own quantity and a flag instead.
And nothing about a person is sent: an item's figures, a quantity, a time.
"""

import datetime
import json
import urllib.error
import urllib.request

LOCATION = "MAIN"
"""The server sees one stock location, as the extraction does."""
SALES_DAYS = 28
EMPTY_BELOW = 1e-6
"""A closing stock at or below this is an empty shelf (rounding of units of measure)."""
TIMEOUT_SECONDS = 20
BATCH = 500

SOURCE_FALLBACK = "odoo_fallback"
FLAG_UNREACHABLE = "server_unreachable"
FLAG_NO_ANSWER = "no_answer"


class ServerError(Exception):
    """The server could not be reached or did not answer as expected."""


def item_state(
    item_id,
    as_of,
    on_hand,
    open_orders=(),
    recent_sales=(),
    erp_suggested_qty=None,
    committed=0.0,
    recent_empty=(),
):
    """One item of a recommendation request.

    ``open_orders`` are ``(quantity, expected_date or None)`` pairs;
    ``recent_sales`` are daily quantities, oldest first, and ``recent_empty``
    says for the same days whether the day ended with nothing on hand (see
    ``empty_days``). ``committed`` is what customers have ordered and not yet
    received: it counts against the stock, as it does in Odoo's own forecast.
    Negative stock, which Odoo allows, is sent as zero: the server reads stock
    on hand as what can be sold.
    """
    state = {
        "item_id": item_id,
        "location_id": LOCATION,
        "as_of": as_of.isoformat(),
        "on_hand": max(float(on_hand), 0.0),
        "backlog": max(float(committed), 0.0),
        "open_orders": [
            {"quantity": float(quantity), "expected": None if day is None else day.isoformat()}
            for quantity, day in open_orders
            if quantity > 0
        ],
        "recent_sales": [max(float(quantity), 0.0) for quantity in recent_sales],
    }
    if erp_suggested_qty is not None:
        state["erp_suggested_qty"] = max(float(erp_suggested_qty), 0.0)
    if recent_empty and len(recent_empty) == len(state["recent_sales"]):
        state["recent_empty"] = [bool(empty) for empty in recent_empty]
    return state


def decision(item_id, quantity, recommendation_id=None, order_reference=None, decided_at=None):
    """One planner decision: what was ordered for an item, and when. No user is named."""
    moment = decided_at or datetime.datetime.now(datetime.timezone.utc)
    record = {
        "item_id": item_id,
        "location_id": LOCATION,
        "quantity": max(float(quantity), 0.0),
        "decided_at": moment.isoformat(),
    }
    if recommendation_id:
        record["recommendation_id"] = recommendation_id
    if order_reference:
        record["order_reference"] = order_reference
    return record


def _post(url, token, path, body, timeout):
    if not url:
        raise ServerError("no server address is configured")
    headers = {"Content-Type": "application/json", "User-Agent": "replenishlab_shadow"}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    request = urllib.request.Request(
        url.rstrip("/") + path,
        data=json.dumps(body).encode("utf-8"),
        headers=headers,
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return json.loads(response.read().decode("utf-8"))
    except urllib.error.HTTPError as error:
        error.close()  # the error carries the open response
        raise ServerError(f"the server answered HTTP {error.code}") from error
    except (urllib.error.URLError, OSError, ValueError) as error:
        raise ServerError(f"the server could not be reached ({error})") from error


def fetch_recommendations(url, token, states, timeout=TIMEOUT_SECONDS):
    """Ask for one recommendation per state; returns them keyed by item id."""
    answers = {}
    for start in range(0, len(states), BATCH):
        answer = _post(
            url, token, "/v1/recommendations", {"items": states[start : start + BATCH]}, timeout
        )
        try:
            for made in answer["recommendations"]:
                answers[made["item_id"]] = made
        except (KeyError, TypeError) as error:
            raise ServerError("the server's answer could not be read") from error
    return answers


def send_decisions(url, token, decisions, timeout=TIMEOUT_SECONDS):
    """Tell the server what was ordered; returns how many decisions it linked."""
    if not decisions:
        return 0
    answer = _post(url, token, "/v1/decisions", {"decisions": decisions}, timeout)
    return int(answer.get("linked", 0)) if isinstance(answer, dict) else 0


def rule_values(recommendation, now):
    """The columns of a reordering rule, from the server's answer for its item."""
    quantity = recommendation.get("recommended_qty")
    reference = recommendation.get("reference_qty")
    return {
        "rl_recommended_qty": 0.0 if quantity is None else float(quantity),
        "rl_has_recommendation": quantity is not None,
        "rl_reference_qty": 0.0 if reference is None else float(reference),
        "rl_source": recommendation.get("source") or "",
        "rl_flags": ", ".join(recommendation.get("flags") or []),
        "rl_explanation": recommendation.get("explanation") or "",
        "rl_recommendation_id": recommendation.get("recommendation_id") or "",
        "rl_updated_at": now,
    }


def fallback_values(erp_qty, now, flag=FLAG_UNREACHABLE):
    """The columns when the server gave nothing: Odoo's own quantity, and a flag saying so."""
    return {
        "rl_recommended_qty": max(float(erp_qty or 0.0), 0.0),
        "rl_has_recommendation": False,
        "rl_reference_qty": 0.0,
        "rl_source": SOURCE_FALLBACK,
        "rl_flags": flag,
        "rl_explanation": (
            "The recommendation server gave no answer for this item. "
            "The quantity shown is Odoo's own."
        ),
        "rl_recommendation_id": "",
        "rl_updated_at": now,
    }


def empty_days(on_hand, moves, as_of, days=SALES_DAYS):
    """Whether each of the ``days`` days before ``as_of`` ended with nothing on hand.

    Oldest first, like ``daily_sales``. Odoo keeps no daily stock level, so it
    is worked out backwards: the stock at the end of a day is the stock on
    hand now, less everything that has moved since. ``moves`` are ``(date,
    quantity)`` pairs of all that entered the stock (positive) or left it
    (negative): receipts, deliveries, returns, scrap, inventory adjustments.

    A day that ended empty sold what was there, not what was asked for; the
    server needs to know, or it reads a shortage as falling demand.
    """
    since = [0.0] * (days + 1)
    for day, quantity in moves:
        back = min(max((as_of - day).days, 0), days + 1)
        if back <= days:
            since[back] += quantity
    closing = float(on_hand) - since[0]
    empty = []
    for back in range(1, days + 1):
        empty.append(closing <= EMPTY_BELOW)
        closing -= since[back]
    return empty[::-1]


def daily_sales(moves, as_of, days=SALES_DAYS):
    """Daily sales of the ``days`` days before ``as_of``, oldest first.

    ``moves`` are ``(date, quantity)`` pairs: positive for a delivery to a
    customer, negative for a return. A day that nets below zero counts as zero.
    """
    totals = [0.0] * days
    for day, quantity in moves:
        back = (as_of - day).days
        if 1 <= back <= days:
            totals[days - back] += quantity
    return [max(total, 0.0) for total in totals]
