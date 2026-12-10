"""Odoo to the canonical tables, through its JSON-2 external API (FR-ING-06).

JSON-2 came with Odoo 19: ``POST /json/2/<model>/<method>`` with a bearer API
key and a JSON object of named arguments. The older XML-RPC and JSON-RPC
services are deprecated and are not used. Field names were read from Odoo's
20.0 source; Odoo 19 is expected to work where they are the same.

**The adapter only reads.** ``OdooClient`` refuses every method that is not
on its short list of reading methods, so nothing here can create or change a
record, whatever the API key would allow. A read-only API key, which Odoo 20
can issue, is enough, and is what the adapter was run with against a real
Odoo 20 demo database. The key's user sees what Odoo's access rules let it
see: the records of its own companies.

What is read, and what it becomes:

- storable products (``product.product``) and their first vendor
  (``product.supplierinfo``): the ``items`` table;
- done stock move lines that cross the border of the company's own
  (``internal``) locations: deliveries to customers become ``demand``,
  customer returns reduce it, and every other crossing that is not the receipt
  of a purchase order (scrap, inventory counts, production, returns to a
  vendor) becomes a ``stock_adjustments`` row;
- confirmed purchase order lines (``purchase.order.line``) with the date of
  their last done receipt move: ``purchase_orders``;
- today's stock (``stock.quant``) walked back through those movements:
  ``stock_snapshots``, one a week;
- reordering rules (``stock.warehouse.orderpoint``): ``current_policy``.

Partner names, user names and document numbers are not read (NFR-05).
Vendors appear as ``partner-<id>``.
"""

from __future__ import annotations

import datetime as dt
import json
import urllib.error
import urllib.request
from collections import defaultdict
from collections.abc import Iterator, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from replenishlab.adapters.uci_online_retail import AdapterError, Conversion

READ_METHODS = frozenset({"search_read", "search_count", "read", "fields_get"})
"""The only methods the client will call. None of them changes anything."""

INTERNAL = "internal"
Record = dict[str, Any]
PAGE = 5000


class OdooError(AdapterError):
    """Odoo refused a call, could not be reached, or answered something unexpected."""


@dataclass
class OdooClient:
    """A minimal JSON-2 client that can only read.

    ``database`` is needed when one server hosts several databases. The API
    key is sent as a bearer token and is never written anywhere by this class.
    """

    url: str
    api_key: str = field(repr=False)
    database: str | None = None
    timeout: float = 120.0
    calls: int = 0

    def call(self, model: str, method: str, **arguments: Any) -> Any:
        """Call one reading method of a model with named arguments."""
        if method not in READ_METHODS:
            raise OdooError(f"{model}.{method} is not a reading method; this client only reads")
        headers = {
            "Authorization": f"bearer {self.api_key}",
            "Content-Type": "application/json; charset=utf-8",
            "User-Agent": "replenishlab",
        }
        if self.database:
            headers["X-Odoo-Database"] = self.database
        request = urllib.request.Request(
            f"{self.url.rstrip('/')}/json/2/{model}/{method}",
            data=json.dumps(arguments).encode("utf-8"),
            headers=headers,
            method="POST",
        )
        self.calls += 1
        try:
            with urllib.request.urlopen(request, timeout=self.timeout) as response:
                return json.loads(response.read().decode("utf-8"))
        except urllib.error.HTTPError as error:
            raise OdooError(f"{model}.{method}: {_error_message(error)}") from error
        except (urllib.error.URLError, TimeoutError, OSError) as error:
            raise OdooError(f"{self.url}: cannot be reached ({error})") from error
        except ValueError as error:
            raise OdooError(f"{model}.{method}: the answer is not JSON") from error

    def search_read(
        self,
        model: str,
        domain: Sequence[Any],
        fields: Sequence[str],
        *,
        archived: bool = False,
    ) -> Iterator[dict[str, Any]]:
        """Every record matching a domain, fetched in pages ordered by id."""
        offset = 0
        while True:
            arguments: dict[str, Any] = {
                "domain": list(domain),
                "fields": list(fields),
                "order": "id",
                "limit": PAGE,
                "offset": offset,
            }
            if archived:
                arguments["context"] = {"active_test": False}
            page = self.call(model, "search_read", **arguments)
            if not isinstance(page, list):
                raise OdooError(f"{model}.search_read: expected a list of records")
            yield from page
            if len(page) < PAGE:
                return
            offset += PAGE


def _error_message(error: urllib.error.HTTPError) -> str:
    """What Odoo said, read from the error response, which is then closed."""
    try:
        body = json.loads(error.read().decode("utf-8"))
        return f"HTTP {error.code}: {body.get('message') or body.get('name') or body}"
    except (ValueError, AttributeError):
        return f"HTTP {error.code}"
    finally:
        error.close()


def _ref(value: Any) -> int | None:
    """The id of a many-to-one value, which arrives as ``[id, name]`` or ``false``."""
    if isinstance(value, (list, tuple)) and value:
        return int(value[0])
    if isinstance(value, int) and not isinstance(value, bool):
        return value
    return None


def _day(value: Any) -> str | None:
    """The calendar day of an Odoo date or datetime string (times are in UTC)."""
    return value[:10] if isinstance(value, str) and len(value) >= 10 else None


def _optional(client: OdooClient, model: str, domain: list[Any], fields: list[str]) -> list[Record]:
    """Records of a model that may not be installed: none, instead of an error."""
    try:
        return list(client.search_read(model, domain, fields))
    except OdooError:
        return []


def extract(
    client: OdooClient,
    *,
    name: str = "odoo",
    since: dt.date | None = None,
    today: dt.date | None = None,
    snapshot_every_days: int = 7,
) -> Conversion:
    """Read an Odoo database into the canonical tables.

    ``since`` limits the movements and purchase orders read to those on or
    after a day; without it, everything is read. All internal locations are
    treated as one stock location.
    """
    last_day = today or dt.datetime.now(tz=dt.UTC).date()
    notes: list[str] = []

    # ------------------------------------------------------------------ items
    products = list(
        client.search_read(
            "product.product",
            [["is_storable", "=", True]],
            ["default_code", "standard_price", "lst_price", "product_tmpl_id", "categ_id"],
            archived=True,
        )
    )
    if not products:
        raise OdooError("no storable product was found (is the Inventory app installed?)")
    item_of: dict[int, str] = {}
    used: set[str] = set()
    for product in products:
        code = product.get("default_code")
        item = code.strip() if isinstance(code, str) and code.strip() else f"odoo-{product['id']}"
        if item in used:
            item = f"{item}-{product['id']}"
        used.add(item)
        item_of[int(product["id"])] = item
    template_of = {int(p["id"]): _ref(p.get("product_tmpl_id")) for p in products}

    vendors = _optional(
        client,
        "product.supplierinfo",
        [],
        ["product_id", "product_tmpl_id", "partner_id", "min_qty", "delay", "sequence"],
    )
    vendors.sort(key=lambda row: (row.get("sequence") or 0, row["id"]))
    by_product: dict[int, Record] = {}
    by_template: dict[int, Record] = {}
    for offer in vendors:
        product_id, template_id = (
            _ref(offer.get("product_id")),
            _ref(offer.get("product_tmpl_id")),
        )
        if product_id is not None:
            by_product.setdefault(product_id, offer)
        elif template_id is not None:
            by_template.setdefault(template_id, offer)
    rows = []
    delays = []
    for product in products:
        key = int(product["id"])
        vendor = by_product.get(key) or by_template.get(template_of[key] or -1)
        partner = None if vendor is None else _ref(vendor.get("partner_id"))
        if vendor is not None:
            delays.append(float(vendor.get("delay") or 0))
        category = _ref(product.get("categ_id"))
        rows.append(
            {
                "item_id": item_of[key],
                "unit_cost": float(product.get("standard_price") or 0.0),
                "unit_price": float(product.get("lst_price") or 0.0),
                "moq": float(vendor.get("min_qty") or 0.0) if vendor is not None else 0.0,
                "supplier_id": "" if partner is None else f"partner-{partner}",
                "category": "" if category is None else f"category-{category}",
            }
        )
    items = pd.DataFrame(rows)
    notes.append(f"{len(items):,} storable products read; vendors appear as partner-<id>.")

    # ------------------------------------------------------------------ movements
    period = [] if since is None else [["date", ">=", f"{since.isoformat()} 00:00:00"]]
    crossing = [
        ["state", "=", "done"],
        *period,
        "|",
        "&",
        ["location_id.usage", "=", INTERNAL],
        ["location_dest_id.usage", "!=", INTERNAL],
        "&",
        ["location_id.usage", "!=", INTERNAL],
        ["location_dest_id.usage", "=", INTERNAL],
    ]
    lines = list(
        client.search_read(
            "stock.move.line",
            crossing,
            [
                "product_id",
                "quantity_product_uom",
                "date",
                "location_usage",
                "location_dest_usage",
                "move_id",
            ],
        )
    )

    # ------------------------------------------------------------------ purchase orders
    order_lines = _optional(
        client,
        "purchase.order.line",
        [["state", "=", "purchase"], ["product_id", "!=", False], *period_on("date_order", since)],
        [
            "product_id",
            "product_uom_qty",
            "qty_received",
            "date_order",
            "date_approve",
            "partner_id",
        ],
    )
    receipts = (
        _optional(
            client,
            "stock.move",
            [["purchase_line_id", "!=", False], ["state", "=", "done"]],
            ["purchase_line_id", "date"],
        )
        if order_lines
        else []
    )
    received_on: dict[int, str] = {}
    receipt_moves: set[int] = set()
    for move in receipts:
        line_id, day = _ref(move.get("purchase_line_id")), _day(move.get("date"))
        receipt_moves.add(int(move["id"]))
        if line_id is not None and day is not None:
            received_on[line_id] = max(received_on.get(line_id, day), day)
    purchases = []
    partial = 0
    for line in order_lines:
        product_id = _ref(line.get("product_id"))
        ordered_on = _day(line.get("date_approve")) or _day(line.get("date_order"))
        quantity = float(line.get("product_uom_qty") or 0.0)
        if product_id not in item_of or ordered_on is None or quantity <= 0:
            continue
        received = float(line.get("qty_received") or 0.0)
        complete = received >= quantity * 0.999 and int(line["id"]) in received_on
        partial += int(0 < received < quantity * 0.999)
        partner = _ref(line.get("partner_id"))
        purchases.append(
            {
                "po_line_id": f"pol-{line['id']}",
                "item_id": item_of[product_id],
                "order_date": ordered_on,
                "receipt_date": received_on[int(line["id"])] if complete else "",
                "quantity_ordered": quantity,
                "quantity_received": received if complete else "",
                "supplier_id": "" if partner is None else f"partner-{partner}",
            }
        )
    orders = pd.DataFrame(
        purchases,
        columns=[
            "po_line_id",
            "item_id",
            "order_date",
            "receipt_date",
            "quantity_ordered",
            "quantity_received",
            "supplier_id",
        ],
    )
    complete_lines = int((orders["receipt_date"] != "").sum())
    notes.append(
        f"{len(orders):,} confirmed purchase order lines read, {complete_lines:,} fully "
        f"received. {partial:,} partly received lines are counted as still open."
    )

    # ------------------------------------------------------------------ demand, adjustments
    sold: dict[tuple[str, str], float] = defaultdict(float)
    adjusted: dict[tuple[str, str, str], float] = defaultdict(float)
    net: dict[tuple[str, str], float] = defaultdict(float)
    for line in lines:
        product_id, day = _ref(line.get("product_id")), _day(line.get("date"))
        quantity = float(line.get("quantity_product_uom") or 0.0)
        source, destination = line.get("location_usage"), line.get("location_dest_usage")
        if product_id not in item_of or day is None or quantity == 0:
            continue
        if (source == INTERNAL) == (destination == INTERNAL):
            continue  # a move inside the company's own stock, or outside it
        item = item_of[product_id]
        signed = quantity if destination == INTERNAL else -quantity
        net[day, item] += signed
        other = source if destination == INTERNAL else destination
        if other == "customer":
            sold[day, item] -= signed
        elif not (other == "supplier" and _ref(line.get("move_id")) in receipt_moves):
            adjusted[day, item, str(other)] += signed
    demand = pd.DataFrame(
        [(day, item, quantity) for (day, item), quantity in sorted(sold.items()) if quantity > 0],
        columns=["date", "item_id", "quantity"],
    )
    adjustments = pd.DataFrame(
        [
            (day, item, quantity, reason)
            for (day, item, reason), quantity in sorted(adjusted.items())
            if abs(quantity) > 1e-9
        ],
        columns=["date", "item_id", "quantity", "reason"],
    )
    if demand.empty:
        raise OdooError("no delivery to a customer was found: there is no demand to learn from")
    first_day = dt.date.fromisoformat(min(day for day, _ in net))
    notes.append(
        f"{len(lines):,} stock movements read from {first_day.isoformat()} to "
        f"{last_day.isoformat()}: {len(demand):,} item-days of deliveries to customers, "
        f"{len(adjustments):,} other movements kept as stock adjustments."
    )

    # ------------------------------------------------------------------ snapshots
    quants = list(
        client.search_read(
            "stock.quant", [["location_id.usage", "=", INTERNAL]], ["product_id", "quantity"]
        )
    )
    on_hand: dict[str, float] = defaultdict(float)
    for quant in quants:
        product_id = _ref(quant.get("product_id"))
        if product_id in item_of:
            on_hand[item_of[product_id]] += float(quant.get("quantity") or 0.0)
    days = (last_day - first_day).days + 1
    moved = sorted({item for _, item in net})
    column = {item: index for index, item in enumerate(moved)}
    change = np.zeros((days, len(moved)))
    for (day, item), quantity in net.items():
        offset = (dt.date.fromisoformat(day) - first_day).days
        if 0 <= offset < days:
            change[offset, column[item]] += quantity
    # Stock at the end of a day is today's stock less everything that moved after it.
    end_of_day = np.asarray([on_hand[item] for item in moved]) - (
        change[::-1].cumsum(axis=0)[::-1] - change
    )
    kept = sorted({*range(0, days, max(snapshot_every_days, 1)), days - 1})
    snapshots = pd.DataFrame(
        [
            (
                (first_day + dt.timedelta(days=offset)).isoformat(),
                item,
                float(end_of_day[offset, col]),
            )
            for offset in kept
            for item, col in column.items()
        ],
        columns=["date", "item_id", "on_hand"],
    )
    negative = int((snapshots["on_hand"] < -1e-6).sum())
    if negative:
        notes.append(
            f"{negative:,} reconstructed stock levels are below zero: movements before "
            "the period read, or stock that Odoo itself shows as negative."
        )
    notes.append(
        f"Stock levels rebuilt from today's stock and the movements, one every "
        f"{snapshot_every_days} days ({len(snapshots):,} rows). Odoo keeps no daily history."
    )

    # ------------------------------------------------------------------ current policy
    rules = _optional(
        client,
        "stock.warehouse.orderpoint",
        [],
        ["product_id", "product_min_qty", "product_max_qty"],
    )
    policy_rows: dict[str, dict[str, Any]] = {}
    extra = 0
    for rule in rules:
        product_id = _ref(rule.get("product_id"))
        if product_id not in item_of:
            continue
        item = item_of[product_id]
        if item in policy_rows:
            extra += 1
            continue
        low = float(rule.get("product_min_qty") or 0.0)
        policy_rows[item] = {
            "item_id": item,
            "policy_type": "min_max",
            "min_qty": low,
            "max_qty": max(float(rule.get("product_max_qty") or 0.0), low),
        }
    policy = pd.DataFrame(
        list(policy_rows.values()), columns=["item_id", "policy_type", "min_qty", "max_qty"]
    )
    notes.append(
        f"{len(policy):,} reordering rules read as min/max rules"
        + (
            f"; {extra:,} further rules of products that have several were left out."
            if extra
            else "."
        )
    )

    calibration: dict[str, Any] = {}
    if not (orders["receipt_date"] != "").any():
        assumed = round(float(np.median(delays))) if delays else 1
        calibration["assumed_lead_time_days"] = max(assumed, 0)
        notes.append(
            f"ASSUMED: no received purchase order was found, so a lead time of {assumed} "
            "day(s) is assumed for every item (the median of the vendors' stated delays)."
        )
    notes.append(
        "ASSUMED: a holding rate of 25% a year, and a lost sale costs its margin. Edit "
        "replenishlab.yaml to change them."
    )
    notes.append(
        "All internal locations are read as one stock location; dates are UTC days; "
        "partner names, user names and document numbers were not read."
    )
    tables = {
        "items": items,
        "demand": demand,
        "purchase_orders": orders,
        "stock_snapshots": snapshots,
    }
    if not policy.empty:
        tables["current_policy"] = policy
    if not adjustments.empty:
        tables["stock_adjustments"] = adjustments
    config = {
        "dataset": {"name": name},
        "costs": {
            "holding_rate_per_year": 0.25,
            "fixed_order_cost": 0.0,
            "shortage": {"mode": "lost_sales", "method": "margin"},
        },
        "review_period_days": 1,
        **({"calibration": calibration} if calibration else {}),
    }
    return Conversion(tables=tables, config=config, notes=notes, source="extract-odoo")


def period_on(column: str, since: dt.date | None) -> list[Any]:
    return [] if since is None else [[column, ">=", f"{since.isoformat()} 00:00:00"]]
