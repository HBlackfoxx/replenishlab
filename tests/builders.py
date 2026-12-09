"""A small clean dataset that tests break on purpose.

Two items, A and B, with 400 days of history. The clean dataset produces no
finding at all, so any finding in a test comes from the change the test made.
Tables are lists of rows (dicts of text), written with the csv module, so a
test can put any text in any cell. Row ``i`` of a list is row ``i + 2`` of the
file (the header is row 1).
"""

from __future__ import annotations

import csv
import datetime as dt
from pathlib import Path

Rows = list[dict[str, str]]
Tables = dict[str, Rows]

START = dt.date(2025, 1, 1)
DAYS = 400


def day(offset: int) -> str:
    return (START + dt.timedelta(days=offset)).isoformat()


def file_row(index: int) -> int:
    """File row number of the list element ``index``."""
    return index + 2


def demand_index(offset: int, item: str) -> int:
    """Index in the demand rows of an item's row for a given day (clean dataset only)."""
    return 2 * offset + (0 if item == "A" else 1)


def base_tables(days: int = DAYS) -> Tables:
    items: Rows = [
        {
            "item_id": "A",
            "unit_cost": "2.0",
            "unit_price": "3.0",
            "pack_size": "6",
            "moq": "12",
            "max_order_qty": "120",
            "integer_units": "true",
            "supplier_id": "S1",
            "category": "C1",
            "description": "First item",
        },
        {
            "item_id": "B",
            "unit_cost": "5.0",
            "unit_price": "8.0",
            "pack_size": "1",
            "moq": "0",
            "max_order_qty": "",
            "integer_units": "true",
            "supplier_id": "S1",
            "category": "C1",
            "description": "Second item",
        },
    ]
    demand: Rows = []
    snapshots: Rows = []
    for offset in range(days):
        for item, quantity in (("A", "3"), ("B", "1")):
            demand.append(
                {
                    "date": day(offset),
                    "item_id": item,
                    "quantity": quantity,
                    "stockout_flag": "false",
                }
            )
            snapshots.append({"date": day(offset), "item_id": item, "on_hand": "10"})
    orders: Rows = []
    for item in ("A", "B"):
        for number in range(10):
            placed = number * 30
            orders.append(
                {
                    "po_line_id": f"PO-{item}-{number:02d}",
                    "item_id": item,
                    "order_date": day(placed),
                    "receipt_date": day(placed + 7),
                    "quantity_ordered": "90",
                    "quantity_received": "90",
                    "promised_date": day(placed + 7),
                    "supplier_id": "S1",
                }
            )
    policy: Rows = [
        {
            "item_id": "A",
            "policy_type": "min_max",
            "min_qty": "10",
            "max_qty": "40",
            "order_qty": "",
            "review_period_days": "1",
        },
        {
            "item_id": "B",
            "policy_type": "order_up_to",
            "min_qty": "",
            "max_qty": "20",
            "order_qty": "",
            "review_period_days": "7",
        },
    ]
    return {
        "items": items,
        "demand": demand,
        "purchase_orders": orders,
        "stock_snapshots": snapshots,
        "current_policy": policy,
    }


def write_tables(folder: Path, tables: Tables) -> Path:
    """Write each table as ``<name>.csv`` in ``folder`` and return the folder."""
    folder.mkdir(parents=True, exist_ok=True)
    for name, rows in tables.items():
        columns: list[str] = []
        for row in rows:
            columns.extend(column for column in row if column not in columns)
        with (folder / f"{name}.csv").open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=columns, lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
    return folder


def drop_column(rows: Rows, column: str) -> None:
    for row in rows:
        row.pop(column, None)
