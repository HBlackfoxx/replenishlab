"""An order list from a folder of tables alone (FR-SRV-07).

For a company whose ERP has no connector: the tables it exported say what is
on hand, what is on order and what was sold lately, and that is the state a
recommendation needs. The answer for each item is the one the policy server
would give for that state, written to a file. Nothing is logged and nothing
leaves the machine.
"""

from __future__ import annotations

import datetime as dt
from collections.abc import Sequence

import numpy as np
import pandas as pd

from replenishlab.calibrate.series import build_series
from replenishlab.policies.sensing import WINDOW_DAYS
from replenishlab.schema import Dataset
from replenishlab.serve.recommender import ItemState, OpenOrder, Recommender
from replenishlab.sim import ItemProfile

NO_STOCK = "no_stock_level"
COLUMNS = (
    "item_id",
    "location_id",
    "description",
    "as_of",
    "on_hand",
    "stock_counted_on",
    "on_order",
    "oldest_open_order",
    "recommended_qty",
    "target_level",
    "classical_qty",
    "source",
    "flags",
    "explanation",
)


def _open_orders(dataset: Dataset) -> dict[tuple[str, str], list[tuple[dt.date, OpenOrder]]]:
    """Per item, the order lines not received yet: when placed, how much is left, when due."""
    orders = dataset.table("purchase_orders")
    still_open = orders[orders["receipt_date"].isna()]
    received = (
        still_open["quantity_received"].fillna(0.0)
        if "quantity_received" in still_open.columns
        else pd.Series(0.0, index=still_open.index)
    )
    promised = (
        still_open["promised_date"]
        if "promised_date" in still_open.columns
        else pd.Series(pd.NaT, index=still_open.index)
    )
    found: dict[tuple[str, str], list[tuple[dt.date, OpenOrder]]] = {}
    for item, location, placed, ordered, arrived, due in zip(
        still_open["item_id"],
        still_open["location_id"],
        still_open["order_date"],
        still_open["quantity_ordered"],
        received,
        promised,
        strict=True,
    ):
        left = float(ordered) - float(arrived)
        if left <= 0:
            continue
        expected = None if pd.isna(due) else due.date()
        line = OpenOrder(quantity=left, expected=expected)
        found.setdefault((str(item), str(location)), []).append((placed.date(), line))
    return found


def order_list(
    dataset: Dataset, recommender: Recommender, profiles: Sequence[ItemProfile] | None = None
) -> pd.DataFrame:
    """What to order on the day after the last day of the data, one row per item.

    The items are those the recommender has a profile for (or ``profiles``,
    a selection of them) that the dataset still holds as usable. On hand is
    the last stock snapshot carried forward to the last day with the
    movements recorded since; an item that never had a snapshot gets no
    recommendation, flagged ``no_stock_level``.
    """
    wanted = recommender.profiles if profiles is None else tuple(profiles)
    usable = set(dataset.usable_items())
    keys = [(p.item_id, p.location_id) for p in wanted if (p.item_id, p.location_id) in usable]
    if not keys:
        raise ValueError(
            f"none of the {len(wanted)} items with a profile is a usable item of dataset "
            f"{dataset.name!r}: were the profiles fitted on this data?"
        )
    series = build_series(dataset, keys)
    as_of = series.last_day + dt.timedelta(days=1)
    open_orders = _open_orders(dataset)
    backlog_mode = dataset.config.costs.shortage.mode != "lost_sales"
    items = dataset.table("items")
    described = (
        dict(zip(items["item_id"], items["description"].fillna(""), strict=True))
        if "description" in items.columns
        else {}
    )

    states: list[ItemState] = []
    rows: list[dict[str, object]] = []
    for row, (item_id, location_id) in enumerate(keys):
        stock = series.stock[row, -1]
        counted = np.flatnonzero(np.isfinite(series.on_hand[row]))
        lines = open_orders.get((item_id, location_id), [])
        first = max(series.n_days - WINDOW_DAYS, int(series.first_active[row]))
        owed = float(-series.net[row, -1]) if backlog_mode else 0.0
        rows.append(
            {
                "item_id": item_id,
                "location_id": location_id,
                "description": str(described.get(item_id, "")),
                "as_of": as_of.isoformat(),
                "on_hand": float(stock) if np.isfinite(stock) else None,
                "stock_counted_on": series.day(int(counted[-1])).isoformat()
                if counted.size
                else None,
                "on_order": float(sum(line.quantity for _, line in lines)),
                "oldest_open_order": min(placed for placed, _ in lines).isoformat()
                if lines
                else None,
            }
        )
        if not np.isfinite(stock):
            continue
        states.append(
            ItemState(
                item_id=item_id,
                location_id=location_id,
                as_of=as_of,
                on_hand=float(stock),
                backlog=owed if np.isfinite(owed) and owed > 0 else 0.0,
                open_orders=[line for _, line in lines],
                recent_sales=[float(value) for value in series.sales[row, first:]],
                recent_empty=[bool(value) for value in series.stockout[row, first:]],
            )
        )

    answers = {
        (answer.item_id, answer.location_id): answer for answer in recommender.recommend(states)
    }
    for line in rows:
        answer = answers.get((str(line["item_id"]), str(line["location_id"])))
        if answer is None:
            line.update(
                recommended_qty=None,
                target_level=None,
                classical_qty=None,
                source="none",
                flags=NO_STOCK,
                explanation="No recommendation: the tables hold no stock level for this item "
                "(add its stock on hand to stock_snapshots).",
            )
        else:
            line.update(
                recommended_qty=answer.recommended_qty,
                target_level=answer.target_level,
                classical_qty=answer.reference_qty,
                source=answer.source,
                flags=";".join(answer.flags),
                explanation=answer.explanation,
            )
    return pd.DataFrame(rows, columns=list(COLUMNS))
