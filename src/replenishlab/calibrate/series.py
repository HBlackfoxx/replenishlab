"""Daily series: the canonical tables as dense arrays on one date axis (FR-CAL-01).

Calibration specification, sections 1.1 and 1.2. One row per usable
item-location, one column per calendar day from the first record of the
earliest item to the last day of the dataset.

An item's history starts at its own first record and ends at the last day of
the **dataset**, not at its own last record: the days after a slow item's last
sale are days without demand, and dropping them would overstate its demand.
"""

from __future__ import annotations

import datetime as dt
from collections.abc import Sequence
from dataclasses import dataclass
from functools import cached_property

import numpy as np
import numpy.typing as npt
import pandas as pd

from replenishlab.schema import Dataset, aggregate_daily_demand
from replenishlab.sim import Calendar

FloatArray = npt.NDArray[np.float64]
IntArray = npt.NDArray[np.int64]
BoolArray = npt.NDArray[np.bool_]

KEYS = ["item_id", "location_id"]


@dataclass(frozen=True)
class OrderLines:
    """The purchase order lines of the calibrated items, as arrays of one entry per line.

    ``ordered`` and ``received`` are columns of the series' date axis and may
    lie before its first day; ``received`` is -1 for a line still open.
    """

    row: IntArray
    ordered: IntArray
    received: IntArray
    quantity_ordered: FloatArray
    quantity_received: FloatArray

    @property
    def is_open(self) -> BoolArray:
        return np.asarray(self.received < 0)


@dataclass(frozen=True)
class DailySeries:
    """What the tables say happened, per item (rows) and day (columns).

    ``sales`` are the recorded quantities, returns netted within the day.
    ``active`` marks the days of an item's history. ``stockout`` marks the days
    known to have ended with nothing on hand: a stockout flag, a snapshot at
    zero, or stock reconstructed from movements at zero. ``informed`` says
    whether an item has any such information at all. ``on_hand`` holds the
    recorded snapshots (not-a-number where there is none) and ``stock`` adds
    the days reconstructed between snapshots.

    ``net`` is the stock computed from one recorded level and every recorded
    movement after it, never corrected by later snapshots and never floored:
    comparing it with the snapshots shows what the tables fail to explain, and
    under backlog a negative value is demand waiting to be served.
    """

    keys: tuple[tuple[str, str], ...]
    first_day: dt.date
    sales: FloatArray
    active: BoolArray
    stockout: BoolArray
    informed: BoolArray
    on_hand: FloatArray
    stock: FloatArray
    net: FloatArray
    receipts: FloatArray
    adjustments: FloatArray
    orders_placed: FloatArray
    lines: OrderLines

    @property
    def n_items(self) -> int:
        return len(self.keys)

    @property
    def n_days(self) -> int:
        return int(self.sales.shape[1])

    @property
    def last_day(self) -> dt.date:
        return self.first_day + dt.timedelta(days=self.n_days - 1)

    @cached_property
    def calendar(self) -> Calendar:
        return Calendar.from_start(self.first_day, self.n_days)

    @cached_property
    def first_active(self) -> IntArray:
        """Column of each item's first day of history."""
        return np.asarray(np.argmax(self.active, axis=1), dtype=np.int64)

    @property
    def history_days(self) -> IntArray:
        return np.asarray(self.active.sum(axis=1), dtype=np.int64)

    @property
    def has_snapshots(self) -> BoolArray:
        return np.asarray(np.isfinite(self.on_hand).any(axis=1))

    def day(self, column: int) -> dt.date:
        return self.first_day + dt.timedelta(days=column)

    def column(self, dates: pd.Series) -> IntArray:
        """Column of each date (may fall outside the axis)."""
        first = pd.Timestamp(self.first_day)
        return np.asarray((dates - first).dt.days.to_numpy(dtype=np.float64), dtype=np.int64)


def _rows(keys: pd.MultiIndex, frame: pd.DataFrame) -> IntArray:
    """Row of each record's item-location; -1 when the item is not calibrated."""
    return np.asarray(keys.get_indexer(pd.MultiIndex.from_frame(frame[KEYS])), dtype=np.int64)


def build_series(dataset: Dataset, keys: Sequence[tuple[str, str]] | None = None) -> DailySeries:
    """Build the daily arrays of a dataset's usable item-locations."""
    chosen = tuple(dataset.usable_items() if keys is None else keys)
    if not chosen:
        raise ValueError(f"dataset {dataset.name!r} has no usable item")
    index = pd.MultiIndex.from_tuples(chosen, names=KEYS)
    n = len(chosen)

    daily = aggregate_daily_demand(dataset.table("demand"))
    last = daily["date"].max()
    row = _rows(index, daily)
    daily, row = daily.loc[row >= 0], row[row >= 0]
    first = daily["date"].min()
    days = int((last - first).days) + 1
    column = np.asarray((daily["date"] - first).dt.days, dtype=np.int64)

    sales = np.zeros((n, days))
    sales[row, column] = daily["quantity"].to_numpy(dtype=np.float64)
    flagged = np.zeros((n, days), dtype=np.bool_)
    flagged[row, column] = daily["stockout"].to_numpy(dtype=np.bool_)
    informed = np.zeros(n, dtype=np.bool_)
    np.logical_or.at(informed, row, daily["flag_known"].to_numpy(dtype=np.bool_))
    first_column = np.full(n, days, dtype=np.int64)
    np.minimum.at(first_column, row, column)
    active = np.arange(days)[None, :] >= first_column[:, None]

    def placed(frame: pd.DataFrame, date_column: str, values: FloatArray) -> FloatArray:
        """Sum ``values`` into an items x days array at each record's item and date."""
        out = np.zeros((n, days))
        where = _rows(index, frame)
        when = np.asarray((frame[date_column] - first).dt.days, dtype=np.int64)
        inside = (where >= 0) & (when >= 0) & (when < days)
        np.add.at(out, (where[inside], when[inside]), values[inside])
        return out

    orders = dataset.table("purchase_orders")
    received = orders.loc[orders["receipt_date"].notna()]
    receipts = placed(
        received, "receipt_date", received["quantity_received"].to_numpy(dtype=np.float64)
    )
    orders_placed = placed(orders, "order_date", np.ones(len(orders)))
    line_row = _rows(index, orders)
    known = line_row >= 0
    is_open = orders["receipt_date"].isna().to_numpy(dtype=np.bool_)
    arrival = (orders["receipt_date"].fillna(first) - first).dt.days.to_numpy(dtype=np.int64)
    lines = OrderLines(
        row=line_row[known],
        ordered=np.asarray((orders["order_date"] - first).dt.days, dtype=np.int64)[known],
        received=np.where(is_open, -1, arrival)[known],
        quantity_ordered=orders["quantity_ordered"].to_numpy(dtype=np.float64)[known],
        quantity_received=orders["quantity_received"].to_numpy(dtype=np.float64, na_value=0.0)[
            known
        ],
    )

    adjustments = np.zeros((n, days))
    if "stock_adjustments" in dataset.tables:
        table = dataset.table("stock_adjustments")
        adjustments = placed(table, "date", table["quantity"].to_numpy(dtype=np.float64))

    on_hand = np.full((n, days), np.nan)
    if "stock_snapshots" in dataset.tables:
        snapshots = dataset.table("stock_snapshots")
        where = _rows(index, snapshots)
        when = np.asarray((snapshots["date"] - first).dt.days, dtype=np.int64)
        inside = (where >= 0) & (when >= 0) & (when < days)
        on_hand[where[inside], when[inside]] = snapshots["on_hand"].to_numpy(dtype=np.float64)[
            inside
        ]
    informed |= np.isfinite(on_hand).any(axis=1)

    # Stock between snapshots, from movements: yesterday's stock plus what came in, minus
    # what went out, never below zero. Unknown until an item's first snapshot.
    stock = np.full((n, days), np.nan)
    net = np.full((n, days), np.nan)
    level = np.full(n, np.nan)
    running = np.full(n, np.nan)
    anchored = np.zeros(n, dtype=np.bool_)
    lost_sales = dataset.config.costs.shortage.mode == "lost_sales"
    for day in range(days):
        change = adjustments[:, day] + receipts[:, day] - sales[:, day]
        level = np.maximum(level + change, 0.0)
        snapshot = on_hand[:, day]
        level = np.where(np.isnan(snapshot), level, snapshot)
        stock[:, day] = level
        # Under backlog an empty shelf may hide waiting demand, so the computed
        # series starts at the first snapshot that shows stock.
        begins = ~anchored & (np.isfinite(snapshot) if lost_sales else snapshot > 0)
        running = np.where(begins, snapshot, running + change)
        anchored |= begins
        net[:, day] = running
    stockout = (flagged | (stock <= 0)) & active

    return DailySeries(
        keys=chosen,
        first_day=first.date(),
        sales=sales,
        active=active,
        stockout=stockout,
        informed=informed,
        on_hand=on_hand,
        stock=stock,
        net=net,
        receipts=receipts,
        adjustments=adjustments,
        orders_placed=orders_placed,
        lines=lines,
    )
