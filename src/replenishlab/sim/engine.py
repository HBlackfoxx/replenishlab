"""The NumPy simulator: periodic-review inventory dynamics for many rows at once.

Simulator specification, sections 2 to 5 (FR-SIM-01 to FR-SIM-06). One row is
one item in one scenario. Each simulated day:

1. **Receive** what is due today; under backlog, arrivals first serve waiting demand.
   Before that, a stock adjustment carried by the streams (scrap, a count
   correction) is applied.
2. **Review and order**, on the item's review days: the controller sees the
   state after receipt and proposes a raw quantity, the constraint layer makes
   it feasible, and it is scheduled to arrive after the pre-sampled lead time.
3. **Demand**: sell what stock allows; the rest is lost, or waits as backlog.
4. **Cost**: holding on the stock left, shortage, and the fixed cost of an order.

An order with lead time L placed on day t can serve demand from day t + L on.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Protocol

import numpy as np
import numpy.typing as npt

from replenishlab.sim.constraints import RoundingMode, apply_constraints
from replenishlab.sim.profile import ItemBatch, protection_interval_forecast, safety_factor
from replenishlab.sim.scenarios import Streams

FloatArray = npt.NDArray[np.float64]
IntArray = npt.NDArray[np.int64]
BoolArray = npt.NDArray[np.bool_]

DAYS_PER_MONTH = 365.0 / 12.0


@dataclass(frozen=True)
class SimOptions:
    """``no_crossing``: an order never arrives before one placed earlier."""

    no_crossing: bool = False
    rounding: RoundingMode = "nearest"
    moq_threshold: float = 0.5


@dataclass
class SimState:
    """Stock of each row. ``pipeline[row, k]`` is the quantity arriving in ``k`` days (k >= 1)."""

    on_hand: FloatArray
    backlog: FloatArray
    pipeline: FloatArray


@dataclass
class Observation:
    """What a controller sees at a review, after today's receipt and before today's demand.

    Quantities are in units; all arrays have one entry per row. ``reviewing``
    marks the rows that may order today; proposals for other rows are ignored.
    ``mu_pi`` and ``sigma_pi`` are the mean and standard deviation of demand
    over the protection interval starting today.
    """

    day: int
    batch: ItemBatch
    reviewing: BoolArray
    on_hand: FloatArray
    backlog: FloatArray
    on_order: FloatArray
    mu_pi: FloatArray
    sigma_pi: FloatArray
    days_since_stockout: FloatArray
    _pipeline: FloatArray = field(repr=False)
    _sales: FloatArray | None = field(repr=False, default=None)

    @property
    def position(self) -> FloatArray:
        """Inventory position: on hand plus on order minus backlog."""
        return self.on_hand + self.on_order - self.backlog

    def _ordered_pipeline(self) -> FloatArray:
        width = self._pipeline.shape[1]
        return self._pipeline[:, (self.day + np.arange(width)) % width]

    def arriving_in(self, days: int) -> FloatArray:
        """Quantity due exactly ``days`` days from today (zero beyond the longest lead time)."""
        width = self._pipeline.shape[1]
        if not 1 <= days < width:
            return np.zeros(len(self.on_hand))
        return np.asarray(self._pipeline[:, (self.day + days) % width])

    def arriving_within(self, days: npt.ArrayLike) -> FloatArray:
        """Quantity due within the next ``days`` days; ``days`` may differ per row."""
        totals = np.cumsum(self._ordered_pipeline(), axis=1)
        last = np.clip(np.asarray(days, dtype=np.int64), 0, totals.shape[1] - 1)
        last = np.broadcast_to(last, (totals.shape[0],))
        return np.asarray(totals[np.arange(totals.shape[0]), last])

    def mean_sales(self, window: int) -> FloatArray:
        """Mean daily sales over the last ``window`` days (fewer at the very start)."""
        if self._sales is None:
            raise RuntimeError("this controller did not ask for a sales history (history_days)")
        length = self._sales.shape[1]
        if window > length:
            raise ValueError(f"window of {window} days exceeds the history kept ({length})")
        seen = min(window, self.day)
        if seen == 0:
            return np.zeros(len(self.on_hand))
        days = (self.day - 1 - np.arange(seen)) % length
        return np.asarray(self._sales[:, days].sum(axis=1) / seen, dtype=np.float64)


class Controller(Protocol):
    """Anything that proposes raw order quantities: a policy, or a rule given as code."""

    history_days: int
    """Days of past sales the controller wants to read; 0 for none."""

    def reset(self, batch: ItemBatch) -> None:
        """Called once before a run."""
        ...

    def act(self, observation: Observation) -> FloatArray:
        """Raw order quantity per row; the constraint layer makes it feasible."""
        ...


@dataclass
class Trajectory:
    """Outcome of a run: totals per row over the measured days (warm-up left out).

    ``records`` holds the day-by-day arrays (rows x all days, warm-up included)
    when the run was made with ``record=True``: demand, sales, unmet, received,
    on_hand, backlog, raw_order, order, cost, stock_change.

    ``stockout_days`` counts days with unmet demand; ``empty_days`` counts days
    that end with nothing on hand, which is what a stock snapshot can show.
    """

    batch: ItemBatch
    n_days: int
    warmup_days: int
    cost: FloatArray
    holding_cost: FloatArray
    shortage_cost: FloatArray
    ordering_cost: FloatArray
    demand: FloatArray
    sales: FloatArray
    unmet: FloatArray
    stock: FloatArray
    orders: FloatArray
    order_quantity: FloatArray
    adjustment: FloatArray
    stockout_days: FloatArray
    empty_days: FloatArray
    final_state: SimState
    records: dict[str, FloatArray] = field(default_factory=dict)

    @property
    def measured_days(self) -> int:
        return self.n_days - self.warmup_days

    @property
    def item_days(self) -> int:
        """Simulated item-days, warm-up included: the unit of the compute budget."""
        return self.batch.size * self.n_days

    @property
    def cost_per_day(self) -> FloatArray:
        return self.cost / self.measured_days

    @property
    def fill_rate(self) -> FloatArray:
        """Units served from stock over units demanded (1 when nothing was demanded)."""
        return np.divide(
            self.sales, self.demand, out=np.ones_like(self.sales), where=self.demand > 0
        )

    @property
    def average_stock(self) -> FloatArray:
        return self.stock / self.measured_days

    @property
    def empty_day_share(self) -> FloatArray:
        """Share of days that end with nothing on hand."""
        return self.empty_days / self.measured_days

    @property
    def orders_per_month(self) -> FloatArray:
        return self.orders / self.measured_days * DAYS_PER_MONTH

    @property
    def mean_adjustment(self) -> FloatArray:
        """Mean distance between raw proposal and final order, per day."""
        return self.adjustment / self.measured_days


def initial_state(batch: ItemBatch, streams: Streams, width: int) -> SimState:
    """A random initial state (simulator specification, section 5).

    The inventory position is the analytic newsvendor level times a factor in
    [0.5, 1.5], split at random between stock on hand and one order in transit.
    """
    rows = batch.size
    if streams.initial is None:
        return SimState(np.zeros(rows), np.zeros(rows), np.zeros((rows, width)))
    forecast = protection_interval_forecast(batch.profiles, streams.start_date, 1)
    target = (
        forecast.mean[:, 0]
        + safety_factor(np.asarray([profile.critical_ratio for profile in batch.profiles]))
        * forecast.std[:, 0]
    )
    level, share, when = streams.initial.T
    position = np.maximum(target, 0.0)[batch.item_index] * (0.5 + level)
    on_hand = position * share
    in_transit = position - on_hand
    whole = batch.integer_units
    on_hand = np.where(whole, np.floor(on_hand + 0.5), on_hand)
    in_transit = np.where(whole, np.floor(in_transit + 0.5), in_transit)
    pipeline = np.zeros((rows, width))
    if width > 1:
        typical = np.maximum(1.0, np.floor(batch.lead_time_mean + 0.5))
        arrival = np.minimum(1 + np.floor(when * typical), width - 1).astype(np.int64)
        pipeline[np.arange(rows), arrival] = in_transit
    else:
        on_hand = on_hand + in_transit
    return SimState(on_hand, np.zeros(rows), pipeline)


def simulate(
    batch: ItemBatch,
    streams: Streams,
    controller: Controller,
    *,
    options: SimOptions | None = None,
    start: SimState | None = None,
    record: bool = False,
) -> Trajectory:
    """Run a controller on pre-sampled streams and return what it cost.

    ``start`` overrides the random initial state. With ``record=True`` the
    day-by-day arrays are kept, which costs memory: use it for small runs.
    """
    options = options or SimOptions()
    rows, days = batch.size, streams.n_days
    if streams.demand.shape[0] != rows:
        raise ValueError(f"streams have {streams.demand.shape[0]} rows, the batch has {rows}")
    demand, lead_time = streams.demand, streams.lead_time

    width = int(lead_time.max()) + 1 if lead_time.size else 1
    if start is not None:
        width = max(width, start.pipeline.shape[1])
    state = start if start is not None else initial_state(batch, streams, width)
    on_hand = state.on_hand.astype(np.float64).copy()
    backlog = state.backlog.astype(np.float64).copy()
    # Circular buffer: slot (day + k) % width holds what arrives k days from `day`.
    pipeline = np.zeros((rows, width))
    pipeline[:, : state.pipeline.shape[1]] = state.pipeline
    pipeline[:, 0] = 0.0
    on_order = pipeline.sum(axis=1)
    # With random yield the planner counts what was ordered until it arrives, while
    # `pipeline` holds what will really arrive. Without it the two are the same array.
    yield_factor = streams.yield_factor
    expected = pipeline.copy() if yield_factor is not None else pipeline
    adjustment = streams.stock_adjustment

    forecast = streams.forecast(batch.profiles)
    item = batch.item_index
    holding, shortage, fixed = batch.holding_cost, batch.shortage_cost, batch.fixed_order_cost
    lost = batch.lost_sales
    any_backlog = not bool(lost.all())
    review = batch.review_period
    daily_review = bool((review == 1).all())
    every_row = np.ones(rows, dtype=np.bool_)
    row_index = np.arange(rows)
    latest_arrival = np.zeros(rows, dtype=np.int64)
    since_stockout = np.full(rows, 365.0)

    history = max(int(controller.history_days), 0)
    past_sales = np.zeros((rows, history)) if history else None

    totals = {
        name: np.zeros(rows)
        for name in (
            "cost",
            "holding_cost",
            "shortage_cost",
            "ordering_cost",
            "demand",
            "sales",
            "unmet",
            "stock",
            "orders",
            "order_quantity",
            "adjustment",
            "stockout_days",
            "empty_days",
        )
    }
    records: dict[str, FloatArray] = {}
    if record:
        records = {
            name: np.zeros((rows, days))
            for name in (
                "demand",
                "sales",
                "unmet",
                "received",
                "on_hand",
                "backlog",
                "raw_order",
                "order",
                "cost",
                "stock_change",
            )
        }

    controller.reset(batch)
    no_order = np.zeros(rows)
    for day in range(days):
        # 1. Adjust (when the streams carry adjustments), then receive.
        if adjustment is not None:
            before = on_hand.copy()
            on_hand += adjustment[:, day]
            np.maximum(on_hand, 0.0, out=on_hand)
            if record:
                records["stock_change"][:, day] = on_hand - before
        slot = day % width
        received = pipeline[:, slot].copy()
        pipeline[:, slot] = 0.0
        on_hand += received
        if yield_factor is None:
            on_order -= received
        else:
            on_order -= expected[:, slot]
            expected[:, slot] = 0.0
        if any_backlog:
            served = np.minimum(on_hand, backlog)
            on_hand -= served
            backlog -= served

        # 2. Review and order.
        reviewing = every_row if daily_review else (day % review) == 0
        raw, quantity = no_order, no_order
        if daily_review or reviewing.any():
            observation = Observation(
                day=day,
                batch=batch,
                reviewing=reviewing,
                on_hand=on_hand,
                backlog=backlog,
                on_order=on_order,
                mu_pi=forecast.mean[item, day],
                sigma_pi=forecast.std[item, day],
                days_since_stockout=since_stockout,
                _pipeline=expected,
                _sales=past_sales,
            )
            raw = np.asarray(controller.act(observation), dtype=np.float64)
            if not daily_review:
                raw = np.where(reviewing, raw, 0.0)
            quantity = apply_constraints(
                raw,
                batch.pack_size,
                batch.moq,
                batch.max_order_qty,
                rounding=options.rounding,
                moq_threshold=options.moq_threshold,
            )
            wait = lead_time[:, day]
            if options.no_crossing:
                arrival = np.maximum(day + wait, latest_arrival)
                latest_arrival = np.where(quantity > 0, arrival, latest_arrival)
                wait = arrival - day
            arriving = quantity
            if yield_factor is not None:
                arriving = quantity * yield_factor[:, day]
                arriving = np.where(batch.integer_units, np.floor(arriving + 0.5), arriving)
            later, later_expected = arriving, quantity
            immediate = wait == 0
            if immediate.any():
                arrived_now = np.where(immediate, arriving, 0.0)
                later = arriving - arrived_now
                later_expected = np.where(immediate, 0.0, quantity)
                on_hand += arrived_now
                received = received + arrived_now
                if any_backlog:
                    served = np.minimum(on_hand, backlog)
                    on_hand -= served
                    backlog -= served
            arrival_slot = (day + wait) % width
            pipeline[row_index, arrival_slot] += later
            if yield_factor is not None:
                expected[row_index, arrival_slot] += later_expected
            on_order += later_expected

        # 3. Demand.
        wanted = demand[:, day]
        sold = np.minimum(on_hand, wanted)
        on_hand -= sold
        unmet = wanted - sold
        if any_backlog:
            backlog += np.where(lost, 0.0, unmet)
        stockout = (on_hand <= 0) & (unmet > 0)
        since_stockout = np.where(stockout, 0.0, since_stockout + 1.0)
        if past_sales is not None:
            past_sales[:, day % history] = sold

        # 4. Cost.
        holding_today = holding * on_hand
        shortage_today = shortage * (np.where(lost, unmet, backlog) if any_backlog else unmet)
        ordered = quantity > 0
        ordering_today = fixed * ordered
        cost_today = holding_today + shortage_today + ordering_today

        # 5. Record.
        if day >= streams.warmup_days:
            totals["cost"] += cost_today
            totals["holding_cost"] += holding_today
            totals["shortage_cost"] += shortage_today
            totals["ordering_cost"] += ordering_today
            totals["demand"] += wanted
            totals["sales"] += sold
            totals["unmet"] += unmet
            totals["stock"] += on_hand
            totals["orders"] += ordered
            totals["order_quantity"] += quantity
            totals["adjustment"] += np.abs(np.where(np.isfinite(raw), raw, 0.0) - quantity)
            totals["stockout_days"] += stockout
            totals["empty_days"] += on_hand <= 0
        if record:
            records["demand"][:, day] = wanted
            records["sales"][:, day] = sold
            records["unmet"][:, day] = unmet
            records["received"][:, day] = received
            records["on_hand"][:, day] = on_hand
            records["backlog"][:, day] = backlog
            records["raw_order"][:, day] = raw
            records["order"][:, day] = quantity
            records["cost"][:, day] = cost_today

    ordered_pipeline = pipeline[:, (days + np.arange(width)) % width]
    return Trajectory(
        batch=batch,
        n_days=days,
        warmup_days=streams.warmup_days,
        final_state=SimState(on_hand, backlog, ordered_pipeline),
        records=records,
        **totals,
    )
