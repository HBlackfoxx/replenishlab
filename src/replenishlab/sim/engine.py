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

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Protocol

import numpy as np
import numpy.typing as npt

from replenishlab.sim.constraints import RoundingMode, apply_constraints, violates_constraints
from replenishlab.sim.demand import Calendar, day_of_year, ordinary_demand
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
    over the protection interval starting today. ``received`` is what arrived
    today; ``weekday`` (0 = Monday) and ``day_of_year`` (0 = 1 January) place
    the day in the calendar.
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
    received: FloatArray | None = None
    _expected: FloatArray | None = field(repr=False, default=None)
    _empty: BoolArray | None = field(repr=False, default=None)
    weekday: int = 0
    day_of_year: int = 0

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

    def arrivals(self) -> FloatArray:
        """Quantity due in 0, 1, 2, ... days, one column each; column 0 is always empty."""
        return np.asarray(self._ordered_pipeline())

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

    def recent(self, window: int) -> tuple[FloatArray, FloatArray, BoolArray]:
        """The last ``window`` days: sales, what the model expected, and empty shelves.

        Three arrays with one column per day, the most recent first; fewer
        columns at the very start of a run. Comparing sales with what the
        demand model expected of an ordinary day (occasional large orders
        apart) tells whether demand has moved away from the fitted level. The
        third array marks the days that ended with nothing on hand: their
        sales are only a lower bound on demand.
        """
        if self._sales is None or self._expected is None:
            raise RuntimeError("this controller did not ask for a sales history (history_days)")
        length = self._sales.shape[1]
        if window > length:
            raise ValueError(f"window of {window} days exceeds the history kept ({length})")
        days = (self.day - 1 - np.arange(min(window, self.day))) % length
        sold = self._sales[:, days]
        empty = (
            np.zeros(sold.shape, dtype=np.bool_) if self._empty is None else self._empty[:, days]
        )
        return sold, self._expected[:, days], empty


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

    ``details`` is filled when the run was made with ``detailed=True``. It holds
    what the evaluation protocol needs beyond the totals, counted per review
    cycle (the days from one review to the next): the number of cycles and of
    cycles with a stockout, sums and sums of squares of the orders placed and
    of the demand per cycle, and the number of orders that broke a constraint.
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
    details: dict[str, FloatArray] = field(default_factory=dict)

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

    def _detail(self, name: str) -> FloatArray:
        if not self.details:
            raise RuntimeError("this run kept no details; simulate with detailed=True")
        return self.details[name]

    @property
    def cycle_service_level(self) -> FloatArray:
        """Share of review cycles in which no demand went unserved (1 without any cycle)."""
        cycles = self._detail("cycles")
        missed = np.divide(
            self._detail("stockout_cycles"), cycles, out=np.zeros_like(cycles), where=cycles > 0
        )
        return np.asarray(1.0 - missed)

    @property
    def order_variability_ratio(self) -> FloatArray:
        """Variance of the orders over variance of the demand, both per review cycle.

        Above one, the policy passes demand swings on to the supplier larger
        than it received them (the bullwhip effect). Not-a-number where demand
        did not vary or fewer than two cycles were measured.
        """

        def variance(total: str, squares: str, count: FloatArray) -> FloatArray:
            mean = np.divide(self._detail(total), count, out=np.zeros_like(count), where=count > 0)
            second = np.divide(
                self._detail(squares), count, out=np.zeros_like(count), where=count > 0
            )
            return np.asarray(np.maximum(second - mean**2, 0.0))

        orders = variance("order_sum", "order_squares", self._detail("reviews"))
        demand = variance("cycle_demand_sum", "cycle_demand_squares", self._detail("cycles"))
        enough = (self._detail("cycles") >= 2) & (demand > 0)
        return np.divide(orders, demand, out=np.full_like(orders, np.nan), where=enough)

    @property
    def violations(self) -> FloatArray:
        """Orders that broke a hard constraint. The constraint layer makes this zero."""
        return self._detail("violations")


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


_TOTALS = (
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
_DETAILS = (
    "reviews",
    "order_sum",
    "order_squares",
    "cycles",
    "stockout_cycles",
    "cycle_demand_sum",
    "cycle_demand_squares",
    "violations",
)
_RECORDS = (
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


class Simulation:
    """A run that is advanced one day at a time.

    ``simulate`` drives it to the end with a controller; the Gymnasium
    environment drives it step by step. Each day has two halves:
    ``observe`` applies adjustments and receipts and returns what a controller
    sees, then ``advance`` places the orders, serves demand and charges costs.

    After ``advance``, ``cost_today``, ``sold_today`` and ``order_today`` hold
    the figures of the day just finished.
    """

    def __init__(
        self,
        batch: ItemBatch,
        streams: Streams,
        *,
        history_days: int = 0,
        options: SimOptions | None = None,
        start: SimState | None = None,
        record: bool = False,
        detailed: bool = False,
    ) -> None:
        self.options = options or SimOptions()
        self.batch, self.streams = batch, streams
        rows, days = batch.size, streams.n_days
        if streams.demand.shape[0] != rows:
            raise ValueError(f"streams have {streams.demand.shape[0]} rows, the batch has {rows}")
        self.rows, self.n_days, self.day = rows, days, 0
        lead_time = streams.lead_time

        width = int(lead_time.max()) + 1 if lead_time.size else 1
        if start is not None:
            width = max(width, start.pipeline.shape[1])
        self.width = width
        state = start if start is not None else initial_state(batch, streams, width)
        self.on_hand = state.on_hand.astype(np.float64).copy()
        self.backlog = state.backlog.astype(np.float64).copy()
        # Circular buffer: slot (day + k) % width holds what arrives k days from `day`.
        self.pipeline = np.zeros((rows, width))
        self.pipeline[:, : state.pipeline.shape[1]] = state.pipeline
        self.pipeline[:, 0] = 0.0
        self.on_order = self.pipeline.sum(axis=1)
        # With random yield the planner counts what was ordered until it arrives, while
        # `pipeline` holds what will really arrive. Without it the two are the same array.
        self.random_yield = streams.yield_factor is not None
        self.expected = self.pipeline.copy() if self.random_yield else self.pipeline

        self.forecast = streams.forecast(batch.profiles)
        self.any_backlog = not bool(batch.lost_sales.all())
        self.daily_review = bool((batch.review_period == 1).all())
        self._every_row = np.ones(rows, dtype=np.bool_)
        self._row_index = np.arange(rows)
        self._no_order = np.zeros(rows)
        self.latest_arrival = np.zeros(rows, dtype=np.int64)
        self.since_stockout = np.full(rows, 365.0)
        calendar = Calendar.from_start(streams.start_date, days)
        self._weekday = calendar.weekday
        self._day_of_year = day_of_year(streams.start_date, days)

        self.history = max(int(history_days), 0)
        self.past_sales = np.zeros((rows, self.history)) if self.history else None
        # Beside the sales of the last days, what the demand models expected for them.
        self.past_expected = np.zeros((rows, self.history)) if self.history else None
        self.past_empty = np.zeros((rows, self.history), dtype=np.bool_) if self.history else None
        # One row per item, not per scenario: what an ordinary day was expected to sell.
        self._daily_mean = (
            np.stack([ordinary_demand(p.demand).mean(calendar) for p in batch.profiles])
            if self.history
            else None
        )
        self.totals = {name: np.zeros(rows) for name in _TOTALS}
        self.record = record
        self.records: dict[str, FloatArray] = (
            {name: np.zeros((rows, days)) for name in _RECORDS} if record else {}
        )
        self.details: dict[str, FloatArray] = (
            {name: np.zeros(rows) for name in _DETAILS} if detailed else {}
        )
        # The review cycle each row is in: its demand so far, whether it had a
        # stockout, and whether it began after the warm-up.
        self._cycle_demand = np.zeros(rows)
        self._cycle_stockout = np.zeros(rows, dtype=np.bool_)
        self._cycle_counts = np.zeros(rows, dtype=np.bool_)
        self._received = self._no_order
        self._reviewing = self._every_row
        self._day_open = False
        self.cost_today = self._no_order
        self.sold_today = self._no_order
        self.order_today = self._no_order

    @property
    def done(self) -> bool:
        return self.day >= self.n_days

    def refit(self, batch: ItemBatch) -> None:
        """From today on, know the same items by other profiles (FR-EVA-09).

        Stock, orders under way and the sales history stay as they are. The
        forecast comes from the new profiles, and so does what the demand
        models expected of the days in the sales history: a controller that
        compares recent sales with the expected compares them with the newest
        fit, not with the one it replaced. Call it between two days.
        """
        if self._day_open:
            raise RuntimeError("profiles change between two days, not during one")
        if batch.size != self.rows or batch.n_scenarios != self.batch.n_scenarios:
            raise ValueError(
                f"the new batch has {batch.size} rows in {batch.n_scenarios} scenario(s), "
                f"the run has {self.rows} in {self.batch.n_scenarios}"
            )
        self.batch = batch
        self.forecast = protection_interval_forecast(
            batch.profiles, self.streams.start_date, self.n_days
        )
        self.any_backlog = self.any_backlog or not bool(batch.lost_sales.all())
        self.daily_review = bool((batch.review_period == 1).all())
        if self.history and self.past_expected is not None:
            calendar = Calendar.from_start(self.streams.start_date, self.n_days)
            self._daily_mean = np.stack(
                [ordinary_demand(p.demand).mean(calendar) for p in batch.profiles]
            )
            kept = np.arange(max(self.day - self.history, 0), self.day)
            self.past_expected[:, kept % self.history] = self._daily_mean[:, kept][batch.item_index]

    def begin_day(self) -> bool:
        """Apply today's adjustments and receipts; say whether any row reviews today."""
        day = self.day
        on_hand = self.on_hand
        adjustment = self.streams.stock_adjustment
        if adjustment is not None:
            before = on_hand.copy()
            on_hand += adjustment[:, day]
            np.maximum(on_hand, 0.0, out=on_hand)
            if self.record:
                self.records["stock_change"][:, day] = on_hand - before
        slot = day % self.width
        received = self.pipeline[:, slot].copy()
        self.pipeline[:, slot] = 0.0
        on_hand += received
        if not self.random_yield:
            self.on_order -= received
        else:
            self.on_order -= self.expected[:, slot]
            self.expected[:, slot] = 0.0
        if self.any_backlog:
            served = np.minimum(on_hand, self.backlog)
            on_hand -= served
            self.backlog -= served
        self._received = received
        self._reviewing = (
            self._every_row if self.daily_review else (day % self.batch.review_period) == 0
        )
        self._day_open = True
        return self.daily_review or bool(self._reviewing.any())

    def observation(self) -> Observation:
        """What a controller sees today. ``begin_day`` must have been called."""
        day, item = self.day, self.batch.item_index
        return Observation(
            day=day,
            batch=self.batch,
            reviewing=self._reviewing,
            on_hand=self.on_hand,
            backlog=self.backlog,
            on_order=self.on_order,
            mu_pi=self.forecast.mean[item, day],
            sigma_pi=self.forecast.std[item, day],
            days_since_stockout=self.since_stockout,
            _pipeline=self.expected,
            _sales=self.past_sales,
            _expected=self.past_expected,
            _empty=self.past_empty,
            received=self._received,
            weekday=int(self._weekday[day]),
            day_of_year=int(self._day_of_year[day]),
        )

    def observe(self) -> Observation:
        """Begin the day if needed and return the observation."""
        if not self._day_open:
            self.begin_day()
        return self.observation()

    def advance(self, raw_order: FloatArray | None = None) -> None:
        """Place today's orders (None: nobody orders), serve demand, charge costs."""
        if not self._day_open:
            self.begin_day()
        day, batch, options = self.day, self.batch, self.options
        on_hand, backlog = self.on_hand, self.backlog
        lost = batch.lost_sales
        received = self._received

        raw, quantity = self._no_order, self._no_order
        if raw_order is not None:
            raw = np.asarray(raw_order, dtype=np.float64)
            if not self.daily_review:
                raw = np.where(self._reviewing, raw, 0.0)
            quantity = apply_constraints(
                raw,
                batch.pack_size,
                batch.moq,
                batch.max_order_qty,
                rounding=options.rounding,
                moq_threshold=options.moq_threshold,
            )
            wait = self.streams.lead_time[:, day]
            if options.no_crossing:
                arrival = np.maximum(day + wait, self.latest_arrival)
                self.latest_arrival = np.where(quantity > 0, arrival, self.latest_arrival)
                wait = arrival - day
            arriving = quantity
            yield_factor = self.streams.yield_factor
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
                if self.any_backlog:
                    served = np.minimum(on_hand, backlog)
                    on_hand -= served
                    backlog -= served
            arrival_slot = (day + wait) % self.width
            self.pipeline[self._row_index, arrival_slot] += later
            if yield_factor is not None:
                self.expected[self._row_index, arrival_slot] += later_expected
            self.on_order += later_expected

        measured = day >= self.streams.warmup_days
        if self.details:
            self._close_cycles(quantity, measured)

        # Demand.
        wanted = self.streams.demand[:, day]
        sold = np.minimum(on_hand, wanted)
        on_hand -= sold
        unmet = wanted - sold
        if self.any_backlog:
            backlog += np.where(lost, 0.0, unmet)
        stockout = (on_hand <= 0) & (unmet > 0)
        if self.details:
            self._cycle_demand += wanted
            self._cycle_stockout |= unmet > 0
        self.since_stockout = np.where(stockout, 0.0, self.since_stockout + 1.0)
        if self.past_sales is not None:
            self.past_sales[:, day % self.history] = sold
        if self.past_expected is not None and self._daily_mean is not None:
            self.past_expected[:, day % self.history] = self._daily_mean[:, day][batch.item_index]
        if self.past_empty is not None:
            self.past_empty[:, day % self.history] = on_hand <= 0

        # Cost.
        holding_today = batch.holding_cost * on_hand
        shortage_today = batch.shortage_cost * (
            np.where(lost, unmet, backlog) if self.any_backlog else unmet
        )
        ordered = quantity > 0
        ordering_today = batch.fixed_order_cost * ordered
        cost_today = holding_today + shortage_today + ordering_today

        # Record.
        if measured:
            totals = self.totals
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
        if self.record:
            records = self.records
            records["demand"][:, day] = wanted
            records["sales"][:, day] = sold
            records["unmet"][:, day] = unmet
            records["received"][:, day] = received
            records["on_hand"][:, day] = on_hand
            records["backlog"][:, day] = backlog
            records["raw_order"][:, day] = raw
            records["order"][:, day] = quantity
            records["cost"][:, day] = cost_today
        self.cost_today, self.sold_today, self.order_today = cost_today, sold, quantity
        self.day = day + 1
        self._day_open = False

    def _close_cycles(self, quantity: FloatArray, measured: bool) -> None:
        """At a review: count the cycle that ends and the order that opens the next."""
        reviewing, details, batch = self._reviewing, self.details, self.batch
        ended = reviewing & self._cycle_counts
        details["cycles"] += ended
        details["stockout_cycles"] += ended & self._cycle_stockout
        details["cycle_demand_sum"] += np.where(ended, self._cycle_demand, 0.0)
        details["cycle_demand_squares"] += np.where(ended, self._cycle_demand**2, 0.0)
        self._cycle_demand = np.where(reviewing, 0.0, self._cycle_demand)
        self._cycle_stockout = self._cycle_stockout & ~reviewing
        self._cycle_counts = np.where(reviewing, measured, self._cycle_counts)
        if measured:
            details["reviews"] += reviewing
            details["order_sum"] += quantity
            details["order_squares"] += quantity**2
            details["violations"] += violates_constraints(
                quantity, batch.pack_size, batch.moq, batch.max_order_qty
            )

    def state(self) -> SimState:
        """Stock now; ``pipeline[row, k]`` is what arrives in ``k`` days."""
        ordered = self.pipeline[:, (self.day + np.arange(self.width)) % self.width]
        return SimState(self.on_hand.copy(), self.backlog.copy(), ordered)

    def result(self) -> Trajectory:
        return Trajectory(
            batch=self.batch,
            n_days=self.n_days,
            warmup_days=self.streams.warmup_days,
            final_state=self.state(),
            records=self.records,
            details=self.details,
            **self.totals,
        )


def simulate(
    batch: ItemBatch,
    streams: Streams,
    controller: Controller,
    *,
    options: SimOptions | None = None,
    start: SimState | None = None,
    record: bool = False,
    detailed: bool = False,
    refits: Mapping[int, tuple[ItemBatch, Controller]] | None = None,
) -> Trajectory:
    """Run a controller on pre-sampled streams and return what it cost.

    ``start`` overrides the random initial state. With ``record=True`` the
    day-by-day arrays are kept, which costs memory: use it for small runs.
    ``detailed=True`` also counts review cycles, order variability and
    constraint violations, for evaluation reports.

    ``refits`` gives, by day, the profiles the items are known by from that
    day on and the controller that takes over with them (FR-EVA-09). The run
    itself goes on: stock, orders under way and the sales history are kept.
    """
    later = dict(refits or {})
    outside = [day for day in later if not 0 < day < streams.n_days]
    if outside:
        raise ValueError(f"refits on days {sorted(outside)}, outside 1 to {streams.n_days - 1}")
    run = Simulation(
        batch,
        streams,
        history_days=max(
            [controller.history_days, *(following.history_days for _, following in later.values())]
        ),
        options=options,
        start=start,
        record=record,
        detailed=detailed,
    )
    controller.reset(batch)
    while not run.done:
        if run.day in later:
            batch, controller = later[run.day]
            run.refit(batch)
            controller.reset(batch)
        if run.begin_day():
            run.advance(controller.act(run.observation()))
        else:
            run.advance()
    return run.result()
