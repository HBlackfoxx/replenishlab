"""The PyTorch simulator: the same dynamics as the NumPy engine, differentiable.

Simulator specification, section 8. Training by backpropagation needs the
cost of a rollout as a differentiable function of the orders, so the day's
equations are written here a second time with PyTorch operations. The NumPy
engine stays the reference: given the same items, streams, starting state and
orders, both produce the same trajectory (``tests/test_torch_backend.py``).

Every function is pure: it takes a state and returns a new one, and never
modifies a tensor in place, which is what automatic differentiation needs.

What has no useful derivative, and what is done about it:

- ``min``, ``max`` and clips keep their exact (sub)gradients.
- Rounding to whole packs uses a straight-through estimator: the value is
  rounded, the derivative is that of the unrounded quantity.
- The minimum order quantity and the fixed cost of placing an order are jumps
  and are not differentiated through. A policy that needs them learns the
  "order or not" decision as a sampled gate (``replenishlab.learn``).

This module needs PyTorch, which is an optional dependency: nothing else in
``replenishlab.sim`` imports it.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from functools import lru_cache
from typing import Literal

import numpy as np
import torch
from torch import Tensor

from replenishlab.sim.constraints import RoundingMode
from replenishlab.sim.demand import Calendar, day_of_year
from replenishlab.sim.engine import SimOptions, SimState, initial_state
from replenishlab.sim.profile import ItemBatch
from replenishlab.sim.scenarios import Streams

_TOLERANCE = 1e-9
OrderIndicator = Literal["hard", "smooth"]


@lru_cache(maxsize=64)
def _keep_all_but(width: int, device: torch.device, dtype: torch.dtype) -> Tensor:
    """Row k is one everywhere except in column k: multiplying by it empties slot k."""
    return 1.0 - torch.eye(width, dtype=dtype, device=device)


def pick_device(name: str = "auto") -> torch.device:
    """``auto`` is the graphics card when PyTorch can use one, otherwise the processor."""
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(name)


@dataclass(frozen=True)
class TorchItems:
    """Item parameters of each row, as tensors."""

    holding_cost: Tensor
    shortage_cost: Tensor
    fixed_order_cost: Tensor
    lost_sales: Tensor
    pack_size: Tensor
    moq: Tensor
    max_order_qty: Tensor
    integer_units: Tensor
    review_period: Tensor
    mean_daily_demand: Tensor
    any_backlog: bool = True
    daily_review: bool = False

    @classmethod
    def from_batch(
        cls, batch: ItemBatch, device: torch.device, dtype: torch.dtype = torch.float64
    ) -> TorchItems:
        def real(values: np.ndarray) -> Tensor:
            return torch.as_tensor(values, dtype=dtype, device=device)

        return cls(
            holding_cost=real(batch.holding_cost),
            shortage_cost=real(batch.shortage_cost),
            fixed_order_cost=real(batch.fixed_order_cost),
            lost_sales=torch.as_tensor(batch.lost_sales, device=device),
            pack_size=real(batch.pack_size),
            moq=real(batch.moq),
            max_order_qty=real(batch.max_order_qty),
            integer_units=torch.as_tensor(batch.integer_units, device=device),
            review_period=torch.as_tensor(batch.review_period, device=device),
            mean_daily_demand=real(batch.mean_daily_demand),
            any_backlog=not bool(batch.lost_sales.all()),
            daily_review=bool((batch.review_period == 1).all()),
        )

    @property
    def rows(self) -> int:
        return int(self.holding_cost.shape[0])


def calendar_features(weekday: np.ndarray, year_day: np.ndarray) -> np.ndarray:
    """Sine and cosine of the weekday and of the day of the year, one row per day."""
    week = 2.0 * math.pi * np.asarray(weekday, dtype=np.float64) / 7.0
    year = 2.0 * math.pi * np.asarray(year_day, dtype=np.float64) / 365.25
    return np.stack([np.sin(week), np.cos(week), np.sin(year), np.cos(year)], axis=-1)


@dataclass(frozen=True)
class TorchStreams:
    """Pre-sampled inputs of a run, as tensors (see ``Streams``).

    ``mu_pi`` and ``sigma_pi`` are the demand forecast over the protection
    interval starting each day, per row. ``calendar`` holds, per day, the sine
    and cosine of the weekday and of the day of the year.
    """

    demand: Tensor
    lead_time: Tensor
    mu_pi: Tensor
    sigma_pi: Tensor
    calendar: Tensor
    warmup_days: int
    yield_factor: Tensor | None = None
    stock_adjustment: Tensor | None = None
    immediate_arrivals: bool = True

    @classmethod
    def from_streams(
        cls,
        streams: Streams,
        batch: ItemBatch,
        device: torch.device,
        dtype: torch.dtype = torch.float64,
    ) -> TorchStreams:
        def real(values: np.ndarray | None) -> Tensor | None:
            return None if values is None else torch.as_tensor(values, dtype=dtype, device=device)

        forecast = streams.forecast(batch.profiles)
        item = batch.item_index
        weekday = Calendar.from_start(streams.start_date, streams.n_days).weekday
        calendar = real(calendar_features(weekday, day_of_year(streams.start_date, streams.n_days)))
        demand, mu_pi = real(streams.demand), real(forecast.mean[item])
        sigma_pi = real(forecast.std[item])
        assert demand is not None and mu_pi is not None and sigma_pi is not None
        assert calendar is not None
        return cls(
            demand=demand,
            lead_time=torch.as_tensor(streams.lead_time, device=device),
            mu_pi=mu_pi,
            sigma_pi=sigma_pi,
            calendar=calendar,
            warmup_days=streams.warmup_days,
            yield_factor=real(streams.yield_factor),
            stock_adjustment=real(streams.stock_adjustment),
            immediate_arrivals=bool((streams.lead_time == 0).any()),
        )

    @property
    def n_days(self) -> int:
        return int(self.demand.shape[1])

    @property
    def width(self) -> int:
        """Slots a pipeline needs: the longest lead time plus one."""
        return int(self.lead_time.max().item()) + 1 if self.lead_time.numel() else 1


@dataclass(frozen=True)
class TorchState:
    """Stock of each row. The pipeline is a circular buffer, as in the NumPy engine:
    slot ``(day + k) % width`` holds what arrives ``k`` days from ``day``.

    ``expected`` is the same buffer in ordered quantities (it differs from
    ``pipeline`` only under random yield). ``past_sales`` keeps the last days'
    sales for the policy's features, the most recent day in column 0, and
    ``past_empty`` whether each of those days ended with nothing on hand.

    ``elapsed`` counts the days simulated before day zero of the current
    streams. It is zero unless the state continues an earlier run, and keeps
    the review days and the sales history in step across the join.
    """

    on_hand: Tensor
    backlog: Tensor
    pipeline: Tensor
    expected: Tensor
    on_order: Tensor
    latest_arrival: Tensor
    since_stockout: Tensor
    past_sales: Tensor
    past_empty: Tensor
    received: Tensor
    elapsed: int = 0

    @classmethod
    def from_sim_state(
        cls,
        state: SimState,
        width: int,
        *,
        history_days: int = 28,
        device: torch.device,
        dtype: torch.dtype = torch.float64,
    ) -> TorchState:
        rows = len(state.on_hand)
        width = max(width, state.pipeline.shape[1])
        pipeline = np.zeros((rows, width))
        pipeline[:, : state.pipeline.shape[1]] = state.pipeline
        pipeline[:, 0] = 0.0
        buffer = torch.as_tensor(pipeline, dtype=dtype, device=device)
        return cls(
            on_hand=torch.as_tensor(state.on_hand, dtype=dtype, device=device),
            backlog=torch.as_tensor(state.backlog, dtype=dtype, device=device),
            pipeline=buffer,
            expected=buffer,
            on_order=buffer.sum(dim=1),
            latest_arrival=torch.zeros(rows, dtype=torch.long, device=device),
            since_stockout=torch.full((rows,), 365.0, dtype=dtype, device=device),
            past_sales=torch.zeros((rows, max(history_days, 1)), dtype=dtype, device=device),
            past_empty=torch.zeros((rows, max(history_days, 1)), dtype=torch.bool, device=device),
            received=torch.zeros(rows, dtype=dtype, device=device),
        )

    @property
    def position(self) -> Tensor:
        """Inventory position: on hand plus on order minus backlog."""
        return self.on_hand + self.on_order - self.backlog

    def arrivals(self, day: int) -> Tensor:
        """Ordered quantity due in 0, 1, 2, ... days; column 0 is empty after the receipt."""
        width = self.expected.shape[1]
        order = (day + torch.arange(width, device=self.expected.device)) % width
        return self.expected[:, order]

    def mean_sales(self, day: int, window: int) -> Tensor:
        """Mean daily sales over the last ``window`` days (fewer at the very start)."""
        seen = min(window, self.elapsed + day, self.past_sales.shape[1])
        if seen == 0:
            return torch.zeros_like(self.on_hand)
        return self.past_sales[:, :seen].sum(dim=1) / seen

    def recent(self, day: int, window: int) -> tuple[Tensor, Tensor]:
        """Sales of the last ``window`` days and whether each ended with an empty shelf.

        One column per day, the most recent first; fewer at the very start
        (``Observation.recent`` of the NumPy engine, without what was expected).
        """
        seen = min(window, self.elapsed + day, self.past_sales.shape[1])
        return self.past_sales[:, :seen], self.past_empty[:, :seen]

    def detached(self) -> TorchState:
        """The same state without its history of operations: a new starting point."""
        expected = self.expected.detach()
        same = self.expected is self.pipeline
        return TorchState(
            on_hand=self.on_hand.detach(),
            backlog=self.backlog.detach(),
            pipeline=expected if same else self.pipeline.detach(),
            expected=expected,
            on_order=self.on_order.detach(),
            latest_arrival=self.latest_arrival,
            since_stockout=self.since_stockout.detach(),
            past_sales=self.past_sales.detach(),
            past_empty=self.past_empty,
            received=self.received.detach(),
            elapsed=self.elapsed,
        )

    def rebased(self, day: int) -> TorchState:
        """The same stock seen from a calendar that restarts at day zero.

        The pipeline buffer is circular in the day number; a run that continues
        in a new set of streams counts its days from zero again.
        """
        width = self.pipeline.shape[1]
        order = (day + torch.arange(width, device=self.pipeline.device)) % width
        expected = self.expected[:, order]
        same = self.expected is self.pipeline
        return replace(
            self,
            pipeline=expected if same else self.pipeline[:, order],
            expected=expected,
            latest_arrival=(self.latest_arrival - day).clamp(min=0),
            elapsed=self.elapsed + day,
        )


def random_start(
    batch: ItemBatch,
    streams: Streams,
    *,
    history_days: int = 28,
    device: torch.device,
    dtype: torch.dtype = torch.float64,
    width: int | None = None,
) -> TorchState:
    """The engine's random initial state (or an empty one when the streams carry none).

    ``width`` is the number of pipeline slots; by default just enough for the
    lead times of these streams. A state that later streams will continue from
    needs room for the longest lead time the items can have.
    """
    needed = int(streams.lead_time.max()) + 1 if streams.lead_time.size else 1
    width = needed if width is None else max(width, needed)
    return TorchState.from_sim_state(
        initial_state(batch, streams, width),
        width,
        history_days=history_days,
        device=device,
        dtype=dtype,
    )


def constrain(
    raw: Tensor,
    items: TorchItems,
    *,
    rounding: RoundingMode = "nearest",
    moq_threshold: float = 0.5,
    straight_through: bool = True,
) -> Tensor:
    """The constraint layer (``sim.constraints.apply_constraints``) on tensors.

    The values are those of the NumPy layer. With ``straight_through`` the
    rounding to whole packs passes the derivative of the unrounded quantity.
    """
    pack, cap = items.pack_size, items.max_order_qty
    quantity = torch.where(torch.isfinite(raw), raw, torch.zeros_like(raw))
    quantity = torch.minimum(quantity.clamp(min=0.0), cap)
    packs = quantity / pack
    if rounding == "nearest":
        whole = torch.floor(packs + 0.5)
    elif rounding == "up":
        whole = torch.ceil(packs - _TOLERANCE)
    else:
        whole = torch.floor(packs + _TOLERANCE)
    if straight_through:
        whole = whole.detach() + (packs - packs.detach())
    quantity = pack * whole

    minimum = pack * torch.ceil(items.moq / pack - _TOLERANCE)
    zero = torch.zeros_like(quantity)
    below = (quantity > 0) & (quantity < minimum)
    quantity = torch.where(
        below, torch.where(quantity >= moq_threshold * minimum, minimum, zero), quantity
    )
    largest = pack * torch.floor(torch.minimum(cap, quantity) / pack + _TOLERANCE)
    quantity = torch.where(quantity > cap, largest, quantity)
    return torch.where(quantity < minimum, zero, quantity)


def _serve_backlog(on_hand: Tensor, backlog: Tensor) -> tuple[Tensor, Tensor]:
    served = torch.minimum(on_hand, backlog)
    return on_hand - served, backlog - served


def begin_day(state: TorchState, day: int, streams: TorchStreams) -> TorchState:
    """Apply today's adjustment and receipt; arrivals first serve waiting demand."""
    on_hand = state.on_hand
    if streams.stock_adjustment is not None:
        on_hand = (on_hand + streams.stock_adjustment[:, day]).clamp(min=0.0)
    width = state.pipeline.shape[1]
    slot = day % width
    keep = _keep_all_but(width, on_hand.device, on_hand.dtype)[slot]
    received = state.pipeline[:, slot]
    on_hand = on_hand + received
    same = state.expected is state.pipeline
    pipeline = state.pipeline * keep
    if same:
        on_order, expected = state.on_order - received, pipeline
    else:
        on_order = state.on_order - state.expected[:, slot]
        expected = state.expected * keep
    backlog = state.backlog
    if bool(backlog.any()):
        on_hand, backlog = _serve_backlog(on_hand, backlog)
    return replace(
        state,
        on_hand=on_hand,
        backlog=backlog,
        pipeline=pipeline,
        expected=expected,
        on_order=on_order,
        received=received,
    )


def reviewing(day: int, items: TorchItems) -> Tensor:
    """The rows that may order today."""
    return (day % items.review_period) == 0


@dataclass(frozen=True)
class DayResult:
    """What happened on one day, per row."""

    quantity: Tensor
    demand: Tensor
    sold: Tensor
    unmet: Tensor
    holding_cost: Tensor
    shortage_cost: Tensor
    ordering_cost: Tensor
    received: Tensor

    @property
    def cost(self) -> Tensor:
        return self.holding_cost + self.shortage_cost + self.ordering_cost


def end_day(
    state: TorchState,
    day: int,
    raw_order: Tensor,
    items: TorchItems,
    streams: TorchStreams,
    *,
    options: SimOptions | None = None,
    project: bool = True,
    straight_through: bool = True,
    order_indicator: OrderIndicator = "hard",
    smooth_scale: float = 0.25,
    order_charge: Tensor | None = None,
    charged_rows: Tensor | None = None,
) -> tuple[TorchState, DayResult]:
    """Place today's orders, serve demand and charge costs (``begin_day`` comes first).

    ``project=False`` skips the constraint layer except for the clip to
    [0, maximum]: the fallback that trains on continuous quantities.

    Who pays the fixed order cost. By default, as in the NumPy engine, every
    row whose final quantity is positive. That is a jump: an order of a
    thousandth of a unit pays the whole cost, and no derivative sees it.
    Training therefore passes ``order_charge`` for the rows in
    ``charged_rows``: the share of the fixed cost each of them pays, decided
    by the policy's "order or not" decision instead of by the quantity.
    ``order_indicator="smooth"`` is the ablation that replaces the jump by a
    smooth function of the quantity.
    """
    options = options or SimOptions()
    raw = raw_order
    if not items.daily_review:
        may_order = reviewing(state.elapsed + day, items)
        raw = torch.where(may_order, raw_order, torch.zeros_like(raw_order))
    if project:
        quantity = constrain(
            raw,
            items,
            rounding=options.rounding,
            moq_threshold=options.moq_threshold,
            straight_through=straight_through,
        )
    else:
        finite = torch.where(torch.isfinite(raw), raw, torch.zeros_like(raw))
        quantity = torch.minimum(finite.clamp(min=0.0), items.max_order_qty)

    wait = streams.lead_time[:, day]
    latest_arrival = state.latest_arrival
    if options.no_crossing:
        arrival = torch.maximum(day + wait, latest_arrival)
        latest_arrival = torch.where(quantity > 0, arrival, latest_arrival)
        wait = arrival - day
    arriving = quantity
    random_yield = streams.yield_factor is not None
    if streams.yield_factor is not None:
        arriving = quantity * streams.yield_factor[:, day]
        arriving = torch.where(items.integer_units, torch.floor(arriving + 0.5), arriving)
    zero = torch.zeros_like(quantity)
    on_hand, backlog, received = state.on_hand, state.backlog, state.received
    later, later_expected = arriving, quantity
    if streams.immediate_arrivals or options.no_crossing:
        immediate = wait == 0
        arrived_now = torch.where(immediate, arriving, zero)
        later = arriving - arrived_now
        later_expected = torch.where(immediate, zero, quantity)
        on_hand, backlog = _serve_backlog(on_hand + arrived_now, backlog)
        received = received + arrived_now

    width = state.pipeline.shape[1]
    slot = ((day + wait) % width).unsqueeze(1)
    pipeline = state.pipeline.scatter_add(1, slot, later.unsqueeze(1))
    if random_yield or state.expected is not state.pipeline:
        expected = state.expected.scatter_add(1, slot, later_expected.unsqueeze(1))
    else:
        expected = pipeline
    on_order = state.on_order + later_expected

    wanted = streams.demand[:, day]
    sold = torch.minimum(on_hand, wanted)
    on_hand = on_hand - sold
    unmet = wanted - sold
    if items.any_backlog:
        backlog = backlog + torch.where(items.lost_sales, zero, unmet)
        short = torch.where(items.lost_sales, unmet, backlog)
    else:
        short = unmet
    stockout = (on_hand <= 0) & (unmet > 0)
    since_stockout = torch.where(stockout, zero, state.since_stockout + 1.0)
    past_sales = torch.cat([sold.unsqueeze(1), state.past_sales[:, :-1]], dim=1)
    past_empty = torch.cat([(on_hand <= 0).unsqueeze(1), state.past_empty[:, :-1]], dim=1)

    holding = items.holding_cost * on_hand
    shortage = items.shortage_cost * short
    if order_indicator == "smooth":
        scale = smooth_scale * (items.mean_daily_demand * items.review_period).clamp(min=1e-9)
        ordered = quantity / (quantity + scale)
    else:
        ordered = (quantity > 0).to(quantity.dtype)
    if order_charge is not None:
        rows = torch.ones_like(items.lost_sales) if charged_rows is None else charged_rows
        ordered = torch.where(rows, order_charge, ordered)
    ordering = items.fixed_order_cost * ordered

    new_state = TorchState(
        on_hand=on_hand,
        backlog=backlog,
        pipeline=pipeline,
        expected=expected,
        on_order=on_order,
        latest_arrival=latest_arrival,
        since_stockout=since_stockout,
        past_sales=past_sales,
        past_empty=past_empty,
        received=received,
        elapsed=state.elapsed,
    )
    result = DayResult(
        quantity=quantity,
        demand=wanted,
        sold=sold,
        unmet=unmet,
        holding_cost=holding,
        shortage_cost=shortage,
        ordering_cost=ordering,
        received=received,
    )
    return new_state, result
