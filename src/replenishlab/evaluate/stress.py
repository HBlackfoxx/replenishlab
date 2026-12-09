"""The stress suite: shocks applied to test scenarios (evaluation protocol, T5; FR-EVA-04).

A shock changes what happens, not what the policies believe: they keep the
item profiles they were built with, and the forecast they are given stays the
one of the calibrated model. The question is how much each policy loses when
the world departs from its calibration.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
import numpy.typing as npt

from replenishlab.sim import Calendar, ItemBatch, Streams

FloatArray = npt.NDArray[np.float64]

OUTAGE_DAYS = 14


def _whole(values: FloatArray, batch: ItemBatch) -> FloatArray:
    """Round the rows of items counted in whole units.

    Halves go to the even neighbour: rounding them all up would turn "demand
    rises 50%" into a rise of 55% for an item that sells five a day.
    """
    whole = batch.integer_units[:, None]
    return np.asarray(np.where(whole, np.rint(values), values), dtype=np.float64)


def _midpoint(streams: Streams) -> int:
    return streams.warmup_days + streams.measured_days // 2


def _scaled(streams: Streams, batch: ItemBatch, factor: float, first_day: int) -> Streams:
    demand = streams.demand.copy()
    demand[:, first_day:] = _whole(demand[:, first_day:] * factor, batch)
    return _with(streams, demand=demand)


def _with(streams: Streams, **changes: object) -> Streams:
    changed = dataclasses.replace(streams, **changes)  # type: ignore[arg-type]
    changed._forecast = None
    return changed


def _more_variable(streams: Streams, batch: ItemBatch) -> Streams:
    """Twice the variance: every day's distance from its expected demand grows by sqrt(2)."""
    calendar = Calendar.from_start(streams.start_date, streams.n_days)
    expected = np.stack([profile.demand.mean(calendar) for profile in batch.profiles])
    expected = expected[batch.item_index]
    demand = np.maximum(expected + np.sqrt(2.0) * (streams.demand - expected), 0.0)
    return _with(streams, demand=_whole(demand, batch))


def _outage(streams: Streams, batch: ItemBatch) -> Streams:
    """Nothing is received for two weeks: what was due then arrives the day after."""
    first = _midpoint(streams)
    resume = first + OUTAGE_DAYS
    ordered = np.arange(streams.n_days)[None, :]
    due = ordered + streams.lead_time
    blocked = (due >= first) & (due < resume)
    lead_time = np.where(blocked, resume - ordered, streams.lead_time)
    return _with(streams, lead_time=lead_time.astype(np.int64))


@dataclass(frozen=True)
class Shock:
    """One stress scenario: an identifier, what it does, and how it changes the streams."""

    id: str
    title: str
    apply: Callable[[Streams, ItemBatch], Streams]


SHOCKS: tuple[Shock, ...] = (
    Shock(
        "X1",
        "Demand rises 50% halfway through",
        lambda streams, batch: _scaled(streams, batch, 1.5, _midpoint(streams)),
    ),
    Shock(
        "X2",
        "Demand falls 50% halfway through",
        lambda streams, batch: _scaled(streams, batch, 0.5, _midpoint(streams)),
    ),
    Shock("X3", "Demand variance doubles", _more_variable),
    Shock(
        "X4",
        "All lead times double",
        lambda streams, batch: _with(streams, lead_time=streams.lead_time * 2),
    ),
    Shock("X5", f"Supplier outage: no receipts for {OUTAGE_DAYS} days", _outage),
    Shock(
        "X6-",
        "Calibration error: true demand is 43% above what the policies believe",
        lambda streams, batch: _scaled(streams, batch, 1.0 / 0.7, 0),
    ),
    Shock(
        "X6+",
        "Calibration error: true demand is 23% below what the policies believe",
        lambda streams, batch: _scaled(streams, batch, 1.0 / 1.3, 0),
    ),
)
