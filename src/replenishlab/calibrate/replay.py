"""History replay: run a policy against what actually happened (FR-SIM-05, FR-EVA-06).

Simulator specification, sections 3 and 5. Instead of sampling demand and
lead times from fitted models, the recorded ones are fed back in, day by day,
starting from the recorded stock. This assumes least, which makes it the
primary evidence in a backtest. Its limit: on a day the company ran out, the
recorded sales are only a lower bound on what a better-stocked policy would
have sold.

Items do not all start on the same day, and the simulator runs a batch over
one span of days. Items are therefore grouped into **windows**: items whose
comparable history starts on the same day are simulated together.
"""

from __future__ import annotations

import datetime as dt
import math
from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np
import numpy.typing as npt

from replenishlab.calibrate.calibration import Calibration
from replenishlab.sim import ItemProfile, SimState, Streams, child_generator, safety_factor

FloatArray = npt.NDArray[np.float64]
IntArray = npt.NDArray[np.int64]
BoolArray = npt.NDArray[np.bool_]

MIN_WINDOW_DAYS = 90
DAYS_PER_YEAR = 365.25


@dataclass(frozen=True)
class HistoryWindow:
    """Items whose comparable history starts on the same day.

    ``rows`` are their rows in the calibration. ``first`` is the column of the
    first day. When the stock just before that day is on record,
    ``on_hand`` holds it, ``backlog`` the demand then waiting (zero under lost
    sales) and ``pipeline[item, k]`` what was already on order, due ``k`` days
    after the first day; otherwise all three are None.
    """

    rows: IntArray
    first: int
    days: int
    on_hand: FloatArray | None
    pipeline: FloatArray | None
    backlog: FloatArray | None = None

    @property
    def recorded_start(self) -> bool:
        return self.on_hand is not None


def _next_month_start(day: dt.date) -> dt.date:
    if day.day == 1:
        return day
    return dt.date(day.year + day.month // 12, day.month % 12 + 1, 1)


def history_windows(
    calibration: Calibration,
    *,
    min_days: int = MIN_WINDOW_DAYS,
    not_before: int | None = None,
    keep: BoolArray | None = None,
) -> list[HistoryWindow]:
    """Group the calibrated items by the day their comparable history starts.

    With stock snapshots, an item starts the day after its first known stock
    level. Without, it starts on its first day of history and its initial
    state is unknown. Items that start later than the earliest ones are moved
    to the first day of the following month, so that a catalogue with many
    introduction dates gives a few windows, not hundreds. Items left with
    fewer than ``min_days`` days are not in any window.

    ``not_before`` is a column of the series: no window starts before that
    day, which is how the last part of a history is replayed on its own.
    ``keep`` marks the items to include.
    """
    series = calibration.series
    days = series.n_days
    known = np.isfinite(series.stock)
    has_stock = known.any(axis=1)
    start = np.where(has_stock, np.argmax(known, axis=1) + 1, series.first_active)
    earliest = int(start.min())
    for row in np.nonzero(start > earliest)[0].tolist():
        moved = _next_month_start(series.day(int(start[row])))
        start[row] = (moved - series.first_day).days
    if not_before is not None:
        start = np.maximum(start, not_before)
    wanted = np.ones(series.n_items, dtype=np.bool_) if keep is None else keep

    lines = series.lines
    windows: list[HistoryWindow] = []
    for first in sorted({int(value) for value in start}):
        if days - first < min_days:
            continue
        for recorded in (True, False):
            rows = np.nonzero((start == first) & (has_stock == recorded) & wanted)[0]
            if rows.size == 0:
                continue
            if not recorded:
                windows.append(HistoryWindow(rows, first, days - first, None, None))
                continue
            on_hand = series.stock[rows, first - 1].copy()
            position = {int(row): index for index, row in enumerate(rows.tolist())}
            underway = (
                (lines.ordered < first) & (lines.received >= first) & np.isin(lines.row, rows)
            )
            wait = lines.received[underway] - first
            width = int(wait.max()) + 1 if wait.size else 1
            pipeline = np.zeros((rows.size, max(width, 2)))
            local = np.asarray([position[int(row)] for row in lines.row[underway]], dtype=np.int64)
            np.add.at(pipeline, (local, wait), lines.quantity_received[underway])
            # What arrives on the first day is in stock before that day's demand.
            on_hand += pipeline[:, 0]
            pipeline[:, 0] = 0.0
            waiting = np.zeros(rows.size)
            if not calibration.lost_sales:
                waiting = np.nan_to_num(np.maximum(-series.net[rows, first - 1], 0.0))
                served = np.minimum(on_hand, waiting)
                on_hand, waiting = on_hand - served, waiting - served
            windows.append(HistoryWindow(rows, first, days - first, on_hand, pipeline, waiting))
    return windows


def reference_stock(profiles: tuple[ItemProfile, ...]) -> FloatArray:
    """A neutral starting stock where none is on record: the analytic newsvendor level."""
    mean = np.asarray([profile.protection_interval_mean for profile in profiles])
    std = np.asarray([profile.protection_interval_std for profile in profiles])
    z = safety_factor(np.asarray([profile.critical_ratio for profile in profiles]))
    level = np.maximum(mean + z * std, 0.0)
    whole = np.asarray([profile.integer_units for profile in profiles])
    return np.asarray(np.where(whole, np.floor(level + 0.5), level), dtype=np.float64)


@dataclass(frozen=True)
class HistoryReplay:
    """One window of recorded history, ready for the simulator.

    ``streams`` holds one row per item: the recorded sales as demand, and for
    each day the lead time an order placed that day would have had. Where the
    company placed an order, that is the recorded one; on other days it is
    drawn from the item's fitted distribution. ``censored`` marks the days
    whose demand may have been higher than recorded.
    """

    window: HistoryWindow
    profiles: tuple[ItemProfile, ...]
    streams: Streams
    start: SimState
    censored: BoolArray

    def start_for(self, n_scenarios: int) -> SimState:
        """The starting state repeated for ``n_scenarios`` rows per item."""
        return SimState(
            on_hand=np.repeat(self.start.on_hand, n_scenarios),
            backlog=np.repeat(self.start.backlog, n_scenarios),
            pipeline=np.repeat(self.start.pipeline, n_scenarios, axis=0),
        )


def history_replays(
    calibration: Calibration,
    *,
    seed: int = 0,
    min_days: int = MIN_WINDOW_DAYS,
    fill_censored: bool = False,
    not_before: int | None = None,
    profiles: Mapping[tuple[str, str], ItemProfile] | None = None,
) -> list[HistoryReplay]:
    """Build the replay of every window of a calibrated dataset.

    By default the demand of a day is what was recorded. On a stockout day
    that is only a lower bound, which favours the company's own policy: it
    cannot lose a sale it has already lost, while another policy cannot win
    it either. With ``fill_censored`` each stockout day gets the demand the
    fitted model expects given its sales (rounded for items counted in whole
    units). The two replays bracket the truth.

    For an out-of-sample replay, ``not_before`` gives the first column to
    replay and ``profiles`` the item profiles fitted on what came before it,
    by item and location; items without one are left out.
    """
    series = calibration.series
    lines = series.lines
    replays: list[HistoryReplay] = []
    known = None
    if profiles is not None:
        known = np.asarray([key in profiles for key in series.keys], dtype=np.bool_)
    windows = history_windows(calibration, min_days=min_days, not_before=not_before, keep=known)
    for window in windows:
        rows, first, days = window.rows, window.first, window.days
        fitted = tuple(
            calibration.items[int(row)].profile
            if profiles is None
            else profiles[series.keys[int(row)]]
            for row in rows
        )
        lead_time = np.empty((rows.size, days), dtype=np.int64)
        for local, row in enumerate(rows.tolist()):
            profile = fitted[local]
            rng = child_generator(seed, "replay lead time", profile.item_id, profile.location_id)
            cumulative = np.cumsum(np.asarray(profile.lead_time_pmf))
            draws = np.searchsorted(cumulative, rng.random(days), side="right")
            lead_time[local] = np.minimum(draws, cumulative.size - 1)
            mine = (lines.row == row) & (lines.ordered >= first)
            done = mine & ~lines.is_open
            placed = lines.ordered[done] - first
            waited = lines.received[done] - lines.ordered[done]
            # Several lines on one day: an order placed that day is complete at the last.
            recorded = np.full(days, -1, dtype=np.int64)
            np.maximum.at(recorded, placed, waited)
            lead_time[local] = np.where(recorded >= 0, recorded, lead_time[local])
            # A line still open has waited until the last day: its lead time is longer.
            for placed_day in (lines.ordered[mine & lines.is_open] - first).tolist():
                elapsed = days - 1 - placed_day
                lead_time[local, placed_day] = max(int(lead_time[local, placed_day]), elapsed + 1)

        adjustment = series.adjustments[rows, first:]
        demand = series.sales[rows, first:].copy()
        if fill_censored:
            for local, row in enumerate(rows.tolist()):
                expected = calibration.expected_demand(row)[first:]
                if fitted[local].integer_units:
                    expected = np.floor(expected + 0.5)
                demand[local] = np.maximum(expected, demand[local])
        streams = Streams(
            demand=demand,
            lead_time=lead_time,
            start_date=series.day(first),
            warmup_days=0,
            n_items=int(rows.size),
            n_scenarios=1,
            name="history",
            stock_adjustment=adjustment.copy() if adjustment.any() else None,
        )
        backlog = np.zeros(rows.size)
        if window.on_hand is not None and window.pipeline is not None:
            on_hand, pipeline = window.on_hand, window.pipeline
            backlog = window.backlog if window.backlog is not None else backlog
        else:
            on_hand, pipeline = reference_stock(fitted), np.zeros((rows.size, 2))
        replays.append(
            HistoryReplay(
                window=window,
                profiles=fitted,
                streams=streams,
                start=SimState(on_hand=on_hand, backlog=backlog, pipeline=pipeline),
                censored=calibration.censored[rows, first:],
            )
        )
    return replays


def bootstrap_streams(
    replay: HistoryReplay,
    n_scenarios: int,
    *,
    seed: int = 0,
    block_days: int = 7,
    season_blocks: int | None = 4,
) -> Streams:
    """Scenarios made of whole blocks of recorded history, drawn with replacement.

    The block bootstrap of the simulator specification, section 3: a way to get
    many scenarios without trusting a fitted distribution. With blocks of seven
    days every scenario keeps the weekly pattern and the day-to-day
    dependence inside a week. Each block of a scenario is drawn from the
    recorded blocks at most ``season_blocks`` blocks away from the same time
    of year, which keeps the yearly pattern; None draws from all blocks.
    Demand and lead time of a day are drawn together.
    """
    source = replay.streams
    days = source.n_days
    n_source = days // block_days
    if n_source < 1:
        raise ValueError(f"history of {days} days is shorter than one block of {block_days}")
    n_blocks = math.ceil(days / block_days)
    period = max(round(DAYS_PER_YEAR / block_days), 1)
    blocks = np.arange(n_source)
    rows = source.n_items * n_scenarios
    demand = np.empty((rows, days))
    lead_time = np.empty((rows, days), dtype=np.int64)
    inside = np.arange(block_days)
    candidates: list[IntArray] = []
    for position in range(n_blocks):
        if season_blocks is None:
            candidates.append(blocks)
            continue
        apart = np.abs((blocks - position + period // 2) % period - period // 2)
        near = blocks[apart <= season_blocks]
        candidates.append(near if near.size else blocks)
    for item, profile in enumerate(replay.profiles):
        rng = child_generator(seed, "block bootstrap", profile.item_id, profile.location_id)
        for scenario in range(n_scenarios):
            chosen = np.asarray(
                [options[rng.integers(options.size)] for options in candidates], dtype=np.int64
            )
            day = (chosen[:, None] * block_days + inside[None, :]).reshape(-1)[:days]
            row = item * n_scenarios + scenario
            demand[row] = source.demand[item, day]
            lead_time[row] = source.lead_time[item, day]
    return Streams(
        demand=demand,
        lead_time=lead_time,
        start_date=source.start_date,
        warmup_days=0,
        n_items=source.n_items,
        n_scenarios=n_scenarios,
        name="history bootstrap",
    )
