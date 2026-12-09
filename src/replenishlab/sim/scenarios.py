"""Scenario sets: named, seeded, pre-sampled demand and lead-time streams (FR-SIM-05, 06).

All random inputs of a simulation are sampled before it starts. Two policies
run on the same streams therefore face exactly the same demand and the same
lead-time draws ("common random numbers"), and the difference between their
costs comes from the policies alone.

Seeds follow NFR-01: one root seed, and one independent child stream per
(scenario set, item, scenario). The child of an item depends on its identity,
not on its position in a list, so adding or removing other items changes
nothing for it.
"""

from __future__ import annotations

import datetime as dt
import hashlib
from collections.abc import Sequence
from dataclasses import dataclass, field

import numpy as np
import numpy.typing as npt

from replenishlab.sim.demand import Calendar
from replenishlab.sim.profile import Forecast, ItemProfile, protection_interval_forecast

FloatArray = npt.NDArray[np.float64]
IntArray = npt.NDArray[np.int64]

SET_NAMES = ("train", "tune", "validation", "test")
"""Learning, classical tuning, model selection, reported numbers. Disjoint by construction."""

MIN_WARMUP_DAYS = 30


def default_warmup_days(profiles: Sequence[ItemProfile]) -> int:
    """W = max(2 x longest lead time, 30): days simulated but left out of the metrics."""
    return max(2 * max(profile.lead_time_max for profile in profiles), MIN_WARMUP_DAYS)


def _words(text: str, count: int = 2) -> tuple[int, ...]:
    """A text as ``count`` stable 32-bit numbers (Python's own hash changes between runs)."""
    digest = hashlib.blake2b(text.encode("utf-8"), digest_size=4 * count).digest()
    return tuple(int.from_bytes(digest[4 * i : 4 * i + 4], "little") for i in range(count))


def child_generator(seed: int, *labels: str | int) -> np.random.Generator:
    """An independent random generator for one named purpose under a root seed (NFR-01).

    Texts become part of the key through a fixed hash, so the same seed and
    labels give the same stream on every machine and in every run.
    """
    key: list[int] = []
    for label in labels:
        key.extend(_words(label) if isinstance(label, str) else (label,))
    return np.random.default_rng(np.random.SeedSequence(seed, spawn_key=tuple(key)))


@dataclass
class Streams:
    """Pre-sampled inputs of a simulation, one row per item-scenario.

    ``demand[row, day]`` is the demand of that day. ``lead_time[row, day]`` is
    the lead time, in days, an order placed on that day would have; it is drawn
    for every day whether or not an order is placed. ``initial`` holds three
    uniform numbers per row from which the simulator builds a random initial
    state; it is None when the caller provides the initial state.

    Two optional inputs. ``yield_factor[row, day]`` is the share of an order
    placed that day which actually arrives (random yield). ``stock_adjustment
    [row, day]`` is a change of the stock on hand at the start of that day that
    is neither a receipt nor a sale: scrap, theft, a count correction. Stock
    never goes below zero.
    """

    demand: FloatArray
    lead_time: IntArray
    start_date: dt.date
    warmup_days: int
    n_items: int
    n_scenarios: int
    initial: FloatArray | None = None
    name: str = "custom"
    yield_factor: FloatArray | None = None
    stock_adjustment: FloatArray | None = None
    _forecast: tuple[tuple[ItemProfile, ...], Forecast] | None = field(
        default=None, repr=False, compare=False
    )

    def __post_init__(self) -> None:
        rows = self.n_items * self.n_scenarios
        if self.demand.shape != self.lead_time.shape or self.demand.shape[0] != rows:
            raise ValueError(
                f"streams need {rows} rows of demand and lead time, got "
                f"{self.demand.shape} and {self.lead_time.shape}"
            )
        if not 0 <= self.warmup_days < self.n_days:
            raise ValueError("warmup_days must leave at least one measured day")
        if self.lead_time.size and int(self.lead_time.min()) < 0:
            raise ValueError("lead times cannot be negative")
        for name, extra in (
            ("yield_factor", self.yield_factor),
            ("stock_adjustment", self.stock_adjustment),
        ):
            if extra is not None and extra.shape != self.demand.shape:
                raise ValueError(f"{name} must have the shape of demand, got {extra.shape}")

    @property
    def n_days(self) -> int:
        return int(self.demand.shape[1])

    @property
    def measured_days(self) -> int:
        return self.n_days - self.warmup_days

    def forecast(self, profiles: tuple[ItemProfile, ...]) -> Forecast:
        """Demand over the protection interval for these items and the simulated days.

        Computed once and kept: tuning runs the same items on the same streams
        many times.
        """
        if self._forecast is None or self._forecast[0] is not profiles:
            self._forecast = (
                profiles,
                protection_interval_forecast(profiles, self.start_date, self.n_days),
            )
        return self._forecast[1]


@dataclass(frozen=True)
class ScenarioSet:
    """A named recipe for streams sampled from fitted models.

    The same set, asked for the same item, always returns the same scenarios.
    Sets with different names never share a stream. ``version`` lets a test set
    be replaced deliberately: bump it and every stream changes.
    """

    name: str
    seed: int
    n_scenarios: int
    horizon_days: int = 365
    warmup_days: int | None = None
    start_date: dt.date = dt.date(2025, 1, 1)
    version: int = 1

    def __post_init__(self) -> None:
        if self.seed < 0 or self.n_scenarios < 1 or self.horizon_days < 1:
            raise ValueError("seed cannot be negative; scenarios and horizon must be at least 1")

    def _generator(self, profile: ItemProfile, scenario: int) -> np.random.Generator:
        key = (
            *_words(f"{self.name}/v{self.version}"),
            *_words(f"{profile.item_id}\x00{profile.location_id}"),
            scenario,
        )
        return np.random.default_rng(np.random.SeedSequence(self.seed, spawn_key=key))

    def sample(self, profiles: Sequence[ItemProfile]) -> Streams:
        """Sample the streams of these items: ``n_scenarios`` rows per item."""
        warmup = default_warmup_days(profiles) if self.warmup_days is None else self.warmup_days
        days = warmup + self.horizon_days
        calendar = Calendar.from_start(self.start_date - dt.timedelta(days=warmup), days)
        rows = len(profiles) * self.n_scenarios
        demand = np.empty((rows, days))
        lead_time = np.empty((rows, days), dtype=np.int64)
        initial = np.empty((rows, 3))
        random_yield = any(profile.has_random_yield for profile in profiles)
        yield_factor = np.ones((rows, days)) if random_yield else None
        row = 0
        for profile in profiles:
            arrival = np.cumsum(np.asarray(profile.lead_time_pmf))
            for scenario in range(self.n_scenarios):
                rng = self._generator(profile, scenario)
                initial[row] = rng.random(3)
                demand[row] = profile.demand.sample(rng, calendar)
                draws = np.searchsorted(arrival, rng.random(days), side="right")
                lead_time[row] = np.minimum(draws, arrival.size - 1)
                if yield_factor is not None and profile.has_random_yield:
                    # Drawn last, so adding a yield to an item changes none of its other draws.
                    shares = np.cumsum(np.asarray(profile.yield_pmf))
                    picks = np.searchsorted(shares, rng.random(days), side="right")
                    values = np.asarray(profile.yield_values, dtype=np.float64)
                    yield_factor[row] = values[np.minimum(picks, values.size - 1)]
                row += 1
        return Streams(
            demand=demand,
            lead_time=lead_time,
            start_date=calendar.start,
            warmup_days=warmup,
            n_items=len(profiles),
            n_scenarios=self.n_scenarios,
            initial=initial,
            name=self.name,
            yield_factor=yield_factor,
        )


def replay_streams(
    demand: FloatArray,
    lead_time: IntArray,
    start_date: dt.date,
    *,
    warmup_days: int = 0,
    name: str = "history",
) -> Streams:
    """Streams that replay a recorded history: one row per item, one scenario.

    ``demand[item, day]`` and ``lead_time[item, day]`` are the recorded values.
    History replay discards no warm-up by default, because the caller starts
    the simulation from the recorded initial state.
    """
    return Streams(
        demand=np.asarray(demand, dtype=np.float64),
        lead_time=np.asarray(lead_time, dtype=np.int64),
        start_date=start_date,
        warmup_days=warmup_days,
        n_items=int(demand.shape[0]),
        n_scenarios=1,
        name=name,
    )
