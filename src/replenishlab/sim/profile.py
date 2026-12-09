"""Item profiles: everything the simulator needs to know about one item-location.

Calibration specification, section 4. A profile is produced by calibration
(milestone M3) or by the synthetic generator, and consumed by the simulator
and the policies. ``ItemBatch`` is the same information for many items and
scenarios at once, as arrays, which is the form the simulator works on.
"""

from __future__ import annotations

import datetime as dt
import math
from collections.abc import Sequence
from dataclasses import dataclass
from functools import cached_property
from typing import Literal

import numpy as np
import numpy.typing as npt
from scipy.special import ndtri

from replenishlab.schema.tables import DEFAULT_LOCATION
from replenishlab.sim.demand import Calendar, DemandModel

FloatArray = npt.NDArray[np.float64]
IntArray = npt.NDArray[np.int64]
BoolArray = npt.NDArray[np.bool_]
ShortageMode = Literal["lost_sales", "backlog"]


def constant_lead_time(days: int) -> tuple[float, ...]:
    """The lead-time distribution "always exactly ``days`` days"."""
    return (*([0.0] * days), 1.0)


@dataclass(frozen=True)
class ItemProfile:
    """Parameters of one item-location.

    ``lead_time_pmf[k]`` is the probability that an order arrives ``k`` days
    after it is placed. ``holding_cost`` (h in the specifications) is per unit
    per day. ``shortage_cost`` (p) is per unit lost under lost sales, and per
    unit per day of waiting under backlog. ``fixed_order_cost`` (K) is paid for
    each order placed. ``max_order_qty`` is infinite when there is no maximum.

    ``yield_values`` and ``yield_pmf`` give the distribution of the share of an
    order that actually arrives (random yield, FR-SIM-09); the default is
    "always everything".
    """

    item_id: str
    demand: DemandModel
    lead_time_pmf: tuple[float, ...]
    holding_cost: float
    shortage_cost: float
    fixed_order_cost: float = 0.0
    shortage_mode: ShortageMode = "lost_sales"
    pack_size: float = 1.0
    moq: float = 0.0
    max_order_qty: float = math.inf
    integer_units: bool = True
    review_period_days: int = 1
    location_id: str = DEFAULT_LOCATION
    yield_values: tuple[float, ...] = (1.0,)
    yield_pmf: tuple[float, ...] = (1.0,)

    def __post_init__(self) -> None:
        pmf = np.asarray(self.lead_time_pmf, dtype=np.float64)
        if pmf.size == 0 or pmf.min() < 0 or abs(float(pmf.sum()) - 1.0) > 1e-6:
            raise ValueError(f"{self.item_id}: lead_time_pmf must be probabilities summing to one")
        if min(self.holding_cost, self.shortage_cost, self.fixed_order_cost, self.moq) < 0:
            raise ValueError(f"{self.item_id}: costs and moq cannot be negative")
        if self.pack_size <= 0 or self.max_order_qty <= 0 or self.review_period_days < 1:
            raise ValueError(
                f"{self.item_id}: pack_size and max_order_qty must be positive, "
                "review_period_days at least 1"
            )
        shares = np.asarray(self.yield_pmf, dtype=np.float64)
        if (
            len(self.yield_values) != shares.size
            or shares.size == 0
            or shares.min() < 0
            or abs(float(shares.sum()) - 1.0) > 1e-6
            or min(self.yield_values) < 0
        ):
            raise ValueError(
                f"{self.item_id}: yield_values and yield_pmf must be non-negative shares "
                "with probabilities summing to one"
            )

    @property
    def mean_daily_demand(self) -> float:
        return self.demand.base_mean

    @property
    def std_daily_demand(self) -> float:
        return math.sqrt(self.demand.base_variance)

    @cached_property
    def lead_time_mean(self) -> float:
        pmf = np.asarray(self.lead_time_pmf)
        return float(pmf @ np.arange(pmf.size))

    @cached_property
    def lead_time_std(self) -> float:
        pmf = np.asarray(self.lead_time_pmf)
        second = float(pmf @ np.arange(pmf.size) ** 2)
        return math.sqrt(max(second - self.lead_time_mean**2, 0.0))

    @property
    def lead_time_max(self) -> int:
        return int(np.nonzero(np.asarray(self.lead_time_pmf))[0][-1])

    @property
    def has_constant_lead_time(self) -> bool:
        return int(np.count_nonzero(np.asarray(self.lead_time_pmf))) == 1

    @property
    def has_random_yield(self) -> bool:
        return self.yield_values != (1.0,)

    @property
    def yield_mean(self) -> float:
        return float(np.asarray(self.yield_values) @ np.asarray(self.yield_pmf))

    @property
    def critical_ratio(self) -> float:
        """p / (p + h): the newsvendor formula stocks up to this quantile of demand."""
        total = self.shortage_cost + self.holding_cost
        return self.shortage_cost / total if total > 0 else 0.5

    @property
    def protection_interval_days(self) -> float:
        """Mean lead time plus review period: the span an order must cover."""
        return self.lead_time_mean + self.review_period_days

    @property
    def protection_interval_mean(self) -> float:
        return self.mean_daily_demand * self.protection_interval_days

    @property
    def protection_interval_std(self) -> float:
        """Includes lead-time variability: E[L+R]·σ_d² + μ_d²·Var(L)."""
        variance = (
            self.protection_interval_days * self.demand.base_variance
            + self.mean_daily_demand**2 * self.lead_time_std**2
        )
        return math.sqrt(variance)


def safety_factor(critical_ratio: FloatArray) -> FloatArray:
    """The normal quantile z of a critical ratio, kept finite at the extremes."""
    return np.asarray(ndtri(np.clip(critical_ratio, 1e-6, 1.0 - 1e-6)), dtype=np.float64)


@dataclass(frozen=True)
class ItemBatch:
    """Many items times many scenarios, as arrays of one entry per simulated row.

    Row ``i * n_scenarios + s`` is item ``i`` in scenario ``s``.
    """

    profiles: tuple[ItemProfile, ...]
    n_scenarios: int
    item_index: IntArray
    holding_cost: FloatArray
    shortage_cost: FloatArray
    fixed_order_cost: FloatArray
    lost_sales: BoolArray
    pack_size: FloatArray
    moq: FloatArray
    max_order_qty: FloatArray
    integer_units: BoolArray
    review_period: IntArray
    mean_daily_demand: FloatArray
    std_daily_demand: FloatArray
    lead_time_mean: FloatArray
    lead_time_std: FloatArray
    critical_ratio: FloatArray

    @classmethod
    def from_profiles(cls, profiles: Sequence[ItemProfile], n_scenarios: int = 1) -> ItemBatch:
        if not profiles or n_scenarios < 1:
            raise ValueError("a batch needs at least one profile and one scenario")
        index = np.repeat(np.arange(len(profiles)), n_scenarios)

        def column(values: list[float]) -> FloatArray:
            return np.asarray(values, dtype=np.float64)[index]

        return cls(
            profiles=tuple(profiles),
            n_scenarios=n_scenarios,
            item_index=index,
            holding_cost=column([p.holding_cost for p in profiles]),
            shortage_cost=column([p.shortage_cost for p in profiles]),
            fixed_order_cost=column([p.fixed_order_cost for p in profiles]),
            lost_sales=np.asarray(
                [p.shortage_mode == "lost_sales" for p in profiles], dtype=np.bool_
            )[index],
            pack_size=column([p.pack_size for p in profiles]),
            moq=column([p.moq for p in profiles]),
            max_order_qty=column([p.max_order_qty for p in profiles]),
            integer_units=np.asarray([p.integer_units for p in profiles], dtype=np.bool_)[index],
            review_period=np.asarray([p.review_period_days for p in profiles], dtype=np.int64)[
                index
            ],
            mean_daily_demand=column([p.mean_daily_demand for p in profiles]),
            std_daily_demand=column([p.std_daily_demand for p in profiles]),
            lead_time_mean=column([p.lead_time_mean for p in profiles]),
            lead_time_std=column([p.lead_time_std for p in profiles]),
            critical_ratio=column([p.critical_ratio for p in profiles]),
        )

    @property
    def n_items(self) -> int:
        return len(self.profiles)

    @property
    def size(self) -> int:
        return len(self.item_index)

    @property
    def lead_time_max(self) -> int:
        return max(profile.lead_time_max for profile in self.profiles)

    def expand(self, per_item: npt.ArrayLike) -> FloatArray:
        """One value per item (or a single value for all) spread over the rows."""
        values = np.atleast_1d(np.asarray(per_item, dtype=np.float64))
        if values.size == 1:
            return np.full(self.size, float(values[0]))
        if values.shape != (self.n_items,):
            raise ValueError(f"expected one value per item ({self.n_items}), got {values.shape}")
        return values[self.item_index]

    def per_item(self, per_row: FloatArray) -> FloatArray:
        """Mean over scenarios of a per-row quantity: one value per item."""
        return np.asarray(per_row.reshape(self.n_items, self.n_scenarios).mean(axis=1))


@dataclass(frozen=True)
class Forecast:
    """Demand over the protection interval starting each day, per item (rows) and day."""

    mean: FloatArray
    std: FloatArray


def protection_interval_forecast(
    profiles: Sequence[ItemProfile], start: dt.date, days: int
) -> Forecast:
    """μ_PI and σ_PI for every item and day (simulator specification, section 6.1).

    μ_PI(t) is the model's expected demand from day t over the protection
    interval (mean lead time plus review period, which may be a fraction of a
    day). σ_PI² adds the variance of that demand and the effect of an uncertain
    lead time, μ² · Var(L), with μ the mean daily demand over the interval.
    """
    longest = max(profile.protection_interval_days for profile in profiles)
    calendar = Calendar.from_start(start, days + math.ceil(longest) + 1)
    mean = np.empty((len(profiles), days))
    std = np.empty((len(profiles), days))
    today = np.arange(days)
    for row, profile in enumerate(profiles):
        span = profile.protection_interval_days
        whole, part = int(span), span - int(span)
        daily_mean = profile.demand.mean(calendar)
        daily_variance = profile.demand.variance(calendar)
        total_mean = np.concatenate(([0.0], np.cumsum(daily_mean)))
        total_variance = np.concatenate(([0.0], np.cumsum(daily_variance)))
        mean[row] = total_mean[today + whole] - total_mean[today] + part * daily_mean[today + whole]
        variance = (
            total_variance[today + whole]
            - total_variance[today]
            + part * daily_variance[today + whole]
            + (mean[row] / span) ** 2 * profile.lead_time_std**2
        )
        std[row] = np.sqrt(variance)
    return Forecast(mean=mean, std=std)
