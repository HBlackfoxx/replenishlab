"""The training distribution: a randomized family of items (simulator specification, 7).

One policy is trained across a wide family of items, so that a new company's
items fall inside it and can be served without retraining. The same ranges
then answer a second question (FR-CAL-07): is a given item inside what the
policy was trained on? An item outside is flagged and should be served by a
tuned classical policy instead.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Annotated, Literal

import numpy as np
from pydantic import AfterValidator, BaseModel, ConfigDict, Field
from scipy import stats

from replenishlab.learn.features import average_demand_interval
from replenishlab.sim import (
    BulkDemand,
    DemandModel,
    HurdleDemand,
    ItemProfile,
    NegativeBinomialDemand,
    ScaledDemand,
    Seasonality,
    ordinary_demand,
)


def _ordered(value: tuple[float, float]) -> tuple[float, float]:
    if value[0] > value[1]:
        raise ValueError(f"range [{value[0]}, {value[1]}] has its low end above its high end")
    return value


Interval = Annotated[tuple[float, float], AfterValidator(_ordered)]

HURDLE_FROM_ADI = 1.25
"""Above this average demand interval a sampled item is a hurdle model."""

ROUNDING_SPREAD_DAYS = 0.75
"""A lead-time spread up to this many days can come from rounding to whole days alone."""

RANGE_SLACK = 0.05
"""An estimated parameter may lie this far (relative) outside a range and still count as inside."""


def lead_time_distribution(mean: float, cv: float) -> tuple[float, ...]:
    """Probabilities of a lead time of 0, 1, 2, ... days: a rounded gamma distribution.

    ``mean`` is in days and ``cv`` the coefficient of variation (standard
    deviation over mean). With no variation the lead time is the mean rounded.
    """
    if mean <= 0 or cv <= 0:
        days = max(math.floor(mean + 0.5), 0)
        return (*([0.0] * days), 1.0)
    shape = 1.0 / (cv * cv)
    scale = mean / shape
    longest = math.ceil(mean * (1.0 + 5.0 * cv)) + 1
    edges = np.arange(longest + 1) - 0.5
    edges[0] = 0.0
    cumulative = stats.gamma.cdf(edges, shape, scale=scale)
    pmf = np.diff(np.concatenate((cumulative, [1.0])))
    pmf = np.maximum(pmf, 0.0)
    return tuple(float(p) for p in pmf / pmf.sum())


def dispersion_ratio(profile: ItemProfile) -> float:
    """Variance over mean of the count behind an item's demand.

    For a count model, of a day's demand. For a hurdle model, of the size of a
    sale beyond its first unit, which is the part the family draws this ratio
    for; how often a sale occurs is covered by the ADI.
    """
    model = ordinary_demand(profile.demand)
    if isinstance(model, ScaledDemand):
        model = model.counts
    if isinstance(model, HurdleDemand):
        extra = model.size_mean - 1.0
        return model.size_variance / extra if extra > 1e-9 else 1.0
    return model.base_variance / model.base_mean if model.base_mean > 0 else math.inf


@dataclass(frozen=True)
class RangeCheck:
    """Whether one item lies inside a family, and the parameters that put it outside."""

    item_id: str
    location_id: str
    in_range: bool
    outside: tuple[str, ...]

    def as_dict(self) -> dict[str, object]:
        return {
            "item_id": self.item_id,
            "location_id": self.location_id,
            "in_training_range": self.in_range,
            "outside": list(self.outside),
        }


class ItemFamily(BaseModel):
    """Ranges from which training items are drawn. Costs are relative to the holding cost.

    ``constrained`` selects the separate family of items with a fixed order
    cost or a minimum order quantity: they use the ordering gate, their
    gradients behave differently, and their results are reported separately.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    mean_daily_demand: Interval = (0.02, 500.0)
    variance_to_mean: Interval = (1.0, 20.0)
    adi: Interval = (1.0, 15.0)
    seasonal_amplitude: Interval = (0.0, 0.6)
    lead_time_mean: Interval = (0.0, 45.0)
    lead_time_cv: Interval = (0.0, 0.6)
    shortage_to_holding: Interval = (5.0, 5000.0)
    constrained: bool = False
    fixed_cost_ratio: Interval = (0.0, 500.0)
    moq_days: Interval = (0.0, 30.0)
    pack_days: Interval = (0.0, 5.0)
    review_periods: tuple[int, ...] = (1, 7, 14)
    shortage_modes: tuple[Literal["lost_sales", "backlog"], ...] = ("lost_sales", "backlog")
    integer_units: bool = True
    constraint_share: float = Field(default=0.5, ge=0.0, le=1.0)

    def sample(self, rng: np.random.Generator, count: int, prefix: str = "F") -> list[ItemProfile]:
        """Draw ``count`` items. Wide ranges are sampled on a log scale."""

        def log_uniform(interval: tuple[float, float]) -> float:
            low, high = max(interval[0], 1e-6), max(interval[1], 1e-6)
            return float(math.exp(rng.uniform(math.log(low), math.log(high))))

        profiles: list[ItemProfile] = []
        for index in range(count):
            mean = log_uniform(self.mean_daily_demand)
            ratio = log_uniform(self.variance_to_mean)
            adi = log_uniform(self.adi)
            amplitude = rng.uniform(*self.seasonal_amplitude, size=2)
            week = rng.uniform(-1.0, 1.0, 7)
            year = np.cos(2 * np.pi * (np.arange(12) - rng.uniform(0, 12)) / 12)
            season = Seasonality(
                tuple(float(f) for f in 1.0 + amplitude[0] * (week - week.mean())),
                tuple(float(f) for f in 1.0 + amplitude[1] * (year - year.mean())),
            )
            demand: DemandModel
            if adi > HURDLE_FROM_ADI:
                occurrence = min(1.0 / adi, 1.0)
                size = max(mean / occurrence, 1.0)
                occurrence = min(mean / size, 1.0)
                extra = size - 1.0
                dispersion = extra / (ratio - 1.0) if ratio > 1.0 + 1e-9 and extra > 0 else math.inf
                demand = HurdleDemand(occurrence, size, dispersion, season)
            else:
                dispersion = mean / (ratio - 1.0) if ratio > 1.0 + 1e-9 else math.inf
                demand = NegativeBinomialDemand(mean, dispersion, season)
            base = max(demand.base_mean, 1e-9)

            pack = 1.0
            moq, fixed = 0.0, 0.0
            if rng.random() < self.constraint_share:
                pack = max(1.0, math.floor(rng.uniform(*self.pack_days) * base + 0.5))
            if self.constrained:
                if rng.random() < self.constraint_share:
                    fixed = log_uniform(
                        (max(self.fixed_cost_ratio[0], 1.0), self.fixed_cost_ratio[1])
                    )
                    fixed *= base  # holding cost is one per unit per day
                if fixed == 0.0 or rng.random() < self.constraint_share:
                    days = rng.uniform(max(self.moq_days[0], 1.0), self.moq_days[1])
                    moq = pack * max(1.0, math.ceil(days * base / pack))
            profiles.append(
                ItemProfile(
                    item_id=f"{prefix}{index:06d}",
                    demand=demand,
                    lead_time_pmf=lead_time_distribution(
                        float(rng.uniform(*self.lead_time_mean)),
                        float(rng.uniform(*self.lead_time_cv)),
                    ),
                    holding_cost=1.0,
                    shortage_cost=log_uniform(self.shortage_to_holding),
                    fixed_order_cost=fixed,
                    shortage_mode=self.shortage_modes[int(rng.integers(len(self.shortage_modes)))],
                    pack_size=pack,
                    moq=moq,
                    integer_units=self.integer_units,
                    review_period_days=int(
                        self.review_periods[int(rng.integers(len(self.review_periods)))]
                    ),
                )
            )
        return profiles

    def check(self, profile: ItemProfile) -> RangeCheck:
        """Say whether an item lies inside the family, and if not, on which parameters."""
        mean = profile.mean_daily_demand
        holding = profile.holding_cost
        factors = (*profile.demand.seasonality.weekday, *profile.demand.seasonality.month)
        amplitude = max(abs(factor - 1.0) for factor in factors)
        lead = profile.lead_time_mean
        figures: list[tuple[str, float, tuple[float, float]]] = [
            ("mean_daily_demand", mean, self.mean_daily_demand),
            # A model that varies less than a Poisson count is harmless.
            ("variance_to_mean", dispersion_ratio(profile), (0.0, self.variance_to_mean[1])),
            # An item selling less than one unit every `adi` days cannot sell more often
            # than its mean allows: the family itself reaches an ADI of one over its
            # lowest mean demand.
            (
                "adi",
                average_demand_interval(profile),
                (0.0, max(self.adi[1], 1.0 / max(self.mean_daily_demand[0], 1e-9))),
            ),
            # Twice the sampled amplitude: sampled patterns reach that far from one.
            ("seasonal_amplitude", amplitude, (0.0, 2.0 * self.seasonal_amplitude[1])),
            ("lead_time_mean", lead, self.lead_time_mean),
            # Rounding to whole days alone gives a short lead time a spread of up to
            # three quarters of a day, whatever its coefficient of variation.
            (
                "lead_time_cv",
                profile.lead_time_std / lead
                if lead > 0 and profile.lead_time_std > ROUNDING_SPREAD_DAYS
                else 0.0,
                (0.0, self.lead_time_cv[1]),
            ),
            (
                "shortage_to_holding",
                profile.shortage_cost / holding if holding > 0 else math.inf,
                self.shortage_to_holding,
            ),
            (
                "pack_days",
                profile.pack_size / mean if mean > 0 else math.inf,
                (0.0, max(self.pack_days[1], 1.0 / max(mean, 1e-9))),
            ),
        ]
        if self.constrained:
            fixed = profile.fixed_order_cost / (holding * mean) if holding * mean > 0 else math.inf
            figures.append(("fixed_cost_ratio", fixed, (0.0, self.fixed_cost_ratio[1])))
            # A minimum of one pack is always inside: for a very slow item even a single
            # unit is many days of demand.
            beyond_one_pack = max(profile.moq - profile.pack_size, 0.0)
            figures.append(
                ("moq_days", beyond_one_pack / mean if mean > 0 else 0.0, (0.0, self.moq_days[1]))
            )
        outside = [
            name
            for name, value, (low, high) in figures
            if not low * (1.0 - RANGE_SLACK) - 1e-12 <= value <= high * (1.0 + RANGE_SLACK) + 1e-12
        ]
        if not self.constrained and (profile.fixed_order_cost > 0 or profile.moq > 0):
            outside.append("fixed cost or minimum order quantity (the family has neither)")
        if profile.review_period_days not in self.review_periods:
            outside.append("review_period_days")
        if profile.shortage_mode not in self.shortage_modes:
            outside.append("shortage_mode")
        if profile.integer_units != self.integer_units:
            outside.append("integer_units")
        if isinstance(profile.demand, BulkDemand):
            outside.append("occasional large orders (the family has none)")
        return RangeCheck(profile.item_id, profile.location_id, not outside, tuple(outside))


def check_training_range(profiles: Sequence[ItemProfile], family: ItemFamily) -> list[RangeCheck]:
    """The range check of every item (FR-CAL-07)."""
    return [family.check(profile) for profile in profiles]
