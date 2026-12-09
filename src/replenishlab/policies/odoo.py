"""Odoo's own replenishment logic as baselines C9 and C10 (FR-POL-10).

"Better than what Odoo already suggests" is the comparison an Odoo user asks
for, so the rules below follow the Odoo 20.0 source as read on 9 December
2026 (files ``stock/models/stock_orderpoint.py``,
``stock/wizard/stock_replenishment_info.py`` and
``purchase_stock/models/product.py``), not a textbook version of them.

What the simulator cannot represent is left out and stated here: Odoo's
forecast also subtracts confirmed outgoing deliveries dated in the future and
adds draft requests for quotation. In the simulator demand is served or lost
the day it occurs and every order is placed at once, so neither exists.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import ClassVar, Self

import numpy as np
import numpy.typing as npt

from replenishlab.policies.base import FloatArray, TunablePolicy, TuningSpace, per_item
from replenishlab.sim import ItemBatch, ItemProfile, Observation

DAYS_PER_MONTH = 365.25 / 12
"""Odoo's own constant for turning a monthly demand into a daily one."""

DEFAULT_HORIZON_DAYS = 365
"""Odoo's default "Replenishment Horizon" (``res.company.horizon_days``)."""


def _round_half_up(values: FloatArray) -> FloatArray:
    return np.floor(values + 0.5)


class OdooReorderingRule(TunablePolicy):
    """C9. An Odoo reordering rule (min/max), as Odoo 20 computes the quantity to order.

    - Forecast = stock on hand, minus backlog, plus receipts due within the
      lead time plus the horizon days. With Odoo's default horizon of 365 days
      that is every open receipt.
    - An order is suggested when the forecast is **strictly below** the
      minimum; a forecast equal to the minimum does not trigger.
    - Quantity = max(min, max) - forecast, **rounded up** to the order multiple.
    - The vendor's minimum quantity is not applied by Odoo. In the simulator
      the constraint layer still enforces it, as it does for every policy.

    Give ``min_qty`` and ``max_qty`` for a rule with fixed levels. Leave them
    out to let the levels follow Odoo's own suggestion, recomputed every
    ``suggest_every_days`` from recent sales:

        min = round(daily demand x coverage days)
        max = round(min + daily demand x frequency days)

    where daily demand is the average of the last ``based_on_days`` days times
    ``factor_percent``. Odoo leaves the coverage and the frequency to the
    user and uses no lead time in the formula. The defaults here are the
    smallest coverage Odoo displays as sufficient (one day more than the lead
    time plus the review period) and an order every 7 days. Both can be tuned
    by simulation, in whole days as in Odoo, which gives "Odoo's suggestion at
    its best settings".
    """

    name: ClassVar[str] = "odoo_reordering_rule"
    parameter_names: ClassVar[tuple[str, ...]] = ("coverage_days", "frequency_days")

    def __init__(
        self,
        min_qty: npt.ArrayLike | None = None,
        max_qty: npt.ArrayLike | None = None,
        *,
        horizon_days: int = DEFAULT_HORIZON_DAYS,
        based_on_days: int = 30,
        factor_percent: float = 100.0,
        coverage_days: npt.ArrayLike | None = None,
        frequency_days: npt.ArrayLike = 7.0,
        suggest_every_days: int = 30,
    ) -> None:
        if (min_qty is None) != (max_qty is None):
            raise ValueError("give both min_qty and max_qty, or neither")
        self.min_qty = None if min_qty is None else per_item(min_qty)
        self.max_qty = None if max_qty is None else per_item(max_qty)
        self.horizon_days = horizon_days
        self.based_on_days = based_on_days
        self.factor_percent = factor_percent
        self.coverage_days = None if coverage_days is None else per_item(coverage_days)
        self.frequency_days = per_item(frequency_days)
        self.suggest_every_days = suggest_every_days
        self.history_days = based_on_days if min_qty is None else 0

    @property
    def suggests_levels(self) -> bool:
        return self.min_qty is None

    def _prepare(self, batch: ItemBatch) -> None:
        self._window = np.ceil(batch.lead_time_mean).astype(np.int64) + self.horizon_days
        if self.min_qty is not None and self.max_qty is not None:
            self._min = batch.expand(self.min_qty)
            self._max = batch.expand(self.max_qty)
            return
        if self.coverage_days is None:
            self._coverage = np.ceil(batch.lead_time_mean) + batch.review_period + 1.0
        else:
            self._coverage = batch.expand(self.coverage_days)
        self._frequency = batch.expand(self.frequency_days)
        # Before any sales are seen, the fitted mean demand stands in for the history.
        self._suggest(batch.mean_daily_demand)

    def _suggest(self, daily_demand: FloatArray) -> None:
        demand = daily_demand * self.factor_percent / 100.0
        self._min = _round_half_up(demand * self._coverage)
        self._max = _round_half_up(self._min + demand * self._frequency)

    def act(self, observation: Observation) -> FloatArray:
        if (
            self.suggests_levels
            and observation.day >= self.based_on_days
            and (observation.day % self.suggest_every_days == 0)
        ):
            self._suggest(observation.mean_sales(self.based_on_days))
        forecast = (
            observation.on_hand - observation.backlog + observation.arriving_within(self._window)
        )
        wanted = np.maximum(self._min, self._max) - forecast
        pack = observation.batch.pack_size
        wanted = pack * np.ceil(wanted / pack - 1e-9)
        return np.where(forecast < self._min, wanted, 0.0)

    @classmethod
    def from_theta(cls, theta: FloatArray) -> Self:
        return cls(coverage_days=theta[:, 0], frequency_days=np.maximum(theta[:, 1], 0.0))

    def theta(self) -> FloatArray:
        if self.coverage_days is None:
            raise ValueError("coverage_days is at its default; give it to read the search vector")
        return np.column_stack([self.coverage_days, self.frequency_days])

    @classmethod
    def tuning_space(cls, profiles: Sequence[ItemProfile]) -> TuningSpace:
        default = np.asarray(
            [
                math.ceil(profile.lead_time_mean) + profile.review_period_days + 1.0
                for profile in profiles
            ]
        )
        zeros = np.zeros(len(profiles))
        return TuningSpace(
            lower=np.column_stack([zeros, zeros]),
            upper=np.column_stack([2 * default + 14, zeros + 30]),
            start=np.column_stack([default, zeros + 7]),
            integer=np.ones(len(profiles), dtype=np.bool_),
        )


class OdooPurchaseSuggestion(TunablePolicy):
    """C10. The "Suggest" quantity of an Odoo 20 purchase order.

        quantity = daily demand x days x percent / 100 - (on hand + incoming)

    rounded up to a whole unit and never negative. Daily demand is the sales
    of the last ``based_on_days`` days turned into a monthly figure the way
    Odoo does and divided by 30.4375, so the default 30-day period divides by
    30.4375, not by 30. "Incoming" counts receipts due within ``days``.

    Odoo's default is 7 days. A rule that looks 7 days ahead when the supplier
    needs longer orders again and again for the same need, so by default
    ``days`` here is each item's protection interval (lead time plus review
    period), rounded up: the setting a user who knows the lead time would choose.

    At 100 percent the rule holds no safety stock, and under lost sales it
    feeds on itself: a stockout lowers recorded sales, which lowers the next
    suggestion. ``percent`` can be tuned by simulation to give the rule its
    best setting.
    """

    name: ClassVar[str] = "odoo_purchase_suggestion"
    parameter_names: ClassVar[tuple[str, ...]] = ("percent",)

    def __init__(
        self,
        *,
        based_on_days: int = 30,
        days: npt.ArrayLike | None = None,
        percent: npt.ArrayLike = 100.0,
    ) -> None:
        if based_on_days < 1:
            raise ValueError("based_on_days must be at least 1")
        self.based_on_days = based_on_days
        self.days = None if days is None else per_item(days)
        self.percent = per_item(percent)
        self.history_days = based_on_days

    def _daily_demand(self, observation: Observation) -> FloatArray:
        sold = observation.mean_sales(self.based_on_days) * self.based_on_days
        if self.based_on_days == 7:
            return sold / 7.0
        months = max(round(self.based_on_days / 30), 1)
        return sold / months / DAYS_PER_MONTH

    def _prepare(self, batch: ItemBatch) -> None:
        if self.days is None:
            self._days = np.ceil(batch.lead_time_mean + batch.review_period)
        else:
            self._days = batch.expand(self.days)
        self._percent = batch.expand(self.percent)

    def act(self, observation: Observation) -> FloatArray:
        if observation.day < self.based_on_days:
            # No full history yet: use the fitted mean so the first weeks are not starved.
            daily = observation.batch.mean_daily_demand
        else:
            daily = self._daily_demand(observation)
        available = np.maximum(observation.on_hand, 0.0) + np.maximum(
            observation.arriving_within(self._days), 0.0
        )
        wanted = daily * self._days * self._percent / 100.0 - available
        return np.asarray(np.maximum(np.ceil(wanted - 1e-9), 0.0), dtype=np.float64)

    @classmethod
    def from_theta(cls, theta: FloatArray) -> Self:
        return cls(percent=theta[:, 0])

    def theta(self) -> FloatArray:
        return self.percent[:, None]

    @classmethod
    def tuning_space(cls, profiles: Sequence[ItemProfile]) -> TuningSpace:
        ones = np.ones((len(profiles), 1))
        return TuningSpace(
            lower=50 * ones,
            upper=400 * ones,
            start=100 * ones,
            integer=np.ones(len(profiles), dtype=np.bool_),
        )


def odoo_levels(
    profiles: Sequence[ItemProfile],
    *,
    coverage_days: float | None = None,
    frequency_days: float = 7.0,
) -> tuple[FloatArray, FloatArray]:
    """Odoo's suggested min and max for items whose daily demand is their fitted mean."""
    minimum, maximum = [], []
    for profile in profiles:
        coverage = (
            math.ceil(profile.lead_time_mean) + profile.review_period_days + 1
            if coverage_days is None
            else coverage_days
        )
        low = math.floor(profile.mean_daily_demand * coverage + 0.5)
        minimum.append(low)
        maximum.append(math.floor(low + profile.mean_daily_demand * frequency_days + 0.5))
    return np.asarray(minimum, dtype=np.float64), np.asarray(maximum, dtype=np.float64)
