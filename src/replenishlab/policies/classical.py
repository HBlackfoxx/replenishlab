"""Classical replenishment rules C1 to C6 (policies specification, section 2).

These are the rules a learned policy has to beat. Each proposes a raw
quantity from the inventory position (stock on hand, plus stock on order,
minus backlog); the constraint layer then makes it feasible.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import ClassVar, Self

import numpy as np
import numpy.typing as npt

from replenishlab.policies.base import FloatArray, TunablePolicy, TuningSpace, per_item
from replenishlab.sim import ItemBatch, ItemProfile, Observation, safety_factor


def _column(profiles: Sequence[ItemProfile], attribute: str) -> FloatArray:
    return np.asarray([getattr(profile, attribute) for profile in profiles], dtype=np.float64)


class _Scales:
    """Per-item quantities the search bounds are built from."""

    def __init__(self, profiles: Sequence[ItemProfile]) -> None:
        self.integer = np.asarray([profile.integer_units for profile in profiles], dtype=np.bool_)
        self.mean = _column(profiles, "protection_interval_mean")
        self.std = _column(profiles, "protection_interval_std")
        self.daily = _column(profiles, "mean_daily_demand")
        self.review = _column(profiles, "review_period_days")
        self.pack = _column(profiles, "pack_size")
        self.moq = _column(profiles, "moq")
        holding = _column(profiles, "holding_cost")
        fixed = _column(profiles, "fixed_order_cost")
        # Economic order quantity: the batch size that balances ordering and holding cost.
        self.eoq = np.sqrt(
            np.divide(2 * fixed * self.daily, holding, out=np.zeros_like(fixed), where=holding > 0)
        )
        self.unit = np.where(self.integer, 1.0, 0.01 * np.maximum(self.daily, 1e-9))
        self.newsvendor = np.maximum(
            self.mean + safety_factor(_column(profiles, "critical_ratio")) * self.std, 0.0
        )
        # A level above which more stock cannot plausibly pay.
        self.ceiling = self.mean + 8 * self.std + np.maximum(self.moq, self.pack) + self.eoq + 1
        self.batch = np.maximum.reduce([self.eoq, self.daily * self.review, self.moq, self.pack])

    def space(
        self, lower: list[FloatArray], upper: list[FloatArray], start: list[FloatArray]
    ) -> TuningSpace:
        low = np.column_stack(lower)
        high = np.maximum(np.column_stack(upper), low + self.unit[:, None])
        first = np.clip(np.column_stack(start), low, high)
        return TuningSpace(lower=low, upper=high, start=first, integer=self.integer)


class BaseStock(TunablePolicy):
    """C1. Every review, order up to ``level`` (also called order-up-to).

    Optimal with backlog and a constant lead time. Weak under lost sales with
    long lead times, where it over-orders after a stockout.
    """

    name: ClassVar[str] = "base_stock"
    parameter_names: ClassVar[tuple[str, ...]] = ("level",)

    def __init__(self, level: npt.ArrayLike) -> None:
        self.level = per_item(level)

    def _prepare(self, batch: ItemBatch) -> None:
        self._level = batch.expand(self.level)

    def act(self, observation: Observation) -> FloatArray:
        return self._level - observation.position

    @classmethod
    def from_theta(cls, theta: FloatArray) -> Self:
        return cls(theta[:, 0])

    def theta(self) -> FloatArray:
        return self.level[:, None]

    @classmethod
    def tuning_space(cls, profiles: Sequence[ItemProfile]) -> TuningSpace:
        s = _Scales(profiles)
        return s.space([np.zeros_like(s.mean)], [s.ceiling], [s.newsvendor])


class MinMax(TunablePolicy):
    """C2. The (s,S) rule: at or below ``reorder_point``, order up to ``order_up_to``.

    Optimal with a fixed order cost under classical assumptions; what most
    ERPs offer as min/max. Searched as (reorder point, gap), the gap being
    ``order_up_to - reorder_point``.
    """

    name: ClassVar[str] = "min_max"
    parameter_names: ClassVar[tuple[str, ...]] = ("reorder_point", "order_up_to")

    def __init__(self, reorder_point: npt.ArrayLike, order_up_to: npt.ArrayLike) -> None:
        self.reorder_point = per_item(reorder_point)
        self.order_up_to = per_item(order_up_to)

    def _prepare(self, batch: ItemBatch) -> None:
        self._reorder_point = batch.expand(self.reorder_point)
        self._order_up_to = batch.expand(self.order_up_to)

    def act(self, observation: Observation) -> FloatArray:
        position = observation.position
        return np.where(position <= self._reorder_point, self._order_up_to - position, 0.0)

    @classmethod
    def from_theta(cls, theta: FloatArray) -> Self:
        return cls(theta[:, 0], theta[:, 0] + np.maximum(theta[:, 1], 0.0))

    def theta(self) -> FloatArray:
        return np.column_stack([self.reorder_point, self.order_up_to - self.reorder_point])

    @classmethod
    def tuning_space(cls, profiles: Sequence[ItemProfile]) -> TuningSpace:
        s = _Scales(profiles)
        return s.space(
            [np.zeros_like(s.mean), s.unit],
            [s.ceiling, 4 * s.batch],
            [s.newsvendor, s.batch],
        )


class ReorderPointFixedQty(TunablePolicy):
    """C3. The (s,Q) rule: at or below ``reorder_point``, order ``quantity``."""

    name: ClassVar[str] = "reorder_point_fixed_qty"
    parameter_names: ClassVar[tuple[str, ...]] = ("reorder_point", "quantity")

    def __init__(self, reorder_point: npt.ArrayLike, quantity: npt.ArrayLike) -> None:
        self.reorder_point = per_item(reorder_point)
        self.quantity = per_item(quantity)

    def _prepare(self, batch: ItemBatch) -> None:
        self._reorder_point = batch.expand(self.reorder_point)
        self._quantity = batch.expand(self.quantity)

    def act(self, observation: Observation) -> FloatArray:
        return np.where(observation.position <= self._reorder_point, self._quantity, 0.0)

    @classmethod
    def from_theta(cls, theta: FloatArray) -> Self:
        return cls(theta[:, 0], np.maximum(theta[:, 1], 0.0))

    def theta(self) -> FloatArray:
        return np.column_stack([self.reorder_point, self.quantity])

    @classmethod
    def tuning_space(cls, profiles: Sequence[ItemProfile]) -> TuningSpace:
        s = _Scales(profiles)
        return s.space(
            [np.zeros_like(s.mean), s.unit],
            [s.ceiling, 4 * s.batch],
            [s.newsvendor, s.batch],
        )


class Newsvendor(TunablePolicy):
    """C4. Order up to μ_PI + z·σ_PI, the level following the demand forecast day by day.

    Without an argument, z is the normal quantile of the critical ratio
    p/(p+h): the analytic newsvendor rule, which needs no tuning and is the
    starting point of the learned policy. With ``safety_factor`` given, z is
    that value, which lets it be tuned like any other parameter.
    """

    name: ClassVar[str] = "newsvendor"
    parameter_names: ClassVar[tuple[str, ...]] = ("safety_factor",)

    def __init__(self, safety_factor: npt.ArrayLike | None = None) -> None:
        self.safety_factor = None if safety_factor is None else per_item(safety_factor)

    def _prepare(self, batch: ItemBatch) -> None:
        if self.safety_factor is None:
            self._z = safety_factor(batch.critical_ratio)
        else:
            self._z = batch.expand(self.safety_factor)

    def act(self, observation: Observation) -> FloatArray:
        level = np.maximum(observation.mu_pi + self._z * observation.sigma_pi, 0.0)
        return level - observation.position

    @classmethod
    def from_theta(cls, theta: FloatArray) -> Self:
        return cls(theta[:, 0])

    def theta(self) -> FloatArray:
        if self.safety_factor is None:
            raise ValueError("the analytic newsvendor has no free parameter")
        return self.safety_factor[:, None]

    @classmethod
    def tuning_space(cls, profiles: Sequence[ItemProfile]) -> TuningSpace:
        z = safety_factor(_column(profiles, "critical_ratio"))
        return TuningSpace(
            lower=np.full((len(profiles), 1), -3.0),
            upper=np.full((len(profiles), 1), 10.0),
            start=np.clip(z, -3.0, 10.0)[:, None],
            integer=np.zeros(len(profiles), dtype=np.bool_),
        )


class CappedBaseStock(TunablePolicy):
    """C5. Base-stock, but never order more than ``cap`` at once.

    Strong under lost sales with long lead times: after a stockout the plain
    rule tries to replace demand that was lost and will never be served.
    """

    name: ClassVar[str] = "capped_base_stock"
    parameter_names: ClassVar[tuple[str, ...]] = ("level", "cap")

    def __init__(self, level: npt.ArrayLike, cap: npt.ArrayLike) -> None:
        self.level = per_item(level)
        self.cap = per_item(cap)

    def _prepare(self, batch: ItemBatch) -> None:
        self._level = batch.expand(self.level)
        self._cap = batch.expand(self.cap)

    def act(self, observation: Observation) -> FloatArray:
        return np.minimum(self._level - observation.position, self._cap)

    @classmethod
    def from_theta(cls, theta: FloatArray) -> Self:
        return cls(theta[:, 0], np.maximum(theta[:, 1], 0.0))

    def theta(self) -> FloatArray:
        return np.column_stack([self.level, self.cap])

    @classmethod
    def tuning_space(cls, profiles: Sequence[ItemProfile]) -> TuningSpace:
        s = _Scales(profiles)
        smallest = np.maximum.reduce([s.pack, s.moq, 0.25 * s.daily * s.review, s.unit])
        typical = np.maximum(2 * s.daily * s.review, smallest)
        return s.space(
            [np.zeros_like(s.mean), smallest],
            [s.ceiling, s.ceiling],
            [s.newsvendor, typical],
        )


class ConstantOrder(TunablePolicy):
    """C6. Order the same ``quantity`` at every review, whatever the stock.

    Looks naive, yet it is asymptotically optimal for lost sales as the lead
    time grows, which makes it a useful reference.
    """

    name: ClassVar[str] = "constant_order"
    parameter_names: ClassVar[tuple[str, ...]] = ("quantity",)

    def __init__(self, quantity: npt.ArrayLike) -> None:
        self.quantity = per_item(quantity)

    def _prepare(self, batch: ItemBatch) -> None:
        self._quantity = batch.expand(self.quantity)

    def act(self, observation: Observation) -> FloatArray:
        return self._quantity

    @classmethod
    def from_theta(cls, theta: FloatArray) -> Self:
        return cls(theta[:, 0])

    def theta(self) -> FloatArray:
        return self.quantity[:, None]

    @classmethod
    def tuning_space(cls, profiles: Sequence[ItemProfile]) -> TuningSpace:
        s = _Scales(profiles)
        typical = s.daily * s.review
        return s.space([np.zeros_like(s.mean)], [3 * typical + s.moq + s.pack], [typical])
