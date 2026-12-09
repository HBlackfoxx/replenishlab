"""Exact optima on small instances, and the policies that share their machinery.

Policies specification: R1 (exact optimum by dynamic programming, FR-POL-06),
C7 (myopic policies, FR-POL-03) and C11 (projected inventory level,
FR-POL-11).

**Small instance** means: whole units, demand with no seasonality, a constant
lead time, and a review every day. Then the state at a review is a short
vector of whole numbers and every quantity of interest can be tabulated.

Under **lost sales** the state is (stock on hand after today's receipt,
quantity arriving in 1 day, ..., in L - 1 days). All three policy families
are built from one operator, ``advance``: given a function of tomorrow's
state, the expected value of it today, over today's demand.

Under **backlog** the state collapses to the inventory position, a single
number, because unmet demand is served later instead of disappearing.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import ClassVar

import numpy as np
import numpy.typing as npt

from replenishlab.policies.base import FloatArray, Policy, TuningSpace, per_item
from replenishlab.sim import ItemBatch, ItemProfile, Observation

MAX_TABLE_CELLS = 150_000_000
"""Refuse to build tables larger than this (about 1.2 GB of numbers)."""


class SmallInstanceError(ValueError):
    """The item is outside what the exact methods can handle."""


def _require_small(profile: ItemProfile, shortage_mode: str) -> int:
    """Check the small-instance conditions and return the constant lead time."""
    problems = []
    if profile.shortage_mode != shortage_mode:
        problems.append(f"shortage mode is {profile.shortage_mode}, expected {shortage_mode}")
    if not profile.integer_units or profile.pack_size != int(profile.pack_size):
        problems.append("units and pack size must be whole numbers")
    if not profile.demand.seasonality.is_flat:
        problems.append("demand must have no seasonality")
    if not profile.has_constant_lead_time:
        problems.append("the lead time must be constant")
    if profile.review_period_days != 1:
        problems.append("the review period must be one day")
    if problems:
        raise SmallInstanceError(f"{profile.item_id}: " + "; ".join(problems))
    return profile.lead_time_max


def _convolve(pmf: FloatArray, times: int) -> FloatArray:
    """Distribution of the sum of ``times`` independent draws."""
    total = np.array([1.0])
    for _ in range(times):
        total = np.convolve(total, pmf)
    return total


def default_max_position(profile: ItemProfile) -> int:
    """A cap on the inventory position that an optimal policy does not reach.

    Under lost sales an optimal policy orders no more than the matching
    backlog system would, whose best level is the critical-ratio quantile of
    demand over L + 1 days. A margin is added, and room for a batch when
    there is a fixed order cost or a minimum order quantity.
    """
    lead = profile.lead_time_max
    total = np.cumsum(_convolve(profile.demand.pmf(1e-12), lead + 1))
    level = int(np.searchsorted(total, max(profile.critical_ratio, 0.5)))
    batch = 0.0
    if profile.fixed_order_cost > 0 and profile.holding_cost > 0:
        batch = math.sqrt(
            2 * profile.fixed_order_cost * profile.mean_daily_demand / profile.holding_cost
        )
    margin = max(3, math.ceil(0.1 * level))
    return level + margin + math.ceil(2 * batch) + int(profile.moq) + int(profile.pack_size) - 1


def _allowed_quantities(profile: ItemProfile, size: int) -> npt.NDArray[np.bool_]:
    """Which order quantities 0 .. size - 1 satisfy the item's hard constraints."""
    quantity = np.arange(size)
    feasible = (
        (quantity >= profile.moq)
        & (quantity <= profile.max_order_qty)
        & (quantity % int(profile.pack_size) == 0)
    )
    return np.asarray((quantity == 0) | feasible)


@dataclass(frozen=True)
class ExactSolution:
    """An optimal policy and its long-run average cost per day."""

    cost: float
    policy: Policy
    iterations: int
    max_position: int


class TablePolicy(Policy):
    """Order quantities read from one table per item, indexed by the lost-sales state."""

    name: ClassVar[str] = "table"

    def __init__(self, tables: Sequence[FloatArray], name: str | None = None) -> None:
        self.tables = list(tables)
        if name is not None:
            self.name = name  # type: ignore[misc]

    def _lookup(self, observation: Observation) -> FloatArray:
        batch = observation.batch
        if batch.n_items != len(self.tables):
            raise ValueError(f"{len(self.tables)} tables for {batch.n_items} items")
        values = np.empty(batch.size)
        for index, table in enumerate(self.tables):
            rows = slice(index * batch.n_scenarios, (index + 1) * batch.n_scenarios)
            top = table.shape[0] - 1
            state = [observation.on_hand[rows]]
            state += [observation.arriving_in(days)[rows] for days in range(1, table.ndim)]
            cell = tuple(np.clip(np.rint(part), 0, top).astype(np.int64) for part in state)
            values[rows] = table[cell]
        return values

    def act(self, observation: Observation) -> FloatArray:
        return self._lookup(observation)

    def subset(self, index: npt.NDArray[np.int64]) -> TablePolicy:
        return TablePolicy([self.tables[int(item)] for item in index], self.name)


class PositionTablePolicy(Policy):
    """Order-up-to levels read from one table per item, indexed by the inventory position."""

    name: ClassVar[str] = "position_table"

    def __init__(self, tables: Sequence[FloatArray], lowest: Sequence[int]) -> None:
        self.tables = list(tables)
        self.lowest = list(lowest)

    def act(self, observation: Observation) -> FloatArray:
        batch = observation.batch
        position = observation.position
        raw = np.empty(batch.size)
        for index, (table, lowest) in enumerate(zip(self.tables, self.lowest, strict=True)):
            rows = slice(index * batch.n_scenarios, (index + 1) * batch.n_scenarios)
            cell = np.clip(np.rint(position[rows]) - lowest, 0, len(table) - 1).astype(np.int64)
            raw[rows] = table[cell] - position[rows]
        return raw

    def subset(self, index: npt.NDArray[np.int64]) -> PositionTablePolicy:
        chosen = [int(item) for item in index]
        return PositionTablePolicy(
            [self.tables[item] for item in chosen], [self.lowest[item] for item in chosen]
        )


class LostSalesGrid:
    """Tables over the lost-sales state of one small item."""

    def __init__(self, profile: ItemProfile, *, max_position: int | None = None) -> None:
        self.lead = _require_small(profile, "lost_sales")
        if self.lead < 1:
            raise SmallInstanceError(f"{profile.item_id}: the lead time must be at least one day")
        self.profile = profile
        self.top = default_max_position(profile) if max_position is None else max_position
        size = self.top + 1
        self.size = size
        self._check_size(self.lead)

        pmf = profile.demand.pmf(1e-12)
        stock, left = np.indices((size, size))
        sold = stock - left
        usable = (left >= 1) & (sold >= 0) & (sold < len(pmf))
        # leftover[x, y]: probability that y units remain when the day starts with x.
        self.leftover = np.where(usable, pmf[np.clip(sold, 0, len(pmf) - 1)], 0.0)
        self.leftover[:, 0] = 1.0 - self.leftover[:, 1:].sum(axis=1)
        self.expected_leftover: FloatArray = np.asarray(
            self.leftover @ np.arange(size), dtype=np.float64
        )
        # Expected cost of a day that starts with x units: holding on what is left,
        # shortage on what is lost. E[(D - x)+] = E[D] - x + E[(x - D)+].
        lost = profile.mean_daily_demand - np.arange(size) + self.expected_leftover
        self.day_cost = profile.holding_cost * self.expected_leftover + profile.shortage_cost * lost

        quantity = np.arange(size)
        self.allowed = _allowed_quantities(profile, size)
        self.order_cost = profile.fixed_order_cost * (quantity > 0)
        self._order_cost_allowed = np.where(self.allowed, self.order_cost, np.inf)
        # Sum of the state's entries, for states of every length up to the lead time.
        self._position = [np.zeros(()), *self._positions()]

    def _positions(self) -> list[FloatArray]:
        return [
            np.asarray(np.indices((self.size,) * dims).sum(axis=0), dtype=np.float64)
            for dims in range(1, self.lead + 1)
        ]

    def _feasible(self, position: FloatArray) -> npt.NDArray[np.bool_]:
        """Orders that keep the position within the grid and satisfy the constraints."""
        quantity = np.arange(self.size)
        # Ordering nothing is always possible, also in states beyond the cap,
        # which exist on the grid but are never reached from inside it.
        within = (position[..., None] + quantity <= self.top) | (quantity == 0)
        return np.asarray(self.allowed & within)

    def advance(self, values: FloatArray) -> FloatArray:
        """Expected value today of a function of tomorrow's state.

        ``values[u, ...]`` is a function of tomorrow's stock after receipt
        ``u``. The result ``[x, a, ...]`` is its expectation when today starts
        with ``x`` units and ``a`` units arrive tomorrow: u = (x - demand)+ + a.
        """
        size = self.size
        rest = values.shape[1:]
        flat = values.reshape(size, -1)
        result = np.empty((size, size, *rest))
        rows = np.arange(size)
        for arriving in range(size):
            shifted = flat[np.minimum(rows + arriving, self.top)]
            result[:, arriving] = (self.leftover @ shifted).reshape(size, *rest)
        return result

    def _best(
        self, total: FloatArray, position: FloatArray, with_orders: bool
    ) -> tuple[FloatArray, FloatArray | None]:
        """Minimum of ``total[..., q]`` over the feasible orders q of each state.

        Orders the constraints forbid already carry an infinite cost. The rest
        must keep the position within the grid, so a state at ``position`` may
        order q = 0 .. top - position: a prefix. The minimum over a prefix is a
        running minimum read at one index, which is much cheaper than masking.
        ``total`` is overwritten.
        """
        limit = np.clip(self.top - position, 0, self.top).astype(np.int64)[..., None]
        if with_orders:
            masked = np.where(np.arange(self.size) <= limit, total, np.inf)
            return (
                np.asarray(masked.min(axis=-1), dtype=np.float64),
                np.asarray(masked.argmin(axis=-1), dtype=np.float64),
            )
        np.minimum.accumulate(total, axis=-1, out=total)
        return np.asarray(np.take_along_axis(total, limit, axis=-1)[..., 0]), None

    def _backup(
        self, values: FloatArray, with_orders: bool = False
    ) -> tuple[FloatArray, FloatArray | None]:
        """One step of dynamic programming: the best cost-to-go, and on request the order.

        Works one slice at a time so the full table over (state, order) is never held.
        """
        size, lead = self.size, self.lead
        if lead == 1:
            total = self.advance(values)
            total += self.day_cost[:, None]
            total += self._order_cost_allowed
            return self._best(total, self._position[1], with_orders)
        best = np.empty((size,) * lead)
        order = np.empty((size,) * lead) if with_orders else None
        flat = values.reshape(size, -1)
        rows = np.arange(size)
        rest = values.shape[1:]
        position = self._position[lead - 1]
        head = self.day_cost.reshape(size, *([1] * (lead - 1)))
        for arriving in range(size):
            shifted = flat[np.minimum(rows + arriving, self.top)]
            total = (self.leftover @ shifted).reshape(size, *rest)
            total += head
            total += self._order_cost_allowed
            lowest, chosen = self._best(total, position + arriving, with_orders)
            best[:, arriving] = lowest
            if order is not None and chosen is not None:
                order[:, arriving] = chosen
        return best, order

    def solve(self, *, tolerance: float = 1e-6, max_iterations: int = 50_000) -> ExactSolution:
        """The optimal policy and its average cost per day, by relative value iteration.

        Stops when the cost per day is pinned down to ``tolerance`` (relative).
        """
        values = np.zeros((self.size,) * self.lead)
        gain = 0.0
        iterations = 0
        while True:
            iterations += 1
            updated, _ = self._backup(values)
            change = updated - values
            low, high = float(change.min()), float(change.max())
            gain = 0.5 * (low + high)
            values = updated - updated.flat[0]
            if high - low <= tolerance * max(abs(gain), 1.0):
                break
            if iterations >= max_iterations:
                raise RuntimeError(
                    f"value iteration did not converge in {max_iterations} iterations"
                )
        _, order = self._backup(values, with_orders=True)
        assert order is not None
        return ExactSolution(gain, TablePolicy([order], name="optimal"), iterations, self.top)

    def _check_size(self, dimensions: int) -> None:
        if self.size**dimensions > MAX_TABLE_CELLS:
            raise SmallInstanceError(
                f"{self.profile.item_id}: a table of {self.size}^{dimensions} cells is too large; "
                "the exact methods are for small instances"
            )

    def arrival_cost(self) -> FloatArray:
        """Expected cost of the day an order arrives, by state and order quantity."""
        self._check_size(self.lead + 1)
        cost = self.day_cost
        for _ in range(self.lead):
            cost = self.advance(cost)
        return cost

    def myopic(self, periods: int = 1) -> FloatArray:
        """C7. The order minimizing expected cost over the next one or two arrival days.

        One period: the cost of the day this order arrives. Two periods: that,
        plus the best achievable cost of the following day, given that the
        next order will be chosen the same one-period way.
        """
        if periods not in (1, 2):
            raise ValueError("myopic policies look one or two periods ahead")
        feasible = self._feasible(self._position[self.lead])
        total = np.where(feasible, self.arrival_cost() + self.order_cost, np.inf)
        if periods == 2:
            total = total + self.advance(total.min(axis=-1))
        return np.asarray(total.argmin(axis=-1), dtype=np.float64)

    def projected_on_hand(self) -> FloatArray:
        """Expected stock on hand when an order placed now would arrive, before it is added."""
        projected = self.expected_leftover
        for _ in range(self.lead - 1):
            projected = self.advance(projected)
        return projected


def solve_lost_sales(
    profile: ItemProfile, *, max_position: int | None = None, tolerance: float = 1e-6
) -> ExactSolution:
    """R1 under lost sales: the exact optimal policy of a small item."""
    return LostSalesGrid(profile, max_position=max_position).solve(tolerance=tolerance)


def solve_backlog(
    profile: ItemProfile, *, max_position: int | None = None, tolerance: float = 1e-8
) -> ExactSolution:
    """R1 under backlog: the exact optimal policy of a small item.

    With backlog and a constant lead time L, the cost L days from now depends
    only on the inventory position after ordering and on demand over L + 1
    days, so the position is the whole state.
    """
    lead = _require_small(profile, "backlog")
    one_day = profile.demand.pmf(1e-12)
    over_lead = _convolve(one_day, lead + 1)
    top = default_max_position(profile) if max_position is None else max_position
    lowest = -len(one_day)
    positions = np.arange(lowest, top + 1)
    size = len(positions)

    demand = np.arange(len(over_lead))
    net = positions[:, None] - demand
    level_cost = (
        profile.holding_cost * np.maximum(net, 0) + profile.shortage_cost * np.maximum(-net, 0)
    ) @ over_lead
    # After ordering up to y, tomorrow's position is y minus one day of demand.
    tomorrow = np.clip(positions[:, None] - np.arange(len(one_day)) - lowest, 0, size - 1)

    quantity = positions[None, :] - positions[:, None]
    allowed = _allowed_quantities(profile, size)
    feasible = (quantity >= 0) & allowed[np.clip(quantity, 0, size - 1)]
    order_cost = profile.fixed_order_cost * (quantity > 0)

    values = np.zeros(size)
    gain = 0.0
    total = np.zeros((size, size))
    iterations = 0
    while True:
        iterations += 1
        after = level_cost + values[tomorrow] @ one_day
        total = np.where(feasible, order_cost + after, np.inf)
        updated = total.min(axis=1)
        change = updated - values
        low, high = float(change.min()), float(change.max())
        gain = 0.5 * (low + high)
        values = updated - updated[0]
        if high - low <= tolerance * max(abs(gain), 1.0):
            break
        if iterations >= 200_000:
            raise RuntimeError("value iteration did not converge")
    levels = positions[total.argmin(axis=1)].astype(np.float64)
    return ExactSolution(gain, PositionTablePolicy([levels], [lowest]), iterations, top)


def optimal_policy(profiles: Sequence[ItemProfile]) -> tuple[Policy, FloatArray]:
    """Exact optimal policies for several small lost-sales items, and their costs per day."""
    solutions = [solve_lost_sales(profile) for profile in profiles]
    tables = [solution.policy.tables[0] for solution in solutions]  # type: ignore[attr-defined]
    return TablePolicy(tables, name="optimal"), np.asarray([s.cost for s in solutions])


class Myopic(TablePolicy):
    """C7. Minimize expected cost over the next one or two arrival days (lost sales).

    Near-optimal in many lost-sales settings. Exact, and therefore limited to
    small instances.
    """

    def __init__(self, profiles: Sequence[ItemProfile], periods: int = 1) -> None:
        super().__init__(
            [LostSalesGrid(profile).myopic(periods) for profile in profiles],
            name=f"myopic_{periods}",
        )
        self.periods = periods


class ProjectedInventoryLevel(Policy):
    """C11. Order so that the expected stock on hand when the order arrives equals ``level``.

    A strong lost-sales rule: unlike base-stock it knows that demand lost on
    the way will not come back. The projection is exact, so the rule is
    limited to small instances; the level is tuned by simulation.
    """

    name: ClassVar[str] = "projected_inventory_level"
    parameter_names: ClassVar[tuple[str, ...]] = ("level",)

    def __init__(self, projections: Sequence[FloatArray], level: npt.ArrayLike) -> None:
        self._table = TablePolicy(projections)
        self.level = per_item(level)

    @classmethod
    def projections(cls, profiles: Sequence[ItemProfile]) -> list[FloatArray]:
        """The expensive part, computed once and shared by every candidate level."""
        return [LostSalesGrid(profile).projected_on_hand() for profile in profiles]

    @classmethod
    def for_profiles(
        cls, profiles: Sequence[ItemProfile], level: npt.ArrayLike
    ) -> ProjectedInventoryLevel:
        return cls(cls.projections(profiles), level)

    def _prepare(self, batch: ItemBatch) -> None:
        self._level = batch.expand(self.level)

    def act(self, observation: Observation) -> FloatArray:
        return self._level - self._table._lookup(observation)

    def subset(self, index: npt.NDArray[np.int64]) -> ProjectedInventoryLevel:
        chosen = np.asarray(index)
        level = self.level if self.level.size == 1 else self.level[chosen]
        return ProjectedInventoryLevel(self._table.subset(chosen).tables, level)

    @classmethod
    def tuning_space(cls, profiles: Sequence[ItemProfile]) -> TuningSpace:
        daily = np.asarray([profile.mean_daily_demand for profile in profiles])
        std = np.asarray([profile.std_daily_demand for profile in profiles])
        extra = np.asarray([max(profile.moq, profile.pack_size) for profile in profiles])
        return TuningSpace(
            lower=np.zeros((len(profiles), 1)),
            upper=(daily + 8 * std + extra + 1)[:, None],
            start=(daily + std)[:, None],
            integer=np.ones(len(profiles), dtype=np.bool_),
        )
