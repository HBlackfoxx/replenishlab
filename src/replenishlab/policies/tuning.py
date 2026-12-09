"""Tune policy parameters per item by simulation (FR-POL-04).

Policies specification, section 2.1. The objective is the average cost per
day on a scenario set that is never the test set. All items are tuned at
once: every evaluation is one simulation of all items and scenarios, each
item at its own candidate parameters.

- **One parameter:** bracketing, then golden-section search.
- **Two parameters:** a coarse grid, then Nelder-Mead refinement.
- **Whole units:** the search ends by comparing neighbouring whole values,
  because the cost of an integer item only changes at whole numbers.

The number of simulated item-days is recorded, so that a report can print the
tuning budget next to a learned policy's training budget.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from itertools import product

import numpy as np

from replenishlab.policies.base import FloatArray, Policy, TunablePolicy, TuningSpace
from replenishlab.sim import ItemBatch, ItemProfile, ScenarioSet, SimOptions, Streams, simulate

Builder = Callable[[FloatArray], Policy]

_GOLDEN = (np.sqrt(5.0) - 1.0) / 2.0


@dataclass(frozen=True)
class TuneSettings:
    grid_points: int = 9
    """Points per axis of the coarse grid of a two-parameter search. Five was too
    coarse: on two items of the lost-sales test bed the grid missed the narrow
    region where a cap helps and the search settled where the cap never binds."""
    max_iterations: int = 40
    """Golden-section or Nelder-Mead iterations at most."""
    polish_rounds: int = 30
    """Rounds of comparing whole-number neighbours, at most; stops when none is better."""
    relative_tolerance: float = 1e-3
    """Stop when the search interval is this small relative to the parameter range."""


@dataclass
class TuningResult:
    """Tuned parameters (one row per item) and what the search cost."""

    policy: Policy
    theta: FloatArray
    cost: FloatArray
    evaluations: int
    item_days: int
    scenario_set: str


class _Objective:
    """Average cost per day of each item, for one candidate vector per item."""

    def __init__(
        self,
        build: Builder,
        space: TuningSpace,
        batch: ItemBatch,
        streams: Streams,
        options: SimOptions | None,
    ) -> None:
        self.build, self.space, self.batch, self.streams = build, space, batch, streams
        self.options = options
        self.evaluations = 0
        self.item_days = 0

    def clip(self, theta: FloatArray) -> FloatArray:
        return np.clip(theta, self.space.lower, None)

    def __call__(self, theta: FloatArray) -> FloatArray:
        trajectory = simulate(
            self.batch, self.streams, self.build(self.clip(theta)), options=self.options
        )
        self.evaluations += 1
        self.item_days += trajectory.item_days
        return self.batch.per_item(trajectory.cost_per_day)


def _golden_section(
    objective: _Objective, space: TuningSpace, settings: TuneSettings
) -> tuple[FloatArray, FloatArray]:
    low, high = space.lower[:, 0].copy(), space.upper[:, 0].copy()
    best_x, best_f = space.start[:, 0].copy(), objective(space.start)

    def keep(x: FloatArray, f: FloatArray) -> None:
        nonlocal best_x, best_f
        better = f < best_f
        best_x, best_f = np.where(better, x, best_x), np.where(better, f, best_f)

    # Bracketing: push the upper end out while the cost is still falling there.
    f_high = objective(high[:, None])
    keep(high, f_high)
    for _ in range(6):
        falling = f_high <= best_f
        if not falling.any():
            break
        high = np.where(falling, high + 2.0 * (high - low), high)
        f_high = np.where(falling, objective(high[:, None]), f_high)
        keep(high, f_high)

    width = high - low
    tolerance = np.where(space.integer, 0.5, settings.relative_tolerance * width)
    left, right = high - _GOLDEN * width, low + _GOLDEN * width
    f_left, f_right = objective(left[:, None]), objective(right[:, None])
    keep(left, f_left)
    keep(right, f_right)
    for _ in range(settings.max_iterations):
        if ((high - low) <= tolerance).all():
            break
        go_left = f_left < f_right
        high = np.where(go_left, right, high)
        low = np.where(go_left, low, left)
        width = high - low
        new_left, new_right = high - _GOLDEN * width, low + _GOLDEN * width
        probe = np.where(go_left, new_left, new_right)
        f_probe = objective(probe[:, None])
        keep(probe, f_probe)
        f_left, f_right = (
            np.where(go_left, f_probe, f_right),
            np.where(go_left, f_left, f_probe),
        )
        left, right = new_left, new_right
    return best_x[:, None], best_f


def _nelder_mead(
    objective: _Objective, start: FloatArray, step: FloatArray, settings: TuneSettings
) -> tuple[FloatArray, FloatArray]:
    """Nelder-Mead for all items at once; each item keeps its own simplex."""
    n_items, n_parameters = start.shape
    simplex = np.repeat(start[:, None, :], n_parameters + 1, axis=1)
    for k in range(n_parameters):
        simplex[:, k + 1, k] += step[:, k]
    values = np.column_stack([objective(simplex[:, k]) for k in range(n_parameters + 1)])
    rows = np.arange(n_items)
    scale = np.maximum(np.abs(step).max(axis=1), 1e-12)
    for _ in range(settings.max_iterations):
        order = np.argsort(values, axis=1)
        simplex = simplex[rows[:, None], order]
        values = values[rows[:, None], order]
        size = np.abs(simplex[:, 1:] - simplex[:, :1]).max(axis=(1, 2))
        if (size <= settings.relative_tolerance * scale).all():
            break
        worst = simplex[:, -1]
        centre = simplex[:, :-1].mean(axis=1)
        reflected = centre + (centre - worst)
        f_reflected = objective(reflected)
        expand = f_reflected < values[:, 0]
        inside = f_reflected >= values[:, -1]
        outside = (f_reflected >= values[:, -2]) & ~inside
        second = np.where(
            expand[:, None],
            centre + 2.0 * (reflected - centre),
            np.where(
                outside[:, None],
                centre + 0.5 * (reflected - centre),
                centre + 0.5 * (worst - centre),
            ),
        )
        f_second = objective(second)
        take_second = (
            (expand & (f_second < f_reflected))
            | (outside & (f_second <= f_reflected))
            | (inside & (f_second < values[:, -1]))
        )
        take_reflected = ~take_second & ~inside & ~(outside & (f_second > f_reflected))
        shrink = ~take_second & ~take_reflected
        simplex[:, -1] = np.where(
            take_second[:, None], second, np.where(take_reflected[:, None], reflected, worst)
        )
        values[:, -1] = np.where(
            take_second, f_second, np.where(take_reflected, f_reflected, values[:, -1])
        )
        if shrink.any():
            shrunk = simplex[:, :1] + 0.5 * (simplex[:, 1:] - simplex[:, :1])
            simplex[:, 1:] = np.where(shrink[:, None, None], shrunk, simplex[:, 1:])
            for k in range(1, n_parameters + 1):
                values[:, k] = np.where(shrink, objective(simplex[:, k]), values[:, k])
    best = values.argmin(axis=1)
    return simplex[rows, best], values[rows, best]


def _grid_then_nelder_mead(
    objective: _Objective, space: TuningSpace, settings: TuneSettings
) -> tuple[FloatArray, FloatArray]:
    points = settings.grid_points
    fractions = np.linspace(0.0, 1.0, points)
    span = space.upper - space.lower
    best_x, best_f = space.start.copy(), objective(space.start)
    for combination in product(fractions, repeat=space.n_parameters):
        candidate = space.lower + np.asarray(combination) * span
        f = objective(candidate)
        better = f < best_f
        best_x, best_f = np.where(better[:, None], candidate, best_x), np.where(better, f, best_f)
    refined_x, refined_f = _nelder_mead(objective, best_x, span / (2.0 * (points - 1)), settings)
    better = refined_f < best_f
    return np.where(better[:, None], refined_x, best_x), np.where(better, refined_f, best_f)


def _polish_whole_units(
    objective: _Objective,
    space: TuningSpace,
    theta: FloatArray,
    cost: FloatArray,
    settings: TuneSettings,
) -> tuple[FloatArray, FloatArray]:
    """For integer items, move to the best neighbouring whole-number parameters."""
    if not space.integer.any():
        return theta, cost
    whole = space.integer[:, None]
    theta = np.where(whole, np.rint(theta), theta)
    cost = objective(theta)
    moves = [np.asarray(move) for move in product((-1.0, 0.0, 1.0), repeat=space.n_parameters)]
    moves = [move for move in moves if move.any()]
    for _ in range(settings.polish_rounds):
        improved = np.zeros(len(theta), dtype=np.bool_)
        centre = theta.copy()
        for move in moves:
            candidate = objective.clip(np.where(whole, centre + move, centre))
            f = objective(candidate)
            better = f < cost
            theta = np.where(better[:, None], candidate, theta)
            cost = np.where(better, f, cost)
            improved |= better
        if not improved.any():
            break
    return theta, cost


def tune(
    build: Builder,
    space: TuningSpace,
    profiles: Sequence[ItemProfile],
    scenarios: ScenarioSet,
    *,
    settings: TuneSettings | None = None,
    options: SimOptions | None = None,
) -> TuningResult:
    """Search each item's parameters for the lowest average cost per day.

    ``build`` turns a candidate (one row per item) into a policy. ``scenarios``
    must not be the test set: tuning on the scenarios a result is reported on
    would flatter the tuned policy.
    """
    if scenarios.name == "test":
        raise ValueError("policies are tuned on the 'tune' scenario set, never on 'test'")
    settings = settings or TuneSettings()
    batch = ItemBatch.from_profiles(profiles, scenarios.n_scenarios)
    objective = _Objective(build, space, batch, scenarios.sample(profiles), options)
    if space.n_parameters == 1:
        theta, cost = _golden_section(objective, space, settings)
    else:
        theta, cost = _grid_then_nelder_mead(objective, space, settings)
    theta, cost = _polish_whole_units(objective, space, theta, cost, settings)
    theta = objective.clip(theta)
    return TuningResult(
        policy=build(theta),
        theta=theta,
        cost=cost,
        evaluations=objective.evaluations,
        item_days=objective.item_days,
        scenario_set=scenarios.name,
    )


def tune_policy(
    policy: type[TunablePolicy],
    profiles: Sequence[ItemProfile],
    scenarios: ScenarioSet,
    *,
    settings: TuneSettings | None = None,
    options: SimOptions | None = None,
) -> TuningResult:
    """Tune a classical policy class from the bounds it derives for these items."""
    return tune(
        policy.from_theta,
        policy.tuning_space(profiles),
        profiles,
        scenarios,
        settings=settings,
        options=options,
    )
