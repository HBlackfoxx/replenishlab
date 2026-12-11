"""A minimal evaluation harness: policies compared on identical scenarios (FR-EVA-01).

Every policy runs on the same pre-sampled streams, so two policies can be
compared scenario by scenario ("paired"), which removes the noise that
differs from one scenario to the next and leaves the effect of the policies.

This is the M2 version: cost, fill rate, stock and order counts, and the
paired comparison. The full metric set, statistics across training seeds,
stress tests and the report come with milestone M5.
"""

from __future__ import annotations

import datetime as dt
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Protocol

import numpy as np
import numpy.typing as npt
import pandas as pd

from replenishlab.sim import (
    Controller,
    ItemBatch,
    ItemProfile,
    ScenarioSet,
    SimOptions,
    SimState,
    Streams,
    Trajectory,
    simulate,
)

FloatArray = npt.NDArray[np.float64]

PolicyFactory = Callable[[Sequence[ItemProfile]], Controller]
"""Builds a policy for the items it is given, in their order."""


def paired_bootstrap(
    differences: FloatArray,
    *,
    n_resamples: int = 2000,
    confidence: float = 0.95,
    seed: int = 0,
) -> tuple[FloatArray, FloatArray]:
    """Bootstrap confidence interval of the mean of each row of paired differences.

    ``differences[item, scenario]`` is policy A minus policy B on the same
    scenario. Scenarios are resampled with replacement, the same resamples for
    every row. Returns the lower and upper ends per row.
    """
    n_scenarios = differences.shape[1]
    rng = np.random.default_rng(seed)
    counts = rng.multinomial(n_scenarios, np.full(n_scenarios, 1.0 / n_scenarios), size=n_resamples)
    means = differences @ counts.T / n_scenarios
    tail = (1.0 - confidence) / 2.0
    low, high = np.quantile(means, [tail, 1.0 - tail], axis=1)
    return np.asarray(low), np.asarray(high)


@dataclass(frozen=True)
class PolicyResult:
    """Outcome of one policy: arrays of one row per item and one column per scenario."""

    name: str
    cost_per_day: FloatArray
    fill_rate: FloatArray
    average_stock: FloatArray
    orders_per_month: FloatArray
    mean_adjustment: FloatArray

    @classmethod
    def from_trajectory(cls, name: str, trajectory: Trajectory) -> PolicyResult:
        shape = (trajectory.batch.n_items, trajectory.batch.n_scenarios)
        return cls(
            name=name,
            cost_per_day=trajectory.cost_per_day.reshape(shape),
            fill_rate=trajectory.fill_rate.reshape(shape),
            average_stock=trajectory.average_stock.reshape(shape),
            orders_per_month=trajectory.orders_per_month.reshape(shape),
            mean_adjustment=trajectory.mean_adjustment.reshape(shape),
        )


@dataclass(frozen=True)
class Comparison:
    """Policy ``a`` against policy ``b``: positive differences mean ``a`` costs more.

    Per item: the mean cost difference per day with its confidence interval,
    and a label for ``a``: "win" when the whole interval is below zero, "loss"
    when it is above, "tie" when it contains zero. ``total`` is the difference
    summed over items, with its own interval.
    """

    a: str
    b: str
    difference: FloatArray
    low: FloatArray
    high: FloatArray
    total: float
    total_low: float
    total_high: float

    @property
    def labels(self) -> npt.NDArray[np.str_]:
        return np.where(self.high < 0, "win", np.where(self.low > 0, "loss", "tie"))

    @property
    def counts(self) -> dict[str, int]:
        labels = self.labels
        return {label: int((labels == label).sum()) for label in ("win", "tie", "loss")}

    @property
    def verdict(self) -> str:
        """What may be claimed about the totals (evaluation protocol, section 6)."""
        if self.total_high < 0:
            return f"{self.a} beats {self.b}"
        if self.total_low > 0:
            return f"{self.b} beats {self.a}"
        return f"{self.a} and {self.b} are indistinguishable"


@dataclass
class Evaluation:
    """Results of several policies on one scenario set."""

    profiles: tuple[ItemProfile, ...]
    scenario_set: str
    results: dict[str, PolicyResult]
    item_days: int

    def summary(self) -> pd.DataFrame:
        """One row per policy: total cost per day and averages over items and scenarios."""
        rows = [
            {
                "policy": result.name,
                "cost_per_day": float(result.cost_per_day.mean(axis=1).sum()),
                "fill_rate": float(result.fill_rate.mean()),
                "average_stock": float(result.average_stock.mean(axis=1).sum()),
                "orders_per_month": float(result.orders_per_month.mean(axis=1).sum()),
            }
            for result in self.results.values()
        ]
        return pd.DataFrame(rows).set_index("policy")

    def compare(
        self, a: str, b: str, *, n_resamples: int = 2000, confidence: float = 0.95, seed: int = 0
    ) -> Comparison:
        """Paired comparison of two evaluated policies on cost per day."""
        differences = self.results[a].cost_per_day - self.results[b].cost_per_day
        low, high = paired_bootstrap(
            differences, n_resamples=n_resamples, confidence=confidence, seed=seed
        )
        total = differences.sum(axis=0, keepdims=True)
        total_low, total_high = paired_bootstrap(
            total, n_resamples=n_resamples, confidence=confidence, seed=seed
        )
        return Comparison(
            a=a,
            b=b,
            difference=differences.mean(axis=1),
            low=low,
            high=high,
            total=float(total.mean()),
            total_low=float(total_low[0]),
            total_high=float(total_high[0]),
        )


def evaluate(
    policies: Mapping[str, Controller],
    profiles: Sequence[ItemProfile],
    scenarios: ScenarioSet,
    *,
    options: SimOptions | None = None,
) -> Evaluation:
    """Run every policy on the same streams of a scenario set."""
    if not policies:
        raise ValueError("nothing to evaluate")
    batch = ItemBatch.from_profiles(profiles, scenarios.n_scenarios)
    streams = scenarios.sample(profiles)
    results: dict[str, PolicyResult] = {}
    item_days = 0
    for name, policy in policies.items():
        trajectory = simulate(batch, streams, policy, options=options)
        results[name] = PolicyResult.from_trajectory(name, trajectory)
        item_days += trajectory.item_days
    return Evaluation(
        profiles=tuple(profiles), scenario_set=scenarios.name, results=results, item_days=item_days
    )


class Replay(Protocol):
    """A stretch of recorded history ready for the simulator (see ``calibrate.history_replays``)."""

    @property
    def profiles(self) -> tuple[ItemProfile, ...]: ...

    @property
    def streams(self) -> Streams: ...

    @property
    def start(self) -> SimState: ...

    @property
    def censored(self) -> npt.NDArray[np.bool_]: ...


@dataclass(frozen=True)
class Refit:
    """From ``date`` on, items are known by newer profiles (FR-EVA-09).

    ``profiles`` holds them by item and location; an item without one keeps
    the profile it had. ``policies`` builds each policy for the newer
    profiles, by the names used in ``backtest``.
    """

    date: dt.date
    profiles: Mapping[tuple[str, str], ItemProfile]
    policies: Mapping[str, PolicyFactory]


@dataclass(frozen=True)
class Stage:
    """A stretch of a replay served with one set of profiles, from ``day`` on.

    ``policies`` is None for the stretch that keeps the replay's own
    profiles: the policies are then the ones the caller gave.
    """

    day: int
    profiles: tuple[ItemProfile, ...]
    policies: Mapping[str, PolicyFactory] | None = None


def stages(replay: Replay, refits: Sequence[Refit]) -> list[Stage]:
    """The stretches of a replay, given the refits that fall before or inside it.

    The first stage starts on day 0. A refit dated on the first day of the
    replay or before it changes how the replay starts; one dated after its
    last day is left out.
    """
    start, days = replay.streams.start_date, replay.streams.n_days
    plan = [Stage(0, tuple(replay.profiles))]
    for refit in sorted(refits, key=lambda one: one.date):
        day = (refit.date - start).days
        if day >= days:
            continue
        profiles = tuple(
            refit.profiles.get((profile.item_id, profile.location_id), profile)
            for profile in plan[-1].profiles
        )
        stage = Stage(max(day, 0), profiles, refit.policies)
        if stage.day == plan[-1].day:
            plan[-1] = stage
        else:
            plan.append(stage)
    return plan


def backtest(
    policies: Mapping[str, PolicyFactory],
    replays: Sequence[Replay],
    *,
    options: SimOptions | None = None,
    refits: Sequence[Refit] = (),
) -> pd.DataFrame:
    """Run policies against a company's recorded history (FR-EVA-06).

    Every policy faces the recorded demand and lead times of each item, from
    the recorded starting stock. A policy is given as a function that builds
    it for a list of items, because items are replayed in groups that share a
    first day. Returns one row per item and policy: days replayed, days whose
    demand may have been higher than recorded, cost per day, fill rate,
    average stock, orders per month, and units not served, demanded and sold.

    One history is one scenario: the differences between policies carry no
    confidence interval here. On stockout days the recorded demand is a lower
    bound; ``history_replays(..., fill_censored=True)`` gives the other bracket.

    With ``refits`` the replay goes on through each of them: from its date
    the items are known by the newer profiles and served by the policies
    built for those, from the stock the policy has reached.
    """
    if not policies:
        raise ValueError("nothing to evaluate")
    rows: list[pd.DataFrame] = []
    for replay in replays:
        plan = stages(replay, refits)
        batches = [ItemBatch.from_profiles(stage.profiles) for stage in plan]
        for name in policies:
            controllers = [
                (policies if stage.policies is None else stage.policies)[name](stage.profiles)
                for stage in plan
            ]
            run = simulate(
                batches[0],
                replay.streams,
                controllers[0],
                start=replay.start,
                options=options,
                refits={
                    stage.day: (batches[number], controllers[number])
                    for number, stage in enumerate(plan)
                    if number > 0
                },
            )
            rows.append(
                pd.DataFrame(
                    {
                        "item_id": [profile.item_id for profile in replay.profiles],
                        "location_id": [profile.location_id for profile in replay.profiles],
                        "policy": name,
                        "days": run.measured_days,
                        "censored_days": replay.censored.sum(axis=1),
                        "cost_per_day": run.cost_per_day,
                        "fill_rate": run.fill_rate,
                        "average_stock": run.average_stock,
                        "orders_per_month": run.orders_per_month,
                        "unmet": run.unmet,
                        "demand": run.demand,
                        "sales": run.sales,
                    }
                )
            )
    return pd.concat(rows, ignore_index=True)
