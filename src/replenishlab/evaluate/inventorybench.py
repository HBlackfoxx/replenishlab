"""The framework's policies on InventoryBench, an external benchmark (FR-EVA-08, suite T8).

InventoryBench (Baek, Fu, Ma and Peng, 2026; MIT licence) holds 1,320
lost-sales games of about fifty periods: 720 from synthetic demand patterns
and 600 from weekly sales of real products, each with a lead time of zero, of
four periods, or random (one to three periods, or the order never arrives).
A policy sees five past demands, then orders once a period. Its score is the
benchmark's own **normalized reward**:

    max(0, (profit x units sold - holding cost x stock left each period)
           / (profit x total demand))

averaged over the instances. Nothing here downloads the benchmark or runs its
code: ``load_instances`` reads the instance files of a copy the user has
obtained, and ``Game`` plays them by the rules its documentation states.
``score_orders`` reproduces the scores the benchmark ships for its own
baseline to the last digit, which is how the rules were checked.

The benchmark's demand moves (trends, seasons, sudden shifts), so a policy
fitted once would be scored on its forecast, not on its ordering rule.
``Recalibrated`` therefore does at every period what the framework does once
for a company: fit an item profile to what has been seen, give it to a policy
(tuned by simulation on that profile, when the policy has parameters), and
take one order from it.
"""

from __future__ import annotations

import datetime as dt
import json
import math
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol

import numpy as np
import numpy.typing as npt
import pandas as pd

from replenishlab.evaluate.study import TUNABLE
from replenishlab.policies import Newsvendor, Policy, tune_policy
from replenishlab.sim import (
    ItemBatch,
    ItemProfile,
    NegativeBinomialDemand,
    Observation,
    ScenarioSet,
    apply_constraints,
)
from replenishlab.sim.profile import protection_interval_forecast

FloatArray = npt.NDArray[np.float64]
BoolArray = npt.NDArray[np.bool_]

BATCHES = tuple(
    f"{kind}/{lead}"
    for kind in ("real_trajectory", "synthetic_trajectory")
    for lead in ("lead_time_0", "lead_time_4", "lead_time_stochastic")
)
PROMISED = {"lead_time_0": 0, "lead_time_4": 4, "lead_time_stochastic": 2}
"""The lead time a policy is told, per folder; the benchmark fixes these."""

PRIOR_ORDERS = 2.0
"""Weight of the promised lead time, in orders, before any arrival is seen."""
MIN_LEVEL = 0.05
_CALENDAR_START = dt.date(2024, 1, 1)


class BenchmarkError(ValueError):
    """A folder that is not a copy of the benchmark, or orders that do not fit it."""


@dataclass(frozen=True)
class Instance:
    """One game: what a policy is told, and what it will face.

    ``history`` is the handful of past demands a policy may see. ``demand``,
    ``lead_time`` (infinite: the order placed that period never arrives),
    ``profit`` and ``holding_cost`` have one entry per period.
    """

    path: str
    batch: str
    item_id: str
    promised_lead_time: int
    history: FloatArray
    dates: tuple[str, ...]
    demand: FloatArray
    lead_time: FloatArray
    profit: FloatArray
    holding_cost: FloatArray

    @property
    def n_periods(self) -> int:
        return int(self.demand.size)


def _read_instance(folder: Path, root: Path) -> Instance:
    train = pd.read_csv(folder / "train.csv")
    test = pd.read_csv(folder / "test.csv")
    names = [str(column) for column in test.columns if str(column).startswith("demand_")]
    if not names:
        raise BenchmarkError(f"{folder}: test.csv has no demand column")
    item = names[0][len("demand_") :]
    relative = folder.relative_to(root).as_posix()
    kind, lead, *_ = relative.split("/")
    if lead not in PROMISED:
        raise BenchmarkError(f"{folder}: cannot tell the promised lead time from the path")
    lead_time = pd.to_numeric(test[f"lead_time_{item}"], errors="coerce").to_numpy(
        dtype=np.float64, na_value=np.inf
    )
    return Instance(
        path=relative,
        batch=f"{kind}/{lead}",
        item_id=item,
        promised_lead_time=PROMISED[lead],
        history=train[f"demand_{item}"].to_numpy(dtype=np.float64),
        dates=tuple(str(value) for value in test[f"exact_dates_{item}"]),
        demand=test[f"demand_{item}"].to_numpy(dtype=np.float64),
        lead_time=lead_time,
        profit=test[f"profit_{item}"].to_numpy(dtype=np.float64),
        holding_cost=test[f"holding_cost_{item}"].to_numpy(dtype=np.float64),
    )


def load_instances(benchmark_dir: Path, batches: Sequence[str] | None = None) -> list[Instance]:
    """Read the instances under the benchmark's ``benchmark`` folder, in a fixed order."""
    root = Path(benchmark_dir)
    wanted = BATCHES if batches is None else tuple(batches)
    unknown = [batch for batch in wanted if batch not in BATCHES]
    if unknown:
        raise BenchmarkError(
            f"unknown batch(es): {', '.join(unknown)}; known: {', '.join(BATCHES)}"
        )
    folders = [
        file.parent
        for batch in wanted
        for file in sorted((root / batch).rglob("test.csv"))
        if (file.parent / "train.csv").is_file()
    ]
    if not folders:
        raise BenchmarkError(f"{root}: no instance found (expected <batch>/.../test.csv)")
    return [_read_instance(folder, root) for folder in folders]


# --------------------------------------------------------------------------------------
# The game
# --------------------------------------------------------------------------------------


@dataclass(frozen=True)
class View:
    """What the benchmark shows a policy before it orders, one entry per instance.

    ``active`` marks the instances that still have periods to play. The other
    fields are the benchmark's per-period inputs: stock at the end of the last
    period, units ordered and not yet arrived (orders that will never arrive
    are not in it), and last period's demand, order and arrivals.
    """

    period: int
    active: BoolArray
    on_hand: FloatArray
    in_transit: FloatArray
    previous_demand: FloatArray
    previous_order: FloatArray
    previous_arrivals: FloatArray
    profit: FloatArray
    holding_cost: FloatArray


class Game:
    """Many instances played side by side, one period at a time.

    Each period: the policy orders; what is due arrives (an order with lead
    time zero arrives at once); demand is served from stock and the rest is
    lost; the reward is profit times units sold minus holding cost times the
    stock left.
    """

    def __init__(self, instances: Sequence[Instance]) -> None:
        self.instances = tuple(instances)
        count = len(self.instances)
        self.length = np.asarray([instance.n_periods for instance in self.instances])
        periods = int(self.length.max())
        finite = [instance.lead_time[np.isfinite(instance.lead_time)] for instance in instances]
        longest = int(max((leads.max() for leads in finite if leads.size), default=0))

        def padded(name: str, fill: float) -> FloatArray:
            table = np.full((count, periods), fill)
            for row, instance in enumerate(self.instances):
                table[row, : instance.n_periods] = getattr(instance, name)
            return table

        self.demand = padded("demand", 0.0)
        self.lead_time = padded("lead_time", np.inf)
        self.profit = padded("profit", 0.0)
        self.holding_cost = padded("holding_cost", 0.0)
        self.n_periods = periods
        self.period = 0
        self.on_hand = np.zeros(count)
        self.due = np.zeros((count, periods + longest + 1))
        self.orders = np.zeros((count, periods))
        self.sold = np.zeros(count)
        self.earned = np.zeros(count)
        self.held = np.zeros(count)
        self._rows = np.arange(count)

    @property
    def done(self) -> bool:
        return self.period >= self.n_periods

    def view(self) -> View:
        period = self.period
        last = period - 1
        nothing = np.zeros(len(self.instances))
        return View(
            period=period,
            active=period < self.length,
            on_hand=self.on_hand.copy(),
            in_transit=self.due[:, period:].sum(axis=1),
            previous_demand=self.demand[:, last].copy() if period else nothing,
            previous_order=self.orders[:, last].copy() if period else nothing,
            previous_arrivals=self.due[:, last].copy() if period else nothing,
            profit=self.profit[:, min(period, self.n_periods - 1)].copy(),
            holding_cost=self.holding_cost[:, min(period, self.n_periods - 1)].copy(),
        )

    def step(self, orders: npt.ArrayLike) -> None:
        """Play one period. Orders are cut to whole units, as the benchmark does."""
        period = self.period
        active = period < self.length
        asked = np.nan_to_num(np.asarray(orders, dtype=np.float64), nan=0.0, posinf=0.0)
        quantity = np.where(active, np.trunc(np.maximum(asked, 0.0)), 0.0)
        self.orders[:, period] = quantity
        lead = self.lead_time[:, period]
        arrives = active & np.isfinite(lead)
        when = period + np.where(arrives, lead, 0.0).astype(np.int64)
        np.add.at(self.due, (self._rows[arrives], when[arrives]), quantity[arrives])

        self.on_hand += self.due[:, period]
        sold = np.minimum(self.demand[:, period], self.on_hand)
        self.on_hand -= sold
        self.sold += sold
        self.earned += self.profit[:, period] * sold
        self.held += np.where(active, self.holding_cost[:, period] * self.on_hand, 0.0)
        self.period += 1

    def scores(self) -> pd.DataFrame:
        """One row per instance, with the benchmark's normalized reward."""
        demand = self.demand.sum(axis=1)
        perfect = self.profit[:, 0] * demand
        reward = self.earned - self.held
        normalized = np.where(
            perfect > 0, np.maximum(reward / np.where(perfect > 0, perfect, 1.0), 0.0), 0.0
        )
        return pd.DataFrame(
            {
                "path": [instance.path for instance in self.instances],
                "batch": [instance.batch for instance in self.instances],
                "normalized_reward": normalized,
                "reward": reward,
                "perfect_foresight": perfect,
                "service_level": np.where(
                    demand > 0, self.sold / np.where(demand > 0, demand, 1.0), 1.0
                ),
                "units_ordered": self.orders.sum(axis=1),
            }
        )


def score_orders(instances: Sequence[Instance], orders: Sequence[npt.ArrayLike]) -> pd.DataFrame:
    """Score given order decisions, one array of orders per instance."""
    game = Game(instances)
    table = np.zeros((len(game.instances), game.n_periods))
    for row, (instance, given) in enumerate(zip(game.instances, orders, strict=True)):
        values = np.asarray(given, dtype=np.float64)
        if values.size != instance.n_periods:
            raise BenchmarkError(
                f"{instance.path}: {values.size} orders for {instance.n_periods} periods"
            )
        table[row, : values.size] = values
    while not game.done:
        game.step(table[:, game.period])
    return game.scores()


def read_orders(results_dir: Path, instances: Sequence[Instance]) -> list[FloatArray]:
    """Read ``results.csv`` (period, order_quantity) of each instance from a submission."""
    orders = []
    for instance in instances:
        file = Path(results_dir) / instance.path / "results.csv"
        if not file.is_file():
            raise BenchmarkError(f"{file}: missing")
        orders.append(pd.read_csv(file)["order_quantity"].to_numpy(dtype=np.float64))
    return orders


def summary(scores: pd.DataFrame) -> dict[str, Any]:
    """The benchmark's ``scores.json``: the overall score and one score per batch."""
    reward = scores["normalized_reward"]

    def stats(values: pd.Series) -> dict[str, float]:
        return {
            "mean": float(values.mean()),
            "median": float(values.median()),
            "std": float(values.std(ddof=0)),
            "min": float(values.min()),
            "max": float(values.max()),
        }

    batches = {}
    for batch in BATCHES:
        part = scores[scores["batch"] == batch]
        if part.empty:
            continue
        batches[batch] = {
            "num_instances": len(part),
            "score": float(part["normalized_reward"].mean()),
            "normalized_reward_stats": stats(part["normalized_reward"]),
            "service_level_mean": float(part["service_level"].mean()),
        }
    return {
        "overall_score": float(reward.mean()),
        "total_instances": len(scores),
        "batches": batches,
        "overall_stats": stats(reward),
    }


def write_submission(out_dir: Path, game: Game) -> Path:
    """Write a played game in the benchmark's submission layout; returns ``scores.json``.

    ``results/<instance>/results.csv`` holds the orders, so that the
    benchmark's own evaluation script can score the same decisions.
    """
    out = Path(out_dir)
    for row, instance in enumerate(game.instances):
        folder = out / "results" / instance.path
        folder.mkdir(parents=True, exist_ok=True)
        periods = instance.n_periods
        frame = pd.DataFrame(
            {
                "period": np.arange(1, periods + 1),
                "order_quantity": game.orders[row, :periods].astype(np.int64),
            }
        )
        frame.to_csv(folder / "results.csv", index=False, lineterminator="\n")
    path = out / "scores.json"
    path.write_text(json.dumps(summary(game.scores()), indent=2) + "\n", encoding="utf-8")
    return path


# --------------------------------------------------------------------------------------
# A policy of the framework as a player
# --------------------------------------------------------------------------------------


class Player(Protocol):
    """Anything that can play: told the instances once, then asked for orders each period."""

    def start(self, instances: Sequence[Instance]) -> None: ...

    def orders(self, view: View) -> FloatArray: ...


def play(instances: Sequence[Instance], player: Player) -> Game:
    """Let a player order through every period of every instance."""
    game = Game(instances)
    player.start(game.instances)
    while not game.done:
        game.step(player.orders(game.view()))
    return game


@dataclass
class _Supply:
    """What one instance's arrivals have taught about its supplier.

    The benchmark never shows a lead time. It shows what was ordered, what
    arrived, and how much is on its way, and from these the fate of each
    order follows: an order that does not show up in "on its way" is lost,
    and an arrival is matched to the oldest open order of that size.
    """

    promised: int
    open_orders: list[list[float]] = field(default_factory=list)
    lead_counts: dict[int, float] = field(default_factory=dict)
    placed: int = 0
    lost: int = 0
    in_transit: float = 0.0

    def observe(self, period: int, order: float, arrived: float, in_transit: float) -> None:
        """Take in the period before ``period``: its order, its arrivals, and what is left."""
        last = period - 1
        if order > 0:
            self.placed += 1
            kept = self.in_transit + order - arrived
            if in_transit < kept - 0.5 * order:
                self.lost += 1
            else:
                self.open_orders.append([float(last), order])
        left = arrived
        same = [entry for entry in self.open_orders if abs(entry[1] - left) < 0.5]
        if left > 0 and same:
            self._record(last - int(same[0][0]))
            self.open_orders.remove(same[0])
            left = 0.0
        while left > 0.5 and self.open_orders:
            oldest = self.open_orders[0]
            self._record(last - int(oldest[0]))
            taken = min(left, oldest[1])
            left -= taken
            oldest[1] -= taken
            if oldest[1] < 0.5:
                self.open_orders.pop(0)
        self.in_transit = in_transit

    def _record(self, lead: int) -> None:
        self.lead_counts[lead] = self.lead_counts.get(lead, 0.0) + 1.0

    def lead_time_pmf(self) -> tuple[float, ...]:
        """The lead times seen so far, starting from the promised one.

        Lost orders are not in it. They never enter "on its way", so the
        stock position a policy reads is already free of them and an
        order-up-to rule places the missing quantity again at once. Adding a
        period of lead time per expected loss on top of that was tried and
        scored lower, for the analytic rule and for a tuned one.
        """
        counts = dict(self.lead_counts)
        counts[self.promised] = counts.get(self.promised, 0.0) + PRIOR_ORDERS
        pmf = np.zeros(max(counts) + 1)
        for lead, weight in counts.items():
            pmf[lead] = weight
        return tuple(float(value) for value in pmf / pmf.sum())


class Recalibrated:
    """A policy of the framework playing the benchmark, re-fitted every period.

    At each period, per instance: the demand model is a negative binomial (a
    Poisson when demand varies no more than one) fitted to the last ``window``
    demands; the lead time is what the arrivals have shown so far; holding
    cost and shortage cost are the benchmark's holding cost and profit. The
    policy named ``policy`` is then built for these profiles (tuned on
    ``tune_scenarios`` simulated scenarios of ``tune_days`` periods when it
    has parameters) and asked for one order, which the constraint layer
    rounds to whole units.

    ``policy`` is ``"newsvendor"`` (the analytic rule, no tuning) or the name
    of a tunable classical policy, such as ``"capped_base_stock"``.
    """

    def __init__(
        self,
        policy: str = "newsvendor",
        *,
        window: int = 8,
        tune_scenarios: int = 8,
        tune_days: int = 120,
        seed: int = 0,
    ) -> None:
        if policy != "newsvendor" and policy not in TUNABLE:
            raise ValueError(f"unknown policy {policy!r}; known: newsvendor, {', '.join(TUNABLE)}")
        if window < 2:
            raise ValueError("the window must hold at least two demands")
        self.policy, self.window = policy, window
        self.scenarios = ScenarioSet("tune", seed, tune_scenarios, horizon_days=tune_days)
        self.tuning_item_days = 0

    def start(self, instances: Sequence[Instance]) -> None:
        self.instances = tuple(instances)
        self.seen = [list(instance.history) for instance in self.instances]
        self.supply = [_Supply(instance.promised_lead_time) for instance in self.instances]

    def profiles(self, view: View) -> list[ItemProfile]:
        """The item profile of every instance, from what has been seen so far."""
        profiles = []
        for row, instance in enumerate(self.instances):
            recent = np.asarray(self.seen[row][-self.window :], dtype=np.float64)
            mean = max(float(recent.mean()), MIN_LEVEL) if recent.size else MIN_LEVEL
            variance = float(recent.var(ddof=1)) if recent.size > 1 else mean
            dispersion = mean**2 / (variance - mean) if variance > mean * 1.001 else math.inf
            profiles.append(
                ItemProfile(
                    item_id=instance.path,
                    demand=NegativeBinomialDemand(mean, max(dispersion, 0.02)),
                    lead_time_pmf=self.supply[row].lead_time_pmf(),
                    holding_cost=max(float(view.holding_cost[row]), 1e-9),
                    shortage_cost=max(float(view.profit[row]), 1e-9),
                    shortage_mode="lost_sales",
                )
            )
        return profiles

    def _policy(self, profiles: Sequence[ItemProfile]) -> Policy:
        if self.policy == "newsvendor":
            return Newsvendor()
        tuned = tune_policy(TUNABLE[self.policy], profiles, self.scenarios)
        self.tuning_item_days += tuned.item_days
        return tuned.policy

    def orders(self, view: View) -> FloatArray:
        if view.period:
            for row in np.nonzero(view.period <= self._lengths())[0].tolist():
                self.seen[row].append(float(view.previous_demand[row]))
                self.supply[row].observe(
                    view.period,
                    float(view.previous_order[row]),
                    float(view.previous_arrivals[row]),
                    float(view.in_transit[row]),
                )
        profiles = self.profiles(view)
        policy = self._policy(profiles)
        batch = ItemBatch.from_profiles(profiles, 1)
        policy.reset(batch)
        raw = np.asarray(policy.act(self._observation(view, batch, policy)), dtype=np.float64)
        raw = np.where(np.isfinite(raw), np.maximum(raw, 0.0), 0.0)
        return apply_constraints(raw, batch.pack_size, batch.moq, batch.max_order_qty)

    def _lengths(self) -> npt.NDArray[np.int64]:
        return np.asarray([instance.n_periods for instance in self.instances], dtype=np.int64)

    def _observation(self, view: View, batch: ItemBatch, policy: Policy) -> Observation:
        """The benchmark's inputs as the framework's policies read them."""
        rows = batch.size
        forecast = protection_interval_forecast(batch.profiles, _CALENDAR_START, 1)
        known = min(len(history) for history in self.seen)
        kept = max(int(policy.history_days), 0)
        sales = None
        if kept:
            # Column (known - 1 - i) % kept holds the i-th most recent demand.
            sales = np.zeros((rows, kept))
            for row, history in enumerate(self.seen):
                recent = history[-min(kept, known) :]
                for back, value in enumerate(reversed(recent)):
                    sales[row, (known - 1 - back) % kept] = value
        width = max(len(profile.lead_time_pmf) for profile in batch.profiles) + 1
        pipeline = np.zeros((rows, width))
        ahead = np.asarray(
            [max(instance.promised_lead_time, 1) for instance in self.instances], dtype=np.int64
        )
        pipeline[np.arange(rows), (known + ahead) % width] = view.in_transit
        return Observation(
            day=known,
            batch=batch,
            reviewing=np.ones(rows, dtype=np.bool_),
            on_hand=view.on_hand,
            backlog=np.zeros(rows),
            on_order=view.in_transit,
            mu_pi=forecast.mean[:, 0],
            sigma_pi=forecast.std[:, 0],
            days_since_stockout=np.full(rows, 365.0),
            _pipeline=pipeline,
            _sales=sales,
            received=view.previous_arrivals,
        )
