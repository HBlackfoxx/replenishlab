"""A full evaluation: several policies, one set of items, every figure the protocol asks for.

Evaluation protocol, sections 1 to 3. A study

1. tunes the classical policies on the ``tune`` scenarios (E2, E4);
2. runs every policy on the same ``test`` scenarios (E1) and keeps, per item
   and scenario, the metrics of section 2;
3. computes the perfect-foresight bound on those scenarios;
4. runs every policy again under each shock of the stress suite.

The result holds raw figures only; ``replenishlab.evaluate.report`` turns
them into tables and sentences.
"""

from __future__ import annotations

import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field

import numpy as np
import numpy.typing as npt
from pydantic import BaseModel, ConfigDict, Field

from replenishlab.evaluate.bounds import perfect_foresight_bound
from replenishlab.evaluate.stress import SHOCKS
from replenishlab.policies import (
    BaseStock,
    CappedBaseStock,
    Fallback,
    MinMax,
    Newsvendor,
    OdooPurchaseSuggestion,
    OdooReorderingRule,
    Policy,
    ReorderPointFixedQty,
    Sensing,
    TunablePolicy,
    TuningResult,
    tune,
    tune_policy,
)
from replenishlab.sim import (
    ItemBatch,
    ItemProfile,
    ScenarioSet,
    Trajectory,
    classify_model,
    simulate,
)

FloatArray = npt.NDArray[np.float64]
BoolArray = npt.NDArray[np.bool_]

TUNABLE: dict[str, type[TunablePolicy]] = {
    "newsvendor_tuned": Newsvendor,
    "base_stock": BaseStock,
    "capped_base_stock": CappedBaseStock,
    "min_max": MinMax,
    "reorder_point_fixed_qty": ReorderPointFixedQty,
    "odoo_rule": OdooReorderingRule,
    "odoo_suggest": OdooPurchaseSuggestion,
}
UNTUNED: dict[str, Callable[[], Policy]] = {
    "newsvendor": Newsvendor,
    "odoo_rule_default": OdooReorderingRule,
    "odoo_suggest_default": OdooPurchaseSuggestion,
}
SENSING = "sensing_newsvendor"
"""The newsvendor rule on a forecast that follows recent sales, its safety factor
tuned with that forecast."""

LABELS = {
    "newsvendor": "Newsvendor rule (analytic)",
    "newsvendor_tuned": "Newsvendor rule, tuned",
    SENSING: "Newsvendor rule following recent sales, tuned",
    "base_stock": "Base-stock, tuned",
    "capped_base_stock": "Capped base-stock, tuned",
    "min_max": "Min/max (s,S), tuned",
    "reorder_point_fixed_qty": "Reorder point with fixed quantity, tuned",
    "odoo_rule": "Odoo reordering rule, tuned",
    "odoo_rule_default": "Odoo reordering rule, default settings",
    "odoo_suggest": "Odoo purchase suggestion, tuned",
    "odoo_suggest_default": "Odoo purchase suggestion, default settings",
    "company": "Company's stated rule",
    "learned": "Learned policy",
}
FALLBACK = "capped_base_stock"
"""The classical policy that serves the items a learned policy must not serve."""

METRICS = (
    "cost",
    "normalized_cost",
    "holding_cost",
    "shortage_cost",
    "ordering_cost",
    "demand",
    "sales",
    "fill_rate",
    "cycle_service_level",
    "stockout_days",
    "average_stock",
    "days_of_cover",
    "turnover",
    "orders_per_month",
    "order_variability",
    "adjustment",
    "violations",
)


class StudyConfig(BaseModel):
    """What an evaluation depends on. The same config and seed give the same numbers."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    name: str = "evaluation"
    seed: int = Field(default=0, ge=0)
    scenarios: int = Field(default=32, ge=2)
    horizon_days: int = Field(default=365, ge=30)
    tune_scenarios: int = Field(default=16, ge=1)
    tune_horizon_days: int = Field(default=365, ge=30)
    policies: tuple[str, ...] | None = None
    stress: bool = True
    resamples: int = Field(default=1000, ge=100)
    max_rows: int = Field(default=40_000, ge=1)


def default_policies(profiles: Sequence[ItemProfile]) -> tuple[str, ...]:
    """The classical policies a study compares when the config names none.

    The min/max rule is added when an item has a fixed order cost or a minimum
    order quantity, the settings it is made for.
    """
    names = [
        "newsvendor",
        "newsvendor_tuned",
        SENSING,
        "base_stock",
        "capped_base_stock",
        "odoo_rule",
    ]
    if any(profile.fixed_order_cost > 0 or profile.moq > 0 for profile in profiles):
        names.append("min_max")
    return tuple(names)


def sensing_newsvendor(theta: FloatArray) -> Policy:
    """The newsvendor rule with given safety factors, on a forecast that follows sales."""
    return Sensing(Newsvendor.from_theta(theta))


def tune_named(name: str, profiles: Sequence[ItemProfile], scenarios: ScenarioSet) -> TuningResult:
    """Tune one of the named classical policies on a scenario set."""
    if name == SENSING:
        return tune(sensing_newsvendor, Newsvendor.tuning_space(profiles), profiles, scenarios)
    return tune_policy(TUNABLE[name], profiles, scenarios)


def tuning_scenarios(config: StudyConfig) -> ScenarioSet:
    """The scenario set a study tunes its classical policies on."""
    return ScenarioSet(
        "tune", config.seed, config.tune_scenarios, horizon_days=config.tune_horizon_days
    )


def cost_scale(profiles: Sequence[ItemProfile]) -> FloatArray:
    """h x sigma of demand over the protection interval: what "normalized" divides by."""
    return np.asarray([max(p.holding_cost * p.protection_interval_std, 1e-12) for p in profiles])


@dataclass
class Outcome:
    """One policy's figures: per metric, an items x scenarios array.

    ``stress[shock]`` is the mean cost per day of each item under that shock.
    """

    name: str
    kind: str
    label: str
    metrics: dict[str, FloatArray]
    stress: dict[str, FloatArray] = field(default_factory=dict)
    tuning_item_days: int = 0
    tuning_evaluations: int = 0
    tuning_seconds: float = 0.0

    @property
    def cost(self) -> FloatArray:
        return self.metrics["cost"]


@dataclass
class Study:
    """Everything an evaluation measured.

    ``focus`` names the policy the others are compared with: the learned policy
    when there is one, otherwise the company's rule, otherwise the newsvendor
    rule. ``runs`` holds the cost of each training run of the learned method
    (items x scenarios each); the learned outcome is their average.
    ``bound`` is the perfect-foresight lower bound per item and scenario.
    ``policies`` holds the policy objects, with their tuned parameters, by name
    (the learned runs as ``learned#1``, ``learned#2``, ...).
    """

    config: StudyConfig
    profiles: tuple[ItemProfile, ...]
    classes: tuple[str, ...]
    scale: FloatArray
    outcomes: dict[str, Outcome]
    focus: str
    bound: FloatArray
    policies: dict[str, Policy] = field(default_factory=dict)
    runs: list[FloatArray] = field(default_factory=list)
    outside_range: BoolArray | None = None
    evaluation_item_days: int = 0
    seconds: float = 0.0

    @property
    def n_items(self) -> int:
        return len(self.profiles)

    def classical(self) -> list[str]:
        return [name for name, outcome in self.outcomes.items() if outcome.kind == "classical"]

    def policy(self, name: str) -> Policy:
        """The policy behind an outcome; for the learned method, its first training run."""
        return self.policies["learned#1" if name == "learned" else name]


def _metrics(
    run: Trajectory, profiles: Sequence[ItemProfile], scale: FloatArray
) -> dict[str, FloatArray]:
    batch = run.batch
    shape = (batch.n_items, batch.n_scenarios)
    days = run.measured_days

    def table(values: FloatArray) -> FloatArray:
        return np.asarray(values, dtype=np.float64).reshape(shape)

    mean_demand = np.asarray([max(p.mean_daily_demand, 1e-12) for p in profiles])[:, None]
    stock = table(run.average_stock)
    demand = table(run.demand) / days
    return {
        "cost": table(run.cost_per_day),
        "normalized_cost": table(run.cost_per_day) / scale[:, None],
        "holding_cost": table(run.holding_cost) / days,
        "shortage_cost": table(run.shortage_cost) / days,
        "ordering_cost": table(run.ordering_cost) / days,
        "demand": demand,
        "sales": table(run.sales) / days,
        "fill_rate": table(run.fill_rate),
        "cycle_service_level": table(run.cycle_service_level),
        "stockout_days": table(run.stockout_days) / days,
        "average_stock": stock,
        "days_of_cover": stock / mean_demand,
        "turnover": np.divide(demand * 365.0, stock, out=np.full(shape, np.nan), where=stock > 0),
        "orders_per_month": table(run.orders_per_month),
        "order_variability": table(run.order_variability_ratio),
        "adjustment": table(run.mean_adjustment),
        "violations": table(run.violations),
    }


def run_study(
    profiles: Sequence[ItemProfile],
    config: StudyConfig,
    *,
    learned: Sequence[Policy] = (),
    outside_range: npt.ArrayLike | None = None,
    company: Policy | None = None,
    classes: Sequence[str] | None = None,
    progress: Callable[[str], None] | None = None,
) -> Study:
    """Evaluate classical policies, and optionally learned ones and the company's rule.

    ``learned`` holds the policies of one learned method, one per training run.
    ``outside_range`` marks the items they must not serve; those keep the tuned
    capped base-stock rule. ``company`` is the stated rule of every item, in the
    order of ``profiles``. ``classes`` gives each item's demand class; by
    default it is derived from the item's demand model.
    """
    say = progress or (lambda message: None)
    items = tuple(profiles)
    if not items:
        raise ValueError("nothing to evaluate: no item")
    names = list(config.policies if config.policies is not None else default_policies(items))
    unknown = [
        name for name in names if name not in TUNABLE and name not in UNTUNED and name != SENSING
    ]
    if unknown:
        known = ", ".join([*UNTUNED, *TUNABLE, SENSING])
        raise ValueError(f"unknown policy name(s): {', '.join(unknown)}; known: {known}")
    outside = None if outside_range is None else np.asarray(outside_range, dtype=np.bool_)
    needs_fallback = bool(learned) and outside is not None and bool(outside.any())
    if needs_fallback and FALLBACK not in names:
        names.append(FALLBACK)
    if "newsvendor" not in names:
        names.insert(0, "newsvendor")  # the zero of the score scale

    tune_set = tuning_scenarios(config)
    test_set = ScenarioSet("test", config.seed, config.scenarios, horizon_days=config.horizon_days)

    policies: dict[str, Policy] = {}
    outcomes: dict[str, Outcome] = {}
    for name in names:
        outcome = Outcome(name, "classical", LABELS[name], {})
        if name in TUNABLE or name == SENSING:
            say(f"tuning {LABELS[name]} on {len(items)} items ...")
            tick = time.perf_counter()
            tuned = tune_named(name, items, tune_set)
            policies[name] = tuned.policy
            outcome.tuning_item_days = tuned.item_days
            outcome.tuning_evaluations = tuned.evaluations
            outcome.tuning_seconds = time.perf_counter() - tick
        else:
            policies[name] = UNTUNED[name]()
        outcomes[name] = outcome
    if company is not None:
        policies["company"] = company
        outcomes["company"] = Outcome("company", "company", LABELS["company"], {})
    run_names = []
    for number, policy in enumerate(learned, start=1):
        name = f"learned#{number}"
        policies[name] = (
            Fallback(policy, policies[FALLBACK], outside)
            if outside is not None and needs_fallback
            else policy
        )
        run_names.append(name)

    scale = cost_scale(items)
    started = time.perf_counter()  # the tuning above has its own clock
    per_chunk = max(1, config.max_rows // config.scenarios)
    collected: dict[str, list[dict[str, FloatArray]]] = {name: [] for name in policies}
    stressed: dict[str, dict[str, list[FloatArray]]] = {name: {} for name in policies}
    bounds: list[FloatArray] = []
    item_days = 0
    for first in range(0, len(items), per_chunk):
        index = np.arange(first, min(first + per_chunk, len(items)))
        chunk = [items[int(item)] for item in index]
        say(f"evaluating items {first + 1} to {first + len(chunk)} of {len(items)} ...")
        batch = ItemBatch.from_profiles(chunk, config.scenarios)
        streams = test_set.sample(chunk)
        shape = (len(chunk), config.scenarios)
        bounds.append(perfect_foresight_bound(batch, streams).reshape(shape))
        subsets = {name: policy.subset(index) for name, policy in policies.items()}
        for name, policy in subsets.items():
            run = simulate(batch, streams, policy, detailed=True)
            collected[name].append(_metrics(run, chunk, scale[index]))
            item_days += run.item_days
        if config.stress:
            for shock in SHOCKS:
                shocked = shock.apply(streams, batch)
                for name, policy in subsets.items():
                    run = simulate(batch, shocked, policy)
                    cost = run.cost_per_day.reshape(shape).mean(axis=1)
                    stressed[name].setdefault(shock.id, []).append(cost)
                    item_days += run.item_days

    def joined(name: str) -> dict[str, FloatArray]:
        return {
            metric: np.concatenate([part[metric] for part in collected[name]]) for metric in METRICS
        }

    def joined_stress(name: str) -> dict[str, FloatArray]:
        return {shock: np.concatenate(parts) for shock, parts in stressed[name].items()}

    for name in outcomes:
        outcomes[name].metrics = joined(name)
        outcomes[name].stress = joined_stress(name)
    runs: list[FloatArray] = []
    if run_names:
        per_run = [joined(name) for name in run_names]
        runs = [metrics["cost"] for metrics in per_run]
        averaged = {
            metric: np.mean([metrics[metric] for metrics in per_run], axis=0) for metric in METRICS
        }
        stress_runs = [joined_stress(name) for name in run_names]
        outcomes["learned"] = Outcome(
            "learned",
            "learned",
            LABELS["learned"],
            averaged,
            {
                shock: np.mean([stress[shock] for stress in stress_runs], axis=0)
                for shock in stress_runs[0]
            },
        )

    focus = "learned" if run_names else "company" if company is not None else "newsvendor"
    return Study(
        config=config,
        profiles=items,
        classes=tuple(classes)
        if classes is not None
        else tuple(classify_model(profile.demand)[2] for profile in items),
        scale=scale,
        outcomes=outcomes,
        focus=focus,
        bound=np.concatenate(bounds),
        policies=policies,
        runs=runs,
        outside_range=outside,
        evaluation_item_days=item_days,
        seconds=time.perf_counter() - started,
    )


def retune(
    study: Study,
    profiles: Sequence[ItemProfile],
    *,
    progress: Callable[[str], None] | None = None,
) -> dict[str, Policy]:
    """The policies of a study for the same items known by newer profiles (FR-EVA-09).

    ``profiles`` are the study's items in the same order. Every tuned policy
    is tuned again on them, on the scenario set the study tuned on. The
    others are kept: an analytic rule reads the profiles at each run, the
    company's rule is what the company states, and a learned policy is the
    same network, with the newly tuned rule for the items it must not serve.
    """
    items = tuple(profiles)
    if len(items) != study.n_items:
        raise ValueError(f"expected the {study.n_items} items of the study, got {len(items)}")
    say = progress or (lambda message: None)
    tune_set = tuning_scenarios(study.config)
    policies: dict[str, Policy] = {}
    for name, policy in study.policies.items():
        if name in TUNABLE or name == SENSING:
            say(f"tuning {LABELS[name]} again ...")
            policies[name] = tune_named(name, items, tune_set).policy
        else:
            policies[name] = policy
    for name, policy in policies.items():
        if name.startswith("learned#") and isinstance(policy, Fallback):
            policies[name] = Fallback(policy.primary, policies[FALLBACK], policy.use_fallback)
    return policies
