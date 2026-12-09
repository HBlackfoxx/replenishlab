"""Tuning classical policies by simulation (FR-POL-04) and the evaluation harness (FR-EVA-01)."""

from __future__ import annotations

import numpy as np
import pytest
from scipy import stats

from replenishlab.evaluate import evaluate, paired_bootstrap
from replenishlab.policies import (
    BaseStock,
    CappedBaseStock,
    ConstantOrder,
    MinMax,
    Newsvendor,
    OdooPurchaseSuggestion,
    ProjectedInventoryLevel,
    TuneSettings,
    optimal_policy,
    solve_backlog,
    tune,
    tune_policy,
)
from replenishlab.sim import (
    ItemBatch,
    ItemProfile,
    NegativeBinomialDemand,
    ScenarioSet,
    Seasonality,
    simulate,
)
from tests.instances import CAPPED_BASE_STOCK, instance

BACKLOG = [(4, 1), (4, 2), (9, 1), (9, 3), (19, 2), (39, 1)]


def exact_backlog_cost(level: float, penalty: float, lead: int) -> float:
    """Cost per day of base-stock at ``level``: Poisson(5) demand, backlog, h = 1."""
    demand = np.arange(400)
    pmf = stats.poisson.pmf(demand, 5 * (lead + 1))
    return float((np.maximum(level - demand, 0) + penalty * np.maximum(demand - level, 0)) @ pmf)


def test_tuned_base_stock_matches_the_closed_form_and_dynamic_programming() -> None:
    """Milestone M2 acceptance: with backlog and a constant lead time, the tuned level is
    within one unit of the closed-form optimum and its cost within 0.5% of the exact optimum."""
    profiles = [instance("poisson", p, lead, shortage_mode="backlog") for p, lead in BACKLOG]
    tuned = tune_policy(
        BaseStock, profiles, ScenarioSet("tune", seed=2, n_scenarios=200, horizon_days=1000)
    )
    validation = ScenarioSet("validation", seed=3, n_scenarios=200, horizon_days=2000)
    batch = ItemBatch.from_profiles(profiles, 200)
    simulated = batch.per_item(
        simulate(batch, validation.sample(profiles), tuned.policy).cost_per_day
    )

    for index, (penalty, lead) in enumerate(BACKLOG):
        level = float(tuned.theta[index, 0])
        closed_form = stats.poisson.ppf(penalty / (penalty + 1), 5 * (lead + 1))
        optimum = solve_backlog(profiles[index]).cost
        assert abs(level - closed_form) <= 1
        # Exact cost of the tuned level, free of sampling noise.
        assert exact_backlog_cost(level, penalty, lead) <= 1.005 * optimum
        # And what the simulator measures for it on scenarios it was not tuned on.
        assert simulated[index] == pytest.approx(optimum, rel=0.01)


def test_tuning_records_its_budget_and_refuses_the_test_set() -> None:
    profiles = [instance("poisson", 4, 1), instance("poisson", 9, 2)]
    scenarios = ScenarioSet("tune", seed=1, n_scenarios=10, horizon_days=200, warmup_days=30)
    result = tune_policy(ConstantOrder, profiles, scenarios)
    assert result.scenario_set == "tune"
    assert result.item_days == result.evaluations * 2 * 10 * 230
    assert result.theta.shape == (2, 1)
    assert isinstance(result.policy, ConstantOrder)
    np.testing.assert_array_equal(result.policy.quantity, result.theta[:, 0])
    assert (result.theta == np.rint(result.theta)).all()  # whole units for integer items
    with pytest.raises(ValueError, match="never on 'test'"):
        tune_policy(BaseStock, profiles, ScenarioSet("test", seed=1, n_scenarios=10))


def test_tuned_level_is_the_best_whole_level_on_its_scenarios() -> None:
    profiles = [instance("poisson", 9, 2), instance("geometric", 4, 1)]
    scenarios = ScenarioSet("tune", seed=5, n_scenarios=40, horizon_days=600)
    result = tune_policy(BaseStock, profiles, scenarios)
    batch, streams = ItemBatch.from_profiles(profiles, 40), scenarios.sample(profiles)
    levels = np.arange(5.0, 41.0)
    costs = np.array(
        [
            batch.per_item(simulate(batch, streams, BaseStock(level)).cost_per_day)
            for level in levels
        ]
    )
    np.testing.assert_array_equal(result.theta[:, 0], levels[costs.argmin(axis=0)])
    np.testing.assert_allclose(result.cost, costs.min(axis=0))


def test_two_parameter_search_finds_the_published_capped_base_stock_costs() -> None:
    keys = [("poisson", 4, 2), ("poisson", 9, 3)]
    profiles = [instance(*key) for key in keys]
    capped = tune_policy(
        CappedBaseStock, profiles, ScenarioSet("tune", seed=2, n_scenarios=60, horizon_days=1500)
    )
    plain = tune_policy(
        BaseStock, profiles, ScenarioSet("tune", seed=2, n_scenarios=60, horizon_days=1500)
    )
    result = evaluate(
        {"capped": capped.policy, "plain": plain.policy},
        profiles,
        ScenarioSet("test", seed=9, n_scenarios=100, horizon_days=3000),
    )
    costs = result.results["capped"].cost_per_day.mean(axis=1)
    for key, cost in zip(keys, costs, strict=True):
        assert cost == pytest.approx(CAPPED_BASE_STOCK[key], rel=0.015)
    comparison = result.compare("capped", "plain")
    assert comparison.verdict == "capped beats plain"
    assert comparison.counts == {"win": 2, "tie": 0, "loss": 0}


def test_min_max_with_a_fixed_order_cost_approaches_the_exact_optimum() -> None:
    profile = instance("poisson", 9, 1, shortage_mode="backlog", fixed_order_cost=30.0)
    tuned = tune_policy(
        MinMax, [profile], ScenarioSet("tune", seed=4, n_scenarios=100, horizon_days=1500)
    )
    validation = ScenarioSet("validation", seed=6, n_scenarios=200, horizon_days=2000)
    batch = ItemBatch.from_profiles([profile], 200)
    cost = float(simulate(batch, validation.sample([profile]), tuned.policy).cost_per_day.mean())
    assert cost == pytest.approx(solve_backlog(profile).cost, rel=0.015)
    gap = tuned.theta[0, 1]
    assert gap > 5  # batches, not a daily top-up


def test_custom_builders_and_real_valued_parameters_can_be_tuned() -> None:
    profiles = [instance("poisson", 4, 2)]
    scenarios = ScenarioSet("tune", seed=2, n_scenarios=40, horizon_days=800)
    projections = ProjectedInventoryLevel.projections(profiles)
    level = tune(
        lambda theta: ProjectedInventoryLevel(projections, theta[:, 0]),
        ProjectedInventoryLevel.tuning_space(profiles),
        profiles,
        scenarios,
    )
    base = tune_policy(BaseStock, profiles, scenarios)
    assert level.cost[0] < base.cost[0]  # the projected level beats plain base-stock here

    factor = tune_policy(Newsvendor, profiles, scenarios, settings=TuneSettings(max_iterations=25))
    # On an item without seasonality a tuned safety factor is a tuned base-stock level.
    assert factor.cost[0] == pytest.approx(base.cost[0], rel=0.002)
    assert factor.theta[0, 0] != np.rint(factor.theta[0, 0])


def test_tuning_gives_odoo_purchase_suggestion_its_best_setting() -> None:
    profiles = [instance("poisson", 9, 2)]
    scenarios = ScenarioSet("tune", seed=2, n_scenarios=40, horizon_days=800)
    tuned = tune_policy(OdooPurchaseSuggestion, profiles, scenarios)
    batch, streams = ItemBatch.from_profiles(profiles, 40), scenarios.sample(profiles)
    default = float(simulate(batch, streams, OdooPurchaseSuggestion()).cost_per_day.mean())
    assert tuned.theta[0, 0] > 100  # some safety stock
    assert tuned.cost[0] < 0.5 * default  # at 100% the rule starves itself under lost sales


def test_seasonal_item_prefers_a_level_that_follows_the_forecast() -> None:
    season = Seasonality(month=(0.4, 0.4, 0.6, 0.8, 1.0, 1.4, 1.8, 1.8, 1.4, 1.0, 0.8, 0.6))
    profile = ItemProfile(
        "S", NegativeBinomialDemand(20.0, 5.0, season), (0, 0, 0, 0.3, 0.4, 0.3), 0.05, 2.0
    )
    scenarios = ScenarioSet("tune", seed=1, n_scenarios=40, horizon_days=730)
    fixed = tune_policy(BaseStock, [profile], scenarios)
    following = tune_policy(Newsvendor, [profile], scenarios)
    assert following.cost[0] < 0.9 * fixed.cost[0]


# --- Evaluation harness ---------------------------------------------------------------


def test_evaluate_runs_every_policy_on_the_same_scenarios() -> None:
    profiles = [instance("poisson", 4, 1), instance("poisson", 9, 2)]
    scenarios = ScenarioSet("test", seed=3, n_scenarios=50, horizon_days=1000)
    optimal, _ = optimal_policy(profiles)
    result = evaluate(
        {
            "optimal": optimal,
            "base_stock": BaseStock([11.0, 17.0]),
            "twin": BaseStock([11.0, 17.0]),
        },
        profiles,
        scenarios,
    )
    assert result.scenario_set == "test"
    assert result.item_days == 3 * 2 * 50 * (1000 + 30)
    summary = result.summary()
    assert list(summary.index) == ["optimal", "base_stock", "twin"]
    rows = summary.to_dict("index")
    assert rows["optimal"]["cost_per_day"] < rows["base_stock"]["cost_per_day"]
    assert 0 < rows["optimal"]["fill_rate"] < 1

    better = result.compare("optimal", "base_stock")
    assert better.verdict == "optimal beats base_stock"
    assert better.total < 0 and better.total_high < 0
    assert better.labels.tolist() == ["win", "win"]
    assert (better.low <= better.difference).all() and (better.difference <= better.high).all()

    worse = result.compare("base_stock", "optimal")
    assert worse.verdict == "optimal beats base_stock"
    assert worse.counts == {"win": 0, "tie": 0, "loss": 2}
    assert worse.total == pytest.approx(-better.total)

    same = result.compare("base_stock", "twin")
    assert same.verdict == "base_stock and twin are indistinguishable"
    assert same.counts == {"win": 0, "tie": 2, "loss": 0}
    with pytest.raises(ValueError, match="nothing to evaluate"):
        evaluate({}, profiles, scenarios)


def test_paired_comparison_sees_what_an_unpaired_one_would_miss() -> None:
    """Costs vary a lot between scenarios but the gap between two policies does not."""
    rng = np.random.default_rng(0)
    scenario_effect = rng.normal(100, 30, size=(1, 200))
    a = scenario_effect + rng.normal(0.0, 0.5, size=(1, 200))
    b = scenario_effect + 1.0 + rng.normal(0.0, 0.5, size=(1, 200))
    low, high = paired_bootstrap(a - b, seed=1)
    assert low[0] < -1 < high[0]
    assert high[0] < 0  # a is clearly cheaper although the scenarios differ by far more
    assert high[0] - low[0] < 0.5
    again = paired_bootstrap(a - b, seed=1)
    np.testing.assert_array_equal(again[0], low)  # reproducible


def test_bootstrap_interval_covers_the_true_mean_about_as_often_as_stated() -> None:
    rng = np.random.default_rng(1)
    differences = rng.normal(0.3, 2.0, size=(400, 60))
    low, high = paired_bootstrap(differences, n_resamples=1000, seed=2)
    coverage = ((low <= 0.3) & (high >= 0.3)).mean()
    assert 0.90 <= coverage <= 0.98
