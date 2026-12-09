"""Exact optima, myopic policies and the projected inventory level on small instances.

Requirements FR-POL-03, FR-POL-06 and FR-POL-11. Milestone M2 acceptance: the
published optimal costs of the classic lost-sales test bed are reproduced.
"""

from __future__ import annotations

import numpy as np
import pytest
from scipy import stats

from replenishlab.policies import (
    LostSalesGrid,
    Myopic,
    ProjectedInventoryLevel,
    SmallInstanceError,
    TablePolicy,
    optimal_policy,
    solve_backlog,
    solve_lost_sales,
)
from replenishlab.sim import (
    HurdleDemand,
    ItemBatch,
    ItemProfile,
    NegativeBinomialDemand,
    ScenarioSet,
    Seasonality,
    constant_lead_time,
    simulate,
)
from tests.instances import LEAD_TIMES, MYOPIC, MYOPIC_2, OPTIMAL, PENALTIES, instance

# Published costs are printed to two decimals and accurate to about 0.01.
PUBLISHED_TOLERANCE = 0.015

# Lead times up to 3 solve in under two seconds each; lead time 4 takes minutes.
QUICK = [key for key in OPTIMAL if key[2] <= 3]
SLOW = [key for key in OPTIMAL if key not in QUICK]


@pytest.mark.parametrize("key", QUICK, ids=lambda key: f"{key[0]} p={key[1]} L={key[2]}")
def test_published_optimal_costs_are_reproduced(key: tuple[str, int, int]) -> None:
    assert solve_lost_sales(instance(*key)).cost == pytest.approx(
        OPTIMAL[key], abs=PUBLISHED_TOLERANCE
    )


@pytest.mark.slow
@pytest.mark.parametrize("key", SLOW, ids=lambda key: f"{key[0]} p={key[1]} L={key[2]}")
def test_published_optimal_costs_are_reproduced_on_the_large_instances(
    key: tuple[str, int, int],
) -> None:
    solution = solve_lost_sales(instance(*key), tolerance=1e-5)
    assert solution.cost == pytest.approx(OPTIMAL[key], abs=PUBLISHED_TOLERANCE)


def test_test_bed_is_complete() -> None:
    assert len(OPTIMAL) == 2 * len(PENALTIES) * len(LEAD_TIMES) == 32
    assert len(QUICK) + len(SLOW) == 32


SIMULATED = [("poisson", 4, 1), ("poisson", 9, 2), ("poisson", 19, 3), ("geometric", 4, 2)]


@pytest.fixture(scope="module")
def test_bed_runs() -> dict[str, np.ndarray]:
    """Optimal and myopic policies simulated on the same long scenarios."""
    profiles = [instance(*key) for key in SIMULATED]
    scenarios = ScenarioSet("test", seed=11, n_scenarios=100, horizon_days=4000, warmup_days=200)
    streams, batch = scenarios.sample(profiles), ItemBatch.from_profiles(profiles, 100)
    optimal, exact = optimal_policy(profiles)
    policies = {"optimal": optimal, "myopic": Myopic(profiles, 1), "myopic_2": Myopic(profiles, 2)}
    runs = {
        name: simulate(batch, streams, policy).cost_per_day.reshape(len(profiles), 100)
        for name, policy in policies.items()
    }
    runs["exact"] = exact
    return runs


def test_simulator_and_dynamic_programming_agree(test_bed_runs: dict[str, np.ndarray]) -> None:
    """Two independent implementations of the dynamics give the same cost.

    The exact cost comes from the solver's own transition tables; the
    simulated one from running the solver's policy in the simulator.
    """
    simulated = test_bed_runs["optimal"]
    mean = simulated.mean(axis=1)
    standard_error = simulated.std(axis=1, ddof=1) / np.sqrt(simulated.shape[1])
    exact = test_bed_runs["exact"]
    assert (np.abs(mean - exact) <= 4 * standard_error + 0.002 * exact).all(), (mean, exact)
    for key, cost in zip(SIMULATED, mean, strict=True):
        assert cost == pytest.approx(OPTIMAL[key], rel=0.01)


def test_myopic_policies_match_their_published_costs(test_bed_runs: dict[str, np.ndarray]) -> None:
    for name, published in (("myopic", MYOPIC), ("myopic_2", MYOPIC_2)):
        costs = test_bed_runs[name].mean(axis=1)
        for key, cost in zip(SIMULATED, costs, strict=True):
            assert cost == pytest.approx(published[key], rel=0.01), (name, key)
    # Looking two periods ahead is never worse here, and the optimum is never beaten.
    optimal = test_bed_runs["optimal"].mean(axis=1)
    assert (test_bed_runs["myopic_2"].mean(axis=1) <= test_bed_runs["myopic"].mean(axis=1)).all()
    assert (optimal <= test_bed_runs["myopic_2"].mean(axis=1) + 1e-9).all()


def test_a_larger_grid_does_not_change_the_optimum() -> None:
    profile = instance("poisson", 9, 2)
    default = LostSalesGrid(profile)
    wider = LostSalesGrid(profile, max_position=default.top + 8)
    assert wider.solve().cost == pytest.approx(default.solve().cost, rel=1e-5)


def test_optimal_orders_respect_the_hard_constraints() -> None:
    free = solve_lost_sales(instance("poisson", 9, 2))
    packed = solve_lost_sales(instance("poisson", 9, 2, pack_size=6.0, moq=12.0))
    orders = packed.policy.tables[0]  # type: ignore[attr-defined]
    assert set(np.unique(orders)) <= {0.0, 12.0, 18.0, 24.0, 30.0, 36.0}
    assert packed.cost > free.cost
    capped = solve_lost_sales(instance("poisson", 9, 2, max_order_qty=6.0))
    assert capped.policy.tables[0].max() <= 6  # type: ignore[attr-defined]
    assert capped.cost >= free.cost


def test_a_fixed_order_cost_makes_the_optimum_order_in_batches() -> None:
    plain = solve_lost_sales(instance("poisson", 9, 1))
    costly = solve_lost_sales(instance("poisson", 9, 1, fixed_order_cost=20.0))
    orders = costly.policy.tables[0]  # type: ignore[attr-defined]
    assert costly.cost > plain.cost
    assert orders[0] > plain.policy.tables[0][0]  # type: ignore[attr-defined]
    assert (orders == 0).sum() > (plain.policy.tables[0] == 0).sum()  # type: ignore[attr-defined]


@pytest.mark.parametrize(("penalty", "lead"), [(4, 0), (4, 2), (9, 1), (19, 4)])
def test_backlog_optimum_is_the_newsvendor_quantile(penalty: int, lead: int) -> None:
    """With backlog, constant lead time and no fixed cost, base-stock at the p/(p+h)
    quantile of demand over L + 1 days is optimal, and its cost has a closed form."""
    profile = instance("poisson", penalty, lead, shortage_mode="backlog")
    solution = solve_backlog(profile)
    mean = 5 * (lead + 1)
    level = stats.poisson.ppf(penalty / (penalty + 1), mean)
    demand = np.arange(400)
    exact = (
        np.maximum(level - demand, 0) + penalty * np.maximum(demand - level, 0)
    ) @ stats.poisson.pmf(demand, mean)
    assert solution.cost == pytest.approx(exact, rel=1e-6)
    table = solution.policy.tables[0]  # type: ignore[attr-defined]
    lowest = solution.policy.lowest[0]  # type: ignore[attr-defined]
    positions = np.arange(lowest, lowest + len(table))
    np.testing.assert_array_equal(table, np.maximum(positions, level))


def test_backlog_with_a_fixed_cost_gives_a_min_max_policy() -> None:
    profile = instance("poisson", 9, 1, shortage_mode="backlog", fixed_order_cost=30.0)
    solution = solve_backlog(profile)
    table = solution.policy.tables[0]  # type: ignore[attr-defined]
    lowest = solution.policy.lowest[0]  # type: ignore[attr-defined]
    positions = np.arange(lowest, lowest + len(table))
    ordering = table > positions
    reorder_point = positions[ordering].max()
    assert ordering[positions <= reorder_point].all()  # order at or below s ...
    assert len(np.unique(table[ordering])) == 1  # ... always up to the same S
    assert table[ordering][0] - reorder_point > 5  # in batches of more than a day of demand
    assert solution.cost > solve_backlog(instance("poisson", 9, 1, shortage_mode="backlog")).cost


def test_projection_and_myopic_order_with_a_lead_time_of_one() -> None:
    """With L = 1 the stock when the order arrives is what today's demand leaves."""
    profile = instance("poisson", 4, 1)
    grid = LostSalesGrid(profile)
    demand = stats.poisson(5)
    stock = np.arange(grid.size)
    expected_left = np.array(
        [(np.maximum(x - np.arange(60), 0) @ demand.pmf(np.arange(60))) for x in stock]
    )
    np.testing.assert_allclose(grid.projected_on_hand(), expected_left, atol=1e-9)
    # Myopic with L = 1 is a newsvendor on tomorrow's stock: the order grows as stock falls.
    order = grid.myopic(1)
    assert order[0] == demand.ppf(4 / 5)
    assert (np.diff(order) <= 0).all()


def test_projected_inventory_level_orders_the_gap_to_its_level() -> None:
    profiles = [instance("poisson", 4, 2)]
    policy = ProjectedInventoryLevel.for_profiles(profiles, 7.0)
    batch = ItemBatch.from_profiles(profiles, 50)
    streams = ScenarioSet("validation", seed=1, n_scenarios=50, horizon_days=2000).sample(profiles)
    cost = float(simulate(batch, streams, policy).cost_per_day.mean())
    optimal = float(simulate(batch, streams, optimal_policy(profiles)[0]).cost_per_day.mean())
    # A good level puts this rule within 2% of the optimum on this instance.
    assert optimal <= cost <= 1.02 * optimal
    space = ProjectedInventoryLevel.tuning_space(profiles)
    assert space.lower[0, 0] <= 7 <= space.upper[0, 0]


def test_table_policy_clips_states_outside_its_grid() -> None:
    profile = instance("poisson", 4, 2)
    table = np.arange(9.0).reshape(3, 3)
    batch = ItemBatch.from_profiles([profile], 1)
    streams = ScenarioSet("validation", seed=1, n_scenarios=1, horizon_days=5).sample([profile])
    run = simulate(batch, streams, TablePolicy([table]), record=True)
    assert run.records["raw_order"].max() <= 8
    with pytest.raises(ValueError, match="tables for"):
        simulate(batch, streams, TablePolicy([table, table]))


@pytest.mark.parametrize(
    ("profile", "reason"),
    [
        (
            ItemProfile("A", NegativeBinomialDemand(5.0), (0.0, 0.5, 0.5), 1.0, 4.0),
            "lead time must be constant",
        ),
        (
            ItemProfile(
                "A",
                NegativeBinomialDemand(5.0),
                constant_lead_time(1),
                1.0,
                4.0,
                review_period_days=7,
            ),
            "review period",
        ),
        (
            ItemProfile(
                "A",
                HurdleDemand(
                    0.5, 2.0, seasonality=Seasonality(weekday=(2.0, 1, 1, 1, 1, 0.5, 0.5))
                ),
                constant_lead_time(1),
                1.0,
                4.0,
            ),
            "no seasonality",
        ),
        (instance("poisson", 4, 1, shortage_mode="backlog"), "shortage mode"),
        (
            ItemProfile("A", NegativeBinomialDemand(5.0), constant_lead_time(0), 1.0, 4.0),
            "at least one day",
        ),
    ],
)
def test_exact_methods_refuse_what_they_cannot_handle(profile: ItemProfile, reason: str) -> None:
    with pytest.raises(SmallInstanceError, match=reason):
        LostSalesGrid(profile)


def test_tables_that_would_not_fit_are_refused() -> None:
    big = ItemProfile("A", NegativeBinomialDemand(400.0), constant_lead_time(4), 1.0, 9.0)
    with pytest.raises(SmallInstanceError, match="too large"):
        LostSalesGrid(big)
    with pytest.raises(ValueError, match="one or two"):
        LostSalesGrid(instance("poisson", 4, 1)).myopic(3)
