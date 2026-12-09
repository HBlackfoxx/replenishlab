"""The simulator: event order, costs, conservation of stock, scenario sets, speed.

Requirements FR-SIM-01 to FR-SIM-06, NFR-01 and NFR-02.
"""

from __future__ import annotations

import datetime as dt
import math
import time
from collections.abc import Sequence

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from scipy import stats

from replenishlab.policies import BaseStock, CappedBaseStock, ConstantOrder
from replenishlab.sim import (
    HurdleDemand,
    ItemBatch,
    ItemProfile,
    NegativeBinomialDemand,
    Observation,
    ScenarioSet,
    SimOptions,
    SimState,
    Trajectory,
    constant_lead_time,
    default_warmup_days,
    replay_streams,
    simulate,
    violates_constraints,
)
from replenishlab.sim.engine import initial_state

START = dt.date(2025, 1, 1)


def run_single(
    demand: Sequence[float],
    lead: Sequence[int] | int,
    policy: object,
    *,
    on_hand: float = 0.0,
    options: SimOptions | None = None,
    **profile: object,
) -> Trajectory:
    """One item on a hand-written history, from a known stock and an empty pipeline."""
    days = len(demand)
    leads = [lead] * days if isinstance(lead, int) else list(lead)
    settings_ = {"holding_cost": 1.0, "shortage_cost": 10.0, **profile}
    item = ItemProfile(
        "A",
        NegativeBinomialDemand(3.0),
        constant_lead_time(max(leads)),
        **settings_,  # type: ignore[arg-type]
    )
    streams = replay_streams(np.array([demand], dtype=np.float64), np.array([leads]), START)
    start = SimState(np.array([on_hand]), np.zeros(1), np.zeros((1, 1)))
    return simulate(
        ItemBatch.from_profiles([item]),
        streams,
        policy,  # type: ignore[arg-type]
        start=start,
        options=options,
        record=True,
    )


def test_event_order_and_costs_under_lost_sales() -> None:
    """Receive, order, demand; an order with lead time 2 placed on day t serves day t+2."""
    run = run_single([3] * 6, 2, BaseStock(8.0), on_hand=5.0)
    records = run.records
    assert records["order"][0].tolist() == [3, 3, 2, 3, 3, 2]
    assert records["received"][0].tolist() == [0, 0, 3, 3, 2, 3]
    assert records["sales"][0].tolist() == [3, 2, 3, 3, 2, 3]
    assert records["unmet"][0].tolist() == [0, 1, 0, 0, 1, 0]
    assert records["on_hand"][0].tolist() == [2, 0, 0, 0, 0, 0]
    assert records["backlog"][0].tolist() == [0] * 6
    # Holding 1 per unit left, shortage 10 per unit lost.
    assert records["cost"][0].tolist() == [2, 10, 0, 0, 10, 0]
    assert run.cost[0] == 22
    assert run.fill_rate[0] == pytest.approx(16 / 18)
    assert run.stockout_days[0] == 2
    assert run.orders[0] == 6


def test_backlog_waits_and_is_charged_every_day() -> None:
    run = run_single([3] * 6, 2, BaseStock(8.0), on_hand=5.0, shortage_mode="backlog")
    records = run.records
    # The unit short on day 1 is served from the receipt of day 2, and so on.
    assert records["backlog"][0].tolist() == [0, 1, 1, 1, 1, 1]
    assert records["sales"][0].tolist() == [3, 2, 2, 2, 2, 2]
    assert records["order"][0].tolist() == [3, 3, 3, 3, 3, 3]
    assert records["cost"][0].tolist() == [2, 10, 10, 10, 10, 10]


def test_fixed_order_cost_is_paid_per_order() -> None:
    run = run_single([3] * 6, 1, ConstantOrder(3.0), on_hand=3.0, fixed_order_cost=7.0)
    assert run.ordering_cost[0] == 6 * 7
    assert run.cost[0] == run.holding_cost[0] + run.shortage_cost[0] + run.ordering_cost[0]


def test_lead_time_zero_arrives_before_the_demand_of_the_day() -> None:
    run = run_single([3] * 4, 0, BaseStock(5.0))
    assert run.records["order"][0].tolist() == [5, 3, 3, 3]
    assert run.records["received"][0].tolist() == [5, 3, 3, 3]
    assert run.unmet[0] == 0


def test_orders_cross_unless_forbidden() -> None:
    leads = [5, 1, 5, 5, 5, 5, 5]
    crossing = run_single([0] * 7, leads, ConstantOrder(1.0))
    assert crossing.records["received"][0].tolist() == [0, 0, 1, 0, 0, 1, 0]
    ordered = run_single([0] * 7, leads, ConstantOrder(1.0), options=SimOptions(no_crossing=True))
    assert ordered.records["received"][0].tolist() == [0, 0, 0, 0, 0, 2, 0]


def test_orders_are_placed_on_review_days_only() -> None:
    run = run_single([2] * 21, 1, BaseStock(30.0), review_period_days=7)
    placed = np.nonzero(run.records["order"][0])[0]
    assert placed.tolist() == [0, 7, 14]


def test_constraint_layer_sits_between_policy_and_order() -> None:
    run = run_single([5] * 8, 1, BaseStock(22.0), pack_size=6.0, moq=12.0, max_order_qty=18.0)
    orders = run.records["order"][0]
    assert orders[0] == 18  # wanted 22: capped at 18, a multiple of 6
    assert set(orders.tolist()) <= {0.0, 12.0, 18.0}
    assert run.adjustment[0] > 0
    assert (run.records["raw_order"][0] != orders).any()


class _Careless:
    """A controller that proposes nonsense, to test what the simulator guarantees anyway."""

    history_days = 0

    def __init__(self, seed: int, scale: float) -> None:
        self.rng = np.random.default_rng(seed)
        self.scale = scale

    def reset(self, batch: ItemBatch) -> None:
        self.rows = batch.size

    def act(self, observation: Observation) -> np.ndarray:
        raw = self.rng.normal(0.5, 1.0, self.rows) * self.scale
        raw[self.rng.random(self.rows) < 0.05] = np.nan
        return raw


@st.composite
def _profiles(draw: st.DrawFn) -> ItemProfile:
    if draw(st.booleans()):
        demand: object = NegativeBinomialDemand(
            draw(st.floats(0.2, 30)), draw(st.sampled_from([math.inf, 0.7, 4.0]))
        )
    else:
        demand = HurdleDemand(draw(st.floats(0.05, 0.9)), draw(st.floats(1, 8)), 2.0)
    weights = np.array(draw(st.lists(st.floats(0.01, 1), min_size=1, max_size=6)))
    pack = float(draw(st.sampled_from([1, 1, 6, 10])))
    moq = pack * draw(st.integers(0, 4))
    has_cap = draw(st.booleans())
    return ItemProfile(
        item_id=f"item-{draw(st.integers(0, 10**6))}",
        demand=demand,  # type: ignore[arg-type]
        lead_time_pmf=tuple(float(w) for w in weights / weights.sum()),
        holding_cost=draw(st.floats(0.01, 2)),
        shortage_cost=draw(st.floats(0.1, 30)),
        fixed_order_cost=draw(st.sampled_from([0.0, 5.0])),
        shortage_mode=draw(st.sampled_from(["lost_sales", "backlog"])),
        pack_size=pack,
        moq=moq,
        max_order_qty=max(moq, pack) * draw(st.integers(1, 20)) if has_cap else math.inf,
        review_period_days=draw(st.sampled_from([1, 1, 3, 7])),
    )


@settings(max_examples=80, deadline=None)
@given(
    profiles=st.lists(_profiles(), min_size=1, max_size=3, unique_by=lambda p: p.item_id),
    seed=st.integers(0, 10**6),
    no_crossing=st.booleans(),
    careless=st.booleans(),
)
def test_stock_is_conserved_in_every_trajectory(
    profiles: list[ItemProfile], seed: int, no_crossing: bool, careless: bool
) -> None:
    """Milestone M2 acceptance: nothing appears or disappears, whatever the policy proposes."""
    scenarios = ScenarioSet("tune", seed=seed, n_scenarios=2, horizon_days=45, warmup_days=10)
    streams = scenarios.sample(profiles)
    batch = ItemBatch.from_profiles(profiles, 2)
    width = int(streams.lead_time.max()) + 1
    start = initial_state(batch, streams, width)
    scale = float(max(p.protection_interval_mean for p in profiles)) + 5.0
    policy: object = (
        _Careless(seed, scale)
        if careless
        else BaseStock([p.protection_interval_mean * 1.5 for p in profiles])
    )
    run = simulate(
        batch,
        streams,
        policy,  # type: ignore[arg-type]
        start=start,
        options=SimOptions(no_crossing=no_crossing),
        record=True,
    )
    r = run.records
    demand, sales, unmet = r["demand"], r["sales"], r["unmet"]
    on_hand, backlog, received, order = r["on_hand"], r["backlog"], r["received"], r["order"]

    assert (on_hand >= 0).all() and (backlog >= 0).all()
    assert ((on_hand == 0) | (backlog == 0)).all()  # never stock and waiting demand together
    assert (sales >= 0).all() and (sales <= demand).all()
    np.testing.assert_array_equal(unmet, demand - sales)

    # Net stock (on hand minus backlog) moves by receipts minus what leaves.
    lost = batch.lost_sales[:, None]
    leaving = np.where(lost, sales, demand)
    net = on_hand - backlog
    before = np.column_stack([start.on_hand - start.backlog, net[:, :-1]])
    np.testing.assert_allclose(net, before + received - leaving, atol=1e-9)
    assert (backlog[batch.lost_sales] == 0).all()

    # Everything ordered is either received or still on its way at the end.
    in_transit_start = start.pipeline.sum(axis=1)
    in_transit_end = run.final_state.pipeline.sum(axis=1)
    np.testing.assert_allclose(
        in_transit_start + order.sum(axis=1), received.sum(axis=1) + in_transit_end, atol=1e-9
    )

    # Orders are feasible and placed on review days only.
    constraints = (batch.pack_size[:, None], batch.moq[:, None], batch.max_order_qty[:, None])
    assert not violates_constraints(order, *constraints).any()
    days = np.arange(order.shape[1])
    off_review = (days[None, :] % batch.review_period[:, None]) != 0
    assert (order[off_review] == 0).all()

    # Totals are the sums of the measured days.
    measured = slice(streams.warmup_days, None)
    np.testing.assert_allclose(run.cost, r["cost"][:, measured].sum(axis=1))
    np.testing.assert_allclose(run.sales, sales[:, measured].sum(axis=1))
    np.testing.assert_allclose(run.stock, on_hand[:, measured].sum(axis=1))


def test_base_stock_under_backlog_matches_the_closed_form() -> None:
    """With backlog and a constant lead time L, the best level is the p/(p+h) quantile of
    demand over L + 1 days, and its cost is known exactly (success criterion S1)."""
    item = ItemProfile(
        "A", NegativeBinomialDemand(5.0), constant_lead_time(2), 1.0, 9.0, shortage_mode="backlog"
    )
    scenarios = ScenarioSet("validation", seed=1, n_scenarios=200, horizon_days=1000)
    streams, batch = scenarios.sample([item]), ItemBatch.from_profiles([item], 200)
    best = stats.poisson.ppf(0.9, 15)
    costs = {
        level: float(simulate(batch, streams, BaseStock(level)).cost_per_day.mean())
        for level in (best - 1, best, best + 1)
    }
    assert min(costs, key=costs.__getitem__) == best
    demand = np.arange(200)
    exact = (np.maximum(best - demand, 0) + 9 * np.maximum(demand - best, 0)) @ stats.poisson.pmf(
        demand, 15
    )
    assert costs[best] == pytest.approx(exact, rel=0.005)


ITEMS = [
    ItemProfile("A", NegativeBinomialDemand(5.0, 2.0), (0.0, 0.2, 0.5, 0.3), 0.1, 3.0),
    ItemProfile("B", HurdleDemand(0.4, 6.0, 2.0), constant_lead_time(9), 0.02, 3.0, pack_size=6),
]


def test_a_scenario_set_always_gives_the_same_streams() -> None:
    scenarios = ScenarioSet("test", seed=7, n_scenarios=3, horizon_days=100)
    first, again = scenarios.sample(ITEMS), scenarios.sample(ITEMS)
    np.testing.assert_array_equal(first.demand, again.demand)
    np.testing.assert_array_equal(first.lead_time, again.lead_time)
    assert first.demand.shape == (6, 100 + first.warmup_days)
    assert first.warmup_days == default_warmup_days(ITEMS) == 30
    assert set(np.unique(first.lead_time[:3])) <= {1, 2, 3}
    assert (first.lead_time[3:] == 9).all()


def test_sets_seeds_and_versions_do_not_share_streams() -> None:
    base = ScenarioSet("test", seed=7, n_scenarios=3, horizon_days=100).sample(ITEMS).demand
    for other in (
        ScenarioSet("tune", seed=7, n_scenarios=3, horizon_days=100),
        ScenarioSet("test", seed=8, n_scenarios=3, horizon_days=100),
        ScenarioSet("test", seed=7, n_scenarios=3, horizon_days=100, version=2),
    ):
        assert not np.array_equal(other.sample(ITEMS).demand, base)


def test_an_items_streams_do_not_depend_on_the_other_items() -> None:
    """One child stream per (set, item, scenario): the item's identity is the key."""
    scenarios = ScenarioSet("test", seed=7, n_scenarios=3, horizon_days=100, warmup_days=30)
    together = scenarios.sample(ITEMS)
    alone = scenarios.sample([ITEMS[1]])
    np.testing.assert_array_equal(together.demand[3:], alone.demand)
    np.testing.assert_array_equal(together.lead_time[3:], alone.lead_time)
    more = ScenarioSet("test", seed=7, n_scenarios=5, horizon_days=100, warmup_days=30)
    np.testing.assert_array_equal(more.sample([ITEMS[1]]).demand[:3], alone.demand)


def test_policies_face_identical_randomness() -> None:
    """Common random numbers (FR-SIM-06): the streams do not depend on the policy."""
    scenarios = ScenarioSet("test", seed=3, n_scenarios=20, horizon_days=200)
    streams, batch = scenarios.sample(ITEMS), ItemBatch.from_profiles(ITEMS, 20)
    one = simulate(batch, streams, BaseStock([20.0, 60.0]), record=True)
    two = simulate(batch, streams, CappedBaseStock([25.0, 70.0], [8.0, 30.0]), record=True)
    np.testing.assert_array_equal(one.records["demand"], two.records["demand"])
    np.testing.assert_array_equal(one.demand, two.demand)
    assert not np.array_equal(one.cost, two.cost)


def test_warmup_is_left_out_of_the_metrics() -> None:
    scenarios = ScenarioSet("test", seed=3, n_scenarios=4, horizon_days=120, warmup_days=40)
    streams, batch = scenarios.sample(ITEMS), ItemBatch.from_profiles(ITEMS, 4)
    run = simulate(batch, streams, BaseStock([20.0, 60.0]), record=True)
    assert (run.n_days, run.warmup_days, run.measured_days) == (160, 40, 120)
    assert run.item_days == 8 * 160
    np.testing.assert_allclose(run.demand, run.records["demand"][:, 40:].sum(axis=1))
    np.testing.assert_allclose(run.cost_per_day, run.records["cost"][:, 40:].mean(axis=1))
    np.testing.assert_allclose(run.average_stock, run.records["on_hand"][:, 40:].mean(axis=1))


def test_random_initial_state_is_centred_on_the_newsvendor_level() -> None:
    scenarios = ScenarioSet("train", seed=1, n_scenarios=500, horizon_days=10)
    streams, batch = scenarios.sample(ITEMS), ItemBatch.from_profiles(ITEMS, 500)
    state = initial_state(batch, streams, 10)
    position = state.on_hand + state.pipeline.sum(axis=1)
    for index, item in enumerate(ITEMS):
        level = item.protection_interval_mean + stats.norm.ppf(item.critical_ratio) * (
            item.protection_interval_std
        )
        rows = position[index * 500 : (index + 1) * 500]
        assert rows.min() >= 0.5 * level - 1 and rows.max() <= 1.5 * level + 1
        assert rows.mean() == pytest.approx(level, rel=0.05)
    assert (state.pipeline[:, 0] == 0).all()
    assert (state.on_hand == np.rint(state.on_hand)).all()


def test_mismatched_streams_are_refused() -> None:
    scenarios = ScenarioSet("test", seed=3, n_scenarios=4, horizon_days=50)
    with pytest.raises(ValueError, match="rows"):
        simulate(ItemBatch.from_profiles(ITEMS, 2), scenarios.sample(ITEMS), BaseStock(10.0))


def test_simulator_reaches_a_million_item_days_per_second() -> None:
    """Milestone M2 acceptance and NFR-02."""
    profiles = [
        ItemProfile(
            f"I{i}", NegativeBinomialDemand(5.0 + i % 20, 4.0), (0, 0, 0.3, 0.4, 0.3), 0.01, 2.0
        )
        for i in range(500)
    ]
    scenarios = ScenarioSet("tune", seed=0, n_scenarios=10, horizon_days=365)
    streams, batch = scenarios.sample(profiles), ItemBatch.from_profiles(profiles, 10)
    policy = CappedBaseStock(60.0, 30.0)
    rates = []
    for _ in range(3):
        started = time.perf_counter()
        run = simulate(batch, streams, policy)
        rates.append(run.item_days / (time.perf_counter() - started))
    assert max(rates) >= 1_000_000, f"{max(rates):,.0f} item-days per second"
