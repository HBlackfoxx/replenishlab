"""A forecast that follows recent sales: the factor, the wrapper, and where it is used.

Requirement FR-POL-12; policies specification, section 11.
"""

from __future__ import annotations

import dataclasses
import datetime as dt

import numpy as np
import pytest

from replenishlab.evaluate import SHOCKS, StudyConfig, run_study
from replenishlab.evaluate.study import LABELS, SENSING, default_policies, tune_named
from replenishlab.evaluate.suites import lost_sales_testbed
from replenishlab.policies import Newsvendor, Sensing, explain
from replenishlab.policies.sensing import HIGHEST, LOWEST, WINDOW_DAYS
from replenishlab.sim import (
    BulkDemand,
    ItemBatch,
    ItemProfile,
    NegativeBinomialDemand,
    Observation,
    ScenarioSet,
    constant_lead_time,
    simulate,
)
from replenishlab.sim.snapshot import snapshot_observation
from tests.test_sim_engine import run_single

TODAY = dt.date(2026, 12, 10)
MEAN = 3.0


def item() -> ItemProfile:
    """Poisson demand of three a day: 84 expected over the 28 days of the window."""
    return ItemProfile("A", NegativeBinomialDemand(MEAN), constant_lead_time(2), 1.0, 10.0)


def observed(sales: object, empty: object = None, days: int = WINDOW_DAYS) -> Observation:
    history = np.broadcast_to(np.asarray(sales, dtype=np.float64), (1, days))
    marks = None if empty is None else np.broadcast_to(np.asarray(empty, dtype=bool), (1, days))
    batch = ItemBatch.from_profiles([item()], 1)
    return snapshot_observation(batch, TODAY, on_hand=[0.0], sales=history, empty=marks)


def factor(sales: object, empty: object = None) -> float:
    policy = Sensing(Newsvendor())
    observation = observed(sales, empty)
    policy.reset(observation.batch)
    return float(policy.factor(observation)[0])


# --------------------------------------------------------------------------- the factor


def test_sales_as_expected_leave_the_forecast_alone() -> None:
    assert factor(MEAN) == 1.0
    # 10% above the expected over four weeks is within what chance gives.
    assert factor(MEAN * 1.1) == 1.0


def test_the_factor_follows_sales_that_clearly_moved() -> None:
    # (168 sold + 4) / (84 expected + 4): the prior of four sales pulls towards one.
    assert factor(2 * MEAN) == pytest.approx(172 / 88)
    assert factor(MEAN / 2) == pytest.approx(46 / 88)
    # Pulled towards one from both sides.
    assert factor(2 * MEAN) < 2 and factor(MEAN / 2) > 0.5


def test_the_factor_stays_within_its_bounds() -> None:
    assert factor(0.0) == LOWEST
    assert factor(1000.0) <= HIGHEST
    assert LOWEST < factor(MEAN / 2) < 1 < factor(2 * MEAN) < HIGHEST


def test_one_enormous_day_is_not_a_new_level() -> None:
    sales = np.full(WINDOW_DAYS, MEAN)
    sales[5] = 500.0
    assert factor(sales) == 1.0


def test_a_fast_steady_seller_that_moved_is_not_taken_for_large_orders() -> None:
    # Four hundred a day, Poisson: four standard deviations are a fifth of a day's sales.
    fast = ItemProfile("F", NegativeBinomialDemand(400.0), constant_lead_time(2), 1.0, 10.0)
    batch = ItemBatch.from_profiles([fast], 1)
    history = np.full((1, WINDOW_DAYS), 800.0)
    observation = snapshot_observation(batch, TODAY, on_hand=[0.0], sales=history)
    policy = Sensing(Newsvendor())
    policy.reset(batch)
    assert float(policy.factor(observation)[0]) == pytest.approx(2.0, abs=0.01)


def test_days_with_an_empty_shelf_cannot_lower_the_forecast() -> None:
    # A shelf empty for four weeks sold little: that says nothing about demand.
    assert factor(0.0, empty=True) == 1.0
    assert factor(1.0, empty=True) == 1.0
    assert factor(1.0, empty=False) < 1.0
    # Selling more than expected and still running out is evidence of more demand.
    assert factor(2 * MEAN, empty=True) == factor(2 * MEAN)


def test_a_variable_item_needs_more_sales_to_move() -> None:
    steady = ItemProfile("A", NegativeBinomialDemand(MEAN), constant_lead_time(2), 1.0, 10.0)
    lumpy = ItemProfile("B", NegativeBinomialDemand(MEAN, 0.5), constant_lead_time(2), 1.0, 10.0)
    batch = ItemBatch.from_profiles([steady, lumpy], 1)
    sales = np.full((2, WINDOW_DAYS), MEAN * 1.6)
    observation = snapshot_observation(batch, TODAY, on_hand=[0.0, 0.0], sales=sales)
    policy = Sensing(Newsvendor())
    policy.reset(batch)
    moved = policy.factor(observation)
    assert 1.0 <= moved[1] < moved[0]


def test_occasional_large_orders_are_left_out_of_what_was_expected() -> None:
    """Sales count without the large days, so the expected must leave them out too."""
    ordinary = NegativeBinomialDemand(MEAN)
    bulk = ItemProfile("A", BulkDemand(ordinary, 0.02, (400.0,)), constant_lead_time(2), 1.0, 10.0)
    batch = ItemBatch.from_profiles([bulk], 1)
    sales = np.full((1, WINDOW_DAYS), MEAN)
    observation = snapshot_observation(batch, TODAY, on_hand=[0.0], sales=sales)
    assert observation.recent(WINDOW_DAYS)[1][0].tolist() == [MEAN] * WINDOW_DAYS
    policy = Sensing(Newsvendor())
    policy.reset(batch)
    # Four ordinary weeks of an item that averages 11 a day with its large orders.
    assert policy.factor(observation)[0] == 1.0

    seen: list[float] = []

    class Probe:
        history_days = 1

        def reset(self, batch: ItemBatch) -> None:
            pass

        def act(self, observation: Observation) -> np.ndarray:
            seen.extend(observation.recent(1)[1][0].tolist())
            return np.zeros(1)

    scenarios = ScenarioSet("validation", 5, 2, horizon_days=30)
    simulate(ItemBatch.from_profiles([bulk], 2), scenarios.sample([bulk]), Probe())
    assert set(seen) == {MEAN}


# --------------------------------------------------------------------------- the wrapper


def test_the_wrapped_policy_sees_the_corrected_forecast() -> None:
    plain, following = Newsvendor(), Sensing(Newsvendor())
    steady, risen = observed(MEAN), observed(2 * MEAN)
    for policy in (plain, following):
        policy.reset(steady.batch)
    assert following.act(steady)[0] == plain.act(steady)[0]

    by = following.factor(risen)[0]
    # For a Poisson count the spread grows with the square root of the level.
    corrected = dataclasses.replace(
        risen, mu_pi=risen.mu_pi * by, sigma_pi=risen.sigma_pi * np.sqrt(by)
    )
    assert following.act(risen)[0] == plain.act(corrected)[0] > plain.act(risen)[0]


def test_the_explanation_shows_the_forecast_the_rule_really_used() -> None:
    """FR-POL-09: the figures of the sentence must add up for the planner."""
    following = Sensing(Newsvendor())
    risen = observed(2 * MEAN)
    following.reset(risen.batch)
    told = explain(following, risen, reference_name=None)[0]
    by = float(following.factor(risen)[0])
    assert told.forecast_factor == pytest.approx(by)
    assert told.expected_demand == pytest.approx(risen.mu_pi[0] * by)
    assert told.target == pytest.approx(told.expected_demand + told.safety_stock)
    assert f"Expected demand follows recent sales: {by:.2f} times the fitted forecast" in told.text
    steady = explain(following, observed(MEAN), reference_name=None)[0]
    assert steady.forecast_factor == 1.0
    assert "follows recent sales" not in steady.text


def test_the_wrapper_keeps_the_history_its_policy_needs_and_follows_a_subset() -> None:
    policy = Sensing(Newsvendor(), window=14, strength=2.0)
    assert policy.history_days == 14
    part = policy.subset(np.array([0]))
    assert isinstance(part, Sensing)
    assert (part.window, part.strength) == (14, 2.0)
    with pytest.raises(ValueError, match="window"):
        Sensing(Newsvendor(), window=0)


def test_a_run_gives_sales_expected_sales_and_empty_shelves() -> None:
    seen: list[tuple[list[float], list[float], list[bool]]] = []

    class Probe:
        history_days = 3

        def reset(self, batch: ItemBatch) -> None:
            pass

        def act(self, observation: Observation) -> np.ndarray:
            sold, expected, empty = observation.recent(3)
            seen.append((sold[0].tolist(), expected[0].tolist(), empty[0].tolist()))
            with pytest.raises(ValueError, match="exceeds the history"):
                observation.recent(4)
            return np.zeros(1)

    # Six on hand and nothing ordered: sells 5, then 1, then nothing.
    run_single([5, 1, 4, 2], 1, Probe(), on_hand=6.0)
    assert seen[0] == ([], [], [])
    assert seen[1] == ([5.0], [MEAN], [False])
    # The most recent day comes first; the shelf was empty at the end of the last two.
    assert seen[3] == ([0.0, 1.0, 5.0], [MEAN] * 3, [True, True, False])


def test_a_reported_state_marks_empty_shelves_and_unreported_days() -> None:
    batch = ItemBatch.from_profiles([item()], 1)
    observation = snapshot_observation(
        batch,
        TODAY,
        on_hand=[0.0],
        sales=[[7.0, 7.0, 1.0, 9.0]],
        empty=[[False, False, True, False]],
        reported=[[False, False, True, True]],
    )
    sold, expected, empty = observation.recent(4)
    assert sold[0].tolist() == [9.0, 1.0, 7.0, 7.0]
    assert empty[0].tolist() == [False, True, False, False]
    # A day nobody reported is taken as expected: it is evidence of nothing.
    assert expected[0].tolist() == [MEAN, MEAN, 7.0, 7.0]
    with pytest.raises(RuntimeError, match="sales history"):
        snapshot_observation(batch, TODAY, on_hand=[0.0]).recent(1)


# --------------------------------------------------------------------------- in simulation


def cost(policy: object, items: list[ItemProfile], shock: str | None = None) -> float:
    scenarios = ScenarioSet("validation", 3, 8, horizon_days=240)
    batch = ItemBatch.from_profiles(items, scenarios.n_scenarios)
    streams = scenarios.sample(items)
    if shock is not None:
        streams = next(s for s in SHOCKS if s.id == shock).apply(streams, batch)
    return float(simulate(batch, streams, policy).cost_per_day.mean())  # type: ignore[arg-type]


def test_following_sales_pays_when_demand_moves_and_costs_little_when_it_does_not() -> None:
    items = lost_sales_testbed()[:8]
    plain, following = Newsvendor(), Sensing(Newsvendor())
    assert cost(following, items, "X1") < 0.95 * cost(plain, items, "X1")
    assert cost(following, items, "X2") < 0.95 * cost(plain, items, "X2")
    assert cost(following, items) < 1.03 * cost(plain, items)


# --------------------------------------------------------------------------- in a study


def test_a_study_tunes_and_reports_the_rule_that_follows_sales() -> None:
    items = lost_sales_testbed()[:3]
    assert SENSING in default_policies(items)
    tune_set = ScenarioSet("tune", 1, 2, horizon_days=120)
    tuned = tune_named(SENSING, items, tune_set)
    assert isinstance(tuned.policy, Sensing)
    assert tuned.theta.shape == (3, 1)

    config = StudyConfig(
        scenarios=4,
        horizon_days=120,
        tune_scenarios=2,
        tune_horizon_days=120,
        resamples=100,
        policies=("newsvendor", SENSING),
    )
    study = run_study(items, config)
    outcome = study.outcomes[SENSING]
    assert outcome.label == LABELS[SENSING]
    assert outcome.cost.shape == (3, 4)
    assert outcome.tuning_evaluations > 0
    assert set(outcome.stress) == {shock.id for shock in SHOCKS}
