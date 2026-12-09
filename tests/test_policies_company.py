"""C8, the company's stated rule (FR-POL-05)."""

from __future__ import annotations

import datetime as dt

import numpy as np
import pandas as pd
import pytest

from replenishlab.policies import BaseStock, CompanyPolicy, MinMax, ReorderPointFixedQty
from replenishlab.sim import (
    ItemBatch,
    ItemProfile,
    NegativeBinomialDemand,
    ScenarioSet,
    SimState,
    constant_lead_time,
    replay_streams,
    simulate,
)

START = dt.date(2025, 1, 1)


def profile(item_id: str, review: int = 1) -> ItemProfile:
    return ItemProfile(
        item_id,
        NegativeBinomialDemand(4.0, 3.0),
        constant_lead_time(2),
        holding_cost=1.0,
        shortage_cost=9.0,
        review_period_days=review,
    )


TABLE = pd.DataFrame(
    {
        "item_id": ["up_to", "fixed", "min_max", "elsewhere"],
        "location_id": ["MAIN", "MAIN", "MAIN", "STORE"],
        "policy_type": ["order_up_to", "reorder_point_fixed_qty", "min_max", "min_max"],
        "min_qty": [np.nan, 8.0, 10.0, 1.0],
        "max_qty": [30.0, np.nan, 25.0, 2.0],
        "order_qty": [np.nan, 12.0, np.nan, np.nan],
        "review_period_days": [7, 1, 1, 1],
    }
)
PROFILES = [profile("min_max"), profile("fixed"), profile("up_to", review=7)]


def orders(policy: CompanyPolicy, item: ItemProfile, on_hand: float, days: int = 8) -> list[float]:
    """Orders of one item with no demand at all, from a given stock."""
    streams = replay_streams(np.zeros((1, days)), np.full((1, days), 2), START)
    start = SimState(np.array([on_hand]), np.zeros(1), np.zeros((1, 1)))
    run = simulate(ItemBatch.from_profiles([item]), streams, policy, start=start, record=True)
    return [float(q) for q in run.records["order"][0]]


def test_rules_are_read_from_the_table_in_the_order_of_the_items() -> None:
    policy = CompanyPolicy.from_table(TABLE, PROFILES)
    assert policy.policy_type == ("min_max", "reorder_point_fixed_qty", "order_up_to")
    assert policy.trigger.tolist() == [10.0, 8.0, np.inf]
    assert policy.up_to.tolist() == [25.0, 0.0, 30.0]
    assert policy.quantity.tolist() == [0.0, 12.0, 0.0]
    assert policy.name == "company"
    assert CompanyPolicy.stated(TABLE, [*PROFILES, profile("unknown")]) == [True] * 3 + [False]


def test_min_max_orders_up_to_the_maximum_at_or_below_the_minimum() -> None:
    policy = CompanyPolicy.from_table(TABLE, [PROFILES[0]])
    assert orders(policy, PROFILES[0], on_hand=11.0) == [0.0] * 8
    # At the minimum the rule fires; the position is then 25 and it stays quiet.
    assert orders(policy, PROFILES[0], on_hand=10.0) == [15.0, *[0.0] * 7]


def test_fixed_quantity_rule_orders_the_same_quantity_each_time() -> None:
    policy = CompanyPolicy.from_table(TABLE, [PROFILES[1]])
    assert orders(policy, PROFILES[1], on_hand=8.0) == [12.0, *[0.0] * 7]
    # What is on order counts: the next day the position is 12 and nothing is ordered.
    assert orders(policy, PROFILES[1], on_hand=0.0)[:2] == [12.0, 0.0]
    assert orders(policy, PROFILES[1], on_hand=9.0) == [0.0] * 8


def test_order_up_to_orders_at_every_review_and_only_then() -> None:
    policy = CompanyPolicy.from_table(TABLE, [PROFILES[2]])
    # Reviewed every seven days: the first day, then day 7, when nothing is missing.
    assert orders(policy, PROFILES[2], on_hand=18.0) == [12.0, *[0.0] * 7]


def test_the_company_rules_match_the_classical_policies_they_are() -> None:
    """Simulated on the same scenarios, each stated rule costs what its classical twin costs."""
    scenarios = ScenarioSet("tune", seed=5, n_scenarios=20, horizon_days=200)
    pairs = [
        (PROFILES[0], MinMax(10.0, 25.0)),
        (PROFILES[1], ReorderPointFixedQty(8.0, 12.0)),
        (PROFILES[2], BaseStock(30.0)),
    ]
    for item, classical in pairs:
        batch = ItemBatch.from_profiles([item], 20)
        streams = scenarios.sample([item])
        stated = simulate(batch, streams, CompanyPolicy.from_table(TABLE, [item]))
        reference = simulate(batch, streams, classical)
        np.testing.assert_array_equal(stated.cost, reference.cost)


def test_an_item_without_a_rule_is_an_error() -> None:
    with pytest.raises(KeyError, match="no stated rule"):
        CompanyPolicy.from_table(TABLE, [profile("unknown")])


def test_a_rule_without_its_parameters_or_of_an_unknown_type_is_rejected() -> None:
    with pytest.raises(ValueError, match="lacks a parameter"):
        CompanyPolicy(["min_max"], [np.nan], [10.0], [np.nan])
    with pytest.raises(ValueError, match="unknown policy type"):
        CompanyPolicy(["magic"], [1.0], [2.0], [3.0])
