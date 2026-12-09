"""Simulator inputs added for calibration: random yield, stock adjustments, scaled demand.

Requirements FR-SIM-05 and FR-SIM-09, and NFR-01 for the random streams.
"""

from __future__ import annotations

import dataclasses
import datetime as dt

import numpy as np
import pytest

from replenishlab.policies import BaseStock, ConstantOrder
from replenishlab.sim import (
    Calendar,
    ItemBatch,
    ItemProfile,
    NegativeBinomialDemand,
    ScaledDemand,
    ScenarioSet,
    SimState,
    Streams,
    Trajectory,
    child_generator,
    constant_lead_time,
    demand_class,
    simulate,
)

START = dt.date(2025, 1, 1)


def run(
    demand: list[float],
    lead: int,
    policy: object,
    *,
    on_hand: float = 0.0,
    yields: list[float] | None = None,
    adjustments: list[float] | None = None,
    **profile: object,
) -> Trajectory:
    days = len(demand)
    item = ItemProfile(
        "A",
        NegativeBinomialDemand(3.0),
        constant_lead_time(lead),
        holding_cost=1.0,
        shortage_cost=10.0,
        **profile,  # type: ignore[arg-type]
    )
    streams = Streams(
        demand=np.array([demand], dtype=np.float64),
        lead_time=np.full((1, days), lead, dtype=np.int64),
        start_date=START,
        warmup_days=0,
        n_items=1,
        n_scenarios=1,
        yield_factor=None if yields is None else np.array([yields], dtype=np.float64),
        stock_adjustment=None if adjustments is None else np.array([adjustments]),
    )
    start = SimState(np.array([on_hand]), np.zeros(1), np.zeros((1, 1)))
    return simulate(
        ItemBatch.from_profiles([item]),
        streams,
        policy,  # type: ignore[arg-type]
        start=start,
        record=True,
    )


def test_random_yield_delivers_a_share_of_what_was_ordered() -> None:
    """The planner counts the ordered quantity until it arrives; stock gets the yielded one."""
    result = run([0] * 5, 2, ConstantOrder(10.0), yields=[0.5, 1.0, 0.8, 1.0, 1.0])
    assert result.records["order"][0].tolist() == [10] * 5
    assert result.records["received"][0].tolist() == [0, 0, 5, 10, 8]
    assert result.records["on_hand"][0].tolist() == [0, 0, 5, 15, 23]


def test_position_under_random_yield_uses_the_ordered_quantity() -> None:
    # Base stock 20: the first order is 20, of which only half arrives two days later.
    # Until then the position is 20 and nothing more is ordered.
    result = run([0] * 5, 2, BaseStock(20.0), yields=[0.5] * 5)
    assert result.records["order"][0].tolist() == [20, 0, 10, 0, 5]
    assert result.records["received"][0].tolist() == [0, 0, 10, 0, 5]


def test_yield_is_rounded_for_items_counted_in_whole_units() -> None:
    whole = run([0] * 3, 1, ConstantOrder(5.0), yields=[0.5] * 3)
    by_weight = run([0] * 3, 1, ConstantOrder(5.0), yields=[0.5] * 3, integer_units=False)
    assert whole.records["received"][0].tolist() == [0, 3, 3]
    assert by_weight.records["received"][0].tolist() == [0, 2.5, 2.5]


def test_stock_adjustment_changes_stock_before_the_day_starts() -> None:
    result = run([2] * 4, 1, ConstantOrder(0.0), on_hand=10.0, adjustments=[0, -3, 0, -50])
    assert result.records["on_hand"][0].tolist() == [8, 3, 1, 0]
    # The last adjustment could only remove the one unit that was left.
    assert result.records["stock_change"][0].tolist() == [0, -3, 0, -1]
    assert result.unmet[0] == 2


def test_empty_days_count_days_that_end_without_stock() -> None:
    result = run([3, 3, 3, 0], 1, ConstantOrder(0.0), on_hand=6.0)
    assert result.records["on_hand"][0].tolist() == [3, 0, 0, 0]
    assert result.empty_days[0] == 3
    assert result.stockout_days[0] == 1  # only one of them had demand that went unserved
    assert result.empty_day_share[0] == pytest.approx(0.75)


def test_streams_reject_inputs_of_the_wrong_shape() -> None:
    with pytest.raises(ValueError, match="yield_factor"):
        Streams(
            demand=np.zeros((1, 5)),
            lead_time=np.ones((1, 5), dtype=np.int64),
            start_date=START,
            warmup_days=0,
            n_items=1,
            n_scenarios=1,
            yield_factor=np.ones((1, 4)),
        )


def test_a_yield_distribution_adds_draws_without_changing_the_others() -> None:
    plain = ItemProfile(
        "A", NegativeBinomialDemand(4.0, 2.0), (0.0, 0.5, 0.5), holding_cost=1.0, shortage_cost=5.0
    )
    lossy = dataclasses.replace(plain, yield_values=(0.5, 1.0), yield_pmf=(0.25, 0.75))
    scenarios = ScenarioSet("tune", seed=3, n_scenarios=4, horizon_days=400)
    without, with_yield = scenarios.sample([plain]), scenarios.sample([lossy])
    assert without.yield_factor is None
    np.testing.assert_array_equal(without.demand, with_yield.demand)
    np.testing.assert_array_equal(without.lead_time, with_yield.lead_time)
    assert with_yield.yield_factor is not None
    assert set(np.unique(with_yield.yield_factor)) == {0.5, 1.0}
    assert with_yield.yield_factor.mean() == pytest.approx(lossy.yield_mean, abs=0.02)
    assert lossy.has_random_yield
    assert not plain.has_random_yield


def test_profile_rejects_a_yield_that_is_not_a_distribution() -> None:
    with pytest.raises(ValueError, match="yield"):
        ItemProfile(
            "A",
            NegativeBinomialDemand(1.0),
            constant_lead_time(1),
            holding_cost=1.0,
            shortage_cost=1.0,
            yield_values=(0.5, 1.0),
            yield_pmf=(0.5, 0.6),
        )


def test_scaled_demand_is_a_count_on_a_grid() -> None:
    counts = NegativeBinomialDemand(8.0, 2.0)
    scaled = ScaledDemand(counts, 0.25)
    calendar = Calendar.from_start(START, 2000)
    sample = scaled.sample(np.random.default_rng(1), calendar)
    assert np.allclose(sample / 0.25, np.round(sample / 0.25))
    assert scaled.base_mean == pytest.approx(2.0)
    assert scaled.base_variance == pytest.approx(counts.base_variance / 16)
    assert sample.mean() == pytest.approx(2.0, rel=0.1)
    np.testing.assert_allclose(scaled.mean(calendar), 0.25 * counts.mean(calendar))
    np.testing.assert_allclose(scaled.variance(calendar), 0.0625 * counts.variance(calendar))
    with pytest.raises(NotImplementedError):
        scaled.pmf()
    with pytest.raises(ValueError, match="unit"):
        ScaledDemand(counts, 0.0)


def test_child_generators_are_reproducible_and_independent() -> None:
    first = child_generator(7, "lead time", "A", 3).random(5)
    again = child_generator(7, "lead time", "A", 3).random(5)
    other_item = child_generator(7, "lead time", "B", 3).random(5)
    other_seed = child_generator(8, "lead time", "A", 3).random(5)
    np.testing.assert_array_equal(first, again)
    assert not np.array_equal(first, other_item)
    assert not np.array_equal(first, other_seed)


@pytest.mark.parametrize(
    ("adi", "cv2", "expected"),
    [(1.0, 0.1, "smooth"), (1.0, 0.8, "erratic"), (3.0, 0.1, "intermittent"), (3.0, 0.8, "lumpy")],
)
def test_demand_classes(adi: float, cv2: float, expected: str) -> None:
    assert demand_class(adi, cv2) == expected
