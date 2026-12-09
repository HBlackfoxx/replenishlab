"""Classical rules C1 to C6 and Odoo's rules C9 and C10, on hand-written histories.

Requirements FR-POL-01, FR-POL-02 and FR-POL-10.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pytest
from scipy import stats

from replenishlab.policies import (
    BaseStock,
    CappedBaseStock,
    ConstantOrder,
    MinMax,
    Newsvendor,
    OdooPurchaseSuggestion,
    OdooReorderingRule,
    ReorderPointFixedQty,
    odoo_levels,
)
from replenishlab.sim import (
    ItemBatch,
    ItemProfile,
    NegativeBinomialDemand,
    Observation,
    constant_lead_time,
)
from tests.test_sim_engine import run_single


def orders(
    policy: object, demand: Sequence[float], lead: int = 1, **settings: object
) -> list[float]:
    result: list[float] = run_single(demand, lead, policy, **settings).records["order"][0].tolist()  # type: ignore[arg-type]
    return result


def test_min_max_orders_up_to_the_maximum_at_or_below_the_minimum() -> None:
    assert orders(MinMax(5, 12), [3] * 7, on_hand=12.0) == [0, 0, 0, 9, 0, 0, 9]
    # "At or below": a position exactly on the reorder point triggers.
    assert orders(MinMax(6, 12), [3] * 4, on_hand=12.0) == [0, 0, 6, 0]


def test_reorder_point_with_a_fixed_quantity() -> None:
    assert orders(ReorderPointFixedQty(5, 10), [3] * 7, on_hand=12.0) == [0, 0, 0, 10, 0, 0, 10]


def test_capped_base_stock_never_orders_more_than_its_cap() -> None:
    assert orders(CappedBaseStock(20, 4), [0] * 7) == [4, 4, 4, 4, 4, 0, 0]
    assert orders(BaseStock(20), [0] * 3) == [20, 0, 0]


def test_constant_order_ignores_the_stock() -> None:
    assert orders(ConstantOrder(3), [0, 9, 0, 0]) == [3, 3, 3, 3]


def test_newsvendor_level_follows_the_forecast() -> None:
    """run_single items: Poisson(3) a day, h = 1, p = 10, so over 2 days mean 6 and variance 6."""
    z = stats.norm.ppf(10 / 11)
    assert orders(Newsvendor(), [0] * 2)[0] == round(6 + z * np.sqrt(6))
    assert orders(Newsvendor(safety_factor=0.0), [0] * 2)[0] == 6
    assert orders(Newsvendor(safety_factor=-5.0), [0] * 2)[0] == 0  # the level is never negative
    with pytest.raises(ValueError, match="no free parameter"):
        Newsvendor().theta()


def test_per_item_parameters_must_match_the_items() -> None:
    with pytest.raises(ValueError, match="one value per item"):
        run_single([1], 1, BaseStock([5.0, 6.0]))


def test_search_vectors_round_trip() -> None:
    theta = np.array([[4.0, 3.0], [10.0, 0.5]])
    for policy in (MinMax, ReorderPointFixedQty, CappedBaseStock, OdooReorderingRule):
        np.testing.assert_array_equal(policy.from_theta(theta).theta(), theta)
    assert MinMax.from_theta(theta).order_up_to.tolist() == [7, 10.5]
    for single in (BaseStock, ConstantOrder, Newsvendor, OdooPurchaseSuggestion):
        np.testing.assert_array_equal(single.from_theta(theta[:, :1]).theta(), theta[:, :1])


def test_tuning_spaces_contain_their_starting_point() -> None:
    profiles = [
        ItemProfile("A", NegativeBinomialDemand(5.0), constant_lead_time(2), 1.0, 9.0),
        ItemProfile(
            "B", NegativeBinomialDemand(0.3, 2.0), constant_lead_time(20), 0.01, 5.0,
            fixed_order_cost=4.0, pack_size=6.0, moq=12.0, review_period_days=7,
        ),
    ]  # fmt: skip
    for policy in (
        BaseStock,
        MinMax,
        ReorderPointFixedQty,
        CappedBaseStock,
        ConstantOrder,
        Newsvendor,
        OdooReorderingRule,
        OdooPurchaseSuggestion,
    ):
        space = policy.tuning_space(profiles)
        assert space.lower.shape == space.upper.shape == space.start.shape
        assert space.n_parameters == len(policy.parameter_names)
        assert (space.lower <= space.start).all() and (space.start <= space.upper).all()
        assert (space.lower < space.upper).all()


# --- Odoo -----------------------------------------------------------------------------


def test_odoo_rule_triggers_strictly_below_the_minimum() -> None:
    """Odoo 20: ``compare(qty_forecast, product_min_qty) < 0``. A min/max rule triggers at it."""
    demand = [3] * 5  # forecast before ordering: 11, 8, 5, 2
    assert orders(OdooReorderingRule(5, 12), demand, on_hand=11.0) == [0, 0, 0, 10, 0]
    assert orders(MinMax(5, 12), demand, on_hand=11.0) == [0, 0, 7, 0, 0]


def test_odoo_rule_rounds_up_to_the_order_multiple() -> None:
    # Wanted 12 - 2 = 10 units; in packs of 6 Odoo rounds up to 12, a min/max rule to the nearest.
    assert orders(OdooReorderingRule(5, 12), [3] * 4, on_hand=11.0, pack_size=6.0)[3] == 12
    assert orders(OdooReorderingRule(5, 15), [3] * 4, on_hand=11.0, pack_size=6.0)[3] == 18
    assert orders(MinMax(5, 15), [3] * 4, on_hand=11.0, pack_size=6.0)[2] == 12


def test_odoo_rule_uses_the_larger_of_min_and_max() -> None:
    assert orders(OdooReorderingRule(8, 3), [0] * 2, on_hand=1.0)[0] == 7


def test_odoo_suggested_levels_follow_recent_sales() -> None:
    """min = round(daily demand x coverage), max = round(min + daily demand x frequency)."""
    policy = OdooReorderingRule()
    # Before any history: the fitted mean of 3 a day; coverage = lead 1 + review 1 + 1 = 3 days.
    run_single([4.0], 1, policy, on_hand=1000.0)
    assert (policy._min[0], policy._max[0]) == (9, 30)
    # After 30 days of selling 4 a day the levels are recomputed from the sales.
    run_single([4.0] * 31, 1, policy, on_hand=1000.0)
    assert (policy._min[0], policy._max[0]) == (12, 40)

    tuned = OdooReorderingRule(coverage_days=5, frequency_days=2, factor_percent=150)
    run_single([4.0], 1, tuned, on_hand=1000.0)
    assert (tuned._min[0], tuned._max[0]) == (23, 32)  # round(4.5 x 5), round(23 + 4.5 x 2)

    item = ItemProfile("A", NegativeBinomialDemand(3.0), constant_lead_time(1), 1.0, 10.0)
    low, high = odoo_levels([item])
    assert (low[0], high[0]) == (9, 30)
    with pytest.raises(ValueError, match="both"):
        OdooReorderingRule(min_qty=5)


def observe(
    on_hand: float, daily_sales: float, days: int = 30, arriving: float = 0.0
) -> Observation:
    """An observation on day 40 with a flat sales history and one receipt due tomorrow."""
    item = ItemProfile("A", NegativeBinomialDemand(3.0), constant_lead_time(1), 1.0, 10.0)
    pipeline = np.zeros((1, 4))
    pipeline[0, (40 + 1) % 4] = arriving
    return Observation(
        day=40,
        batch=ItemBatch.from_profiles([item]),
        reviewing=np.array([True]),
        on_hand=np.array([on_hand]),
        backlog=np.zeros(1),
        on_order=np.array([arriving]),
        mu_pi=np.array([6.0]),
        sigma_pi=np.array([2.4]),
        days_since_stockout=np.array([365.0]),
        _pipeline=pipeline,
        _sales=np.full((1, days), daily_sales),
    )


def test_odoo_purchase_suggestion_formula() -> None:
    """quantity = daily demand x days x percent - (on hand + incoming), rounded up, at least 0.

    The 30-day period divides the month's sales by 30.4375, as Odoo's code does.
    """
    policy = OdooPurchaseSuggestion(days=2)
    policy.reset(observe(1, 3).batch)
    daily = 90 / 30.4375
    assert policy.act(observe(1, 3))[0] == np.ceil(daily * 2 - 1) == 5
    assert policy.act(observe(1, 3, arriving=2))[0] == 3  # incoming stock is subtracted
    assert policy.act(observe(50, 3))[0] == 0

    boosted = OdooPurchaseSuggestion(days=2, percent=150)
    boosted.reset(observe(1, 3).batch)
    assert boosted.act(observe(1, 3))[0] == np.ceil(daily * 2 * 1.5 - 1) == 8

    weekly = OdooPurchaseSuggestion(based_on_days=7, days=2)
    weekly.reset(observe(1, 3, days=7).batch)
    assert weekly.act(observe(1, 3, days=7))[0] == 5  # 21 / 7 = 3 a day exactly

    default = OdooPurchaseSuggestion()
    default.reset(observe(1, 3).batch)
    assert default._days[0] == 2  # lead time 1 + review period 1


def test_observation_reads_the_pipeline_and_the_sales_history() -> None:
    seen: dict[str, list[float]] = {"in_2": [], "within_1": [], "within_3": [], "sales": []}

    class Probe:
        history_days = 3

        def reset(self, batch: ItemBatch) -> None:
            pass

        def act(self, observation: Observation) -> np.ndarray:
            seen["in_2"].append(float(observation.arriving_in(2)[0]))
            seen["within_1"].append(float(observation.arriving_within(1)[0]))
            seen["within_3"].append(float(observation.arriving_within(3)[0]))
            seen["sales"].append(float(observation.mean_sales(3)[0]))
            assert observation.position[0] == observation.on_hand[0] + observation.on_order[0]
            return np.array([observation.day + 1.0])  # order 1, 2, 3, ... with lead time 3

    run_single([1, 2, 3, 4, 5], 3, Probe(), on_hand=100.0)
    # On day t the orders of days t-2 and t-1 arrive in 1 and 2 days.
    assert seen["in_2"] == [0, 1, 2, 3, 4]
    assert seen["within_1"] == [0, 0, 1, 2, 3]
    assert seen["within_3"] == [0, 1, 3, 5, 7]
    assert seen["sales"] == [0, 1, 1.5, 2, 3]
