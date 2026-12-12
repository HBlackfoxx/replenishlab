"""Demand models, the calendar, item profiles and the protection-interval forecast."""

from __future__ import annotations

import datetime as dt
import math

import numpy as np
import pytest

from replenishlab.sim import (
    BulkDemand,
    Calendar,
    HurdleDemand,
    ItemBatch,
    ItemProfile,
    NegativeBinomialDemand,
    ScaledDemand,
    Seasonality,
    classify_model,
    constant_lead_time,
    ordinary_demand,
    protection_interval_forecast,
)

SEASONAL = Seasonality(
    weekday=(1.3, 1.1, 1.0, 1.0, 1.2, 0.9, 0.5),
    month=(0.7, 0.8, 0.9, 1.0, 1.1, 1.2, 1.3, 1.2, 1.1, 1.0, 0.9, 0.8),
)


def test_calendar_matches_the_standard_library() -> None:
    start = dt.date(2024, 2, 27)  # crosses a leap day
    calendar = Calendar.from_start(start, 800)
    days = [start + dt.timedelta(days=offset) for offset in range(800)]
    assert calendar.weekday.tolist() == [day.weekday() for day in days]
    assert calendar.month.tolist() == [day.month - 1 for day in days]
    assert len(calendar) == 800


@pytest.mark.parametrize(
    "model",
    [
        NegativeBinomialDemand(5.0),
        NegativeBinomialDemand(5.0, 1.0),
        NegativeBinomialDemand(40.0, 6.0, SEASONAL),
        HurdleDemand(0.3, 4.0, 2.0),
        HurdleDemand(0.2, 1.0),
        HurdleDemand(0.6, 7.0, math.inf, SEASONAL),
    ],
    ids=["poisson", "geometric", "seasonal count", "hurdle", "hurdle size one", "seasonal hurdle"],
)
def test_samples_follow_the_stated_mean_and_variance(model: object) -> None:
    calendar = Calendar.from_start(dt.date(2025, 1, 1), 364)
    draws = model.sample(np.random.default_rng(1), calendar, 4000)  # type: ignore[attr-defined]
    mean, variance = model.mean(calendar), model.variance(calendar)  # type: ignore[attr-defined]
    assert draws.shape == (4000, 364)
    assert (draws >= 0).all()
    assert (draws == np.rint(draws)).all()
    standard_error = np.sqrt(variance / 4000)
    assert np.abs(draws.mean(axis=0) - mean).max() < 6 * standard_error.max()
    np.testing.assert_allclose(draws.var(axis=0).mean(), variance.mean(), rtol=0.03)
    # Seasonal factors average one, so a whole number of weeks has the base mean on average.
    if model.seasonality.is_flat:  # type: ignore[attr-defined]
        np.testing.assert_allclose(mean, model.base_mean)  # type: ignore[attr-defined]
        np.testing.assert_allclose(variance, model.base_variance)  # type: ignore[attr-defined]


def test_one_scenario_and_many_scenarios_use_the_same_draws() -> None:
    calendar = Calendar.from_start(dt.date(2025, 1, 1), 50)
    for model in (NegativeBinomialDemand(8.0, 3.0), HurdleDemand(0.4, 5.0, 2.0)):
        single = model.sample(np.random.default_rng(3), calendar)
        assert single.shape == (50,)
        assert (model.sample(np.random.default_rng(3), calendar) == single).all()


@pytest.mark.parametrize(
    "model",
    [NegativeBinomialDemand(5.0), NegativeBinomialDemand(5.0, 1.0), HurdleDemand(0.3, 4.0, 2.0)],
)
def test_pmf_is_the_distribution_of_a_day(model: object) -> None:
    pmf = model.pmf()  # type: ignore[attr-defined]
    values = np.arange(len(pmf))
    assert pmf.min() >= 0
    assert pmf.sum() == pytest.approx(1.0)
    assert float(pmf @ values) == pytest.approx(model.base_mean, rel=1e-8)  # type: ignore[attr-defined]
    second = float(pmf @ values**2)
    assert second - model.base_mean**2 == pytest.approx(model.base_variance, rel=1e-6)  # type: ignore[attr-defined]


def test_large_orders_come_on_top_of_ordinary_demand() -> None:
    ordinary = NegativeBinomialDemand(5.0, 2.0)
    model = BulkDemand(ordinary, 0.02, (60.0, 80.0, 150.0))
    calendar = Calendar.from_start(dt.date(2025, 1, 1), 364)
    draws = model.sample(np.random.default_rng(2), calendar, 3000)
    large = draws >= 60
    # A large day is one of the recorded sizes, and about one day in fifty is large.
    assert set(np.unique(draws[large])) == {60.0, 80.0, 150.0}
    assert large.mean() == pytest.approx(0.02, rel=0.05)
    assert draws[~large].mean() == pytest.approx(5.0, rel=0.02)
    assert model.base_mean == pytest.approx(0.98 * 5.0 + 0.02 * (60 + 80 + 150) / 3)
    assert draws.mean() == pytest.approx(model.base_mean, rel=0.02)
    assert draws.var() == pytest.approx(model.base_variance, rel=0.05)
    np.testing.assert_allclose(model.mean(calendar), model.base_mean)
    np.testing.assert_allclose(model.variance(calendar), model.base_variance)
    # Most of the variance, and little of the mean, comes from the large days.
    assert model.base_variance > 5 * ordinary.base_variance
    assert model.base_mean < 1.5 * ordinary.base_mean

    pmf = model.pmf()
    values = np.arange(len(pmf))
    assert pmf.sum() == pytest.approx(1.0)
    assert float(pmf @ values) == pytest.approx(model.base_mean, rel=1e-8)
    assert pmf[150] == pytest.approx(0.02 / 3)
    # The class of an item describes its ordinary days.
    assert ordinary_demand(model) is ordinary
    assert ordinary_demand(ordinary) is ordinary
    assert classify_model(model) == classify_model(ordinary)
    seasonal = BulkDemand(NegativeBinomialDemand(5.0, 2.0, SEASONAL), 0.02, (60.0,))
    assert seasonal.seasonality is SEASONAL
    with pytest.raises(ValueError, match="probability"):
        BulkDemand(ordinary, 0.0, (60.0,))
    with pytest.raises(ValueError, match="size"):
        BulkDemand(ordinary, 0.02, ())


def test_a_level_moves_the_mean_and_leaves_the_rest_of_the_model() -> None:
    """FR-LRN-12: demand that has left the fitted level is drawn from the model itself."""
    calendar = Calendar.from_start(dt.date(2025, 1, 1), 364)
    level = np.repeat([[0.5], [2.0]], 3000, axis=0) * np.ones((1, 364))
    steady = np.ones((6000, 364))
    count = NegativeBinomialDemand(40.0, 6.0, SEASONAL)
    for model in (count, HurdleDemand(0.2, 4.0, 2.0, SEASONAL)):
        usual = model.sample(np.random.default_rng(1), calendar, 6000)
        # A level of one is the model as it is, to the last random number.
        same = model.sample(np.random.default_rng(1), calendar, 6000, steady)
        np.testing.assert_array_equal(same, usual)
        moved = model.sample(np.random.default_rng(1), calendar, 6000, level)
        assert (moved == np.rint(moved)).all()
        np.testing.assert_allclose(moved[:3000].mean(), 0.5 * usual.mean(), rtol=0.02)
        np.testing.assert_allclose(moved[3000:].mean(), 2.0 * usual.mean(), rtol=0.02)
    # The variance follows the mean as the model says: mean + mean squared / k.
    doubled = 2.0 * count.mean(calendar)
    moved = count.sample(np.random.default_rng(2), calendar, 6000, level)[3000:]
    np.testing.assert_allclose(
        moved.var(axis=0).mean(), (doubled + doubled**2 / 6.0).mean(), rtol=0.03
    )
    # One row of levels serves a single scenario too.
    one = count.sample(np.random.default_rng(3), calendar, level=np.full(364, 2.0))
    assert one.shape == (364,)
    assert one.mean() == pytest.approx(80.0, rel=0.1)


def test_a_level_reaches_each_kind_of_model_in_its_own_way() -> None:
    calendar = Calendar.from_start(dt.date(2025, 1, 1), 200)
    rng = np.random.default_rng(4)
    # An intermittent item sells more often, and never more often than every day.
    always = HurdleDemand(0.4, 3.0).sample(rng, calendar, 50, np.full((50, 200), 5.0))
    assert (always >= 1).all()
    assert always.mean() == pytest.approx(3.0, rel=0.03)
    # An item sold by weight stays on its grid.
    weighed = ScaledDemand(NegativeBinomialDemand(20.0), 0.25)
    heavier = weighed.sample(rng, calendar, 50, np.full((50, 200), 2.0))
    assert heavier.mean() == pytest.approx(10.0, rel=0.03)
    assert (heavier * 4 == np.rint(heavier * 4)).all()
    # Large orders do not follow the level: with a level of zero they are all that is left.
    wholesale = BulkDemand(NegativeBinomialDemand(5.0), 0.05, (100.0, 200.0))
    left = wholesale.sample(rng, calendar, 200, np.zeros((200, 200)))
    assert set(np.unique(left)) == {0.0, 100.0, 200.0}
    assert (left > 0).mean() == pytest.approx(0.05, abs=0.005)


def test_geometric_is_dispersion_one() -> None:
    pmf = NegativeBinomialDemand(5.0, 1.0).pmf()
    np.testing.assert_allclose(pmf[:4], [(1 / 6) * (5 / 6) ** k for k in range(4)])


def test_invalid_models_and_profiles_are_rejected() -> None:
    with pytest.raises(ValueError, match="7 weekday"):
        Seasonality(weekday=(1.0,) * 6)
    with pytest.raises(ValueError, match="probability"):
        HurdleDemand(1.2, 3.0)
    with pytest.raises(ValueError, match="summing to one"):
        ItemProfile("A", NegativeBinomialDemand(5.0), (0.5, 0.2), 1.0, 4.0)
    with pytest.raises(ValueError, match="pack_size"):
        ItemProfile("A", NegativeBinomialDemand(5.0), (1.0,), 1.0, 4.0, pack_size=0)


def test_profile_derives_its_statistics() -> None:
    profile = ItemProfile(
        "A", NegativeBinomialDemand(10.0, 5.0), (0.0, 0.5, 0.0, 0.5), 0.5, 4.5, review_period_days=7
    )
    assert profile.mean_daily_demand == 10
    assert profile.std_daily_demand == pytest.approx(math.sqrt(10 + 100 / 5))
    assert profile.lead_time_mean == 2
    assert profile.lead_time_std == 1
    assert profile.lead_time_max == 3
    assert not profile.has_constant_lead_time
    assert profile.critical_ratio == pytest.approx(0.9)
    assert profile.protection_interval_days == 9
    assert profile.protection_interval_mean == 90
    # E[L+R] x daily variance + daily mean squared x Var(L)
    assert profile.protection_interval_std == pytest.approx(math.sqrt(9 * 30 + 100 * 1))
    assert constant_lead_time(3) == (0.0, 0.0, 0.0, 1.0)


def test_forecast_of_a_flat_item_is_constant_and_follows_seasons_otherwise() -> None:
    flat = ItemProfile("F", NegativeBinomialDemand(10.0, 5.0), (0.0, 0.5, 0.0, 0.5), 0.5, 4.5)
    seasonal = ItemProfile("S", NegativeBinomialDemand(10.0, 5.0, SEASONAL), (0.0, 0.0, 1.0), 1, 9)
    start = dt.date(2025, 1, 6)  # a Monday
    forecast = protection_interval_forecast([flat, seasonal], start, 60)
    np.testing.assert_allclose(forecast.mean[0], flat.protection_interval_mean)
    np.testing.assert_allclose(forecast.std[0], flat.protection_interval_std)
    # Protection interval of 3 days from Monday 6 January: Monday, Tuesday, Wednesday.
    assert forecast.mean[1, 0] == pytest.approx(10 * 0.7 * (1.3 + 1.1 + 1.0))
    assert forecast.mean[1].max() > 1.2 * forecast.mean[1].min()


def test_fractional_protection_interval_is_interpolated() -> None:
    profile = ItemProfile("A", NegativeBinomialDemand(10.0), (0.0, 0.5, 0.5), 1.0, 9.0)
    forecast = protection_interval_forecast([profile], dt.date(2025, 1, 1), 5)
    np.testing.assert_allclose(forecast.mean[0], 10 * 2.5)


def test_batch_lays_items_out_scenario_by_scenario() -> None:
    profiles = [
        ItemProfile("A", NegativeBinomialDemand(5.0), (0.0, 1.0), 1.0, 4.0, pack_size=6),
        ItemProfile("B", HurdleDemand(0.5, 2.0), (1.0,), 2.0, 8.0, shortage_mode="backlog"),
    ]
    batch = ItemBatch.from_profiles(profiles, 3)
    assert (batch.size, batch.n_items, batch.n_scenarios) == (6, 2, 3)
    assert batch.item_index.tolist() == [0, 0, 0, 1, 1, 1]
    assert batch.pack_size.tolist() == [6, 6, 6, 1, 1, 1]
    assert batch.lost_sales.tolist() == [True, True, True, False, False, False]
    assert batch.expand([10, 20]).tolist() == [10, 10, 10, 20, 20, 20]
    assert batch.expand(7).tolist() == [7] * 6
    assert batch.per_item(np.arange(6.0)).tolist() == [1, 4]
    with pytest.raises(ValueError, match="one value per item"):
        batch.expand([1, 2, 3])
