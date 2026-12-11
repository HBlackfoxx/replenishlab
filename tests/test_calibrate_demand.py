"""Demand calibration: class, seasonal factors, the fit that corrects for stockouts.

Requirements FR-CAL-01 to FR-CAL-03 and FR-CAL-08.
"""

from __future__ import annotations

import datetime as dt
import math

import numpy as np
import pytest
from scipy import stats

from replenishlab.calibrate.demand import (
    LEVEL_PRIOR_SPREAD,
    at_least,
    classify,
    expected_demand,
    fit_counts,
    fit_item,
    fit_occurrence,
    heavier_tail,
    mean_given_at_least,
    seasonal_factors,
)
from replenishlab.calibrate.series import DailySeries, OrderLines
from replenishlab.calibrate.store import model_from_dict, model_to_dict
from replenishlab.sim import (
    FLAT,
    BulkDemand,
    Calendar,
    HurdleDemand,
    NegativeBinomialDemand,
    ScaledDemand,
    Seasonality,
)

START = dt.date(2025, 1, 1)  # a Wednesday


def rng(seed: int = 0) -> np.random.Generator:
    return np.random.default_rng(seed)


def shelf(demand: np.ndarray, stock: np.ndarray | float) -> tuple[np.ndarray, np.ndarray]:
    """Sales and stockout days when each day starts with ``stock`` on the shelf."""
    return np.minimum(demand, stock), demand >= stock


# --------------------------------------------------------------------------------------
# The count distributions
# --------------------------------------------------------------------------------------


@pytest.mark.parametrize("alpha", [0.0, 0.25, 2.0])
def test_tail_probability_and_conditional_mean_match_the_distribution(alpha: float) -> None:
    mean = 6.0
    values = np.arange(400)
    if alpha == 0:
        pmf = stats.poisson.pmf(values, mean)
    else:
        k = 1 / alpha
        pmf = stats.nbinom.pmf(values, k, k / (k + mean))
    y = np.array([0.0, 1.0, 4.0, 9.0, 20.0])
    means = np.full(y.shape, mean)
    expected_tail = [pmf[int(v) :].sum() for v in y]
    expected_mean = [(values[int(v) :] * pmf[int(v) :]).sum() / pmf[int(v) :].sum() for v in y]
    np.testing.assert_allclose(at_least(y, means, alpha), expected_tail, rtol=1e-9)
    np.testing.assert_allclose(mean_given_at_least(y, means, alpha), expected_mean, rtol=1e-6)


# --------------------------------------------------------------------------------------
# Fitting a count
# --------------------------------------------------------------------------------------


def test_fit_recovers_level_and_dispersion_without_stockouts() -> None:
    model = NegativeBinomialDemand(12.0, 3.0)
    y = model.sample(rng(1), Calendar.from_start(START, 2000))
    fit = fit_counts(y, np.zeros(y.size, dtype=bool), np.ones(y.size))
    assert fit.level == pytest.approx(y.mean(), rel=1e-4)  # the best level is the plain mean
    assert fit.dispersion == pytest.approx(3.0, rel=0.15)
    assert fit.parameters == 2


def test_fit_falls_back_to_poisson_when_there_is_no_extra_variance() -> None:
    y = NegativeBinomialDemand(7.0).sample(rng(2), Calendar.from_start(START, 1500))
    fit = fit_counts(y, np.zeros(y.size, dtype=bool), np.ones(y.size))
    assert fit.alpha == 0.0
    assert math.isinf(fit.dispersion)
    assert fit.parameters == 1
    assert fit.level == pytest.approx(y.mean())


def test_fit_follows_the_seasonal_factors() -> None:
    season = Seasonality(weekday=(0.4, 0.6, 0.8, 1.0, 1.2, 1.4, 1.6))
    calendar = Calendar.from_start(START, 1400)
    model = NegativeBinomialDemand(10.0, 4.0, season)
    y = model.sample(rng(3), calendar)
    fit = fit_counts(y, np.zeros(y.size, dtype=bool), season.factors(calendar))
    assert fit.level == pytest.approx(10.0, rel=0.05)
    assert fit.dispersion == pytest.approx(4.0, rel=0.25)


@pytest.mark.parametrize("dispersion", [math.inf, 2.0])
def test_censored_fit_removes_most_of_the_bias_of_ignoring_stockouts(dispersion: float) -> None:
    """Sales capped by the stock on the shelf: the plain mean is too low, the fit is not."""
    model = NegativeBinomialDemand(10.0, dispersion)
    demand = model.sample(rng(4), Calendar.from_start(START, 1500))
    stock = rng(5).integers(6, 16, demand.size).astype(np.float64)
    sales, censored = shelf(demand, stock)
    assert censored.mean() > 0.3
    fit = fit_counts(sales, censored, np.ones(sales.size))
    naive = fit_counts(sales, np.zeros(sales.size, dtype=bool), np.ones(sales.size))
    assert naive.level < 9.0
    assert fit.level == pytest.approx(10.0, rel=0.05)
    assert abs(fit.level - 10.0) < 0.25 * abs(naive.level - 10.0)


def test_days_that_started_without_stock_say_nothing() -> None:
    y = NegativeBinomialDemand(5.0, 2.0).sample(rng(6), Calendar.from_start(START, 600))
    idle = np.zeros(300)
    with_idle = fit_counts(
        np.concatenate([y, idle]),
        np.concatenate([np.zeros(y.size, dtype=bool), np.ones(300, dtype=bool)]),
        np.ones(y.size + 300),
    )
    alone = fit_counts(y, np.zeros(y.size, dtype=bool), np.ones(y.size))
    assert with_idle.level == pytest.approx(alone.level)
    assert with_idle.alpha == pytest.approx(alone.alpha)


def test_the_correction_cannot_run_away_when_stock_hid_the_upper_part_of_demand() -> None:
    """Stock of one unit: every sale of one unit that emptied the shelf says only
    "at least one". Nothing in the data limits how large demand was, so the weak
    prior on the level has to."""
    demand = NegativeBinomialDemand(0.6, 0.3).sample(rng(7), Calendar.from_start(START, 700))
    sales, censored = shelf(demand, 1.0)
    fit = fit_counts(sales, censored, np.ones(sales.size))
    naive = float(sales[~censored | (sales > 0)].mean())
    assert naive < fit.level < naive * math.exp(4 * LEVEL_PRIOR_SPREAD)
    assert not fit.at_bound


def test_a_series_without_sales_gets_level_zero() -> None:
    fit = fit_counts(np.zeros(50), np.zeros(50, dtype=bool), np.ones(50))
    assert fit.level == 0.0


def test_occurrence_is_the_share_of_days_with_a_sale_among_days_that_could_have_one() -> None:
    y = np.array([0, 2, 0, 0, 1, 0, 3, 0], dtype=np.float64)
    censored = np.array([0, 0, 1, 1, 1, 0, 0, 0], dtype=bool)
    # Three sales; three ordinary days without one; two stockout days without sales drop out.
    chance, likelihood = fit_occurrence(y, censored, np.ones(8))
    assert chance == pytest.approx(3 / 6)
    assert likelihood == pytest.approx(6 * math.log(0.5))


# --------------------------------------------------------------------------------------
# One item
# --------------------------------------------------------------------------------------


def test_classification_uses_days_that_were_not_censored() -> None:
    y = np.array([2, 0, 2, 0, 2, 0, 9, 9], dtype=np.float64)
    censored = np.array([0, 0, 0, 0, 0, 0, 1, 1], dtype=bool)
    adi, cv2 = classify(y, censored)
    assert adi == pytest.approx(2.0)  # six days, three with a sale
    assert cv2 == pytest.approx(0.0)  # all of size two
    assert classify(np.zeros(5), np.zeros(5, dtype=bool)) == (math.inf, 0.0)


def test_a_fast_item_is_fitted_as_a_count() -> None:
    calendar = Calendar.from_start(START, 730)
    y = NegativeBinomialDemand(20.0, 5.0).sample(rng(8), calendar)
    fit = fit_item(y, np.zeros(730, dtype=bool), np.ones(730), FLAT, rng=rng())
    assert fit.demand_class == "smooth"
    assert fit.family == "count"
    assert isinstance(fit.model, NegativeBinomialDemand)
    assert fit.fitted_mean == pytest.approx(y.mean(), rel=1e-3)
    assert fit.naive_mean == pytest.approx(y.mean())
    assert fit.censored_days == 0
    assert fit.flags == ()
    # Goodness of fit: the model's quantiles sit on the recorded ones.
    assert fit.fitted[0] == pytest.approx(fit.observed[0], rel=0.05)
    assert fit.fitted[3] == pytest.approx(fit.observed[3], rel=0.15)


def test_a_slow_item_with_rare_large_sales_is_fitted_as_a_hurdle() -> None:
    calendar = Calendar.from_start(START, 1460)
    y = HurdleDemand(0.15, 8.0, 2.0).sample(rng(9), calendar)
    fit = fit_item(y, np.zeros(y.size, dtype=bool), np.ones(y.size), FLAT, rng=rng())
    assert fit.demand_class in ("intermittent", "lumpy")
    assert fit.family == "hurdle"
    assert isinstance(fit.model, HurdleDemand)
    assert fit.model.occurrence == pytest.approx(0.15, abs=0.03)
    assert fit.model.size_mean == pytest.approx(8.0, rel=0.15)
    assert fit.fitted_mean == pytest.approx(y.mean(), rel=1e-3)


def test_a_low_count_with_a_strong_season_is_not_forced_into_a_hurdle() -> None:
    """Many days without a sale, but the chance of a sale more than doubles in season:
    a hurdle whose chance is a base value times the factor cannot follow that."""
    season = Seasonality(month=(0.4, 0.4, 0.5, 0.7, 1.0, 1.4, 1.9, 1.9, 1.4, 1.0, 0.7, 0.7))
    calendar = Calendar.from_start(START, 1460)
    model = NegativeBinomialDemand(2.5, 0.6, season)
    y = model.sample(rng(10), calendar)
    fit = fit_item(y, np.zeros(y.size, dtype=bool), season.factors(calendar), season, rng=rng())
    assert fit.demand_class in ("intermittent", "lumpy")
    assert fit.family == "count"
    assert fit.fitted_mean == pytest.approx(y.mean(), rel=0.05)


def test_items_sold_by_weight_are_fitted_on_a_grid() -> None:
    calendar = Calendar.from_start(START, 730)
    y = 0.37 * NegativeBinomialDemand(15.0, 4.0).sample(rng(11), calendar)
    fit = fit_item(y, np.zeros(730, dtype=bool), np.ones(730), FLAT, rng=rng(), integer_units=False)
    assert isinstance(fit.model, ScaledDemand)
    assert "fractional_units_on_grid" in fit.flags
    assert fit.fitted_mean == pytest.approx(y.mean(), rel=0.03)
    assert fit.model.base_mean == pytest.approx(y.mean(), rel=0.03)


def test_flags_tell_what_the_fit_could_not_know() -> None:
    y = NegativeBinomialDemand(4.0).sample(rng(12), Calendar.from_start(START, 200))
    blind = fit_item(y, np.zeros(200, dtype=bool), np.ones(200), FLAT, rng=rng(), informed=False)
    assert "no_stockout_information" in blind.flags
    always_out = fit_item(y, np.ones(200, dtype=bool), np.ones(200), FLAT, rng=rng())
    assert "no_uncensored_day" in always_out.flags
    assert always_out.censored_share == 1.0


def test_expected_demand_fills_in_stockout_days() -> None:
    calendar = Calendar.from_start(START, 900)
    demand = NegativeBinomialDemand(10.0, 3.0).sample(rng(13), calendar)
    sales, censored = shelf(demand, 12.0)
    fit = fit_item(sales, censored, np.ones(900), FLAT, rng=rng())
    filled = expected_demand(fit, sales, censored, np.ones(900))
    np.testing.assert_array_equal(filled[~censored], sales[~censored])
    assert (filled[censored] > sales[censored]).all()
    # The total is close to what demand really was, far closer than the sales.
    assert filled.sum() == pytest.approx(demand.sum(), rel=0.03)
    assert sales.sum() < 0.97 * demand.sum()


def test_heavier_tail_has_more_variance_for_the_same_data() -> None:
    calendar = Calendar.from_start(START, 900)
    demand = NegativeBinomialDemand(10.0, 3.0).sample(rng(14), calendar)
    sales, censored = shelf(demand, 12.0)
    fit = fit_item(sales, censored, np.ones(900), FLAT, rng=rng())
    heavier = heavier_tail(fit, sales, censored, np.ones(900))
    assert heavier.base_variance > 1.2 * fit.model.base_variance
    assert heavier.base_mean > fit.model.base_mean  # a longer tail hides more behind a stockout


# --------------------------------------------------------------------------------------
# Large orders
# --------------------------------------------------------------------------------------


def with_large_days(seed: int, sizes: tuple[float, ...], days: int = 365) -> np.ndarray:
    """A steady seller (about 20 a day) with a few enormous days added."""
    y = NegativeBinomialDemand(20.0, 5.0).sample(rng(seed), Calendar.from_start(START, days))
    where = rng(seed + 100).choice(days, size=len(sizes), replace=False)
    y[where] = sizes
    return y


def test_a_few_enormous_days_are_set_apart_as_large_orders() -> None:
    sizes = (450.0, 600.0, 900.0, 1500.0)
    y = with_large_days(21, sizes)
    nothing = np.zeros(y.size, dtype=bool)
    fit = fit_item(y, nothing, np.ones(y.size), FLAT, rng=rng())
    assert fit.large_days == 4
    assert fit.large_sizes == sizes
    assert fit.large_share == pytest.approx(sum(sizes) / y.sum())
    assert "large_orders" in fit.flags
    model = fit.model
    assert isinstance(model, BulkDemand)
    assert model.probability == pytest.approx(4 / 365)
    assert model.sizes == sizes
    # The ordinary days are described as they are, not stretched to reach the large ones.
    ordinary = model.regular
    assert isinstance(ordinary, NegativeBinomialDemand)
    assert ordinary.level == pytest.approx(20.0, rel=0.05)
    assert ordinary.dispersion == pytest.approx(5.0, rel=0.35)
    assert fit.fitted_mean == pytest.approx(y.mean(), rel=0.01)
    # The same data without the component: the count is stretched and still misses them.
    stretched = fit_counts(y, nothing, np.ones(y.size))
    assert stretched.dispersion < 0.5 * ordinary.dispersion
    draws = model.sample(rng(5), Calendar.from_start(START, 365), 400)
    assert draws.max() == 1500
    assert np.sort(draws, axis=1)[:, -3:].sum() / draws.sum() == pytest.approx(
        np.sort(y)[-3:].sum() / y.sum(), rel=0.25
    )


def test_one_day_beyond_anything_the_model_allows_is_enough() -> None:
    y = with_large_days(22, (2500.0,))
    fit = fit_item(y, np.zeros(y.size, dtype=bool), np.ones(y.size), FLAT, rng=rng())
    assert fit.large_days >= 1
    assert 2500.0 in fit.large_sizes
    assert isinstance(fit.model, BulkDemand)


def test_a_record_day_just_above_the_usual_ones_stays_ordinary() -> None:
    calendar = Calendar.from_start(START, 730)
    flagged = 0
    for seed in range(40):
        y = NegativeBinomialDemand(20.0, 5.0).sample(rng(200 + seed), calendar)
        fit = fit_item(y, np.zeros(730, dtype=bool), np.ones(730), FLAT, rng=rng())
        flagged += fit.large_days > 0
    assert flagged <= 2  # by design about one history in a hundred, per kind of evidence
    # And an item whose "large" days are one day in ten has no exceptions: no component.
    y = NegativeBinomialDemand(20.0, 5.0).sample(rng(7), calendar)
    y[::10] = 400.0
    often = fit_item(y, np.zeros(730, dtype=bool), np.ones(730), FLAT, rng=rng())
    assert often.large_days == 0
    assert not isinstance(often.model, BulkDemand)


def test_a_slow_item_can_have_large_orders_too() -> None:
    calendar = Calendar.from_start(START, 730)
    y = HurdleDemand(0.15, 6.0, 3.0).sample(rng(31), calendar)
    where = rng(32).choice(730, size=4, replace=False)
    y[where] = (300.0, 400.0, 500.0, 800.0)
    fit = fit_item(y, np.zeros(730, dtype=bool), np.ones(730), FLAT, rng=rng())
    assert fit.family == "hurdle"
    assert fit.large_days >= 4
    assert {300.0, 400.0, 500.0, 800.0} <= set(fit.large_sizes)
    model = fit.model
    assert isinstance(model, BulkDemand)
    assert isinstance(model.regular, HurdleDemand)
    assert model.regular.size_mean == pytest.approx(6.0, rel=0.3)


def test_large_orders_survive_storage_and_the_heavier_tail_refit() -> None:
    y = with_large_days(23, (500.0, 700.0, 1200.0))
    nothing = np.zeros(y.size, dtype=bool)
    fit = fit_item(y, nothing, np.ones(y.size), FLAT, rng=rng())
    assert isinstance(fit.model, BulkDemand)
    assert model_from_dict(model_to_dict(fit.model)) == fit.model
    heavier = heavier_tail(fit, y, nothing, np.ones(y.size))
    assert isinstance(heavier, BulkDemand)
    assert heavier.sizes == fit.model.sizes
    assert heavier.regular.base_variance > fit.model.regular.base_variance
    scaled = BulkDemand(ScaledDemand(NegativeBinomialDemand(8.0, 2.0), 0.25), 0.01, (40.5,))
    assert model_from_dict(model_to_dict(scaled)) == scaled


# --------------------------------------------------------------------------------------
# Seasonal factors
# --------------------------------------------------------------------------------------


def series_of(sales: np.ndarray, active: np.ndarray | None = None) -> DailySeries:
    n, days = sales.shape
    empty = np.zeros((n, days))
    nothing = np.empty(0, dtype=np.int64)
    return DailySeries(
        keys=tuple((f"I{row}", "MAIN") for row in range(n)),
        first_day=START,
        sales=sales,
        active=np.ones((n, days), dtype=bool) if active is None else active,
        stockout=np.zeros((n, days), dtype=bool),
        informed=np.ones(n, dtype=bool),
        on_hand=np.full((n, days), np.nan),
        stock=np.full((n, days), np.nan),
        net=np.full((n, days), np.nan),
        receipts=empty,
        adjustments=empty,
        orders_placed=empty,
        lines=OrderLines(nothing, nothing, nothing, np.empty(0), np.empty(0)),
    )


WEEK = Seasonality(weekday=(0.5, 0.7, 0.9, 1.0, 1.1, 1.3, 1.5))
YEAR = Seasonality(month=(0.6, 0.6, 0.7, 0.9, 1.0, 1.2, 1.4, 1.4, 1.3, 1.1, 0.9, 0.9))


def test_a_fast_item_keeps_its_own_seasonal_pattern() -> None:
    calendar = Calendar.from_start(START, 730)
    season = Seasonality(WEEK.weekday, YEAR.month)
    sales = NegativeBinomialDemand(40.0, 50.0, season).sample(rng(20), calendar)[None, :]
    series = series_of(sales)
    factors = seasonal_factors(sales, np.ones_like(sales), series, ["C1"])
    np.testing.assert_allclose(factors.weekday[0], WEEK.weekday, atol=0.06)
    np.testing.assert_allclose(factors.month[0], YEAR.month, atol=0.08)
    assert factors.weekday[0].mean() == pytest.approx(1.0)
    assert factors.month[0].mean() == pytest.approx(1.0)
    assert factors.of(0).weekday == tuple(factors.weekday[0])


def test_a_slow_item_takes_the_pattern_of_its_category() -> None:
    """Alone, a slow item's weekday factors are noise; with fast items of the same
    category beside it, they follow the category."""
    calendar = Calendar.from_start(START, 730)
    fast = [
        NegativeBinomialDemand(30.0, 50.0, WEEK).sample(rng(seed), calendar) for seed in (21, 22)
    ]
    slow = HurdleDemand(0.08, 2.0, seasonality=WEEK).sample(rng(23), calendar)
    sales = np.vstack([*fast, slow])
    together = seasonal_factors(sales, np.ones_like(sales), series_of(sales), ["C1"] * 3)
    alone = seasonal_factors(sales[2:], np.ones_like(sales[2:]), series_of(sales[2:]), ["C1"])
    truth = np.asarray(WEEK.weekday)
    error_together = np.abs(together.weekday[2] - truth).max()
    error_alone = np.abs(alone.weekday[0] - truth).max()
    assert error_together < 0.2
    assert error_together < 0.7 * error_alone


def test_month_factors_need_a_year_of_history() -> None:
    calendar = Calendar.from_start(START, 730)
    season = Seasonality(month=YEAR.month)
    old = NegativeBinomialDemand(40.0, 50.0, season).sample(rng(24), calendar)
    new = NegativeBinomialDemand(40.0, 50.0, season).sample(rng(25), calendar)
    sales = np.vstack([old, new])
    active = np.ones((2, 730), dtype=bool)
    active[1, :500] = False  # the second item has existed for 230 days
    sales[1, :500] = 0.0
    weights = active.astype(np.float64)
    in_category = seasonal_factors(sales, weights, series_of(sales, active), ["C1", "C1"])
    # The young item cannot have month factors of its own: it gets its category's.
    np.testing.assert_allclose(in_category.month[1], YEAR.month, atol=0.1)
    solo = seasonal_factors(sales[1:], weights[1:], series_of(sales[1:], active[1:]), ["C2"])
    np.testing.assert_allclose(solo.month[0], np.ones(12))
