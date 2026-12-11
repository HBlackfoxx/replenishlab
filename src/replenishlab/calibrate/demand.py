"""Demand calibration: class, seasonal factors and a fit that corrects for stockouts.

Calibration specification, section 1 (FR-CAL-01 to FR-CAL-03, FR-CAL-08).

The tables record **sales**. On a day that ended with an empty shelf, demand
was at least the sales and possibly more: the day is *censored*. A fit that
ignores this underestimates demand, the more so the more often the item ran
out. The fit here uses a censored likelihood: an ordinary day says "demand
was exactly y", a censored day says "demand was at least y".
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import numpy.typing as npt
from scipy import optimize, special, stats

from replenishlab.calibrate.series import DailySeries
from replenishlab.sim import (
    BulkDemand,
    DemandModel,
    HurdleDemand,
    NegativeBinomialDemand,
    ScaledDemand,
    Seasonality,
    demand_class,
)

FloatArray = npt.NDArray[np.float64]
IntArray = npt.NDArray[np.int64]
BoolArray = npt.NDArray[np.bool_]

FULL_YEAR_DAYS = 365
"""History needed before an item's own month factors are estimated."""

SEASONAL_PRIOR_STRENGTH = 40.0
"""Shrinkage of seasonal factors: a factor estimated from data worth this many
independent sales is pulled halfway to its prior (the category's factor for an
item, one for a category). It corresponds to a prior belief that an item's
factor lies within about 16% of its category's (1 / 0.16² is about 40)."""

MIN_ALPHA, MAX_ALPHA = 1e-6, 1e3
"""Bounds of the overdispersion alpha = 1/k in variance = mean + alpha · mean²."""

POISSON_LIKELIHOOD_RATIO = 2.71
"""Twice the log-likelihood gain the negative binomial must bring over Poisson
(the 5% level of the test when the tested value lies on the boundary)."""

MAX_LEVEL_FACTOR = 50.0
"""The fitted level may exceed the uncorrected one by at most this factor."""

LEVEL_PRIOR_SPREAD = 0.5
"""How far the corrected level may plausibly lie from the uncorrected one, as a
standard deviation on the log scale (0.5: within a factor of about 2.7, 19
times out of 20). With enough ordinary days the data overrule it. It matters
when stockouts hid the upper part of demand entirely: then nothing in the data
limits the correction, and without this the fit can run to absurd levels."""

FRACTIONAL_GRID_STEPS = 20.0
"""Items sold by weight: the typical sale is split into this many grid steps."""

GOODNESS_LEVELS = (0.5, 0.9, 0.99)

LARGE_DAY_QUANTILE = 0.999
"""A day counts as large when it sold more than ordinary demand exceeds once in
a thousand days."""

LARGE_DAYS_SIGNIFICANCE = 0.01
"""An item gets a large-order component only on evidence ordinary demand alone
would give with at most this probability: more large days than chance allows
(three in one year, four in two), or one day beyond anything the fitted model
produces in a history of this length."""

LARGE_DAYS_MAX_SHARE = 0.05
"""At most this share of an item's days are set apart as large. Beyond that,
the days are not exceptions and the ordinary model has to carry them."""

LARGE_DAYS_ROUNDS = 3
"""Ordinary demand is fitted again without the large days, which can reveal
more of them; this many times at most."""

_TINY_MEAN = 1e-12
"""Stand-in for a mean of zero (a weekday on which the company is closed)."""


# --------------------------------------------------------------------------------------
# Count distributions: negative binomial with mean and alpha = 1/k, Poisson when alpha = 0
# --------------------------------------------------------------------------------------


def _log_pmf_kernel(y: FloatArray, mean: FloatArray, alpha: float) -> FloatArray:
    """log P(N = y) without the term log(y!), which no parameter changes."""
    mean = np.maximum(mean, _TINY_MEAN)
    if alpha <= 0:
        return np.asarray(y * np.log(mean) - mean)
    k = 1.0 / alpha
    return np.asarray(
        special.gammaln(y + k)
        - special.gammaln(k)
        + k * np.log(k / (k + mean))
        + y * np.log(mean / (k + mean))
    )


def at_least(y: FloatArray, mean: FloatArray, alpha: float) -> FloatArray:
    """P(N >= y) for a count with the given mean; 1 where y <= 0."""
    mean = np.maximum(mean, _TINY_MEAN)
    positive = y > 0
    safe = np.where(positive, y, 1.0)
    if alpha <= 0:
        tail = special.gammainc(safe, mean)
    else:
        k = 1.0 / alpha
        tail = special.betainc(safe, k, mean / (k + mean))
    return np.asarray(np.where(positive, tail, 1.0), dtype=np.float64)


def mean_given_at_least(y: FloatArray, mean: FloatArray, alpha: float) -> FloatArray:
    """E[N | N >= y]: what demand was on average on a day that sold y and ran out.

    Uses n · P(N = n) = mean · P(N' = n - 1), where N' is the same count with
    k raised by one (the same Poisson when alpha is zero).
    """
    if alpha <= 0:
        shifted = at_least(y - 1.0, mean, 0.0)
    else:
        k = 1.0 / alpha
        # N' has k + 1 and the same success probability, hence mean · (k + 1) / k.
        shifted = at_least(y - 1.0, mean * (k + 1.0) / k, 1.0 / (k + 1.0))
    tail = np.maximum(at_least(y, mean, alpha), 1e-300)
    return np.asarray(np.maximum(mean * shifted / tail, y), dtype=np.float64)


@dataclass(frozen=True)
class CountFit:
    """A fitted count: mean ``level`` times the day's factor, overdispersion ``alpha``.

    ``log_likelihood`` is that of the data under the fit, and ``parameters`` the
    number of fitted values; together they let two model forms be compared.
    """

    level: float
    alpha: float
    at_bound: bool = False
    log_likelihood: float = 0.0

    @property
    def parameters(self) -> int:
        return 2 if self.alpha > 0 else 1

    @property
    def dispersion(self) -> float:
        """The k of the demand models: infinite for Poisson."""
        return math.inf if self.alpha <= 0 else 1.0 / self.alpha


def fit_counts(
    y: FloatArray,
    censored: BoolArray,
    factors: FloatArray,
    *,
    alpha: float | None = None,
) -> CountFit:
    """Censored maximum-likelihood fit of a count series (FR-CAL-03).

    ``y[t]`` is the recorded quantity of day t, ``censored[t]`` whether demand
    may have been higher, ``factors[t]`` the seasonal factor of the day. With
    ``alpha`` given, only the level is fitted. The negative binomial is kept
    only when the data show more variance than a Poisson count has.

    When there are censored days, the level is held near the uncorrected one
    by a weak prior (``LEVEL_PRIOR_SPREAD``).
    """
    informative = ~censored | (y > 0)  # a censored day without sales says nothing
    y, censored, factors = y[informative], censored[informative], factors[informative]
    weight = float(factors.sum())
    if y.size == 0 or weight <= 0 or float(y.sum()) <= 0:
        return CountFit(0.0, 0.0)
    naive = float(y.sum()) / weight
    exact_y, exact_f = y[~censored], factors[~censored]
    bound_y, bound_f = y[censored], factors[censored]
    low, high = math.log(naive * 0.5), math.log(naive * MAX_LEVEL_FACTOR)

    centre = math.log(naive)

    def misfit(log_level: float, a: float) -> float:
        """Minus the log-likelihood (without the terms no parameter changes)."""
        level = math.exp(log_level)
        total = -float(_log_pmf_kernel(exact_y, level * exact_f, a).sum())
        if bound_y.size:
            tail = at_least(bound_y, level * bound_f, a)
            total -= float(np.log(np.maximum(tail, 1e-300)).sum())
        return total

    def loss(log_level: float, a: float) -> float:
        if bound_y.size == 0:
            return misfit(log_level, a)
        return misfit(log_level, a) + 0.5 * ((log_level - centre) / LEVEL_PRIOR_SPREAD) ** 2

    def best_level(a: float) -> tuple[float, float]:
        if bound_y.size == 0 and a <= 0:
            return centre, loss(centre, a)
        found = optimize.minimize_scalar(loss, bounds=(low, high), args=(a,), method="bounded")
        return float(found.x), float(found.fun)

    constant = float(special.gammaln(exact_y + 1.0).sum())

    def result(log_level: float, a: float, value: float) -> CountFit:
        del value
        return CountFit(
            math.exp(log_level),
            a,
            at_bound=log_level > high - 1e-3,
            log_likelihood=-misfit(log_level, a) - constant,
        )

    if alpha is not None:
        log_level, value = best_level(alpha)
        return result(log_level, alpha, value)

    poisson_level, poisson_loss = best_level(0.0)
    mean, variance = float(exact_y.mean()) if exact_y.size else naive, 0.0
    if exact_y.size > 1:
        variance = float(exact_y.var())
    start_alpha = min(max((variance - mean) / max(mean * mean, 1e-12), 1e-3), 10.0)

    def loss_both(theta: FloatArray) -> float:
        return loss(float(theta[0]), math.exp(float(theta[1])))

    found = optimize.minimize(
        loss_both,
        x0=np.array([poisson_level, math.log(start_alpha)]),
        method="L-BFGS-B",
        bounds=[(low, high), (math.log(MIN_ALPHA), math.log(MAX_ALPHA))],
    )
    if 2.0 * (poisson_loss - float(found.fun)) < POISSON_LIKELIHOOD_RATIO:
        return result(poisson_level, 0.0, poisson_loss)
    return result(float(found.x[0]), math.exp(float(found.x[1])), float(found.fun))


def fit_occurrence(y: FloatArray, censored: BoolArray, factors: FloatArray) -> tuple[float, float]:
    """Probability of a sale on a day at factor one (the hurdle of a hurdle model).

    Returns the probability and the log-likelihood of the days' "sale or no
    sale" under it. The probability of a day is that value times the day's
    factor, at most one.
    """
    sold = y > 0
    empty = ~sold & ~censored  # a day without sales although there was stock
    if not sold.any():
        return 0.0, 0.0
    sold_f, empty_f = factors[sold], factors[empty]

    def loss(occurrence: float) -> float:
        yes = np.clip(occurrence * sold_f, 1e-12, 1.0)
        no = np.clip(1.0 - occurrence * empty_f, 1e-12, 1.0)
        return -float(np.log(yes).sum() + np.log(no).sum())

    if np.allclose(factors, 1.0):
        closed = float(sold.sum() / (sold.sum() + empty.sum()))
        return closed, -loss(closed)
    found = optimize.minimize_scalar(loss, bounds=(1e-9, 1.0), method="bounded")
    return float(found.x), -float(found.fun)


# --------------------------------------------------------------------------------------
# Seasonal factors
# --------------------------------------------------------------------------------------


@dataclass(frozen=True)
class SeasonalFactors:
    """Weekday and month factors per item, each averaging one."""

    weekday: FloatArray
    month: FloatArray

    def of(self, item: int) -> Seasonality:
        return Seasonality(
            tuple(float(f) for f in self.weekday[item]), tuple(float(f) for f in self.month[item])
        )


def _one_hot(codes: IntArray, size: int) -> FloatArray:
    return np.asarray(np.eye(size)[codes], dtype=np.float64)


def _proportional_fit(
    values: FloatArray,
    weights: FloatArray,
    weekday: FloatArray,
    month: FloatArray,
    with_months: BoolArray,
    *,
    pooled: bool = False,
    iterations: int = 25,
) -> tuple[FloatArray, FloatArray, FloatArray]:
    """Fit mean = level × weekday factor × month factor to rows of daily values.

    The factors are those of a Poisson regression with multiplicative effects,
    found by alternating two closed-form updates (iterative proportional
    fitting): each factor is the units sold in its cell divided by the units
    expected there from everything else. ``weekday`` and ``month`` are one-hot
    arrays (days x 7, days x 12). With ``pooled`` the rows share one set of
    factors and keep their own levels.

    Returns levels (rows), weekday factors and month factors (rows x 7 and
    rows x 12, or one row when pooled).
    """
    rows = values.shape[0]
    weighted = values * weights
    totals = weighted.sum(axis=1)
    groups = 1 if pooled else rows
    w_factor = np.ones((groups, 7))
    m_factor = np.ones((groups, 12))
    sold_w = weighted @ weekday
    sold_m = weighted @ month
    if pooled:
        sold_w, sold_m = sold_w.sum(axis=0, keepdims=True), sold_m.sum(axis=0, keepdims=True)
    level = np.zeros(rows)

    def refresh_level() -> None:
        expected = (weights * (w_factor @ weekday.T) * (m_factor @ month.T)).sum(axis=1)
        np.divide(totals, expected, out=level, where=expected > 0)

    def normalised(sold: FloatArray, expected: FloatArray) -> FloatArray:
        factor = np.divide(sold, expected, out=np.ones_like(sold), where=expected > 0)
        mean = factor.mean(axis=1, keepdims=True)
        return np.asarray(np.divide(factor, mean, out=np.ones_like(factor), where=mean > 0))

    refresh_level()
    for _ in range(iterations):
        expected = ((weights * (m_factor @ month.T)) * level[:, None]) @ weekday
        w_factor = normalised(sold_w, expected.sum(axis=0, keepdims=True) if pooled else expected)
        expected = ((weights * (w_factor @ weekday.T)) * level[:, None]) @ month
        fitted = normalised(sold_m, expected.sum(axis=0, keepdims=True) if pooled else expected)
        m_factor = fitted if pooled else np.where(with_months[:, None], fitted, 1.0)
        refresh_level()
    return level, w_factor, m_factor


def seasonal_factors(
    values: FloatArray,
    weights: FloatArray,
    series: DailySeries,
    categories: Sequence[str],
) -> SeasonalFactors:
    """Seasonal factors per item, shrunk toward their category's (section 1.4).

    An item's own factors are trusted in proportion to the sales behind them.
    A fast mover keeps its own pattern; a slow mover, whose own estimate is
    mostly noise, takes the pattern of its category; a category with little
    data stays close to "no pattern". Month factors of an item with less than
    a year of history come from its category alone.
    """
    calendar = series.calendar
    weekday, month = _one_hot(calendar.weekday, 7), _one_hot(calendar.month, 12)
    with_months = series.history_days >= FULL_YEAR_DAYS
    level, own_w, own_m = _proportional_fit(values, weights, weekday, month, with_months)

    # How much each estimate can be trusted: expected units in the cell, discounted
    # by how much more than a Poisson count the item's sales vary.
    count = np.maximum(weights.sum(axis=1), 1.0)
    mean = (values * weights).sum(axis=1) / count
    spread = ((values - mean[:, None]) ** 2 * weights).sum(axis=1) / count
    excess = np.maximum(np.divide(spread, mean, out=np.ones_like(mean), where=mean > 0), 1.0)
    expected = weights * level[:, None] * (own_w @ weekday.T) * (own_m @ month.T)
    support_w = (expected @ weekday) / excess[:, None]
    support_m = (expected @ month) / excess[:, None]

    names = np.asarray(categories, dtype=object)
    pool_w, pool_m = np.ones_like(own_w), np.ones_like(own_m)
    for name in dict.fromkeys(categories):
        members = np.nonzero(names == name)[0]
        yearly = members[with_months[members]]
        _, raw_w, _ = _proportional_fit(
            values[members], weights[members], weekday, month, with_months[members], pooled=True
        )
        trust = support_w[members].sum(axis=0)
        pool_w[members] = 1.0 + trust / (trust + SEASONAL_PRIOR_STRENGTH) * (raw_w[0] - 1.0)
        if yearly.size:
            _, _, raw_m = _proportional_fit(
                values[yearly], weights[yearly], weekday, month, with_months[yearly], pooled=True
            )
            trust = support_m[yearly].sum(axis=0)
            pool_m[members] = 1.0 + trust / (trust + SEASONAL_PRIOR_STRENGTH) * (raw_m[0] - 1.0)

    trust_w = support_w / (support_w + SEASONAL_PRIOR_STRENGTH)
    trust_m = np.where(with_months[:, None], support_m / (support_m + SEASONAL_PRIOR_STRENGTH), 0.0)
    final_w = trust_w * own_w + (1.0 - trust_w) * pool_w
    final_m = trust_m * own_m + (1.0 - trust_m) * pool_m
    return SeasonalFactors(
        weekday=final_w / final_w.mean(axis=1, keepdims=True),
        month=final_m / final_m.mean(axis=1, keepdims=True),
    )


# --------------------------------------------------------------------------------------
# One item
# --------------------------------------------------------------------------------------


@dataclass(frozen=True)
class DemandFit:
    """The fitted demand of one item and the figures the report shows about it.

    ``naive_mean`` is recorded sales per day, with no correction. ``fitted_mean``
    is the mean of the fitted model over the item's history. ``unit`` is 1 for
    items counted in whole units; for others the model works on a grid of that
    step. ``observed`` and ``fitted`` are the mean, the share of days without a
    sale and the 50%, 90% and 99% quantiles of a day's sales: recorded on
    ordinary days, and according to the model. ``large_days`` is the number of
    days set apart as large orders, ``large_share`` the share of the item's
    units sold on them, and ``large_sizes`` what each of them sold.
    """

    model: DemandModel
    demand_class: str
    adi: float
    cv2: float
    history_days: int
    censored_days: int
    naive_mean: float
    fitted_mean: float
    unit: float
    family: str
    counts: CountFit
    occurrence: float
    observed: tuple[float, ...]
    fitted: tuple[float, ...]
    flags: tuple[str, ...]
    large_days: int = 0
    large_share: float = 0.0
    large_sizes: tuple[float, ...] = ()

    @property
    def large(self) -> tuple[float, tuple[float, ...]] | None:
        """The chance and the sizes of a large order, or None when the item has none."""
        if not self.large_sizes or not self.history_days:
            return None
        return self.large_days / self.history_days, self.large_sizes

    @property
    def censored_share(self) -> float:
        return self.censored_days / self.history_days if self.history_days else 0.0


def classify(y: FloatArray, censored: BoolArray) -> tuple[float, float]:
    """ADI and CV² of a series, on the days that were not censored (section 1.3)."""
    usable = y[~censored] if (~censored).any() else y
    sizes = usable[usable > 0]
    if sizes.size == 0:
        return math.inf, 0.0
    adi = usable.size / sizes.size
    cv2 = float(sizes.var() / sizes.mean() ** 2) if sizes.size > 1 else 0.0
    return float(adi), cv2


def _summary(sample: FloatArray) -> tuple[float, ...]:
    if sample.size == 0:
        return (math.nan,) * (2 + len(GOODNESS_LEVELS))
    quantiles = np.quantile(sample, GOODNESS_LEVELS)
    return (float(sample.mean()), float((sample == 0).mean()), *(float(q) for q in quantiles))


def _build_model(
    family: str,
    counts: CountFit,
    occurrence: float,
    seasonality: Seasonality,
    unit: float,
    large: tuple[float, tuple[float, ...]] | None = None,
) -> DemandModel:
    """The demand model of a fit. ``large`` is the chance and the sizes of large orders."""
    model: DemandModel
    if family == "hurdle":
        model = HurdleDemand(occurrence, 1.0 + counts.level, counts.dispersion, seasonality)
    else:
        model = NegativeBinomialDemand(counts.level, counts.dispersion, seasonality)
    if unit != 1.0:
        model = ScaledDemand(model, unit)
    return model if large is None else BulkDemand(model, large[0], large[1])


def _count_quantile(mean: FloatArray, alpha: float, share: FloatArray | float) -> FloatArray:
    """The ``share`` quantile of a count with the given mean and overdispersion."""
    mean = np.maximum(mean, _TINY_MEAN)
    if alpha <= 0:
        return np.asarray(stats.poisson.ppf(share, mean), dtype=np.float64)
    k = 1.0 / alpha
    return np.asarray(stats.nbinom.ppf(share, k, k / (k + mean)), dtype=np.float64)


def large_day_threshold(
    family: str,
    counts: CountFit,
    occurrence: float,
    factors: FloatArray,
    quantile: float = LARGE_DAY_QUANTILE,
) -> FloatArray:
    """Per day, the quantity ordinary demand stays below with probability ``quantile``.

    By default, what it exceeds once in a thousand days.
    """
    if family == "hurdle":
        # A sale occurs with some chance; the size has to be that much rarer.
        chance = np.maximum(np.minimum(1.0, occurrence * factors), _TINY_MEAN)
        share = np.clip(1.0 - (1.0 - quantile) / chance, 0.0, 1.0 - 1e-12)
        return 1.0 + _count_quantile(np.full(factors.shape, counts.level), counts.alpha, share)
    return _count_quantile(counts.level * factors, counts.alpha, quantile)


def _fit_family(
    family: str, y: FloatArray, censored: BoolArray, factors: FloatArray
) -> tuple[CountFit, float]:
    """Fit one model form: the count, and for a hurdle the chance of a sale."""
    if family == "hurdle":
        chance, _ = fit_occurrence(y, censored, factors)
        sold = y > 0
        sizes = fit_counts(y[sold] - 1.0, censored[sold], np.ones(int(sold.sum())))
        return sizes, chance
    return fit_counts(y, censored, factors), 1.0


def find_large_days(
    family: str,
    counts: CountFit,
    occurrence: float,
    y: FloatArray,
    censored: BoolArray,
    factors: FloatArray,
) -> tuple[BoolArray, CountFit, float]:
    """Set apart the days no ordinary demand explains, and fit ordinary demand without them.

    Returns which days are large, and the count and the chance of a sale of
    the ordinary days. No day is set apart without evidence that the fitted
    model cannot explain the item's biggest days. Either there are more days
    above the one-in-a-thousand level than chance gives (three in a year), or
    one day lies beyond what the model would produce once in a hundred
    histories of this length. A record day just above the usual ones proves
    nothing and stays ordinary.
    """
    days = int(y.size)
    none = np.zeros(days, dtype=np.bool_)
    if days == 0:
        return none, counts, occurrence
    needed = int(stats.binom.isf(LARGE_DAYS_SIGNIFICANCE, days, 1.0 - LARGE_DAY_QUANTILE)) + 1
    beyond = large_day_threshold(
        family, counts, occurrence, factors, 1.0 - LARGE_DAYS_SIGNIFICANCE / days
    )
    extreme = bool((y > beyond).any())
    large, kept_counts, kept_chance = none, counts, occurrence
    for _ in range(LARGE_DAYS_ROUNDS):
        found = (y > large_day_threshold(family, kept_counts, kept_chance, factors)) | large
        count = int(found.sum())
        enough = count >= needed or extreme
        if not enough or count <= int(large.sum()) or count > LARGE_DAYS_MAX_SHARE * days:
            break
        large = found
        kept_counts, kept_chance = _fit_family(family, y[~large], censored[~large], factors[~large])
    return large, kept_counts, kept_chance


def _choose_form(
    y: FloatArray, censored: BoolArray, factors: FloatArray
) -> tuple[float, float, str, str, CountFit, float]:
    """Class of a series and the better of the two model forms for it.

    Returns ADI, CV², the demand class, the form ("count" or "hurdle"), its
    fitted count and the chance of a sale (one for a count).
    """
    adi, cv2 = classify(y, censored)
    kind = demand_class(adi, cv2)
    family, occurrence = "count", 1.0
    counts = fit_counts(y, censored, factors)
    if kind in ("intermittent", "lumpy"):
        chance, chance_likelihood = fit_occurrence(y, censored, factors)
        sold = y > 0
        sizes = fit_counts(y[sold] - 1.0, censored[sold], np.ones(int(sold.sum())))
        # Akaike's criterion: twice the parameters minus twice the log-likelihood.
        as_hurdle = 2.0 * (1 + sizes.parameters) - 2.0 * (chance_likelihood + sizes.log_likelihood)
        as_count = 2.0 * counts.parameters - 2.0 * counts.log_likelihood
        if as_hurdle < as_count:
            family, occurrence, counts = "hurdle", chance, sizes
    return adi, cv2, kind, family, counts, occurrence


def fit_item(
    y: FloatArray,
    censored: BoolArray,
    factors: FloatArray,
    seasonality: Seasonality,
    *,
    rng: np.random.Generator,
    integer_units: bool = True,
    informed: bool = True,
) -> DemandFit:
    """Fit the demand model of one item on the days of its history.

    Smooth and erratic items get a negative binomial count (Poisson when the
    data show no extra variance). For intermittent and lumpy items a hurdle
    model is fitted as well (whether a sale occurs, then how large it is) and
    the form that explains the data better is kept: a count with a low mean
    also has days without sales, and a hurdle whose chance of a sale is high
    cannot follow a strong season (section 1.5).
    """
    flags: list[str] = []
    unit = 1.0
    if not integer_units:
        sold_quantities = y[y > 0]
        if sold_quantities.size:
            unit = float(np.median(sold_quantities)) / FRACTIONAL_GRID_STEPS
        flags.append("fractional_units_on_grid")
    counts_y = y if unit == 1.0 else np.floor(y / unit + 0.5)

    adi, cv2, kind, family, counts, occurrence = _choose_form(counts_y, censored, factors)
    large_days, counts, occurrence = find_large_days(
        family, counts, occurrence, counts_y, censored, factors
    )
    large: tuple[float, tuple[float, ...]] | None = None
    if large_days.any():
        recorded = tuple(float(size) for size in np.sort(y[large_days]))
        large = (float(large_days.mean()), recorded)
        flags.append("large_orders")
        # The class and the form describe the ordinary days: a few enormous days make a
        # steady seller look lumpy and can tip the choice between the two forms.
        ordinary = ~large_days
        adi, cv2, kind, family, counts, occurrence = _choose_form(
            counts_y[ordinary], censored[ordinary], factors[ordinary]
        )
    if counts.at_bound:
        flags.append("level_at_upper_bound")
    if not informed:
        flags.append("no_stockout_information")
    if not (~censored).any():
        flags.append("no_uncensored_day")

    model = _build_model(family, counts, occurrence, seasonality, unit, large)
    if family == "hurdle":
        fitted_mean = float(np.minimum(1.0, occurrence * factors).mean() * (1.0 + counts.level))
    else:
        fitted_mean = float(counts.level * factors.mean())
    fitted_mean *= unit
    if large is not None:
        fitted_mean = (1.0 - large[0]) * fitted_mean + large[0] * float(np.mean(large[1]))

    # Goodness of fit: recorded sales of ordinary days against draws from the model.
    draws: FloatArray
    if family == "hurdle":
        occurs = rng.random((20, y.size)) < np.minimum(1.0, occurrence * factors)
        draws = occurs * (1.0 + _draw(rng, np.full((20, y.size), counts.level), counts.alpha))
    else:
        draws = _draw(rng, np.broadcast_to(counts.level * factors, (20, y.size)), counts.alpha)
    draws = draws * unit
    if large is not None:
        drawn = rng.choice(np.asarray(large[1]), size=draws.shape)
        draws = np.where(rng.random(draws.shape) < large[0], drawn, draws)
    sold_total = float(y.sum())
    return DemandFit(
        model=model,
        demand_class=kind,
        adi=adi,
        cv2=cv2,
        history_days=int(y.size),
        censored_days=int(censored.sum()),
        naive_mean=float(y.mean()) if y.size else 0.0,
        fitted_mean=fitted_mean,
        unit=unit,
        family=family,
        counts=counts,
        occurrence=occurrence,
        observed=_summary(y[~censored]),
        fitted=_summary(draws.reshape(-1)),
        flags=tuple(flags),
        large_days=int(large_days.sum()),
        large_share=float(y[large_days].sum()) / sold_total if sold_total > 0 else 0.0,
        large_sizes=() if large is None else large[1],
    )


def _draw(rng: np.random.Generator, mean: FloatArray, alpha: float) -> FloatArray:
    if float(mean.max(initial=0.0)) <= 0:
        return np.zeros(mean.shape)
    if alpha <= 0:
        return rng.poisson(mean).astype(np.float64)
    k = 1.0 / alpha
    return rng.negative_binomial(k, k / (k + mean)).astype(np.float64)


def expected_demand(
    fit: DemandFit, y: FloatArray, censored: BoolArray, factors: FloatArray
) -> FloatArray:
    """Demand of each day: the recorded quantity, or its expectation on a censored day.

    On a censored day that sold y, demand is E[D | D >= y] under the fitted
    model. On a censored day without sales it is the model's plain mean.
    """
    counts = y / fit.unit
    estimate = counts.copy()
    if not censored.any():
        return y.copy()
    c = fit.counts
    if fit.family == "hurdle":
        probability = np.minimum(1.0, fit.occurrence * factors[censored])
        sold = counts[censored]
        size_mean = np.full(sold.shape, c.level)
        given_sale = 1.0 + mean_given_at_least(np.maximum(sold - 1.0, 0.0), size_mean, c.alpha)
        estimate[censored] = np.where(sold > 0, given_sale, probability * (1.0 + c.level))
    else:
        estimate[censored] = mean_given_at_least(
            counts[censored], c.level * factors[censored], c.alpha
        )
    return np.asarray(np.maximum(estimate * fit.unit, y), dtype=np.float64)


def heavier_tail(
    fit: DemandFit, y: FloatArray, censored: BoolArray, factors: FloatArray
) -> DemandModel:
    """The same item refitted under a heavier-tailed assumption (FR-CAL-08).

    The variance beyond Poisson is doubled (a Poisson count becomes a negative
    binomial with variance twice its mean) and the level is fitted again.
    """
    counts_y = y if fit.unit == 1.0 else np.floor(y / fit.unit + 0.5)
    c = fit.counts
    alpha = 2.0 * c.alpha if c.alpha > 0 else 1.0 / max(c.level, 1e-9)
    alpha = min(max(alpha, MIN_ALPHA), MAX_ALPHA)
    if fit.family == "hurdle":
        sold = counts_y > 0
        refit = fit_counts(
            counts_y[sold] - 1.0, censored[sold], np.ones(int(sold.sum())), alpha=alpha
        )
    else:
        refit = fit_counts(counts_y, censored, factors, alpha=alpha)
    return _build_model(
        fit.family, refit, fit.occurrence, fit.model.seasonality, fit.unit, fit.large
    )
