"""Demand models and the calendar they are evaluated on (calibration, section 1.5).

Two families. A **negative binomial** model for items that sell most days: a
count distribution whose variance may exceed its mean (Poisson when it does
not). A **hurdle** model for items that sell on some days only: first whether
a sale occurs at all, then how large it is. Both have a daily mean that
follows weekday and month factors averaging one.
"""

from __future__ import annotations

import datetime as dt
import math
from collections.abc import Callable
from dataclasses import dataclass
from typing import Protocol

import numpy as np
import numpy.typing as npt
from scipy import stats

FloatArray = npt.NDArray[np.float64]
IntArray = npt.NDArray[np.int64]


@dataclass(frozen=True)
class Calendar:
    """Weekday (0 = Monday) and month (0 = January) of consecutive days."""

    start: dt.date
    weekday: IntArray
    month: IntArray

    @classmethod
    def from_start(cls, start: dt.date, days: int) -> Calendar:
        first = np.datetime64(start, "D")
        dates = first + np.arange(days)
        # 1970-01-01, day zero of the calendar, was a Thursday.
        weekday = (dates.astype(np.int64) + 3) % 7
        month = dates.astype("datetime64[M]").astype(np.int64) % 12
        return cls(start=start, weekday=weekday, month=month)

    def __len__(self) -> int:
        return len(self.weekday)


def day_of_year(start: dt.date, days: int) -> IntArray:
    """Day of the year (0 = 1 January) of ``days`` consecutive days from ``start``."""
    dates = np.datetime64(start, "D") + np.arange(days)
    return np.asarray((dates - dates.astype("datetime64[Y]")).astype(np.int64))


@dataclass(frozen=True)
class Seasonality:
    """Multiplicative weekday and month factors, each averaging one."""

    weekday: tuple[float, ...] = (1.0,) * 7
    month: tuple[float, ...] = (1.0,) * 12

    def __post_init__(self) -> None:
        if len(self.weekday) != 7 or len(self.month) != 12:
            raise ValueError("seasonality needs 7 weekday factors and 12 month factors")
        if min(self.weekday) < 0 or min(self.month) < 0:
            raise ValueError("seasonal factors cannot be negative")

    @property
    def is_flat(self) -> bool:
        return all(factor == 1.0 for factor in (*self.weekday, *self.month))

    def factors(self, calendar: Calendar) -> FloatArray:
        weekday = np.asarray(self.weekday, dtype=np.float64)
        month = np.asarray(self.month, dtype=np.float64)
        return weekday[calendar.weekday] * month[calendar.month]


FLAT = Seasonality()

ADI_THRESHOLD = 1.32
CV2_THRESHOLD = 0.49
DEMAND_CLASSES = ("smooth", "erratic", "intermittent", "lumpy")


def demand_class(adi: float, cv2: float) -> str:
    """The Syntetos-Boylan-Croston class of an item (calibration, section 1.3).

    ``adi`` is the average demand interval: days divided by days with a sale.
    ``cv2`` is the squared coefficient of variation of the sizes of those sales.
    """
    if adi < ADI_THRESHOLD:
        return "smooth" if cv2 < CV2_THRESHOLD else "erratic"
    return "intermittent" if cv2 < CV2_THRESHOLD else "lumpy"


def draw_counts(rng: np.random.Generator, mean: FloatArray, dispersion: float) -> FloatArray:
    """Negative binomial draws with the given means; Poisson when dispersion is infinite.

    ``dispersion`` is the parameter k in variance = mean + mean²/k.
    """
    if float(mean.max()) <= 0:
        return np.zeros(mean.shape)
    if math.isinf(dispersion):
        return rng.poisson(mean).astype(np.float64)
    return rng.negative_binomial(dispersion, dispersion / (dispersion + mean)).astype(np.float64)


def count_pmf(mean: float, dispersion: float, size: int) -> FloatArray:
    """P(X = 0 .. size - 1) for a negative binomial (or Poisson) count."""
    values = np.arange(size)
    if mean <= 0:
        point = np.zeros(size)
        point[0] = 1.0
        return point
    if math.isinf(dispersion):
        return np.asarray(stats.poisson.pmf(values, mean), dtype=np.float64)
    return np.asarray(
        stats.nbinom.pmf(values, dispersion, dispersion / (dispersion + mean)), dtype=np.float64
    )


class DemandModel(Protocol):
    """What the simulator and the policies need from a demand model."""

    @property
    def seasonality(self) -> Seasonality: ...

    @property
    def base_mean(self) -> float:
        """Mean daily demand with all seasonal factors at one."""
        ...

    @property
    def base_variance(self) -> float: ...

    def mean(self, calendar: Calendar) -> FloatArray:
        """Mean demand of each day."""
        ...

    def variance(self, calendar: Calendar) -> FloatArray:
        """Variance of the demand of each day."""
        ...

    def sample(
        self,
        rng: np.random.Generator,
        calendar: Calendar,
        n_scenarios: int | None = None,
        level: FloatArray | None = None,
    ) -> FloatArray:
        """Demand per day; with ``n_scenarios`` the result has one row per scenario.

        ``level`` multiplies the mean of each day (one value per day, or per
        scenario and day): demand that has moved away from the fitted level.
        Without it the draws are those of the model itself.
        """
        ...

    def pmf(self, tail: float = 1e-12) -> FloatArray:
        """P(demand = 0, 1, 2, ...) of a day at the base level.

        Cut where the remaining probability falls below ``tail``; what is left
        is added to the last value so the result sums to one.
        """
        ...


def _truncate(pmf_of: Callable[[int], FloatArray], tail: float) -> FloatArray:
    """Grow the support until the missing probability is below ``tail``."""
    size = 16
    while True:
        pmf = pmf_of(size)
        missing = 1.0 - float(pmf.sum())
        if missing <= tail or size >= 1 << 20:
            keep = int(np.searchsorted(np.cumsum(pmf), 1.0 - tail)) + 1
            pmf = pmf[: max(keep, 1)].copy()
            pmf[-1] += 1.0 - float(pmf.sum())
            return pmf
        size *= 2


@dataclass(frozen=True)
class NegativeBinomialDemand:
    """Daily demand is negative binomial around ``level`` times the seasonal factors.

    ``dispersion`` is k in variance = mean + mean²/k; infinite means Poisson.
    A dispersion of 1 is the geometric distribution.
    """

    level: float
    dispersion: float = math.inf
    seasonality: Seasonality = FLAT

    def __post_init__(self) -> None:
        if self.level < 0 or self.dispersion <= 0:
            raise ValueError("level cannot be negative and dispersion must be positive")

    @property
    def base_mean(self) -> float:
        return self.level

    @property
    def base_variance(self) -> float:
        if math.isinf(self.dispersion):
            return self.level
        return self.level + self.level**2 / self.dispersion

    def mean(self, calendar: Calendar) -> FloatArray:
        return self.level * self.seasonality.factors(calendar)

    def variance(self, calendar: Calendar) -> FloatArray:
        mean = self.mean(calendar)
        return mean if math.isinf(self.dispersion) else mean + mean**2 / self.dispersion

    def sample(
        self,
        rng: np.random.Generator,
        calendar: Calendar,
        n_scenarios: int | None = None,
        level: FloatArray | None = None,
    ) -> FloatArray:
        mean = self.mean(calendar)
        if n_scenarios is not None:
            mean = np.broadcast_to(mean, (n_scenarios, len(calendar)))
        if level is not None:
            mean = mean * level
        return draw_counts(rng, mean, self.dispersion)

    def pmf(self, tail: float = 1e-12) -> FloatArray:
        return _truncate(lambda size: count_pmf(self.level, self.dispersion, size), tail)


@dataclass(frozen=True)
class HurdleDemand:
    """Demand occurs with a probability; when it does, its size is one plus a count.

    ``occurrence`` is the probability of a sale on a day at the base level (the
    inverse of the average demand interval); it follows the seasonal factors and
    is capped at one. ``size_mean`` is the mean size of a sale, at least one;
    ``size_dispersion`` is the k of the negative binomial part of the size.
    """

    occurrence: float
    size_mean: float
    size_dispersion: float = math.inf
    seasonality: Seasonality = FLAT

    def __post_init__(self) -> None:
        if not 0 <= self.occurrence <= 1:
            raise ValueError("occurrence is a probability")
        if self.size_mean < 1 or self.size_dispersion <= 0:
            raise ValueError("size_mean is at least one and size_dispersion is positive")

    @property
    def size_variance(self) -> float:
        extra = self.size_mean - 1.0
        if math.isinf(self.size_dispersion):
            return extra
        return extra + extra**2 / self.size_dispersion

    @property
    def base_mean(self) -> float:
        return self.occurrence * self.size_mean

    @property
    def base_variance(self) -> float:
        second_moment = self.size_variance + self.size_mean**2
        return self.occurrence * second_moment - self.base_mean**2

    def probability(self, calendar: Calendar) -> FloatArray:
        return np.minimum(1.0, self.occurrence * self.seasonality.factors(calendar))

    def mean(self, calendar: Calendar) -> FloatArray:
        return self.probability(calendar) * self.size_mean

    def variance(self, calendar: Calendar) -> FloatArray:
        probability = self.probability(calendar)
        second_moment = self.size_variance + self.size_mean**2
        return probability * second_moment - (probability * self.size_mean) ** 2

    def sample(
        self,
        rng: np.random.Generator,
        calendar: Calendar,
        n_scenarios: int | None = None,
        level: FloatArray | None = None,
    ) -> FloatArray:
        shape: tuple[int, ...] = (len(calendar),)
        probability = self.probability(calendar)
        if level is not None:
            # The level moves how often a sale occurs, never beyond every day.
            factors = self.seasonality.factors(calendar)
            probability = np.minimum(1.0, self.occurrence * factors * level)
        if n_scenarios is not None:
            shape = (n_scenarios, len(calendar))
        occurs = rng.random(shape) < probability
        sizes = 1.0 + draw_counts(rng, np.full(shape, self.size_mean - 1.0), self.size_dispersion)
        return occurs * sizes

    def pmf(self, tail: float = 1e-12) -> FloatArray:
        def pmf_of(size: int) -> FloatArray:
            pmf = np.zeros(size)
            pmf[0] = 1.0 - self.occurrence
            pmf[1:] = self.occurrence * count_pmf(
                self.size_mean - 1.0, self.size_dispersion, size - 1
            )
            return pmf

        return _truncate(pmf_of, tail)


@dataclass(frozen=True)
class ScaledDemand:
    """A count model whose counts are multiples of ``unit`` (items sold by weight or volume).

    Demand is ``unit`` times a draw of ``counts``. This puts a continuous
    quantity on a fine grid, so the count models and their fitting apply to it.
    """

    counts: DemandModel
    unit: float

    def __post_init__(self) -> None:
        if self.unit <= 0:
            raise ValueError("unit must be positive")

    @property
    def seasonality(self) -> Seasonality:
        return self.counts.seasonality

    @property
    def base_mean(self) -> float:
        return self.unit * self.counts.base_mean

    @property
    def base_variance(self) -> float:
        return self.unit**2 * self.counts.base_variance

    def mean(self, calendar: Calendar) -> FloatArray:
        return self.unit * self.counts.mean(calendar)

    def variance(self, calendar: Calendar) -> FloatArray:
        return self.unit**2 * self.counts.variance(calendar)

    def sample(
        self,
        rng: np.random.Generator,
        calendar: Calendar,
        n_scenarios: int | None = None,
        level: FloatArray | None = None,
    ) -> FloatArray:
        return self.unit * self.counts.sample(rng, calendar, n_scenarios, level)

    def pmf(self, tail: float = 1e-12) -> FloatArray:
        raise NotImplementedError("a scaled demand model has no distribution over whole units")


@dataclass(frozen=True)
class BulkDemand:
    """Ordinary demand, and now and then a large order.

    On a day, with probability ``probability``, demand is one of ``sizes``,
    drawn at random: the large days an item's history holds, in units.
    Otherwise it is a draw of ``regular``. A count model fitted to every day
    matches the ordinary days and misses these: on wholesale data a handful of
    such days can hold a seventh of a year's units and most of its lost sales.
    The chance of a large order does not follow the season.
    """

    regular: DemandModel
    probability: float
    sizes: tuple[float, ...]

    def __post_init__(self) -> None:
        if not 0.0 < self.probability < 1.0:
            raise ValueError("the probability of a large order must be between 0 and 1")
        if not self.sizes or min(self.sizes) <= 0:
            raise ValueError("a large order needs at least one size, all positive")

    @property
    def seasonality(self) -> Seasonality:
        return self.regular.seasonality

    @property
    def _size_mean(self) -> float:
        return float(np.mean(self.sizes))

    @property
    def _size_square(self) -> float:
        return float(np.mean(np.square(self.sizes)))

    @property
    def base_mean(self) -> float:
        return (
            1.0 - self.probability
        ) * self.regular.base_mean + self.probability * self._size_mean

    @property
    def base_variance(self) -> float:
        ordinary = self.regular.base_variance + self.regular.base_mean**2
        second = (1.0 - self.probability) * ordinary + self.probability * self._size_square
        return max(second - self.base_mean**2, 0.0)

    def mean(self, calendar: Calendar) -> FloatArray:
        ordinary = self.regular.mean(calendar)
        return (1.0 - self.probability) * ordinary + self.probability * self._size_mean

    def variance(self, calendar: Calendar) -> FloatArray:
        ordinary = self.regular.variance(calendar) + self.regular.mean(calendar) ** 2
        second = (1.0 - self.probability) * ordinary + self.probability * self._size_square
        return np.asarray(np.maximum(second - self.mean(calendar) ** 2, 0.0))

    def sample(
        self,
        rng: np.random.Generator,
        calendar: Calendar,
        n_scenarios: int | None = None,
        level: FloatArray | None = None,
    ) -> FloatArray:
        # A level moves ordinary demand; the chance of a large order stays.
        ordinary = self.regular.sample(rng, calendar, n_scenarios, level)
        large = rng.random(ordinary.shape) < self.probability
        sizes = rng.choice(np.asarray(self.sizes, dtype=np.float64), size=ordinary.shape)
        return np.where(large, sizes, ordinary)

    def pmf(self, tail: float = 1e-12) -> FloatArray:
        ordinary = self.regular.pmf(tail)
        whole = np.rint(np.asarray(self.sizes)).astype(np.int64)
        pmf = np.zeros(max(ordinary.size, int(whole.max()) + 1))
        pmf[: ordinary.size] = (1.0 - self.probability) * ordinary
        np.add.at(pmf, whole, self.probability / whole.size)
        return pmf


def ordinary_demand(model: DemandModel) -> DemandModel:
    """The model of ordinary days: the model itself, or what a large-order model wraps."""
    return model.regular if isinstance(model, BulkDemand) else model


def classify_model(model: DemandModel) -> tuple[float, float, str]:
    """ADI, CV² and demand class of a model at its base level (no seasonality).

    ADI is one over the chance of a sale on a day; CV² is the squared
    coefficient of variation of the size of a sale. Occasional large orders
    are left out: the class describes ordinary days.
    """
    model = ordinary_demand(model)
    counts = model.counts if isinstance(model, ScaledDemand) else model
    pmf = counts.pmf(1e-10)
    sale = 1.0 - float(pmf[0])
    if sale <= 1e-12:
        return math.inf, 0.0, demand_class(math.inf, 0.0)
    sizes = np.arange(pmf.size)
    mean = float(sizes @ pmf) / sale
    second = float(sizes**2 @ pmf) / sale
    adi, cv2 = 1.0 / sale, max(second / mean**2 - 1.0, 0.0)
    return adi, cv2, demand_class(adi, cv2)
