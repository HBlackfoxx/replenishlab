"""How far the items' levels of demand stand from a fit made earlier (FR-CAL-11).

A profile holds a level of demand fitted on the past. How well that level
holds a few months on differs from one business to another: as a spread of
the logarithm, a seasonal gift wholesaler's items stood 0.5 to 0.6 away from
their fit, a spirits wholesaler's 0.2 to 0.3. Where it is large, a rule that
follows recent sales pays; where it is small, a rule that trusts the fit does
better. The figure is also the ``shift.spread`` to train a policy with.

It is measured on the data itself, without touching any day a test holds
out: fit on everything up to some day, and compare each item's sales over the
days that follow with what its profile expected.
"""

from __future__ import annotations

import datetime as dt
import tempfile
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np

from replenishlab.calibrate.calibration import CalibrationError, calibrate
from replenishlab.calibrate.holdout import dataset_until
from replenishlab.calibrate.level import LARGE_DAY_FACTOR, LARGE_DAY_SPREADS
from replenishlab.calibrate.series import DailySeries
from replenishlab.schema import Dataset
from replenishlab.sim import Calendar, ordinary_demand

MIN_FIT_DAYS = 180
MIN_ITEMS = 10


@dataclass(frozen=True)
class LevelSpread:
    """The spread, over the items, of the logarithm of sales over forecast.

    ``plain`` is its standard deviation, ``robust`` the one judged from the
    middle half of the items (a few items that stop selling widen the plain
    figure). ``median_ratio`` says whether demand as a whole stood above or
    below the fit.
    """

    fitted_until: dt.date
    days: int
    items: int
    plain: float
    robust: float
    median_ratio: float

    @property
    def value(self) -> float:
        """One figure: the mean of the two, to one decimal. The ``shift.spread`` to train with."""
        return round((self.plain + self.robust) / 2.0, 1)

    def as_dict(self) -> dict[str, Any]:
        return {**asdict(self), "fitted_until": self.fitted_until.isoformat(), "value": self.value}


def level_spread(
    dataset: Dataset, series: DailySeries, until: dt.date, days: int = 90
) -> LevelSpread | None:
    """Fit up to ``days`` before ``until`` and compare the sales of the days up to ``until``.

    ``series`` holds the recorded sales of the dataset's items up to ``until``
    at least. A day's sales count up to the cap of the following forecast, so
    that one enormous order is not read as a new level. None when fewer than
    ``MIN_FIT_DAYS`` days are left to fit on, the fit fails, or fewer than
    ``MIN_ITEMS`` items can be compared.
    """
    start = until - dt.timedelta(days=days)
    if (start - series.first_day).days + 1 < MIN_FIT_DAYS or until > series.last_day:
        return None
    try:
        with tempfile.TemporaryDirectory() as folder:
            profiles = calibrate(dataset_until(dataset, start, Path(folder))).profiles
    except (CalibrationError, ValueError):
        return None
    row = {key: index for index, key in enumerate(series.keys)}
    first = (start - series.first_day).days + 1
    calendar = Calendar.from_start(start + dt.timedelta(days=1), days)
    ratios: list[float] = []
    for profile in profiles:
        index = row.get((profile.item_id, profile.location_id))
        if index is None:
            continue
        sold = series.sales[index, first : first + days]
        model = ordinary_demand(profile.demand)
        expected = model.mean(calendar)
        scatter = max(model.base_variance / max(model.base_mean, 1e-12), 1.0)
        ceiling = np.maximum(
            expected + LARGE_DAY_SPREADS * np.sqrt(scatter * expected) + 1.0,
            LARGE_DAY_FACTOR * expected,
        )
        counted = float(np.minimum(sold, ceiling).sum())
        if expected.sum() > 0 and counted > 0:
            ratios.append(float(np.log(counted / expected.sum())))
    if len(ratios) < MIN_ITEMS:
        return None
    values = np.asarray(ratios)
    low, high = np.percentile(values, [25.0, 75.0])
    return LevelSpread(
        fitted_until=start,
        days=days,
        items=len(ratios),
        plain=float(values.std()),
        robust=float((high - low) / 1.349),
        median_ratio=float(np.exp(np.median(values))),
    )
