"""Where the level of demand stood around each day of a history (FR-CAL-10).

Calibration specification, section 1.9. A fit that gives every day the same
weight returns the average level of a history. When demand has moved, the
average is behind, and fitting again as days come in moves it slowly. Here
the sales around each day are compared with what a first fit expected for
them, which gives the item's *relative level* on that day. Dividing a day's
expected sales by nothing more than that, a second fit returns the level of
the last day.

An item with few sales says little about its own movement, so it follows
that of the whole dataset unless its sales clearly depart from it.
"""

from __future__ import annotations

import numpy as np
import numpy.typing as npt

FloatArray = npt.NDArray[np.float64]
BoolArray = npt.NDArray[np.bool_]

LEVEL_HALF_LIFE_DAYS = 30.0
"""A day this far from the day looked at weighs half as much as that day."""

LEVEL_PRIOR_STRENGTH = 4.0
"""An item's own ratio is pulled towards the dataset's by this many sales, times
the item's variance-to-mean ratio."""

LEVEL_QUIET, LEVEL_CLEAR = 1.5, 3.0
"""An item departs from the dataset's movement only when its sales differ from
it by more than ``LEVEL_QUIET`` standard deviations, and fully from
``LEVEL_CLEAR`` on."""

LEVEL_LOWEST, LEVEL_HIGHEST = 0.25, 4.0
"""Bounds of a relative level."""

LARGE_DAY_SPREADS = 4.0
"""A day's sales count up to this many standard deviations above what the days
around it sold: one large order is not a new level, while a level that has
moved is not cut back to the old one."""

LARGE_DAY_FACTOR = 2.0
"""And always up to this many times what the days around it sold. For a very
fast, very steady seller four standard deviations are a few percent, and a
real move would be cut as if it were a large order."""

POOL_WEIGHT_CAP = 100.0
"""In the dataset's ratio an item weighs by the sales behind its own, up to
this many: one very fast seller does not speak for the catalogue."""


def _weighted_sums(values: FloatArray, decay: float) -> FloatArray:
    """Per row and day, the sum of the row weighted by ``decay`` to the distance in days."""
    rows, days = values.shape
    before, after = np.empty_like(values), np.empty_like(values)
    running = np.zeros(rows)
    for day in range(days):
        running = values[:, day] + decay * running
        before[:, day] = running
    running = np.zeros(rows)
    for day in range(days - 1, -1, -1):
        running = values[:, day] + decay * running
        after[:, day] = running
    return before + after - values


def relative_level(
    sales: FloatArray,
    expected: FloatArray,
    active: BoolArray,
    censored: BoolArray,
    index: FloatArray,
    *,
    half_life: float = LEVEL_HALF_LIFE_DAYS,
) -> tuple[FloatArray, FloatArray]:
    """The level of each item around each day, relative to what a fit expected.

    ``sales[item, day]`` and ``expected[item, day]`` are the recorded sales
    and the ordinary sales the fit expected; ``active`` marks the days the
    item existed, ``censored`` those whose sales are only a lower bound, and
    ``index[item]`` is the item's variance-to-mean ratio (at least one).

    Returns the relative level per item and day, and the dataset's per day.
    A censored day counts only when it sold more than expected: it then says
    demand was higher, and otherwise says nothing. A day's sales are capped
    at what is usual around it: the expected sales, raised to the level of
    the neighbouring days when those sold more, plus a margin of four
    standard deviations or as much again, whichever is larger.
    """
    decay = 0.5 ** (1.0 / half_life)
    spread = index[:, None]
    telling = active & (~censored | (sales > expected))
    counted = np.where(telling, sales, 0.0)
    awaited_once = np.where(telling, expected, 0.0)
    # The level of the days around each day, that day left out.
    others_sold = _weighted_sums(counted, decay) - counted
    others_awaited = _weighted_sums(awaited_once, decay) - awaited_once
    around = np.divide(
        others_sold, others_awaited, out=np.ones_like(counted), where=others_awaited > 0
    )
    usual = expected * np.maximum(around, 1.0)
    ceiling = np.maximum(
        usual + LARGE_DAY_SPREADS * np.sqrt(spread * usual) + 1.0, LARGE_DAY_FACTOR * usual
    )
    sold = _weighted_sums(np.minimum(counted, ceiling), decay)
    awaited = _weighted_sums(awaited_once, decay)
    # The variance of a weighted sum takes the weights squared.
    squared = _weighted_sums(np.where(telling, expected, 0.0), decay * decay)

    known = awaited > 0
    ratio = np.divide(sold, awaited, out=np.ones_like(sold), where=known)
    weight = np.where(known, np.minimum(awaited / spread, POOL_WEIGHT_CAP), 0.0)
    total = weight.sum(axis=0)
    pooled = np.divide(
        (weight * ratio).sum(axis=0), total, out=np.ones_like(total), where=total > 0
    )
    pooled = np.clip(pooled, LEVEL_LOWEST, LEVEL_HIGHEST)

    prior = LEVEL_PRIOR_STRENGTH * spread
    own = (sold + prior * pooled) / (awaited + prior)
    surprise = np.abs(sold - pooled * awaited) / np.sqrt(spread * pooled * squared + 1.0)
    trust = np.clip((surprise - LEVEL_QUIET) / (LEVEL_CLEAR - LEVEL_QUIET), 0.0, 1.0)
    relative = np.clip(pooled + trust * (own - pooled), LEVEL_LOWEST, LEVEL_HIGHEST)
    return np.asarray(relative, dtype=np.float64), np.asarray(pooled, dtype=np.float64)
