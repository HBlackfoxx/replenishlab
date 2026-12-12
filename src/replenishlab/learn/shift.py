"""Demand that drifts away from the item profile during training (FR-LRN-12).

Policies specification, section 12. A policy trained on demand drawn from
the item's own profile reads a forecast that is always right, and learns to
trust it. On real held-out days the level of demand had moved. Here each
simulated row gets a *level* of its own, a number that multiplies the mean
demand of each day; the profile, and the forecast made from it, are not told.

The logarithm of the level is a mean-reverting random walk: each day it keeps
most of yesterday's value and adds a small random step. It wanders, and is
pulled back towards the fitted level, so it neither stays put nor runs away
over a long training run.
"""

from __future__ import annotations

import math

import numpy as np
import numpy.typing as npt
from pydantic import BaseModel, ConfigDict, Field

FloatArray = npt.NDArray[np.float64]


class ShiftConfig(BaseModel):
    """How the level of demand moves in training.

    ``spread`` is how far it strays in the long run: the standard deviation of
    the logarithm of the level. With 0.4 the level lies between 0.67 and 1.5
    two thirds of the time. ``half_life_days`` is how fast it moves: after that
    many days a departure from the fitted level has on average halved.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    spread: float = Field(default=0.4, gt=0.0, le=1.5)
    half_life_days: float = Field(default=90.0, gt=0.0)

    @property
    def persistence(self) -> float:
        """The share of yesterday's departure that is still there today."""
        return float(0.5 ** (1.0 / self.half_life_days))


def log_level_paths(
    rng: np.random.Generator,
    rows: int,
    days: int,
    shift: ShiftConfig,
    start: FloatArray | None = None,
) -> FloatArray:
    """The logarithm of the level of each row on each day (rows x days).

    ``start`` is the value of the day before the first one, per row: a run that
    continues passes where it stopped. Without it the paths start from their
    long-run spread, so a row is as likely to be wrong from its first day as
    to drift into being wrong. The level itself is the exponential of the
    result, as likely above one as below.
    """
    keep = shift.persistence
    step = shift.spread * math.sqrt(1.0 - keep * keep)
    current = shift.spread * rng.standard_normal(rows) if start is None else np.asarray(start)
    if current.shape != (rows,):
        raise ValueError(
            f"the starting levels need one value per row ({rows}), got {current.shape}"
        )
    noise = rng.standard_normal((rows, days))
    paths = np.empty((rows, days))
    for day in range(days):
        current = keep * current + step * noise[:, day]
        paths[:, day] = current
    return paths
