"""A forecast that follows recent sales, for any policy that reads the forecast.

An item profile gives a level of demand fitted on the past. When demand
moves (a season the history never held, growth, a product falling out of
favour), a policy that trusts that level keeps ordering for a world that is
gone. On 90 held-out days of real retail data, rules reading a fitted
forecast cost five times what the fitted models predicted, while a crude rule
averaging recent sales did far better.

``Sensing`` corrects the forecast a policy sees by a factor: what was sold
over the last weeks against what the demand model expected for those very
days. The factor is pulled towards one where recent sales say little (a slow
item sells too rarely for four weeks to prove anything), so a steady item is
left alone and a moving one is followed.
"""

from __future__ import annotations

import dataclasses
from typing import ClassVar

import numpy as np

from replenishlab.policies.base import FloatArray, IntArray, Policy
from replenishlab.sim import ItemBatch, Observation, ordinary_demand

WINDOW_DAYS = 28
PRIOR_STRENGTH = 4.0
"""The factor starts from a belief that it lies around one, about as firm as
four ordinary sales' worth of evidence (a spread of roughly a half)."""
LOWEST, HIGHEST = 0.25, 4.0
"""The factor never leaves this range, whatever recent sales say."""
QUIET, CLEAR = 1.5, 3.0
"""Recent sales within ``QUIET`` standard deviations of the expected are noise and
change nothing; beyond ``CLEAR`` the factor applies in full; in between, in part.
Without this band a steady item pays for the wobble of its own sales."""
LARGE_DAY_SPREADS = 4.0
"""A day's sales count towards the factor up to this many standard deviations
above what was expected: one enormous order is not a new level of demand."""
LARGE_DAY_FACTOR = 2.0
"""And always up to this many times what was expected. For a fast and steady
seller four standard deviations are a few percent of a day, and without this
a level that has really moved would be cut back as if it were a large order."""


class Sensing(Policy):
    """Another policy, given a forecast corrected by recent sales.

    The factor is (recent sales + a) / (expected sales + a), over the last
    ``window`` days, where ``a`` is ``strength`` times the item's variance to
    mean ratio: the more a day's demand varies by itself, the more sales it
    takes to move the factor. It applies only when recent sales differ from
    the expected by more than chance explains (``QUIET`` and ``CLEAR``). The
    forecast mean is multiplied by the factor.
    The forecast spread follows it as demand does: the part that would remain
    for a Poisson count grows with the square root of the factor, the rest in
    proportion.

    Sales, not demand, are what a company sees. A day that ended with an
    empty shelf sold at most what was there: it counts only when it sold more
    than expected, as evidence that demand is higher, and is left out
    otherwise. Without this, a shortage would lower the forecast, the lower
    forecast would order less, and the shortage would feed itself.
    """

    name: ClassVar[str] = "sensing"

    def __init__(
        self,
        policy: Policy,
        *,
        window: int = WINDOW_DAYS,
        strength: float = PRIOR_STRENGTH,
    ) -> None:
        if window < 1 or strength <= 0:
            raise ValueError("the window needs at least one day and the strength must be positive")
        if getattr(policy, "follow", False):
            raise ValueError(
                "this policy already follows recent sales: wrapping it would correct the "
                "forecast twice"
            )
        self.policy, self.window, self.strength = policy, window, strength
        self.history_days = max(policy.history_days, window)

    def reset(self, batch: ItemBatch) -> None:
        self.policy.reset(batch)
        models = [ordinary_demand(profile.demand) for profile in batch.profiles]
        mean = np.maximum(np.asarray([model.base_mean for model in models]), 1e-12)
        variance = np.maximum(np.asarray([model.base_variance for model in models]), 1e-12)
        index = np.maximum(variance / mean, 1.0)[batch.item_index]
        self._index = index
        self._poisson_share = 1.0 / index

    def factor(self, observation: Observation) -> FloatArray:
        """Recent sales over expected sales, pulled towards one, per row."""
        sold, expected, empty = observation.recent(self.window)
        if sold.shape[1] == 0:
            return np.ones(sold.shape[0])
        index = self._index[:, None]
        ceiling = np.maximum(
            expected + LARGE_DAY_SPREADS * np.sqrt(index * expected) + 1.0,
            LARGE_DAY_FACTOR * expected,
        )
        telling = ~empty | (sold > expected)
        counted = np.where(telling, np.minimum(sold, ceiling), 0.0).sum(axis=1)
        awaited = np.where(telling, expected, 0.0).sum(axis=1)
        prior = self.strength * self._index
        factor = (counted + prior) / (awaited + prior)
        # How far recent sales lie from the expected, in standard deviations of what
        # chance alone would give. Inside the quiet band the forecast is left as it is.
        surprise = np.abs(counted - awaited) / np.sqrt(self._index * awaited + 1.0)
        weight = np.clip((surprise - QUIET) / (CLEAR - QUIET), 0.0, 1.0)
        factor = 1.0 + weight * (factor - 1.0)
        return np.asarray(np.clip(factor, LOWEST, HIGHEST), dtype=np.float64)

    def forecast_factor(self, observation: Observation) -> FloatArray:
        return self.factor(observation)

    def act(self, observation: Observation) -> FloatArray:
        factor = self.factor(observation)
        share = self._poisson_share
        spread = np.sqrt(share * factor + (1.0 - share) * factor**2)
        followed = dataclasses.replace(
            observation,
            mu_pi=observation.mu_pi * factor,
            sigma_pi=observation.sigma_pi * spread,
        )
        return self.policy.act(followed)

    def subset(self, index: IntArray) -> Policy:
        return Sensing(self.policy.subset(index), window=self.window, strength=self.strength)
