"""One interface for every policy (FR-POL-01).

A policy maps what is known about an item at a review to a raw order
quantity. Classical rules, tabular optima and, later, learned networks all
implement it, and all pass through the same constraint layer in the simulator.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Sequence
from dataclasses import dataclass
from typing import ClassVar, Self

import numpy as np
import numpy.typing as npt

from replenishlab.sim import ItemBatch, ItemProfile, Observation

FloatArray = npt.NDArray[np.float64]
IntArray = npt.NDArray[np.int64]
BoolArray = npt.NDArray[np.bool_]


class Policy(ABC):
    """Base class. Parameters are one value per item, or a single value for all items."""

    name: ClassVar[str] = "policy"
    history_days: int = 0

    def reset(self, batch: ItemBatch) -> None:
        """Prepare per-row parameters before a run."""
        self._batch = batch
        self._prepare(batch)

    def _prepare(self, batch: ItemBatch) -> None:  # noqa: B027 - optional hook
        """Spread per-item parameters over the rows of the batch."""

    @abstractmethod
    def act(self, observation: Observation) -> FloatArray:
        """Raw order quantity per row."""

    def forecast_factor(self, observation: Observation) -> FloatArray:
        """What the policy multiplies the demand forecast by before reading it, per row.

        One for a policy that reads the forecast as it is given. A policy that
        follows recent sales returns its factor, so that an explanation shows
        the expected demand the policy really used.
        """
        return np.ones(len(observation.on_hand))

    def subset(self, index: IntArray) -> Policy:
        """The same policy for some of its items, in the given order.

        A policy without parameters of its own per item (a learned network, the
        analytic newsvendor rule) is returned as it is.
        """
        return self


class Fallback(Policy):
    """One policy for most items and another for the items marked in ``use_fallback``.

    Used when a learned policy must not serve an item (it lies outside what the
    policy was trained on): that item keeps a classical rule.
    """

    name: ClassVar[str] = "with_fallback"

    def __init__(self, primary: Policy, fallback: Policy, use_fallback: npt.ArrayLike) -> None:
        self.primary, self.fallback = primary, fallback
        self.use_fallback = np.asarray(use_fallback, dtype=np.bool_)
        self.history_days = max(primary.history_days, fallback.history_days)

    def reset(self, batch: ItemBatch) -> None:
        self.primary.reset(batch)
        self.fallback.reset(batch)
        self._rows = self.use_fallback[batch.item_index]

    def act(self, observation: Observation) -> FloatArray:
        if not self._rows.any():
            return self.primary.act(observation)
        return np.where(self._rows, self.fallback.act(observation), self.primary.act(observation))

    def forecast_factor(self, observation: Observation) -> FloatArray:
        return np.where(
            self._rows,
            self.fallback.forecast_factor(observation),
            self.primary.forecast_factor(observation),
        )

    def subset(self, index: IntArray) -> Policy:
        return Fallback(
            self.primary.subset(index), self.fallback.subset(index), self.use_fallback[index]
        )


@dataclass(frozen=True)
class TuningSpace:
    """Where to search for a policy's parameters: one row per item, one column per parameter.

    ``integer`` marks the items whose parameters are whole units, for which the
    search ends by comparing neighbouring whole values.
    """

    lower: FloatArray
    upper: FloatArray
    start: FloatArray
    integer: BoolArray

    @property
    def n_parameters(self) -> int:
        return int(self.lower.shape[1])


class TunablePolicy(Policy):
    """A policy whose per-item parameters can be tuned by simulation (FR-POL-04)."""

    parameter_names: ClassVar[tuple[str, ...]] = ()

    @classmethod
    @abstractmethod
    def from_theta(cls, theta: FloatArray) -> Self:
        """Build the policy from a search vector per item (rows) and parameter (columns)."""

    @abstractmethod
    def theta(self) -> FloatArray:
        """The search vector of this policy, the inverse of ``from_theta``."""

    @classmethod
    @abstractmethod
    def tuning_space(cls, profiles: Sequence[ItemProfile]) -> TuningSpace:
        """Search bounds and starting point derived from the items' parameters."""

    def parameters(self) -> dict[str, FloatArray]:
        """The policy's parameters by name, as the rule states them."""
        return {name: np.asarray(getattr(self, name)) for name in self.parameter_names}

    def subset(self, index: IntArray) -> Policy:
        try:
            theta = self.theta()
        except ValueError:
            return self  # parameters at their defaults: nothing per item to select
        if theta.shape[0] == 1:
            return self  # one value for all items
        return type(self).from_theta(theta[np.asarray(index)])


def per_item(value: npt.ArrayLike) -> FloatArray:
    """A parameter given as one number or one number per item."""
    return np.atleast_1d(np.asarray(value, dtype=np.float64))
