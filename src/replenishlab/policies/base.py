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


def per_item(value: npt.ArrayLike) -> FloatArray:
    """A parameter given as one number or one number per item."""
    return np.atleast_1d(np.asarray(value, dtype=np.float64))
