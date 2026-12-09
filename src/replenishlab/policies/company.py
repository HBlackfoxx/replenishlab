"""C8, the company's own rule: what the ``current_policy`` table states (FR-POL-05).

This is the incumbent every alternative is compared with. It is the *stated*
rule; whether planners really follow it is what the policy check of twin
validation looks at (calibration specification, section 5).
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import ClassVar, Self

import numpy as np
import numpy.typing as npt
import pandas as pd

from replenishlab.policies.base import FloatArray, Policy
from replenishlab.sim import ItemBatch, ItemProfile, Observation

POLICY_TYPES = ("min_max", "reorder_point_fixed_qty", "order_up_to")


class CompanyPolicy(Policy):
    """One stated rule per item: min/max, reorder point with fixed quantity, or order-up-to.

    - ``min_max``: at or below ``min_qty``, order up to ``max_qty``.
    - ``reorder_point_fixed_qty``: at or below ``min_qty``, order ``order_qty``.
    - ``order_up_to``: at every review, order up to ``max_qty``.

    Levels are compared with the inventory position (on hand, plus on order,
    minus backlog). How often a rule is reviewed is part of the item profile.
    """

    name: ClassVar[str] = "company"

    def __init__(
        self,
        policy_type: Sequence[str],
        min_qty: npt.ArrayLike,
        max_qty: npt.ArrayLike,
        order_qty: npt.ArrayLike,
    ) -> None:
        unknown = sorted(set(policy_type) - set(POLICY_TYPES))
        if unknown:
            raise ValueError(f"unknown policy type(s): {', '.join(unknown)}")
        self.policy_type = tuple(policy_type)
        kind = np.asarray(self.policy_type, dtype=object)
        fixed = kind == "reorder_point_fixed_qty"
        self.fixed_quantity = fixed
        # An order-up-to rule has no reorder point: it orders at every review.
        self.trigger = np.where(
            kind == "order_up_to", np.inf, np.asarray(min_qty, dtype=np.float64)
        )
        self.up_to = np.where(fixed, 0.0, np.asarray(max_qty, dtype=np.float64))
        self.quantity = np.where(fixed, np.asarray(order_qty, dtype=np.float64), 0.0)
        if (
            np.isnan(self.trigger).any()
            or np.isnan(self.up_to).any()
            or np.isnan(self.quantity).any()
        ):
            raise ValueError("a stated rule lacks a parameter its type needs")

    @staticmethod
    def stated(table: pd.DataFrame, profiles: Sequence[ItemProfile]) -> list[bool]:
        """Which of these items have a rule in the ``current_policy`` table."""
        rules = set(zip(table["item_id"], table["location_id"], strict=True))
        return [(profile.item_id, profile.location_id) in rules for profile in profiles]

    @classmethod
    def from_table(cls, table: pd.DataFrame, profiles: Sequence[ItemProfile]) -> Self:
        """The rules of these items, in their order. Every item must have one."""
        rules = table.set_index(["item_id", "location_id"])
        keys = [(profile.item_id, profile.location_id) for profile in profiles]
        missing = [key for key in keys if key not in rules.index]
        if missing:
            shown = ", ".join(item for item, _ in missing[:5])
            raise KeyError(f"{len(missing)} item(s) have no stated rule (first: {shown})")
        chosen = rules.loc[keys]
        return cls(
            [str(kind) for kind in chosen["policy_type"]],
            chosen["min_qty"].to_numpy(dtype=np.float64, na_value=np.nan),
            chosen["max_qty"].to_numpy(dtype=np.float64, na_value=np.nan),
            chosen["order_qty"].to_numpy(dtype=np.float64, na_value=np.nan),
        )

    def subset(self, index: npt.NDArray[np.int64]) -> CompanyPolicy:
        chosen = np.asarray(index)
        kind = [self.policy_type[int(item)] for item in chosen]
        fixed = self.fixed_quantity[chosen]
        return CompanyPolicy(
            kind,
            np.where(np.isinf(self.trigger[chosen]), np.nan, self.trigger[chosen]),
            np.where(fixed, np.nan, self.up_to[chosen]),
            np.where(fixed, self.quantity[chosen], np.nan),
        )

    def _prepare(self, batch: ItemBatch) -> None:
        self._trigger = batch.expand(self.trigger)
        self._up_to = batch.expand(self.up_to)
        self._quantity = batch.expand(self.quantity)
        self._fixed = np.asarray(self.fixed_quantity, dtype=np.bool_)[batch.item_index]

    def act(self, observation: Observation) -> FloatArray:
        position = observation.position
        wanted = np.where(self._fixed, self._quantity, self._up_to - position)
        return np.where(position <= self._trigger, wanted, 0.0)
