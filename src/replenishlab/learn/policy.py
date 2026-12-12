"""A trained network as a policy of the NumPy simulator."""

from __future__ import annotations

from typing import Any, ClassVar

import numpy as np
import torch
from torch import nn

from replenishlab.learn.features import (
    HISTORY_DAYS,
    ItemTensors,
    PolicyInputs,
    observation_vector,
    sales_factor,
)
from replenishlab.learn.heads import HeadConfig, apply_gate, decide
from replenishlab.policies.base import FloatArray, Policy
from replenishlab.sim import ItemBatch, Observation


class LearnedPolicy(Policy):
    """A network and its action head, evaluated without randomness.

    The gate orders when its probability is at least one half, and the
    ``min_max`` head uses its hard trigger. ``metadata`` is what the policy
    was saved with (training config, ranges, code version).

    With ``follow`` the policy reads a forecast that follows recent sales
    (policies specification, sections 11 and 12): it was trained that way,
    and applies the factor itself. Wrapping it in ``Sensing`` as well would
    apply the factor twice.
    """

    name: ClassVar[str] = "learned"
    history_days: int = HISTORY_DAYS

    def __init__(
        self,
        net: nn.Module,
        head: HeadConfig,
        *,
        device: torch.device | str = "cpu",
        metadata: dict[str, Any] | None = None,
        follow: bool = False,
    ) -> None:
        self.net = net.to(device).eval()
        self.head = head
        self.follow = follow
        self.device = torch.device(device)
        self.dtype = next(net.parameters()).dtype
        self.metadata = metadata or {}

    def _prepare(self, batch: ItemBatch) -> None:
        self._items = ItemTensors.from_batch(batch, self.device, self.dtype)

    def _factor(self, observation: Observation) -> torch.Tensor:
        sold, expected, empty = observation.recent(HISTORY_DAYS)
        return sales_factor(
            torch.as_tensor(sold, dtype=self.dtype, device=self.device),
            torch.as_tensor(expected, dtype=self.dtype, device=self.device),
            torch.as_tensor(empty, device=self.device),
            self._items.dispersion_index,
        )

    def forecast_factor(self, observation: Observation) -> FloatArray:
        if not self.follow:
            return super().forecast_factor(observation)
        return np.asarray(self._factor(observation).cpu().numpy(), dtype=np.float64)

    def act(self, observation: Observation) -> FloatArray:
        with torch.no_grad():
            inputs = PolicyInputs.from_observation(observation, self.device, self.dtype)
            if self.follow:
                inputs = inputs.following(self._factor(observation), self._items.dispersion_index)
            outputs = self.net(observation_vector(inputs, self._items))
            decision = decide(outputs, inputs, self._items, self.head, training=False)
            raw = decision.raw_order
            if decision.gate_logit is not None:
                raw = apply_gate(raw, decision.gate_logit >= 0, self._items)
        return np.asarray(raw.cpu().numpy(), dtype=np.float64)
