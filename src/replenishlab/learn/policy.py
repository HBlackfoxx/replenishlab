"""A trained network as a policy of the NumPy simulator."""

from __future__ import annotations

from typing import Any, ClassVar

import numpy as np
import torch
from torch import nn

from replenishlab.learn.features import HISTORY_DAYS, ItemTensors, PolicyInputs, observation_vector
from replenishlab.learn.heads import HeadConfig, apply_gate, decide
from replenishlab.policies.base import FloatArray, Policy
from replenishlab.sim import ItemBatch, Observation


class LearnedPolicy(Policy):
    """A network and its action head, evaluated without randomness.

    The gate orders when its probability is at least one half, and the
    ``min_max`` head uses its hard trigger. ``metadata`` is what the policy
    was saved with (training config, ranges, code version).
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
    ) -> None:
        self.net = net.to(device).eval()
        self.head = head
        self.device = torch.device(device)
        self.dtype = next(net.parameters()).dtype
        self.metadata = metadata or {}

    def _prepare(self, batch: ItemBatch) -> None:
        self._items = ItemTensors.from_batch(batch, self.device, self.dtype)

    def act(self, observation: Observation) -> FloatArray:
        with torch.no_grad():
            inputs = PolicyInputs.from_observation(observation, self.device, self.dtype)
            outputs = self.net(observation_vector(inputs, self._items))
            decision = decide(outputs, inputs, self._items, self.head, training=False)
            raw = decision.raw_order
            if decision.gate_logit is not None:
                raw = apply_gate(raw, decision.gate_logit >= 0, self._items)
        return np.asarray(raw.cpu().numpy(), dtype=np.float64)
