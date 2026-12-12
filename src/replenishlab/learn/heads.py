"""Action heads: how a network's outputs become an order (simulator specification, 6.3).

The network does not output an order. It outputs the parameters of a
classical rule, and the rule computes the order from the stock position. The
default, ``capped``, is a state-dependent capped base-stock rule:

    target level  S = max(0, mean + z x std)      of demand over the protection interval
    order cap     C = c x (a generous review period's demand)
    raw order     q = min(max(0, S - position), C)

The network chooses the safety factor z and the cap factor c. Its last layer
starts at zero, so an untrained network outputs z = the analytic newsvendor
safety factor and c = its starting value: training begins at the classical
rule and departs from it only where that pays.

For a policy that follows recent sales, the demand a cap is counted in is
multiplied by the same factor as the forecast: a cap fixed at the fitted
level would sit below the daily demand once demand has risen enough.

Items with a fixed order cost or a minimum order quantity get one more
output, the **gate**: the probability of ordering at all at this review.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Any, Literal

import torch
from torch import Tensor, nn

from replenishlab.learn.features import ItemTensors, PolicyInputs

HeadName = Literal["capped", "safety_factor", "min_max", "quantity"]

_UNIT_SOFTPLUS = math.log(math.e - 1.0)
"""softplus of this value is one."""


@dataclass(frozen=True)
class HeadConfig:
    """Which rule the network parametrizes, and the ranges of its parameters.

    ``cap_start`` is the cap factor of an untrained network: 1 means "a
    review period's mean demand plus two standard deviations". It starts where
    the cap binds now and then, because a cap that never binds receives no
    gradient and would never be learned. ``trigger_temperature`` softens the
    reorder trigger of the ``min_max`` head during training, in standard
    deviations of protection-interval demand.
    """

    name: HeadName = "capped"
    gate: bool = False
    z_low: float = -3.0
    z_high: float = 10.0
    cap_start: float = 1.0
    cap_low: float = 0.05
    cap_high: float = 50.0
    gate_start: float = 2.0
    trigger_temperature: float = 0.25

    @property
    def n_outputs(self) -> int:
        own = {"capped": 2, "safety_factor": 1, "min_max": 2, "quantity": 1}[self.name]
        return own + (1 if self.gate else 0)

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class Decision:
    """What the head decided for each row.

    ``raw_order`` is the proposal before the gate and the constraint layer.
    ``gate_logit`` is the log-odds of ordering (None without a gate).
    ``safety_factor`` and ``cap`` are kept for explanations. ``order_weight``
    is set by a head whose training rule orders "partly" (the softened trigger
    of ``min_max``): the share of an order, and of its fixed cost, placed.
    """

    raw_order: Tensor
    gate_logit: Tensor | None
    safety_factor: Tensor | None = None
    cap: Tensor | None = None
    order_weight: Tensor | None = None


def decide(
    outputs: Tensor,
    inputs: PolicyInputs,
    items: ItemTensors,
    head: HeadConfig,
    *,
    training: bool = False,
) -> Decision:
    """Turn the network's outputs (rows x ``head.n_outputs``) into raw orders."""
    position = inputs.position
    gate_logit = outputs[:, -1] + head.gate_start if head.gate else None
    z: Tensor | None = None
    cap: Tensor | None = None
    followed = inputs.level
    if head.name == "quantity":
        days = nn.functional.softplus(outputs[:, 0] + _UNIT_SOFTPLUS)
        raw = days * items.mean_daily_demand * items.review_period
        return Decision(raw if followed is None else raw * followed, gate_logit)
    review_demand = items.review_demand if followed is None else items.review_demand * followed

    z = (items.newsvendor_z + outputs[:, 0]).clamp(head.z_low, head.z_high)
    level = (inputs.mu_pi + z * inputs.sigma_pi).clamp(min=0.0)
    if head.name == "safety_factor":
        raw = (level - position).clamp(min=0.0)
    elif head.name == "capped":
        log_cap = (math.log(head.cap_start) + outputs[:, 1]).clamp(
            math.log(head.cap_low), math.log(head.cap_high)
        )
        cap = torch.exp(log_cap) * review_demand
        raw = torch.minimum((level - position).clamp(min=0.0), cap)
    else:  # min_max: `level` is the reorder point, the order-up-to level lies a gap above
        gap = nn.functional.softplus(outputs[:, 1] + _UNIT_SOFTPLUS) * review_demand
        up_to = (level + gap - position).clamp(min=0.0)
        if training:
            width = head.trigger_temperature * inputs.sigma_pi.clamp(min=1e-9)
            weight = torch.sigmoid((level - position) / width)
            return Decision(weight * up_to, gate_logit, z, cap, weight)
        raw = torch.where(position <= level, up_to, torch.zeros_like(up_to))
    return Decision(raw, gate_logit, z, cap)


def apply_gate(raw_order: Tensor, order: Tensor, items: ItemTensors) -> Tensor:
    """Combine the proposal with the "order or not" decision of gated items.

    A gated item that orders asks for at least its minimum order quantity; one
    that does not orders nothing. Items without a gate keep their proposal.
    """
    at_least = torch.minimum(torch.maximum(raw_order, items.moq), items.max_order_qty)
    gated = torch.where(order, at_least, torch.zeros_like(raw_order))
    return torch.where(items.needs_gate, gated, raw_order)


class PolicyNet(nn.Module):
    """A small multilayer perceptron from the observation vector to the head's outputs.

    The last layer starts at zero, so that the untrained network outputs zeros
    and the head falls back on its starting values (the classical rule).
    """

    def __init__(self, n_inputs: int, n_outputs: int, hidden: tuple[int, ...] = (128, 128)) -> None:
        super().__init__()
        self.hidden = tuple(hidden)
        layers: list[nn.Module] = []
        width = n_inputs
        for size in hidden:
            layers.extend([nn.Linear(width, size), nn.ELU()])
            width = size
        last = nn.Linear(width, n_outputs)
        nn.init.zeros_(last.weight)
        nn.init.zeros_(last.bias)
        self.body = nn.Sequential(*layers, last)

    def forward(self, observation: Tensor) -> Tensor:
        result: Tensor = self.body(observation)
        return result
