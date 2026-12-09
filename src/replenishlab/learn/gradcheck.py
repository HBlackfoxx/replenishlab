"""Gradient check: do the simulator's gradients say what brute force says? (FR-LRN-10)

Simulator specification, section 8. Training trusts two kinds of gradient.
Both are compared here, on small instances, with a slower method that cannot
be wrong in the same way. Training refuses to start when a check fails.

- The **pathwise** gradient of the continuous outputs (safety factor, cap) is
  compared with finite differences: nudge the output, run the same scenarios
  again, see how the cost moves.
- The **score-function** gradient of the gate is compared with the finite
  difference of the mean cost when the gate's probability is nudged, with the
  same random numbers behind the gate decisions.

The checks use a "policy" whose outputs are constants, the same for every row
and day, so the numbers checked are the gradients with respect to the head's
outputs themselves.
"""

from __future__ import annotations

import dataclasses
import math
from dataclasses import dataclass

import numpy as np
import torch
from torch import Tensor

from replenishlab.learn.heads import HeadConfig
from replenishlab.learn.rollout import RolloutSettings, rollout
from replenishlab.sim import (
    ItemBatch,
    ItemProfile,
    NegativeBinomialDemand,
    ScenarioSet,
    constant_lead_time,
)

CPU = torch.device("cpu")
PATHWISE_TOLERANCE = 0.05
"""The pathwise gradient must be within 5% of the finite difference (plus its noise)."""


@dataclass(frozen=True)
class GradientCheck:
    """One comparison: the gradient training would use against brute force.

    ``error`` is the standard error of the difference where both sides are
    estimates; a check passes when the two agree within ``tolerance`` of the
    brute-force value plus four standard errors.
    """

    name: str
    output: str
    analytic: float
    numeric: float
    error: float
    tolerance: float

    @property
    def passed(self) -> bool:
        allowed = self.tolerance * abs(self.numeric) + 4.0 * self.error + 1e-6
        return math.isfinite(self.analytic) and abs(self.analytic - self.numeric) <= allowed

    def describe(self) -> str:
        verdict = "ok" if self.passed else "FAILED"
        return (
            f"{self.name}, {self.output}: gradient {self.analytic:+.5f}, "
            f"brute force {self.numeric:+.5f} (+/- {self.error:.5f}): {verdict}"
        )

    def as_dict(self) -> dict[str, object]:
        return {**dataclasses.asdict(self), "passed": self.passed}


def _instance(fixed_order_cost: float) -> ItemProfile:
    """A small item: Poisson demand of 5 a day, lead time 2, sold by weight so that
    order quantities are continuous and the cost is differentiable in them."""
    return ItemProfile(
        "gradient-check",
        NegativeBinomialDemand(5.0),
        constant_lead_time(2),
        holding_cost=1.0,
        shortage_cost=9.0,
        fixed_order_cost=fixed_order_cost,
        integer_units=False,
    )


def _mean_cost(
    outputs: Tensor,
    head: HeadConfig,
    batch: ItemBatch,
    seed: int,
    days: int,
    gate_uniforms: Tensor | None,
    gate_discount: float = 1.0,
) -> tuple[Tensor, Tensor]:
    """Mean normalized cost and score term of a constant-output policy on fixed scenarios."""
    streams = ScenarioSet(
        "tune", seed=seed, n_scenarios=batch.n_scenarios, horizon_days=days, warmup_days=0
    ).sample(batch.profiles)
    result = rollout(
        lambda observation: outputs.expand(observation.shape[0], -1),
        head,
        batch,
        streams,
        device=CPU,
        dtype=torch.float64,
        settings=RolloutSettings(project=False, gate_discount=gate_discount),
        gate_uniforms=gate_uniforms,
    )
    return result.normalized.mean(), result.score_loss


def check_pathwise(
    head: HeadConfig,
    *,
    fixed_order_cost: float = 0.0,
    n_scenarios: int = 2048,
    days: int = 60,
    step: float = 1e-3,
    seed: int = 0,
) -> list[GradientCheck]:
    """Pathwise gradient of each continuous output against central finite differences."""
    batch = ItemBatch.from_profiles([_instance(fixed_order_cost)], n_scenarios)
    generator = torch.Generator().manual_seed(seed)
    uniforms = (
        torch.rand((n_scenarios, days), dtype=torch.float64, generator=generator)
        if head.gate
        else None
    )
    # Away from the starting values, so that the cap binds on a good share of days.
    point = torch.zeros(head.n_outputs, dtype=torch.float64)
    point[0] = 0.3
    if head.name in ("capped", "min_max"):
        point[1] = -0.2
    names = {
        "capped": ("safety factor", "cap"),
        "safety_factor": ("safety factor",),
        "min_max": ("reorder point", "gap"),
        "quantity": ("quantity",),
    }[head.name]
    label = "pathwise" + (" with a fixed order cost" if fixed_order_cost > 0 else "")

    outputs = point.clone().requires_grad_(True)
    cost, _ = _mean_cost(outputs, head, batch, seed, days, uniforms)
    (gradient,) = torch.autograd.grad(cost, outputs)
    checks = []
    for index, name in enumerate(names):
        shift = torch.zeros_like(point)
        shift[index] = step
        with torch.no_grad():
            above, _ = _mean_cost(point + shift, head, batch, seed, days, uniforms)
            below, _ = _mean_cost(point - shift, head, batch, seed, days, uniforms)
        numeric = float((above - below) / (2 * step))
        checks.append(
            GradientCheck(label, name, float(gradient[index]), numeric, 0.0, PATHWISE_TOLERANCE)
        )
    return checks


def check_gate(
    head: HeadConfig,
    *,
    fixed_order_cost: float = 20.0,
    n_scenarios: int = 2048,
    days: int = 40,
    step: float = 0.1,
    repeats: int = 12,
    seed: int = 0,
) -> GradientCheck:
    """Score-function gradient of the gate against a finite difference of the mean cost.

    Both sides are noisy estimates, so the comparison is repeated on
    independent batches and allows for the standard error of the difference.
    """
    gated = dataclasses.replace(head, gate=True)
    batch = ItemBatch.from_profiles([_instance(fixed_order_cost)], n_scenarios)
    point = torch.zeros(gated.n_outputs, dtype=torch.float64)
    point[0] = 1.5  # a high target: when the gate opens there is something to order
    point[-1] = -gated.gate_start - 0.4  # orders on about two days in five
    shift = torch.zeros_like(point)
    shift[-1] = step

    score, brute = [], []
    for repeat in range(repeats):
        generator = torch.Generator().manual_seed(seed * 1000 + repeat)
        uniforms = torch.rand((n_scenarios, days), dtype=torch.float64, generator=generator)
        outputs = point.clone().requires_grad_(True)
        cost, score_loss = _mean_cost(outputs, gated, batch, seed + repeat, days, uniforms)
        (gradient,) = torch.autograd.grad(cost + score_loss, outputs)
        score.append(float(gradient[-1]))
        with torch.no_grad():
            above, _ = _mean_cost(point + shift, gated, batch, seed + repeat, days, uniforms)
            below, _ = _mean_cost(point - shift, gated, batch, seed + repeat, days, uniforms)
        brute.append(float((above - below) / (2 * step)))
    difference = np.asarray(score) - np.asarray(brute)
    error = float(difference.std(ddof=1) / math.sqrt(repeats))
    return GradientCheck(
        "score function with a fixed order cost",
        "gate",
        float(np.mean(score)),
        float(np.mean(brute)),
        error,
        0.10,
    )


def run_gradient_checks(head: HeadConfig) -> list[GradientCheck]:
    """The checks training runs before it starts: with and without a fixed order cost."""
    plain = dataclasses.replace(head, gate=False)
    checks = check_pathwise(plain)
    checks.extend(check_pathwise(dataclasses.replace(head, gate=True), fixed_order_cost=20.0))
    checks.append(check_gate(head))
    return checks
