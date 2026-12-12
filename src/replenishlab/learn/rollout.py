"""Run a policy through the differentiable simulator and return what it cost.

Policies specification, section 3.2. The cost of a rollout is a
differentiable function of the network's weights, so its gradient can be
taken directly (the *pathwise* gradient). The "order or not" decision of
gated items is a jump with no useful derivative; it is sampled, and learns
through a *score-function* term instead: the log-probability of each sampled
decision, weighted by how much cheaper or dearer than usual the days after it
turned out.
"""

from __future__ import annotations

import datetime as dt
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
import torch
from torch import Tensor

from replenishlab.learn.features import (
    HISTORY_DAYS,
    ItemTensors,
    PolicyInputs,
    observation_vector,
    sales_factor,
)
from replenishlab.learn.heads import HeadConfig, apply_gate, decide
from replenishlab.sim import Calendar, ItemBatch, SimOptions, SimState, Streams, ordinary_demand
from replenishlab.sim.torch_backend import (
    OrderIndicator,
    TorchItems,
    TorchState,
    TorchStreams,
    begin_day,
    end_day,
    random_start,
)

PolicyFunction = Callable[[Tensor], Tensor]
"""From the observation vector (rows x features) to the head's outputs."""


@dataclass(frozen=True)
class RolloutSettings:
    """How a training rollout treats the parts of the simulator that jump.

    ``project=False`` trains on continuous quantities and leaves the
    constraint layer to evaluation. ``order_indicator="smooth"`` replaces the
    fixed-cost jump by a smooth curve (an ablation). ``gate_discount`` weighs
    later days less when crediting a gate decision. ``follow`` gives the
    policy a forecast that follows recent sales (a ``LearnedPolicy`` built
    with ``follow=True`` reads the same one in evaluation).
    """

    project: bool = True
    order_indicator: OrderIndicator = "hard"
    gate_discount: float = 0.99
    training: bool = True
    follow: bool = False


@dataclass(frozen=True)
class RolloutResult:
    """Per row: mean cost per measured day, in currency and normalized.

    ``normalized`` divides each row's cost by its holding cost times the
    standard deviation of demand over its protection interval, so that every
    item weighs about the same in the loss whatever its price or volume.
    ``score_loss`` is the gate's score-function term, already averaged.
    ``state`` is the stock at the end of the days that were learned from, cut
    loose from the computation: the next rollout can start from it.
    """

    cost: Tensor
    normalized: Tensor
    score_loss: Tensor
    order_rate: Tensor
    state: TorchState

    @property
    def loss(self) -> Tensor:
        return self.normalized.mean() + self.score_loss


def cost_scale(batch: ItemBatch, device: torch.device, dtype: torch.dtype) -> Tensor:
    """h x sigma of demand over the protection interval, per row (the reward scale)."""
    scale = np.asarray(
        [
            max(profile.holding_cost * profile.protection_interval_std, 1e-12)
            for profile in batch.profiles
        ]
    )
    return torch.as_tensor(scale[batch.item_index], dtype=dtype, device=device)


def ordinary_days(
    batch: ItemBatch, streams: Streams, device: torch.device, dtype: torch.dtype
) -> Tensor:
    """What an ordinary day was expected to sell, per row.

    One column per day, starting ``HISTORY_DAYS`` before the first day of the
    streams: a run that continues an earlier one compares its recent sales
    with what the models expected of days before these streams began.
    """
    first = streams.start_date - dt.timedelta(days=HISTORY_DAYS)
    calendar = Calendar.from_start(first, HISTORY_DAYS + streams.n_days)
    expected = np.stack([ordinary_demand(p.demand).mean(calendar) for p in batch.profiles])
    return torch.as_tensor(expected[batch.item_index], dtype=dtype, device=device)


def _leave_one_out_mean(values: Tensor, n_items: int, n_scenarios: int) -> Tensor:
    """For each row, the mean of the other scenarios of the same item (days x rows)."""
    if n_scenarios < 2:
        return values.mean(dim=1, keepdim=True).expand_as(values)
    grouped = values.reshape(values.shape[0], n_items, n_scenarios)
    others = (grouped.sum(dim=2, keepdim=True) - grouped) / (n_scenarios - 1)
    return others.reshape_as(values)


def rollout(
    policy: PolicyFunction,
    head: HeadConfig,
    batch: ItemBatch,
    streams: Streams,
    *,
    device: torch.device,
    dtype: torch.dtype = torch.float32,
    settings: RolloutSettings | None = None,
    options: SimOptions | None = None,
    start: SimState | TorchState | None = None,
    learn_days: int | None = None,
    gate_uniforms: Tensor | None = None,
    generator: torch.Generator | None = None,
) -> RolloutResult:
    """Simulate ``policy`` on ``streams`` and return its cost with gradients attached.

    ``start`` is a starting state; a ``TorchState`` is taken as it is, which
    lets one rollout continue where the previous one stopped.

    ``learn_days`` splits the days in two. The decisions of the first
    ``learn_days`` days are learned from. The days after are there only to
    show what those decisions led to: the policy still acts, but its outputs
    there receive no gradient. Without them, an order placed near the end
    would show its benefit (a sale not lost) and hide its cost (stock left
    over), and the policy would learn to order too much.

    ``gate_uniforms`` (rows x days, in [0, 1)) fixes the random numbers behind
    the sampled gate decisions; the gradient check uses it to compare runs on
    common random numbers.
    """
    settings = settings or RolloutSettings()
    items = TorchItems.from_batch(batch, device, dtype)
    inputs_all = TorchStreams.from_streams(streams, batch, device, dtype)
    item_tensors = ItemTensors.from_batch(batch, device, dtype)
    scale = cost_scale(batch, device, dtype)
    # Room for the longest lead time the items can have, not only the longest one
    # drawn here: the state may be continued on streams that draw a longer one.
    width = max(inputs_all.width, batch.lead_time_max + 1)
    if start is None:
        state = random_start(
            batch, streams, history_days=HISTORY_DAYS, device=device, dtype=dtype, width=width
        )
    elif isinstance(start, TorchState):
        state = start
        if state.pipeline.shape[1] < inputs_all.width:
            raise ValueError("the starting state's pipeline is shorter than the longest lead time")
    else:
        state = TorchState.from_sim_state(
            start, width, history_days=HISTORY_DAYS, device=device, dtype=dtype
        )

    rows, days, warmup = batch.size, streams.n_days, streams.warmup_days
    learn_until = days if learn_days is None else min(learn_days, days)
    carried: TorchState | None = None
    review_days = np.unique(batch.review_period)
    expected_days = ordinary_days(batch, streams, device, dtype) if settings.follow else None
    zero = torch.zeros(rows, dtype=dtype, device=device)
    total, total_normalized, orders = zero, zero, zero
    daily_costs: list[Tensor] = []
    log_probabilities: list[Tensor] = []

    for day in range(days):
        if day == learn_until:
            carried = state.detached().rebased(day)
        state = begin_day(state, day, inputs_all)
        raw, log_probability = zero, zero
        charge: Tensor | None = None
        charged: Tensor | None = None
        today = state.elapsed + day
        if any(today % int(period) == 0 for period in review_days):
            inputs = PolicyInputs.from_torch(state, day, inputs_all)
            if expected_days is not None:
                sold, empty = state.recent(day, HISTORY_DAYS)
                last = HISTORY_DAYS + day
                awaited = expected_days[:, last - sold.shape[1] : last].flip(1)
                index = item_tensors.dispersion_index
                inputs = inputs.following(sales_factor(sold, awaited, empty, index), index)
            if day < learn_until:
                outputs = policy(observation_vector(inputs, item_tensors))
            else:
                with torch.no_grad():
                    outputs = policy(observation_vector(inputs, item_tensors))
            decision = decide(outputs, inputs, item_tensors, head, training=settings.training)
            raw = decision.raw_order
            if settings.training and decision.order_weight is not None:
                charge = decision.order_weight
            if decision.gate_logit is not None:
                logit = decision.gate_logit
                if settings.training:
                    if gate_uniforms is not None:
                        uniform = gate_uniforms[:, day]
                    else:
                        uniform = torch.rand(rows, dtype=dtype, device=device, generator=generator)
                    order = uniform < torch.sigmoid(logit)
                    sampled = torch.where(
                        order,
                        torch.nn.functional.logsigmoid(logit),
                        torch.nn.functional.logsigmoid(-logit),
                    )
                    decides = item_tensors.needs_gate & ((today % items.review_period) == 0)
                    log_probability = torch.where(decides, sampled, zero)
                    # The gate decision pays the fixed cost, not the quantity: given the
                    # decision, the cost is then continuous in the quantity.
                    opened = order.to(dtype)
                    gated = item_tensors.needs_gate
                    charge = (
                        opened if charge is None else torch.where(gated, opened * charge, charge)
                    )
                    charged = gated if decision.order_weight is None else None
                else:
                    order = logit >= 0
                raw = apply_gate(raw, order, item_tensors)
        state, result = end_day(
            state,
            day,
            raw,
            items,
            inputs_all,
            options=options,
            project=settings.project,
            order_indicator=settings.order_indicator,
            order_charge=charge,
            charged_rows=charged,
        )
        normalized = result.cost / scale
        if day >= warmup:
            total = total + result.cost
            total_normalized = total_normalized + normalized
            orders = orders + (result.quantity > 0).to(dtype)
        if head.gate and settings.training:
            daily_costs.append(normalized.detach() if day >= warmup else zero)
            log_probabilities.append(log_probability)

    measured = days - warmup
    score_loss = torch.zeros((), dtype=dtype, device=device)
    if daily_costs:
        # Cost-to-go of each day, later days discounted, minus what the other
        # scenarios of the same item cost from that day on (a baseline that does
        # not depend on the row's own decisions).
        costs = torch.stack(daily_costs)
        to_go = torch.zeros_like(costs)
        running = zero
        for day in range(days - 1, -1, -1):
            running = costs[day] + settings.gate_discount * running
            to_go[day] = running
        advantage = to_go - _leave_one_out_mean(to_go, batch.n_items, batch.n_scenarios)
        score_loss = (torch.stack(log_probabilities) * advantage).sum(dim=0).mean() / measured
    return RolloutResult(
        cost=total / measured,
        normalized=total_normalized / measured,
        score_loss=score_loss,
        order_rate=orders / measured,
        state=carried if carried is not None else state.detached().rebased(days),
    )
