"""What a learned policy sees: the observation vector (simulator specification, 6.2).

Two groups. **Item features** describe which problem is being solved (demand
level and variability, lead time, costs, constraints): they are what lets one
network serve a whole catalogue. **State features** describe the day: stock,
what is on order and when it arrives, recent sales, the calendar, the forecast.

Quantities are divided by the item's mean demand over its protection interval
(lead time plus review period), so they read as "protection intervals of
cover" and are of order one for a fast mover and a slow mover alike.

The same code builds the vector in the PyTorch simulator (training) and in
the NumPy simulator (evaluation), so a trained policy sees in evaluation
exactly what it saw in training.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, replace
from functools import lru_cache

import numpy as np
import torch
from torch import Tensor

from replenishlab.policies.sensing import (
    CLEAR,
    HIGHEST,
    LARGE_DAY_FACTOR,
    LARGE_DAY_SPREADS,
    LOWEST,
    PRIOR_STRENGTH,
    QUIET,
)
from replenishlab.sim import (
    ItemBatch,
    ItemProfile,
    Observation,
    ScaledDemand,
    ordinary_demand,
    safety_factor,
)
from replenishlab.sim.torch_backend import TorchState, TorchStreams, calendar_features

FEATURES_VERSION = 1

BUCKET_EDGES = (1, 2, 3, 5, 8, 15, 29)
"""Arrivals are summed in buckets of days ahead: 1, 2, 3-4, 5-7, 8-14, 15-28, 29+.
The eighth bucket, "today", is what was received this morning."""

ITEM_FEATURES = (
    "log_mean_daily_demand",
    "cv_daily_demand",
    "log_adi",
    "log_lead_time_mean",
    "lead_time_cv",
    "critical_ratio",
    "newsvendor_safety_factor",
    "log_fixed_cost_ratio",
    "log_moq_days",
    "log_pack_days",
    "log_review_period",
    "backlog",
)
STATE_FEATURES = (
    "on_hand",
    "backlog",
    "position",
    "position_deficit",
    "received_today",
    "arriving_1",
    "arriving_2",
    "arriving_3_4",
    "arriving_5_7",
    "arriving_8_14",
    "arriving_15_28",
    "arriving_29_plus",
    "sales_7_days",
    "sales_28_days",
    "since_stockout",
    "weekday_sin",
    "weekday_cos",
    "year_sin",
    "year_cos",
    "forecast_mean",
    "forecast_std",
)
N_FEATURES = len(ITEM_FEATURES) + len(STATE_FEATURES)
HISTORY_DAYS = 28


def average_demand_interval(profile: ItemProfile) -> float:
    """ADI of the fitted model: one over the chance of a sale on a day at the base level."""
    model = ordinary_demand(profile.demand)
    if isinstance(model, ScaledDemand):
        model = model.counts
    no_sale = float(model.pmf(1e-9)[0])
    return 1.0 / max(1.0 - no_sale, 1e-6)


def review_demand(profile: ItemProfile) -> float:
    """A generous review period's demand: its mean plus two standard deviations.

    The scale of the order cap: an order above it is more than a review period
    normally needs.
    """
    review = profile.review_period_days
    return profile.mean_daily_demand * review + 2.0 * profile.std_daily_demand * math.sqrt(review)


def item_features(profile: ItemProfile) -> np.ndarray:
    """The item features of one profile, each scaled to be of order one."""
    mean = max(profile.mean_daily_demand, 1e-9)
    lead = profile.lead_time_mean
    fixed_ratio = (
        profile.fixed_order_cost / (profile.holding_cost * mean)
        if profile.holding_cost > 0
        else 0.0
    )
    z = float(safety_factor(np.asarray([profile.critical_ratio]))[0])
    return np.asarray(
        [
            math.log(mean) / 5.0,
            min(profile.std_daily_demand / mean, 10.0) / 3.0,
            math.log(average_demand_interval(profile)),
            math.log1p(lead) / 4.0,
            profile.lead_time_std / lead if lead > 0 else 0.0,
            profile.critical_ratio,
            z / 3.0,
            math.log1p(fixed_ratio) / 6.0,
            math.log1p(profile.moq / mean) / 3.0,
            math.log1p(profile.pack_size / mean) / 2.0,
            math.log(profile.review_period_days) / 3.0,
            0.0 if profile.shortage_mode == "lost_sales" else 1.0,
        ],
        dtype=np.float64,
    )


@dataclass(frozen=True)
class ItemTensors:
    """Per-row constants a policy needs: the item features and the scales of its action.

    ``quantity_scale`` is mean demand over the protection interval.
    ``newsvendor_z`` is the safety factor of the analytic newsvendor rule.
    ``needs_gate`` marks items with a fixed order cost or a minimum order
    quantity, for which "order or not" is a decision of its own.
    ``dispersion_index`` is the variance of an ordinary day over its mean, at
    least one: how many sales it takes before recent sales prove anything.
    """

    features: Tensor
    mean_daily_demand: Tensor
    review_period: Tensor
    quantity_scale: Tensor
    review_demand: Tensor
    newsvendor_z: Tensor
    moq: Tensor
    max_order_qty: Tensor
    needs_gate: Tensor
    dispersion_index: Tensor

    @classmethod
    def from_profiles(
        cls,
        profiles: Sequence[ItemProfile],
        item_index: np.ndarray,
        device: torch.device,
        dtype: torch.dtype,
    ) -> ItemTensors:
        def rows(values: list[float]) -> Tensor:
            return torch.as_tensor(np.asarray(values)[item_index], dtype=dtype, device=device)

        features = np.stack([item_features(profile) for profile in profiles])[item_index]
        z = safety_factor(np.asarray([profile.critical_ratio for profile in profiles]))
        gate = np.asarray([p.fixed_order_cost > 0 or p.moq > 0 for p in profiles])
        ordinary = [ordinary_demand(profile.demand) for profile in profiles]
        index = [
            max(max(model.base_variance, 1e-12) / max(model.base_mean, 1e-12), 1.0)
            for model in ordinary
        ]
        return cls(
            features=torch.as_tensor(features, dtype=dtype, device=device),
            mean_daily_demand=rows([max(p.mean_daily_demand, 1e-9) for p in profiles]),
            review_period=rows([float(p.review_period_days) for p in profiles]),
            quantity_scale=rows([max(p.protection_interval_mean, 1e-9) for p in profiles]),
            review_demand=rows([max(review_demand(p), 1e-9) for p in profiles]),
            newsvendor_z=rows([float(value) for value in z]),
            moq=rows([p.moq for p in profiles]),
            max_order_qty=rows([p.max_order_qty for p in profiles]),
            needs_gate=torch.as_tensor(gate[item_index], device=device),
            dispersion_index=rows(index),
        )

    @classmethod
    def from_batch(cls, batch: ItemBatch, device: torch.device, dtype: torch.dtype) -> ItemTensors:
        return cls.from_profiles(batch.profiles, batch.item_index, device, dtype)


@dataclass(frozen=True)
class PolicyInputs:
    """The raw quantities of a day, per row, from either simulator.

    ``level`` is set for a policy that follows recent sales: the factor its
    forecast was multiplied by. The quantities a head counts in the item's
    demand (the order cap) are multiplied by it too.
    """

    on_hand: Tensor
    backlog: Tensor
    on_order: Tensor
    arrivals: Tensor
    received: Tensor
    mu_pi: Tensor
    sigma_pi: Tensor
    sales_7: Tensor
    sales_28: Tensor
    since_stockout: Tensor
    calendar: Tensor
    level: Tensor | None = None

    @property
    def position(self) -> Tensor:
        return self.on_hand + self.on_order - self.backlog

    def following(self, factor: Tensor, index: Tensor) -> PolicyInputs:
        """The same day with the forecast multiplied by ``factor`` (``Sensing.act``).

        The spread follows as demand does: the share of the variance a Poisson
        count would have grows with the factor, the rest with its square.
        ``index`` is the items' variance-to-mean ratio.
        """
        share = 1.0 / index
        spread = torch.sqrt(share * factor + (1.0 - share) * factor**2)
        return replace(
            self, mu_pi=self.mu_pi * factor, sigma_pi=self.sigma_pi * spread, level=factor
        )

    @classmethod
    def from_torch(cls, state: TorchState, day: int, streams: TorchStreams) -> PolicyInputs:
        return cls(
            on_hand=state.on_hand,
            backlog=state.backlog,
            on_order=state.on_order,
            arrivals=state.arrivals(day),
            received=state.received,
            mu_pi=streams.mu_pi[:, day],
            sigma_pi=streams.sigma_pi[:, day],
            sales_7=state.mean_sales(day, 7),
            sales_28=state.mean_sales(day, 28),
            since_stockout=state.since_stockout,
            calendar=streams.calendar[day],
        )

    @classmethod
    def from_observation(
        cls, observation: Observation, device: torch.device, dtype: torch.dtype
    ) -> PolicyInputs:
        def tensor(values: np.ndarray) -> Tensor:
            return torch.as_tensor(values, dtype=dtype, device=device)

        received = observation.received
        if received is None:
            received = np.zeros(len(observation.on_hand))
        return cls(
            on_hand=tensor(observation.on_hand),
            backlog=tensor(observation.backlog),
            on_order=tensor(observation.on_order),
            arrivals=tensor(observation.arrivals()),
            received=tensor(received),
            mu_pi=tensor(observation.mu_pi),
            sigma_pi=tensor(observation.sigma_pi),
            sales_7=tensor(observation.mean_sales(7)),
            sales_28=tensor(observation.mean_sales(28)),
            since_stockout=tensor(observation.days_since_stockout),
            calendar=tensor(
                calendar_features(
                    np.asarray(observation.weekday), np.asarray(observation.day_of_year)
                )
            ),
        )


def sales_factor(
    sold: Tensor,
    expected: Tensor,
    empty: Tensor,
    index: Tensor,
    strength: float = PRIOR_STRENGTH,
) -> Tensor:
    """Recent sales over expected sales, pulled towards one, per row.

    The rule of ``replenishlab.policies.Sensing`` on tensors (policies
    specification, section 11), for a learned policy that follows recent
    sales: one function for the training rollout and for evaluation.
    ``sold``, ``expected`` and ``empty`` hold one column per recent day;
    ``index`` is the items' variance-to-mean ratio. The result carries no
    gradient: the factor is a reading, not something a policy steers.
    """
    with torch.no_grad():
        if sold.shape[1] == 0:
            return torch.ones_like(index)
        spread = index.unsqueeze(1)
        ceiling = torch.maximum(
            expected + LARGE_DAY_SPREADS * torch.sqrt(spread * expected) + 1.0,
            LARGE_DAY_FACTOR * expected,
        )
        telling = ~empty | (sold > expected)
        nothing = torch.zeros_like(sold)
        counted = torch.where(telling, torch.minimum(sold, ceiling), nothing).sum(dim=1)
        awaited = torch.where(telling, expected, nothing).sum(dim=1)
        prior = strength * index
        factor = (counted + prior) / (awaited + prior)
        surprise = (counted - awaited).abs() / torch.sqrt(index * awaited + 1.0)
        weight = ((surprise - QUIET) / (CLEAR - QUIET)).clamp(0.0, 1.0)
        return (1.0 + weight * (factor - 1.0)).clamp(LOWEST, HIGHEST)


@lru_cache(maxsize=64)
def _buckets(width: int, device: torch.device, dtype: torch.dtype) -> Tensor:
    """A width x 7 matrix that sums arrivals due in 1 .. width-1 days into the buckets."""
    matrix = torch.zeros((width, len(BUCKET_EDGES)), dtype=dtype, device=device)
    for days in range(1, width):
        bucket = sum(days >= edge for edge in BUCKET_EDGES) - 1
        matrix[days, bucket] = 1.0
    return matrix


def observation_vector(inputs: PolicyInputs, items: ItemTensors) -> Tensor:
    """The feature vector of each row: item features, then state features."""
    scale = items.quantity_scale.unsqueeze(1)
    position = inputs.position
    sigma = inputs.sigma_pi.clamp(min=1e-9)
    deficit = ((position - inputs.mu_pi) / sigma).clamp(-10.0, 10.0) / 3.0
    arrivals = inputs.arrivals
    buckets = arrivals @ _buckets(arrivals.shape[1], arrivals.device, arrivals.dtype)
    amounts = (
        torch.stack(
            [
                inputs.on_hand,
                inputs.backlog,
                position,
                inputs.received,
                inputs.mu_pi,
                inputs.sigma_pi,
            ],
            dim=1,
        )
        / scale
    )
    sales = torch.stack([inputs.sales_7, inputs.sales_28], dim=1) / items.mean_daily_demand[:, None]
    since = inputs.since_stockout.clamp(0.0, 60.0) / 60.0
    return torch.cat(
        [
            items.features,
            amounts[:, :3],
            deficit.unsqueeze(1),
            amounts[:, 3:4],
            buckets / scale,
            sales,
            since.unsqueeze(1),
            inputs.calendar.expand(position.shape[0], 4),
            amounts[:, 4:],
        ],
        dim=1,
    )
