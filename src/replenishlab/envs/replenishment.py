"""Gymnasium environments on the NumPy simulator (simulator specification, section 9).

For reinforcement-learning algorithms that learn by trial and error (TD3,
PPO) instead of differentiating the simulator. One episode is one item in one
scenario; one step is one review period. The observation is the feature
vector of ``replenishlab.learn.features``; the action is the output of an
action head, scaled into [-1, 1], so the agent chooses the parameters of a
classical rule, not a raw quantity (unless the ``quantity`` head is asked
for). The reward is minus the cost of the period, divided by the item's
holding cost times the standard deviation of demand over its protection
interval, so that rewards are of order one for every item.

The task is continuing: an episode is cut at its horizon (``truncated``) and
never ``terminated``.

This module needs Gymnasium and PyTorch (the ``train`` extra).
"""

from __future__ import annotations

import datetime as dt
from collections.abc import Sequence
from typing import Any

import gymnasium as gym
import numpy as np
import numpy.typing as npt
import torch
from gymnasium.vector import AutoresetMode, VectorEnv
from gymnasium.vector.utils import batch_space

from replenishlab.learn.features import (
    HISTORY_DAYS,
    N_FEATURES,
    ItemTensors,
    PolicyInputs,
    observation_vector,
)
from replenishlab.learn.heads import HeadConfig, apply_gate, decide
from replenishlab.learn.trainer import sample_streams
from replenishlab.sim import ItemBatch, ItemProfile, Simulation

FloatArray = npt.NDArray[np.float64]
Float32Array = npt.NDArray[np.float32]

ACTION_SCALE = 3.0
"""An action of 1 moves a head output by this much: three standard deviations of
demand for the safety factor, a factor of twenty for the cap."""

BOUND = 1e6
"""Features are of order one; the observation space only needs finite bounds."""

_CPU = torch.device("cpu")


def action_to_outputs(action: npt.ArrayLike) -> torch.Tensor:
    """Head outputs (rows x outputs) from actions in [-1, 1]."""
    clipped = np.clip(np.asarray(action, dtype=np.float64), -1.0, 1.0)
    return torch.as_tensor(np.atleast_2d(clipped) * ACTION_SCALE)


def raw_order(
    outputs: torch.Tensor, inputs: PolicyInputs, items: ItemTensors, head: HeadConfig
) -> FloatArray:
    """The order a head proposes for its outputs, with the gate applied at one half."""
    decision = decide(outputs, inputs, items, head, training=False)
    order = decision.raw_order
    if decision.gate_logit is not None:
        order = apply_gate(order, decision.gate_logit >= 0, items)
    return np.asarray(order.numpy(), dtype=np.float64)


class _Episodes:
    """A batch of item-scenarios advanced one review period at a time."""

    def __init__(
        self, profiles: Sequence[ItemProfile], head: HeadConfig, horizon_days: int, rows: int
    ) -> None:
        if not profiles:
            raise ValueError("an environment needs at least one item profile")
        reviews = {profile.review_period_days for profile in profiles}
        if rows > 1 and len(reviews) > 1:
            raise ValueError(
                "a vectorized environment steps all rows together: its items must share "
                "one review period"
            )
        self.profiles = list(profiles)
        self.head = head
        self.horizon = horizon_days
        self.rows = rows
        self.longest_review = max(reviews)

    def start(self, rng: np.random.Generator) -> Float32Array:
        chosen = [
            self.profiles[int(index)] for index in rng.integers(len(self.profiles), size=self.rows)
        ]
        self.chosen = chosen
        batch = ItemBatch.from_profiles(chosen, 1)
        first_day = dt.date(2025, 1, 1) + dt.timedelta(days=int(rng.integers(0, 365)))
        # A few days beyond the horizon, so that the state at the horizon can be observed.
        days = self.horizon + self.longest_review + 1
        streams = sample_streams(chosen, 1, days, 0, rng, first_day)
        self.run = Simulation(batch, streams, history_days=HISTORY_DAYS)
        self.items = ItemTensors.from_batch(batch, _CPU, torch.float64)
        self.scale = np.asarray(
            [max(p.holding_cost * p.protection_interval_std, 1e-12) for p in chosen]
        )
        self.run.begin_day()
        return self._observe()

    def _inputs(self) -> PolicyInputs:
        return PolicyInputs.from_observation(self.run.observation(), _CPU, torch.float64)

    def _observe(self) -> Float32Array:
        vector = observation_vector(self._inputs(), self.items)
        return np.asarray(np.clip(vector.numpy(), -BOUND, BOUND), dtype=np.float32)

    def step(self, action: npt.ArrayLike) -> tuple[Float32Array, FloatArray, bool, FloatArray]:
        """Order, then let the days up to the next review pass.

        Returns the next observation, the reward and the cost of the period
        per row, and whether the horizon is reached.
        """
        run = self.run
        order = raw_order(action_to_outputs(action), self._inputs(), self.items, self.head)
        run.advance(order)
        cost = run.cost_today.copy()
        while not run.begin_day():
            run.advance()
            cost += run.cost_today
        return self._observe(), -cost / self.scale, run.day >= self.horizon, cost


class ReplenishmentEnv(gym.Env[Float32Array, Float32Array]):
    """One item in one scenario. Each ``reset`` draws an item and fresh demand and lead times."""

    metadata: dict[str, Any] = {"render_modes": []}  # noqa: RUF012 - Gymnasium's convention

    def __init__(
        self,
        profiles: Sequence[ItemProfile],
        *,
        head: HeadConfig | None = None,
        horizon_days: int = 180,
    ) -> None:
        self.head = head or HeadConfig()
        self._episodes = _Episodes(profiles, self.head, horizon_days, rows=1)
        self.observation_space = gym.spaces.Box(-BOUND, BOUND, (N_FEATURES,), np.float32)
        self.action_space = gym.spaces.Box(-1.0, 1.0, (self.head.n_outputs,), np.float32)

    def reset(
        self, *, seed: int | None = None, options: dict[str, Any] | None = None
    ) -> tuple[Float32Array, dict[str, Any]]:
        super().reset(seed=seed)
        observation = self._episodes.start(self.np_random)
        return observation[0], {"item_id": self._episodes.chosen[0].item_id}

    def step(self, action: Float32Array) -> tuple[Float32Array, float, bool, bool, dict[str, Any]]:
        observation, reward, truncated, cost = self._episodes.step(action)
        return observation[0], float(reward[0]), False, truncated, {"cost": float(cost[0])}


class ReplenishmentVectorEnv(VectorEnv[Float32Array, Float32Array, Any]):
    """Many item-scenarios stepped together; all items must share one review period.

    All rows reach the horizon on the same step. The step after that starts
    new episodes for every row and ignores its actions (Gymnasium's
    "next step" autoreset).
    """

    metadata: dict[str, Any] = {  # noqa: RUF012 - Gymnasium's convention
        "render_modes": [],
        "autoreset_mode": AutoresetMode.NEXT_STEP,
    }

    def __init__(
        self,
        profiles: Sequence[ItemProfile],
        num_envs: int,
        *,
        head: HeadConfig | None = None,
        horizon_days: int = 180,
    ) -> None:
        self.head = head or HeadConfig()
        self.num_envs = num_envs
        self._episodes = _Episodes(profiles, self.head, horizon_days, rows=num_envs)
        self.single_observation_space = gym.spaces.Box(-BOUND, BOUND, (N_FEATURES,), np.float32)
        self.single_action_space = gym.spaces.Box(-1.0, 1.0, (self.head.n_outputs,), np.float32)
        self.observation_space = batch_space(self.single_observation_space, num_envs)
        self.action_space = batch_space(self.single_action_space, num_envs)
        self._finished = False

    def reset(
        self, *, seed: int | None = None, options: dict[str, Any] | None = None
    ) -> tuple[Float32Array, dict[str, Any]]:
        super().reset(seed=seed)
        self._finished = False
        return self._episodes.start(self.np_random), {}

    def step(
        self, actions: Float32Array
    ) -> tuple[
        Float32Array, FloatArray, npt.NDArray[np.bool_], npt.NDArray[np.bool_], dict[str, Any]
    ]:
        never = np.zeros(self.num_envs, dtype=np.bool_)
        if self._finished:
            self._finished = False
            observation = self._episodes.start(self.np_random)
            return observation, np.zeros(self.num_envs), never, never.copy(), {}
        observation, reward, truncated, cost = self._episodes.step(actions)
        self._finished = truncated
        return observation, reward, never, np.full(self.num_envs, truncated), {"cost": cost}
