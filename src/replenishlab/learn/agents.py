"""Methods B and C: TD3 and PPO on the Gymnasium environment (FR-LRN-04, FR-LRN-05).

Policies specification, sections 3.3 and 3.4. These algorithms learn by trial
and error and need no derivative of the simulator. Here they are an
independent check on the differentiable method, and the method of choice if
the dynamics could one day not be differentiated. Both come from
Stable-Baselines3, so no algorithm code is maintained here.

They act through the same action heads as the differentiable method: the
agent chooses a safety factor and a cap, not a raw quantity, unless the
``quantity`` head is asked for. Comparing the two is how the value of that
structure is measured.

This module needs Stable-Baselines3 (the ``train`` extra).
"""

from __future__ import annotations

import json
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, ClassVar, Literal

import numpy as np
import torch
from pydantic import BaseModel, ConfigDict, Field
from stable_baselines3 import PPO, TD3
from stable_baselines3.common.base_class import BaseAlgorithm
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.noise import NormalActionNoise

from replenishlab.envs.replenishment import BOUND, ReplenishmentEnv, action_to_outputs, raw_order
from replenishlab.learn.features import HISTORY_DAYS, ItemTensors, PolicyInputs, observation_vector
from replenishlab.learn.heads import HeadConfig, HeadName
from replenishlab.policies.base import FloatArray, Policy
from replenishlab.provenance import current_provenance
from replenishlab.sim import ItemBatch, ItemProfile, Observation, ScenarioSet, simulate

_CPU = torch.device("cpu")


class AgentConfig(BaseModel):
    """One training run of TD3 or PPO. Unused settings of the other algorithm are ignored."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    algorithm: Literal["td3", "ppo"] = "td3"
    head: HeadName = "capped"
    gate: bool = False
    total_steps: int = Field(default=100_000, ge=1)
    n_envs: int = Field(default=4, ge=1)
    horizon_days: int = Field(default=180, ge=1)
    learning_rate: float = Field(default=1e-3, gt=0.0)
    gamma: float = Field(default=0.99, gt=0.0, le=1.0)
    batch_size: int = Field(default=256, ge=1)
    hidden: tuple[int, ...] = (128, 128)
    seed: int = Field(default=0, ge=0)
    # TD3
    buffer_size: int = Field(default=200_000, ge=1)
    learning_starts: int = Field(default=2_000, ge=0)
    action_noise: float = Field(default=0.1, ge=0.0)
    tau: float = Field(default=0.005, gt=0.0, le=1.0)
    # PPO
    n_steps: int = Field(default=512, ge=1)
    n_epochs: int = Field(default=10, ge=1)
    entropy_coefficient: float = Field(default=0.0, ge=0.0)
    initial_log_std: float = 0.0


class AgentPolicy(Policy):
    """A trained Stable-Baselines3 agent as a policy of the NumPy simulator."""

    name: ClassVar[str] = "agent"
    history_days: int = HISTORY_DAYS

    def __init__(self, model: BaseAlgorithm, head: HeadConfig) -> None:
        self.model = model
        self.head = head

    def _prepare(self, batch: ItemBatch) -> None:
        self._items = ItemTensors.from_batch(batch, _CPU, torch.float64)

    def act(self, observation: Observation) -> FloatArray:
        inputs = PolicyInputs.from_observation(observation, _CPU, torch.float64)
        vector = observation_vector(inputs, self._items).numpy()
        seen = np.clip(vector, -BOUND, BOUND).astype(np.float32)
        action, _ = self.model.predict(seen, deterministic=True)
        return raw_order(action_to_outputs(action), inputs, self._items, self.head)


@dataclass
class AgentResult:
    policy: AgentPolicy
    config: AgentConfig
    seconds: float
    validation_cost: float | None = None

    def as_dict(self) -> dict[str, Any]:
        return {
            "config": self.config.model_dump(mode="json"),
            "seconds": self.seconds,
            "validation_cost": self.validation_cost,
        }


def train_agent(config: AgentConfig, profiles: Sequence[ItemProfile]) -> AgentResult:
    """Train one agent on episodes of the given items."""
    started = time.perf_counter()
    head = HeadConfig(name=config.head, gate=config.gate)
    items = list(profiles)

    def make() -> ReplenishmentEnv:
        return ReplenishmentEnv(items, head=head, horizon_days=config.horizon_days)

    env = make_vec_env(make, n_envs=config.n_envs, seed=config.seed)
    arguments: dict[str, Any] = {
        "learning_rate": config.learning_rate,
        "gamma": config.gamma,
        "batch_size": config.batch_size,
        "policy_kwargs": {"net_arch": list(config.hidden)},
        "seed": config.seed,
        "device": "cpu",
        "verbose": 0,
    }
    model: BaseAlgorithm
    if config.algorithm == "td3":
        size = head.n_outputs
        noise = NormalActionNoise(np.zeros(size), config.action_noise * np.ones(size))
        model = TD3(
            "MlpPolicy",
            env,
            buffer_size=config.buffer_size,
            learning_starts=config.learning_starts,
            action_noise=noise,
            tau=config.tau,
            train_freq=(1, "step"),
            gradient_steps=config.n_envs,
            **arguments,
        )
    else:
        arguments["policy_kwargs"]["log_std_init"] = config.initial_log_std
        model = PPO(
            "MlpPolicy",
            env,
            n_steps=config.n_steps,
            n_epochs=config.n_epochs,
            ent_coef=config.entropy_coefficient,
            **arguments,
        )
    model.learn(total_timesteps=config.total_steps)
    env.close()
    return AgentResult(AgentPolicy(model, head), config, time.perf_counter() - started)


def validation_cost(
    policy: Policy, profiles: Sequence[ItemProfile], scenarios: ScenarioSet
) -> float:
    """Mean normalized cost per day of a policy on a scenario set (the tuning objective)."""
    batch = ItemBatch.from_profiles(profiles, scenarios.n_scenarios)
    scale = np.asarray([max(p.holding_cost * p.protection_interval_std, 1e-12) for p in profiles])[
        batch.item_index
    ]
    run = simulate(batch, scenarios.sample(profiles), policy)
    return float((run.cost_per_day / scale).mean())


def td3_configurations(base: AgentConfig) -> list[AgentConfig]:
    """Twelve TD3 settings around ``base``: the tuning budget the specification asks for.

    They vary what TD3 is known to be sensitive to: step size, exploration
    noise, discount, and how fast the target networks follow.
    """
    variants: list[dict[str, Any]] = [
        {},
        {"learning_rate": 3e-4},
        {"learning_rate": 3e-3},
        {"action_noise": 0.05},
        {"action_noise": 0.2},
        {"gamma": 0.95},
        {"gamma": 0.98},
        {"tau": 0.02},
        {"batch_size": 512},
        {"learning_rate": 3e-4, "action_noise": 0.2},
        {"learning_rate": 3e-4, "gamma": 0.95},
        {"action_noise": 0.05, "gamma": 0.95, "tau": 0.02},
    ]
    return [base.model_copy(update={"algorithm": "td3", **variant}) for variant in variants]


def _run_one(
    arguments: tuple[AgentConfig, Sequence[ItemProfile], ScenarioSet],
) -> tuple[AgentConfig, float, float]:
    config, profiles, scenarios = arguments
    torch.set_num_threads(1)
    result = train_agent(config, profiles)
    return config, validation_cost(result.policy, profiles, scenarios), result.seconds


def tune_agent(
    configurations: Sequence[AgentConfig],
    profiles: Sequence[ItemProfile],
    scenarios: ScenarioSet,
    *,
    workers: int = 1,
    progress: Callable[[str], None] | None = None,
) -> list[tuple[AgentConfig, float, float]]:
    """Train every configuration and score it on ``scenarios``; best first.

    Returns (configuration, validation cost, seconds). The scenario set must
    not be the test set: this is model selection.
    """
    if scenarios.name == "test":
        raise ValueError("agents are tuned on the tune or validation set, never on the test set")
    jobs = [(config, list(profiles), scenarios) for config in configurations]
    results: list[tuple[AgentConfig, float, float]] = []
    if workers > 1:
        from concurrent.futures import ProcessPoolExecutor

        with ProcessPoolExecutor(max_workers=workers) as pool:
            for outcome in pool.map(_run_one, jobs):
                results.append(outcome)
                if progress:
                    progress(f"{len(results)}/{len(jobs)}: cost {outcome[1]:.4f}")
    else:
        for job in jobs:
            results.append(_run_one(job))
            if progress:
                progress(f"{len(results)}/{len(jobs)}: cost {results[-1][1]:.4f}")
    return sorted(results, key=lambda outcome: outcome[1])


def save_agent(folder: Path, result: AgentResult) -> None:
    """Write an agent as ``agent.zip`` with its metadata beside it."""
    folder.mkdir(parents=True, exist_ok=True)
    result.policy.model.save(folder / "agent.zip")
    metadata = {
        **result.as_dict(),
        "head": result.policy.head.as_dict(),
        "provenance": current_provenance().as_dict(),
    }
    (folder / "agent.json").write_text(
        json.dumps(metadata, indent=1) + "\n", encoding="utf-8", newline="\n"
    )


def load_agent(folder: Path) -> AgentPolicy:
    """Read an agent written by ``save_agent``; refuses one without its metadata."""
    described = folder / "agent.json"
    if not described.is_file():
        raise FileNotFoundError(f"{described}: an agent is not loaded without its metadata")
    metadata = json.loads(described.read_text(encoding="utf-8"))
    loader = TD3 if metadata["config"]["algorithm"] == "td3" else PPO
    model = loader.load(folder / "agent.zip", device="cpu")
    return AgentPolicy(model, HeadConfig(**metadata["head"]))
