"""Method A: train a policy by gradient descent on simulated cost (FR-LRN-01 to FR-LRN-03).

Policies specification, section 3.2. Each step samples fresh demand and lead
times for a batch of items, rolls the policy out in the differentiable
simulator, and takes one gradient step on the mean normalized cost. There is
no value function and no exploration noise: the simulator's own equations
give the gradient.
"""

from __future__ import annotations

import copy
import datetime as dt
import math
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

import numpy as np
import numpy.typing as npt
import torch
from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

from replenishlab.evaluate.suites import SUITES
from replenishlab.learn.artifact import ArtifactError, load_policy
from replenishlab.learn.family import ItemFamily
from replenishlab.learn.features import N_FEATURES
from replenishlab.learn.gradcheck import GradientCheck, run_gradient_checks
from replenishlab.learn.heads import HeadConfig, HeadName, PolicyNet
from replenishlab.learn.policy import LearnedPolicy
from replenishlab.learn.rollout import RolloutSettings, rollout
from replenishlab.learn.shift import ShiftConfig, log_level_paths
from replenishlab.policies import Newsvendor, Policy, Sensing
from replenishlab.schema.config import ConfigError, format_validation_error, read_yaml_mapping
from replenishlab.sim import (
    Calendar,
    ItemBatch,
    ItemProfile,
    ScenarioSet,
    Streams,
    default_warmup_days,
    simulate,
)
from replenishlab.sim.torch_backend import TorchState, pick_device


class GradientCheckError(RuntimeError):
    """The gradients of the simulator do not match brute force: training must not start."""


class _Model(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class ItemsConfig(_Model):
    """Which items a policy is trained on: exactly one of the three.

    ``suite`` names a fixed reference suite. ``family`` is a randomized family
    from which new items are drawn at every step. ``profiles`` is a profiles
    file written by ``replenishlab calibrate``.
    """

    suite: str | None = None
    family: ItemFamily | None = None
    profiles: Path | None = None
    per_step: int = Field(default=256, ge=1)

    @model_validator(mode="after")
    def _exactly_one_source(self) -> ItemsConfig:
        given = [self.suite is not None, self.family is not None, self.profiles is not None]
        if sum(given) != 1:
            raise ValueError("give exactly one of items.suite, items.family, items.profiles")
        if self.suite is not None and self.suite not in SUITES:
            raise ValueError(f"unknown suite {self.suite!r}; known: {', '.join(SUITES)}")
        return self


class TrainConfig(_Model):
    """Everything a training run depends on. The same config and seed give the same policy.

    A step simulates ``learn_days`` days whose decisions are learned from,
    followed by ``tail_days`` days that only show their consequences (by
    default three times the longest lead time plus review period). With a
    fixed set of items the next step continues from the stock the learned days
    ended with, so no simulated day is spent on warming up again. With a
    randomized family, new items are drawn every ``refresh_every`` steps and
    their first step discards ``warmup_days`` days.

    ``init`` names a policy file to start from (fine-tuning, FR-LRN-07): the
    network, its head and its ordering gate are taken from that file, and
    ``head``, ``gate``, ``cap_start`` and ``hidden`` are ignored.

    ``shift`` makes the level of demand drift away from the item profiles
    during training, without telling the policy (FR-LRN-12); the validation
    scenarios then drift the same way. ``follow`` gives the policy a forecast
    that follows recent sales, in training and wherever it is used afterwards.
    A policy started from a file that follows keeps following.
    """

    name: str = "policy"
    seed: int = Field(default=0, ge=0)
    items: ItemsConfig
    init: Path | None = None
    shift: ShiftConfig | None = None
    follow: bool = False
    head: HeadName = "capped"
    gate: bool | Literal["auto"] = "auto"
    cap_start: float = Field(default=1.0, gt=0.0)
    hidden: tuple[int, ...] = (128, 128)
    steps: int = Field(default=1500, ge=1)
    scenarios_per_item: int = Field(default=64, ge=1)
    learn_days: int = Field(default=30, ge=1)
    tail_days: int | None = Field(default=None, ge=0)
    warmup_days: int = Field(default=30, ge=0)
    refresh_every: int = Field(default=25, ge=1)
    learning_rate: float = Field(default=1e-3, gt=0.0)
    final_learning_rate_share: float = Field(default=0.1, gt=0.0, le=1.0)
    gradient_clip: float = Field(default=1.0, gt=0.0)
    device: Literal["auto", "cpu", "cuda"] = "auto"
    precision: Literal["float32", "float64"] = "float32"
    train_projection: bool = True
    order_indicator: Literal["hard", "smooth"] = "hard"
    gate_discount: float = Field(default=0.99, gt=0.0, le=1.0)
    gradient_check: bool = True
    validate_every: int = Field(default=100, ge=1)
    validation_scenarios: int = Field(default=32, ge=1)
    validation_days: int = Field(default=365, ge=1)
    validation_items: int = Field(default=256, ge=1)


def load_train_config(path: Path) -> TrainConfig:
    try:
        return TrainConfig.model_validate(read_yaml_mapping(path))
    except ValidationError as error:
        raise ConfigError(format_validation_error(error, str(path))) from error


def sample_streams(
    profiles: Sequence[ItemProfile],
    n_scenarios: int,
    days: int,
    warmup_days: int,
    rng: np.random.Generator,
    start_date: dt.date,
    level: npt.NDArray[np.float64] | None = None,
) -> Streams:
    """Fresh training streams: ``n_scenarios`` rows per item, drawn from the item's models.

    The same content as ``ScenarioSet.sample``, drawn item by item instead of
    row by row, which is much faster. Training needs fresh randomness at every
    step, not reproducible named scenarios.

    ``level`` (rows x days) multiplies the mean demand of each row and day:
    demand that has moved away from the profiles. The streams do not record
    it, and the forecast made from the profiles ignores it.
    """
    calendar = Calendar.from_start(start_date, days)
    rows = len(profiles) * n_scenarios
    demand = np.empty((rows, days))
    lead_time = np.empty((rows, days), dtype=np.int64)
    random_yield = any(profile.has_random_yield for profile in profiles)
    yield_factor = np.ones((rows, days)) if random_yield else None
    for index, profile in enumerate(profiles):
        block = slice(index * n_scenarios, (index + 1) * n_scenarios)
        moved = None if level is None else level[block]
        demand[block] = profile.demand.sample(rng, calendar, n_scenarios, moved)
        arrival = np.cumsum(np.asarray(profile.lead_time_pmf))
        draws = np.searchsorted(arrival, rng.random((n_scenarios, days)), side="right")
        lead_time[block] = np.minimum(draws, arrival.size - 1)
        if yield_factor is not None and profile.has_random_yield:
            shares = np.cumsum(np.asarray(profile.yield_pmf))
            picks = np.searchsorted(shares, rng.random((n_scenarios, days)), side="right")
            values = np.asarray(profile.yield_values)
            yield_factor[block] = values[np.minimum(picks, values.size - 1)]
    return Streams(
        demand=demand,
        lead_time=lead_time,
        start_date=start_date,
        warmup_days=warmup_days,
        n_items=len(profiles),
        n_scenarios=n_scenarios,
        initial=rng.random((rows, 3)),
        name="train",
        yield_factor=yield_factor,
    )


@dataclass
class TrainingResult:
    """A trained policy and the record of how it was trained."""

    policy: LearnedPolicy
    config: TrainConfig
    history: list[dict[str, float]]
    gradient_checks: list[GradientCheck]
    validation: dict[str, float]
    seconds: float
    item_days: int
    device: str
    family: ItemFamily | None = None
    trained_items: list[str] = field(default_factory=list)


def default_tail_days(profiles: Sequence[ItemProfile]) -> int:
    """Days simulated after the learned ones to show their consequences.

    Three times the longest lead time plus review period, between 10 and 120.
    """
    longest = max(profile.lead_time_max + profile.review_period_days for profile in profiles)
    return int(min(max(3 * longest, 10), 120))


def _needs_gate(profiles: Sequence[ItemProfile]) -> bool:
    return any(profile.fixed_order_cost > 0 or profile.moq > 0 for profile in profiles)


def shifted_validation_streams(
    profiles: Sequence[ItemProfile], n_scenarios: int, days: int, shift: ShiftConfig, seed: int
) -> Streams:
    """Validation scenarios whose level drifts as it does in training, drawn once from the seed."""
    rng = np.random.default_rng(np.random.SeedSequence(seed, spawn_key=(3,)))
    warmup = default_warmup_days(profiles)
    total = warmup + days
    level = np.exp(log_level_paths(rng, len(profiles) * n_scenarios, total, shift))
    first = dt.date(2025, 1, 1) - dt.timedelta(days=warmup)
    return sample_streams(profiles, n_scenarios, total, warmup, rng, first, level)


class _Validation:
    """Mean normalized cost of a policy on the validation scenarios."""

    def __init__(self, profiles: Sequence[ItemProfile], streams: Streams) -> None:
        self.batch = ItemBatch.from_profiles(profiles, streams.n_scenarios)
        self.streams = streams
        scale = [max(p.holding_cost * p.protection_interval_std, 1e-12) for p in profiles]
        self.scale = np.asarray(scale)[self.batch.item_index]

    def cost(self, policy: Policy) -> float:
        run = simulate(self.batch, self.streams, policy)
        return float((run.cost_per_day / self.scale).mean())


def train(
    config: TrainConfig,
    *,
    profiles: Sequence[ItemProfile] | None = None,
    progress: Callable[[str], None] | None = None,
) -> TrainingResult:
    """Train a policy as the config says. ``profiles`` overrides ``config.items``."""
    say = progress or (lambda message: None)
    started = time.perf_counter()
    device = pick_device(config.device)
    dtype = torch.float32 if config.precision == "float32" else torch.float64
    rng = np.random.default_rng(np.random.SeedSequence(config.seed, spawn_key=(1,)))
    torch.manual_seed(config.seed)

    family = config.items.family
    fixed: list[ItemProfile] | None = None
    if profiles is not None:
        fixed = list(profiles)
    elif config.items.suite is not None:
        fixed = SUITES[config.items.suite]()
    elif config.items.profiles is not None:
        from replenishlab.calibrate.store import load_profiles

        fixed = load_profiles(config.items.profiles)
    if fixed is not None:
        validation_items = fixed[: config.validation_items]
    else:
        assert family is not None
        validation_items = family.sample(
            np.random.default_rng(np.random.SeedSequence(config.seed, spawn_key=(2,))),
            config.validation_items,
        )

    source: LearnedPolicy | None = None
    follow = config.follow
    if config.init is not None:
        source = load_policy(config.init)
        follow = follow or source.follow
        if not isinstance(source.net, PolicyNet):
            raise ArtifactError(f"{config.init}: cannot continue training this policy")
        head, hidden = source.head, source.net.hidden
        say(f"starting from {config.init} (head {head.name}, gate {head.gate})")
    else:
        gate = _needs_gate(validation_items) if config.gate == "auto" else bool(config.gate)
        head = HeadConfig(name=config.head, gate=gate, cap_start=config.cap_start)
        hidden = config.hidden
    settings = RolloutSettings(
        project=config.train_projection,
        order_indicator=config.order_indicator,
        gate_discount=config.gate_discount,
        follow=follow,
    )

    checks: list[GradientCheck] = []
    if config.gradient_check:
        say("checking gradients against brute force ...")
        checks = run_gradient_checks(head)
        failed = [check for check in checks if not check.passed]
        for check in checks:
            say(f"  {check.describe()}")
        if failed:
            raise GradientCheckError(
                "gradient check failed: " + "; ".join(check.describe() for check in failed)
            )

    net = PolicyNet(N_FEATURES, head.n_outputs, hidden)
    if source is not None:
        net.load_state_dict(source.net.state_dict())
    net = net.to(device=device, dtype=dtype)
    optimizer = torch.optim.Adam(net.parameters(), lr=config.learning_rate)
    decay = config.final_learning_rate_share ** (1.0 / max(config.steps, 1))
    scheduler = torch.optim.lr_scheduler.ExponentialLR(optimizer, gamma=decay)
    if config.shift is None:
        validation_streams = ScenarioSet(
            "validation",
            seed=config.seed,
            n_scenarios=config.validation_scenarios,
            horizon_days=config.validation_days,
        ).sample(validation_items)
    else:
        validation_streams = shifted_validation_streams(
            validation_items,
            config.validation_scenarios,
            config.validation_days,
            config.shift,
            config.seed,
        )
    validation = _Validation(validation_items, validation_streams)
    classical = validation.cost(Newsvendor())
    following = validation.cost(Sensing(Newsvendor())) if config.shift is not None else None
    if following is not None:
        say(
            f"on the shifted validation scenarios: newsvendor {classical:.4f}, "
            f"newsvendor following recent sales {following:.4f}"
        )

    def validate() -> float:
        snapshot = copy.deepcopy(net).to("cpu")
        return validation.cost(LearnedPolicy(snapshot, head, follow=follow))

    history: list[dict[str, float]] = []
    best_cost, best_state = math.inf, copy.deepcopy(net.state_dict())
    batch: ItemBatch | None = None
    state: TorchState | None = None
    log_level: npt.NDArray[np.float64] | None = None
    tail = 0
    today = dt.date(2025, 1, 1)
    item_days = 0
    for step in range(1, config.steps + 1):
        if batch is None or (fixed is None and (step - 1) % config.refresh_every == 0):
            if fixed is not None:
                items = fixed
            else:
                assert family is not None
                items = family.sample(rng, config.items.per_step)
            batch = ItemBatch.from_profiles(items, config.scenarios_per_item)
            state, log_level = None, None
            tail = config.tail_days if config.tail_days is not None else default_tail_days(items)
            today = dt.date(2025, 1, 1) + dt.timedelta(days=int(rng.integers(0, 365)))
        warmup = config.warmup_days if state is None else 0
        days = warmup + config.learn_days + tail
        level = None
        if config.shift is not None:
            # Each row's level goes on from where the learned days of the last step ended.
            paths = log_level_paths(rng, batch.size, days, config.shift, log_level)
            level = np.exp(paths)
            log_level = paths[:, warmup + config.learn_days - 1]
        streams = sample_streams(
            batch.profiles, config.scenarios_per_item, days, warmup, rng, today, level
        )
        net.train()
        result = rollout(
            net,
            head,
            batch,
            streams,
            device=device,
            dtype=dtype,
            settings=settings,
            start=state,
            learn_days=warmup + config.learn_days,
        )
        optimizer.zero_grad(set_to_none=True)
        result.loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(net.parameters(), config.gradient_clip)
        optimizer.step()
        scheduler.step()
        state = result.state
        today += dt.timedelta(days=warmup + config.learn_days)
        item_days += batch.size * days

        if step % config.validate_every == 0 or step == config.steps:
            learned = validate()
            row = {
                "step": float(step),
                "train_loss": float(result.normalized.mean().item()),
                "gradient_norm": float(norm),
                "validation_cost": learned,
                "newsvendor_cost": classical,
                "order_rate": float(result.order_rate.mean().item()),
                "seconds": time.perf_counter() - started,
            }
            history.append(row)
            if learned < best_cost:
                best_cost, best_state = learned, copy.deepcopy(net.state_dict())
            say(
                f"step {step:5d}  train {row['train_loss']:.4f}  validation {learned:.4f}  "
                f"(newsvendor {classical:.4f})  {row['seconds']:.0f}s"
            )

    net.load_state_dict(best_state)
    policy = LearnedPolicy(copy.deepcopy(net).to("cpu"), head, follow=follow)
    figures = {
        "learned": best_cost,
        "newsvendor": classical,
        "relative_to_newsvendor": best_cost / classical if classical else math.nan,
    }
    if following is not None:
        figures["following_newsvendor"] = following
    return TrainingResult(
        policy=policy,
        config=config,
        history=history,
        gradient_checks=checks,
        validation=figures,
        seconds=time.perf_counter() - started,
        item_days=item_days,
        device=str(device),
        family=family,
        trained_items=[] if fixed is None else [profile.item_id for profile in fixed],
    )


def as_metadata(result: TrainingResult) -> dict[str, Any]:
    """What is saved with the weights of a trained policy."""
    return {
        "config": result.config.model_dump(mode="json"),
        "validation": result.validation,
        "seconds": result.seconds,
        "item_days": result.item_days,
        "device": result.device,
        "gradient_checks": [check.as_dict() for check in result.gradient_checks],
        "follow": result.policy.follow,
        "family": None if result.family is None else result.family.model_dump(mode="json"),
        "trained_items": result.trained_items,
        "history": result.history,
    }
