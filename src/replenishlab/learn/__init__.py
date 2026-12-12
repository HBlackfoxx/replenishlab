"""Learned policies: networks trained through the differentiable simulator.

This package needs PyTorch (the ``train`` extra). The reinforcement-learning
agents of ``replenishlab.learn.agents`` also need Stable-Baselines3 and are
imported from that module directly.
"""

from replenishlab.learn.artifact import (
    ArtifactError,
    check_policy_range,
    load_policy,
    save_policy,
    training_family,
)
from replenishlab.learn.family import ItemFamily, RangeCheck, check_training_range
from replenishlab.learn.features import ITEM_FEATURES, N_FEATURES, STATE_FEATURES
from replenishlab.learn.gradcheck import GradientCheck, run_gradient_checks
from replenishlab.learn.heads import HeadConfig, PolicyNet
from replenishlab.learn.policy import LearnedPolicy
from replenishlab.learn.report import write_training
from replenishlab.learn.rollout import RolloutResult, RolloutSettings, rollout
from replenishlab.learn.shift import ShiftConfig, log_level_paths
from replenishlab.learn.trainer import (
    GradientCheckError,
    ItemsConfig,
    TrainConfig,
    TrainingResult,
    load_train_config,
    train,
)

__all__ = [
    "ITEM_FEATURES",
    "N_FEATURES",
    "STATE_FEATURES",
    "ArtifactError",
    "GradientCheck",
    "GradientCheckError",
    "HeadConfig",
    "ItemFamily",
    "ItemsConfig",
    "LearnedPolicy",
    "PolicyNet",
    "RangeCheck",
    "RolloutResult",
    "RolloutSettings",
    "ShiftConfig",
    "TrainConfig",
    "TrainingResult",
    "check_policy_range",
    "check_training_range",
    "load_policy",
    "load_train_config",
    "log_level_paths",
    "rollout",
    "run_gradient_checks",
    "save_policy",
    "train",
    "training_family",
    "write_training",
]
