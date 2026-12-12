"""Saved policies: weights that cannot be separated from where they came from (FR-LRN-06).

A policy file holds the network's weights together with everything needed to
use them correctly and to judge them: the feature list they expect, the action
head, the training config and seed, the randomized family they were trained on,
the validation result, and the version of the code. A file without that
metadata is refused.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any

import torch

from replenishlab.learn.family import ItemFamily, RangeCheck
from replenishlab.learn.features import FEATURES_VERSION, ITEM_FEATURES, N_FEATURES, STATE_FEATURES
from replenishlab.learn.heads import HeadConfig, PolicyNet
from replenishlab.learn.policy import LearnedPolicy
from replenishlab.provenance import current_provenance
from replenishlab.sim import ItemProfile

ARTIFACT_FORMAT = 1
_REQUIRED = ("format", "features_version", "features", "head", "hidden", "weights", "metadata")
_REQUIRED_METADATA = ("config", "validation", "provenance")


class ArtifactError(ValueError):
    """A policy file that cannot be trusted: incomplete, or made for other features."""


def save_policy(path: Path, policy: LearnedPolicy, metadata: dict[str, Any]) -> None:
    """Write a policy and its metadata to one file.

    ``metadata`` must hold at least the training ``config`` and the
    ``validation`` result; the code version is added here.
    """
    net = policy.net
    if not isinstance(net, PolicyNet):
        raise ArtifactError("only a PolicyNet can be saved")
    complete = {**metadata, "provenance": current_provenance().as_dict()}
    missing = [key for key in _REQUIRED_METADATA if key not in complete]
    if missing:
        raise ArtifactError(f"metadata lacks: {', '.join(missing)}")
    content = {
        "format": ARTIFACT_FORMAT,
        "features_version": FEATURES_VERSION,
        "features": [*ITEM_FEATURES, *STATE_FEATURES],
        "head": policy.head.as_dict(),
        "follow": policy.follow,
        "hidden": list(net.hidden),
        "precision": str(policy.dtype).removeprefix("torch."),
        "weights": {name: value.cpu() for name, value in net.state_dict().items()},
        "metadata": complete,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(content, path)


def load_policy(path: Path, *, device: str = "cpu") -> LearnedPolicy:
    """Read a policy file. Refuses a file without metadata or with another feature list."""
    try:
        content = torch.load(path, map_location="cpu", weights_only=True)
    except Exception as error:
        raise ArtifactError(f"{path}: not a policy file ({error})") from error
    if not isinstance(content, dict):
        raise ArtifactError(f"{path}: not a policy file")
    missing = [key for key in _REQUIRED if key not in content]
    if missing:
        raise ArtifactError(f"{path}: the policy file lacks {', '.join(missing)}")
    if content["format"] != ARTIFACT_FORMAT:
        raise ArtifactError(
            f"{path}: policy format {content['format']!r}, expected {ARTIFACT_FORMAT}"
        )
    metadata = content["metadata"]
    lacking = [key for key in _REQUIRED_METADATA if key not in (metadata or {})]
    if lacking:
        raise ArtifactError(
            f"{path}: the policy has no {', '.join(lacking)} in its metadata and is refused"
        )
    expected = [*ITEM_FEATURES, *STATE_FEATURES]
    if content["features_version"] != FEATURES_VERSION or content["features"] != expected:
        raise ArtifactError(
            f"{path}: the policy was trained on another feature list than this version computes"
        )
    head = HeadConfig(**content["head"])
    net = PolicyNet(N_FEATURES, head.n_outputs, tuple(content["hidden"]))
    net.load_state_dict(content["weights"])
    if content.get("precision") == "float64":
        net = net.double()
    # A file written before policies could follow recent sales holds one that does not.
    follow = bool(content.get("follow", False))
    return LearnedPolicy(net, head, device=device, metadata=metadata, follow=follow)


def training_family(policy: LearnedPolicy) -> ItemFamily | None:
    """The randomized family a policy was trained on, or None when it had a fixed item list."""
    family = policy.metadata.get("family")
    return None if family is None else ItemFamily.model_validate(family)


def check_policy_range(policy: LearnedPolicy, profiles: Sequence[ItemProfile]) -> list[RangeCheck]:
    """Whether each item lies inside what the policy was trained on (FR-CAL-07).

    A policy trained on a fixed list of items has no range: only those very
    items count as inside.
    """
    family = training_family(policy)
    if family is not None:
        return [family.check(profile) for profile in profiles]
    trained = set(policy.metadata.get("trained_items", []))
    return [
        RangeCheck(
            profile.item_id,
            profile.location_id,
            profile.item_id in trained,
            ()
            if profile.item_id in trained
            else ("not one of the items the policy was trained on",),
        )
        for profile in profiles
    ]
