"""Item profiles on disk: one JSON file a later command can load back.

The file holds everything the simulator needs about each item and nothing
about how it was estimated; the calibration report holds that.
"""

from __future__ import annotations

import json
import math
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from replenishlab.provenance import current_provenance
from replenishlab.sim import (
    BulkDemand,
    DemandModel,
    HurdleDemand,
    ItemProfile,
    NegativeBinomialDemand,
    ScaledDemand,
    Seasonality,
)

PROFILES_FORMAT = 1


def _finite(value: float) -> float | None:
    """JSON has no infinity: an infinite value is written as null."""
    return None if math.isinf(value) else value


def _infinite(value: Any) -> float:
    return math.inf if value is None else float(value)


def model_to_dict(model: DemandModel) -> dict[str, object]:
    if isinstance(model, BulkDemand):
        return {
            "family": "bulk",
            "probability": model.probability,
            "sizes": list(model.sizes),
            "regular": model_to_dict(model.regular),
        }
    if isinstance(model, ScaledDemand):
        return {"family": "scaled", "unit": model.unit, "counts": model_to_dict(model.counts)}
    season = {
        "weekday": list(model.seasonality.weekday),
        "month": list(model.seasonality.month),
    }
    if isinstance(model, HurdleDemand):
        return {
            "family": "hurdle",
            "occurrence": model.occurrence,
            "size_mean": model.size_mean,
            "size_dispersion": _finite(model.size_dispersion),
            **season,
        }
    if isinstance(model, NegativeBinomialDemand):
        return {
            "family": "negative_binomial",
            "level": model.level,
            "dispersion": _finite(model.dispersion),
            **season,
        }
    raise TypeError(f"cannot store a demand model of type {type(model).__name__}")


def model_from_dict(data: dict[str, Any]) -> DemandModel:
    family = data.get("family")
    if family == "bulk":
        return BulkDemand(
            model_from_dict(data["regular"]),
            float(data["probability"]),
            tuple(float(size) for size in data["sizes"]),
        )
    if family == "scaled":
        return ScaledDemand(model_from_dict(data["counts"]), float(data["unit"]))
    season = Seasonality(
        tuple(float(f) for f in data["weekday"]), tuple(float(f) for f in data["month"])
    )
    if family == "hurdle":
        return HurdleDemand(
            float(data["occurrence"]),
            float(data["size_mean"]),
            _infinite(data["size_dispersion"]),
            season,
        )
    if family == "negative_binomial":
        return NegativeBinomialDemand(float(data["level"]), _infinite(data["dispersion"]), season)
    raise ValueError(f"unknown demand model family {family!r}")


def profile_to_dict(profile: ItemProfile) -> dict[str, object]:
    return {
        "item_id": profile.item_id,
        "location_id": profile.location_id,
        "demand": model_to_dict(profile.demand),
        "lead_time_pmf": list(profile.lead_time_pmf),
        "holding_cost": profile.holding_cost,
        "shortage_cost": profile.shortage_cost,
        "fixed_order_cost": profile.fixed_order_cost,
        "shortage_mode": profile.shortage_mode,
        "pack_size": profile.pack_size,
        "moq": profile.moq,
        "max_order_qty": _finite(profile.max_order_qty),
        "integer_units": profile.integer_units,
        "review_period_days": profile.review_period_days,
        "yield_values": list(profile.yield_values),
        "yield_pmf": list(profile.yield_pmf),
    }


def profile_from_dict(data: dict[str, Any]) -> ItemProfile:
    return ItemProfile(
        item_id=str(data["item_id"]),
        location_id=str(data["location_id"]),
        demand=model_from_dict(data["demand"]),
        lead_time_pmf=tuple(float(p) for p in data["lead_time_pmf"]),
        holding_cost=float(data["holding_cost"]),
        shortage_cost=float(data["shortage_cost"]),
        fixed_order_cost=float(data["fixed_order_cost"]),
        shortage_mode=data["shortage_mode"],
        pack_size=float(data["pack_size"]),
        moq=float(data["moq"]),
        max_order_qty=_infinite(data["max_order_qty"]),
        integer_units=bool(data["integer_units"]),
        review_period_days=int(data["review_period_days"]),
        yield_values=tuple(float(v) for v in data["yield_values"]),
        yield_pmf=tuple(float(p) for p in data["yield_pmf"]),
    )


def save_profiles(path: Path, profiles: Sequence[ItemProfile], *, dataset: str) -> None:
    content = {
        "format": PROFILES_FORMAT,
        "dataset": dataset,
        "provenance": current_provenance().as_dict(),
        "profiles": [profile_to_dict(profile) for profile in profiles],
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(content, indent=1) + "\n", encoding="utf-8", newline="\n")


def load_profiles(path: Path) -> list[ItemProfile]:
    """Read a profiles file written by ``save_profiles``."""
    content = json.loads(path.read_text(encoding="utf-8"))
    if content.get("format") != PROFILES_FORMAT:
        raise ValueError(
            f"{path}: profiles format {content.get('format')!r}, expected {PROFILES_FORMAT}"
        )
    return [profile_from_dict(entry) for entry in content["profiles"]]
