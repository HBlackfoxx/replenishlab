"""Config of the synthetic company generator.

Every field has a default, so an empty config generates a small company.
Ranges are written ``[low, high]``. Unknown keys are rejected.
"""

from __future__ import annotations

import datetime as dt
from pathlib import Path
from typing import Annotated, Literal

from pydantic import AfterValidator, BaseModel, ConfigDict, Field, ValidationError

from replenishlab.schema.config import ConfigError, format_validation_error, read_yaml_mapping


def _ordered(value: tuple[float, float]) -> tuple[float, float]:
    low, high = value
    if low > high:
        raise ValueError(f"range [{low}, {high}] has its low end above its high end")
    return value


def _positive(value: tuple[float, float]) -> tuple[float, float]:
    if value[0] <= 0:
        raise ValueError(f"range [{value[0]}, {value[1]}] must start above zero")
    return value


def _shares[K](value: dict[K, float]) -> dict[K, float]:
    if any(share < 0 for share in value.values()) or sum(value.values()) <= 0:
        raise ValueError("shares must be non-negative and not all zero")
    return value


Interval = Annotated[tuple[float, float], AfterValidator(_ordered)]
"""A range sampled uniformly."""

LogInterval = Annotated[tuple[float, float], AfterValidator(_ordered), AfterValidator(_positive)]
"""A range sampled log-uniformly, so it must be positive."""

Share = Annotated[float, Field(ge=0.0, le=1.0)]


class _Model(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class DemandConfig(_Model):
    """Two families of items: fast movers (negative binomial) and slow movers (hurdle)."""

    slow_mover_share: Share = 0.35
    fast_level: LogInterval = (1.0, 100.0)
    fast_variance_to_mean: LogInterval = (1.0, 8.0)
    slow_adi: LogInterval = (1.5, 12.0)
    slow_size_mean: LogInterval = (1.0, 12.0)
    slow_size_variance_to_mean: LogInterval = (1.0, 6.0)
    weekday_amplitude: Interval = (0.0, 0.5)
    yearly_amplitude: Interval = (0.0, 0.5)


class LeadTimeConfig(_Model):
    supplier_mean_days: LogInterval = (2.0, 30.0)
    supplier_cv: Interval = (0.0, 0.5)
    item_factor: LogInterval = (0.8, 1.2)


class ConstraintConfig(_Model):
    pack_share: Share = 0.5
    pack_sizes: tuple[int, ...] = (6, 10, 12, 20, 24, 50, 100)
    pack_max_days_of_demand: float = Field(default=5.0, gt=0.0)
    moq_share: Share = 0.3
    moq_days: Interval = (2.0, 15.0)
    max_order_share: Share = 0.1
    max_order_days: float = Field(default=90.0, gt=0.0)


PolicyType = Literal["min_max", "reorder_point_fixed_qty", "order_up_to"]


def _default_type_shares() -> dict[PolicyType, float]:
    return {"min_max": 0.6, "reorder_point_fixed_qty": 0.2, "order_up_to": 0.2}


class PolicyConfig(_Model):
    """The ordering rules the synthetic company follows."""

    type_shares: Annotated[dict[PolicyType, float], AfterValidator(_shares)] = Field(
        default_factory=_default_type_shares
    )
    safety_factor: Interval = (0.0, 2.5)
    cycle_days: LogInterval = (7.0, 30.0)
    daily_review_share: Share = 0.7
    periodic_review_days: int = Field(default=7, ge=1)


class ItemConfig(_Model):
    unit_cost: LogInterval = (0.5, 200.0)
    markup: Interval = (0.15, 1.0)


class OutputConfig(_Model):
    """Switch tables off to produce a company with poorer data."""

    stockout_flags: bool = True
    stock_snapshots: bool = True
    current_policy: bool = True
    true_demand: bool = True
    stock_adjustments: bool = False


class AnomalyConfig(_Model):
    """Ways a real company departs from what its tables say. All off by default.

    **Shrinkage**: stock that disappears without a sale (theft, scrap, a count
    correction). Each item loses a share of its usual stock a few times a
    year. The losses are written to the truth folder, and to the canonical
    ``stock_adjustments`` table only when ``outputs.stock_adjustments`` is on.

    **Overrides**: the planner changes the quantity the stated rule asked for,
    on a share of the orders.
    """

    shrinkage_events_per_year: float = Field(default=0.0, ge=0.0)
    shrinkage_fraction: Interval = (0.05, 0.3)
    override_share: Share = 0.0
    override_factor: LogInterval = (0.3, 3.0)


class SynthConfig(_Model):
    name: str = "synthetic-company"
    seed: int = Field(default=0, ge=0)
    n_items: int = Field(default=200, ge=1)
    history_days: int = Field(default=730, ge=1)
    start_date: dt.date = dt.date(2025, 1, 1)
    warmup_days: int = Field(default=90, ge=0)
    n_suppliers: int = Field(default=8, ge=1)
    n_categories: int = Field(default=6, ge=1)
    currency: str = "EUR"
    shortage_mode: Literal["lost_sales", "backlog"] = "lost_sales"
    holding_rate_per_year: float = Field(default=0.25, ge=0.0)
    items: ItemConfig = ItemConfig()
    demand: DemandConfig = DemandConfig()
    lead_time: LeadTimeConfig = LeadTimeConfig()
    constraints: ConstraintConfig = ConstraintConfig()
    policy: PolicyConfig = PolicyConfig()
    outputs: OutputConfig = OutputConfig()
    anomalies: AnomalyConfig = AnomalyConfig()


def load_synth_config(path: Path | None) -> SynthConfig:
    """Load a generator config from YAML; None gives the defaults."""
    if path is None:
        return SynthConfig()
    try:
        return SynthConfig.model_validate(read_yaml_mapping(path))
    except ValidationError as error:
        raise ConfigError(format_validation_error(error, str(path))) from error
