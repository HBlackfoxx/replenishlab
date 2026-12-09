"""Generate a synthetic company: canonical tables with known ground truth (FR-ING-07).

Item parameters, demand and lead times are sampled here. The company's
history is then produced by the simulator (``replenishlab.sim``) running the
company's own ordering rules, so the generated history and every later
simulation share one implementation of the dynamics and of the constraint layer.
"""

from __future__ import annotations

import datetime as dt
import json
import math
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np
import numpy.typing as npt
import pandas as pd
import yaml

from replenishlab.provenance import current_provenance
from replenishlab.schema.config import CONFIG_FILE_NAME
from replenishlab.sim import (
    Calendar,
    DemandModel,
    HurdleDemand,
    ItemBatch,
    ItemProfile,
    NegativeBinomialDemand,
    Observation,
    Seasonality,
    SimState,
    Streams,
    demand_class,
    simulate,
)
from replenishlab.synth.config import PolicyType, SynthConfig

FloatArray = npt.NDArray[np.float64]
IntArray = npt.NDArray[np.int64]

TRUTH_DIR = "ground_truth"

_POLICY_TYPES: tuple[PolicyType, ...] = ("min_max", "reorder_point_fixed_qty", "order_up_to")
_MIN_MAX, _FIXED_QTY, _ORDER_UP_TO = 0, 1, 2


@dataclass
class SyntheticCompany:
    """Canonical tables, the truth behind them, and the dataset config to write beside them.

    ``profiles`` are the true item profiles the history was simulated with. They
    are not written anywhere; tests compare calibrated profiles with them.
    """

    config: SynthConfig
    tables: dict[str, pd.DataFrame]
    truth: dict[str, pd.DataFrame]
    dataset_config: dict[str, object]
    profiles: list[ItemProfile]


@dataclass
class _History:
    """What happened day by day, and every order placed (item, quantity, day, arrival day)."""

    served: FloatArray
    end_stock: FloatArray
    shortfall: FloatArray
    stock_change: FloatArray
    order_item: IntArray
    order_qty: FloatArray
    order_day: IntArray
    order_arrival: IntArray


class _CompanyRules:
    """The company's stated ordering rules, followed exactly.

    A controller for the simulator: min/max, reorder point with a fixed
    quantity, or order-up-to, depending on the item. With ``override`` (one
    factor per item and day) the planner multiplies what the rule asks for.
    """

    history_days = 0

    def __init__(
        self,
        kind: IntArray,
        trigger: FloatArray,
        up_to: FloatArray,
        fixed_qty: FloatArray,
        override: FloatArray | None = None,
    ) -> None:
        self.kind, self.trigger, self.up_to, self.fixed_qty = kind, trigger, up_to, fixed_qty
        self.override = override

    def reset(self, batch: ItemBatch) -> None:
        """Nothing to prepare: one row per item, in item order."""

    def act(self, observation: Observation) -> FloatArray:
        position = observation.position
        wanted = np.where(self.kind == _FIXED_QTY, self.fixed_qty, self.up_to - position)
        order = np.nan_to_num(np.where(position <= self.trigger, wanted, 0.0))
        if self.override is not None:
            order = order * self.override[:, observation.day]
        return order


def _run_history(
    profiles: Sequence[ItemProfile],
    demand: FloatArray,
    lead: IntArray,
    first_day: dt.date,
    warmup_days: int,
    rules: _CompanyRules,
    opening_stock: FloatArray,
    *,
    stock_adjustment: FloatArray | None = None,
) -> _History:
    """Simulate the company from its opening stock, with an empty pipeline."""
    n = len(profiles)
    streams = Streams(
        demand=demand,
        lead_time=lead,
        start_date=first_day,
        warmup_days=warmup_days,
        n_items=n,
        n_scenarios=1,
        name="synthetic history",
        stock_adjustment=stock_adjustment,
    )
    start = SimState(on_hand=opening_stock, backlog=np.zeros(n), pipeline=np.zeros((n, 1)))
    trajectory = simulate(
        ItemBatch.from_profiles(profiles), streams, rules, start=start, record=True
    )
    records = trajectory.records
    day, item = np.nonzero(records["order"].T)
    return _History(
        served=records["sales"],
        end_stock=records["on_hand"],
        shortfall=records["unmet"],
        stock_change=records["stock_change"],
        order_item=item,
        order_qty=records["order"][item, day],
        order_day=day,
        order_arrival=day + lead[item, day],
    )


def lead_time_pmf(mean: float, cv: float) -> FloatArray:
    """Exact distribution of a lead time in days; entry ``k`` is P(lead time = k + 1 days).

    A lead time is a log-normal draw with the given mean and coefficient of
    variation, rounded to whole days (half up), at least one day, and at most
    the last day of the returned support.
    """
    if cv <= 0:
        point = np.zeros(max(1, math.floor(mean + 0.5)))
        point[-1] = 1.0
        return point
    sigma = math.sqrt(math.log1p(cv * cv))
    mu = math.log(mean) - 0.5 * sigma * sigma
    longest = max(1, math.ceil(mean * math.exp(3.5 * sigma))) + 1
    edges = np.arange(1, longest) + 0.5
    cdf = np.array(
        [0.5 * (1.0 + math.erf((math.log(edge) - mu) / (sigma * math.sqrt(2.0)))) for edge in edges]
    )
    return np.diff(np.concatenate(([0.0], cdf, [1.0])))


def _sample_lead_times(rng: np.random.Generator, mean: float, cv: float, size: int) -> IntArray:
    longest = len(lead_time_pmf(mean, cv))
    if cv <= 0:
        return np.full(size, longest, dtype=np.int64)
    sigma = math.sqrt(math.log1p(cv * cv))
    draws = mean * np.exp(sigma * rng.standard_normal(size) - 0.5 * sigma * sigma)
    return np.clip(np.floor(draws + 0.5), 1, longest).astype(np.int64)


def _uniform(rng: np.random.Generator, interval: tuple[float, float], size: int) -> FloatArray:
    return np.asarray(rng.uniform(interval[0], interval[1], size), dtype=np.float64)


def _log_uniform(rng: np.random.Generator, interval: tuple[float, float], size: int) -> FloatArray:
    return np.exp(rng.uniform(math.log(interval[0]), math.log(interval[1]), size))


def _dispersion(mean: float, variance_to_mean: float) -> float:
    """Negative binomial dispersion k (variance = mean + mean²/k); infinite means Poisson."""
    if variance_to_mean <= 1.0 + 1e-9 or mean <= 0:
        return math.inf
    return mean / (variance_to_mean - 1.0)


def _shape(values: FloatArray) -> FloatArray:
    """Centre a pattern on zero and scale its largest absolute value to one."""
    centred = values - values.mean()
    return np.asarray(centred / np.abs(centred).max(), dtype=np.float64)


def generate_company(config: SynthConfig) -> SyntheticCompany:
    """Generate a company from a config. The same config gives the same company."""
    n = config.n_items
    total_days = config.warmup_days + config.history_days
    window = slice(config.warmup_days, total_days)
    first_day = pd.Timestamp(config.start_date) - pd.Timedelta(days=config.warmup_days)
    dates = pd.date_range(first_day, periods=total_days, freq="D", unit="s")
    calendar = Calendar.from_start(first_day.date(), total_days)

    # The anomaly stream is the fourth child, so switching anomalies on changes nothing else.
    params_seed, demand_seed, lead_seed, anomaly_seed = np.random.SeedSequence(config.seed).spawn(4)
    rng = np.random.default_rng(params_seed)

    # --- Items: money, grouping ------------------------------------------------------
    item_ids = np.array([f"SKU{index:05d}" for index in range(1, n + 1)], dtype=object)
    unit_cost = np.round(_log_uniform(rng, config.items.unit_cost, n), 2)
    unit_cost = np.maximum(unit_cost, 0.01)
    unit_price = np.round(unit_cost * (1.0 + _uniform(rng, config.items.markup, n)), 2)
    category = rng.integers(0, config.n_categories, n)
    supplier = rng.integers(0, config.n_suppliers, n)

    # --- Demand models ---------------------------------------------------------------
    demand_cfg = config.demand
    slow = rng.random(n) < demand_cfg.slow_mover_share
    level = _log_uniform(rng, demand_cfg.fast_level, n)
    variance_to_mean = _log_uniform(rng, demand_cfg.fast_variance_to_mean, n)
    occurrence = 1.0 / _log_uniform(rng, demand_cfg.slow_adi, n)
    size_mean = _log_uniform(rng, demand_cfg.slow_size_mean, n)
    size_variance_to_mean = _log_uniform(rng, demand_cfg.slow_size_variance_to_mean, n)
    weekday_amplitude = _uniform(rng, demand_cfg.weekday_amplitude, n)
    yearly_amplitude = _uniform(rng, demand_cfg.yearly_amplitude, n)

    weekday_shapes = np.array([_shape(rng.normal(size=7)) for _ in range(config.n_categories)])
    months = np.arange(12)
    month_shapes = np.array(
        [
            _shape(np.cos(2 * np.pi * (months - rng.uniform(0, 12)) / 12) + rng.normal(0, 0.3, 12))
            for _ in range(config.n_categories)
        ]
    )
    weekday_factor = 1.0 + weekday_amplitude[:, None] * weekday_shapes[category]
    month_factor = 1.0 + yearly_amplitude[:, None] * month_shapes[category]

    demand = np.zeros((n, total_days))
    mean_by_day = np.zeros((n, total_days))
    variance_by_day = np.zeros((n, total_days))
    base_mean = np.zeros(n)
    base_std = np.zeros(n)
    adi = np.zeros(n)
    cv2 = np.zeros(n)
    dispersion = np.full(n, np.nan)
    size_dispersion = np.full(n, np.nan)
    models: list[DemandModel] = []
    for index, child in enumerate(demand_seed.spawn(n)):
        item_rng = np.random.default_rng(child)
        seasonality = Seasonality(
            tuple(float(f) for f in weekday_factor[index]),
            tuple(float(f) for f in month_factor[index]),
        )
        model: DemandModel
        if slow[index]:
            k = _dispersion(size_mean[index] - 1.0, size_variance_to_mean[index])
            hurdle = HurdleDemand(float(occurrence[index]), float(size_mean[index]), k, seasonality)
            adi[index] = 1.0 / occurrence[index]
            cv2[index] = hurdle.size_variance / size_mean[index] ** 2
            size_dispersion[index] = k
            model = hurdle
        else:
            k = _dispersion(level[index], variance_to_mean[index])
            model = NegativeBinomialDemand(float(level[index]), k, seasonality)
            zero = math.exp(-level[index]) if math.isinf(k) else (k / (k + level[index])) ** k
            adi[index] = 1.0 / (1.0 - zero)
            positive_mean = level[index] / (1.0 - zero)
            positive_second = (model.base_variance + level[index] ** 2) / (1.0 - zero)
            cv2[index] = positive_second / positive_mean**2 - 1.0
            dispersion[index] = k
        demand[index] = model.sample(item_rng, calendar)
        mean_by_day[index] = model.mean(calendar)
        variance_by_day[index] = model.variance(calendar)
        base_mean[index] = model.base_mean
        base_std[index] = math.sqrt(model.base_variance)
        models.append(model)

    # --- Lead times ------------------------------------------------------------------
    lead_cfg = config.lead_time
    supplier_mean = _log_uniform(rng, lead_cfg.supplier_mean_days, config.n_suppliers)
    supplier_cv = _uniform(rng, lead_cfg.supplier_cv, config.n_suppliers)
    lead_mean_parameter = supplier_mean[supplier] * _log_uniform(rng, lead_cfg.item_factor, n)
    lead_cv_parameter = supplier_cv[supplier]
    lead = np.zeros((n, total_days), dtype=np.int64)
    lead_mean = np.zeros(n)
    lead_std = np.zeros(n)
    pmf_rows: list[tuple[str, int, float]] = []
    lead_pmfs: list[tuple[float, ...]] = []
    for index, child in enumerate(lead_seed.spawn(n)):
        mean, cv = float(lead_mean_parameter[index]), float(lead_cv_parameter[index])
        lead[index] = _sample_lead_times(np.random.default_rng(child), mean, cv, total_days)
        pmf = lead_time_pmf(mean, cv)
        lead_pmfs.append(tuple(float(p) for p in pmf))
        days = np.arange(1, len(pmf) + 1)
        lead_mean[index] = float(pmf @ days)
        lead_std[index] = math.sqrt(max(float(pmf @ days**2) - lead_mean[index] ** 2, 0.0))
        pmf_rows.extend(
            (str(item_ids[index]), int(lead_days), float(p))
            for lead_days, p in zip(days, pmf, strict=True)
            if p > 0
        )
    quoted_days = np.maximum(1, np.floor(supplier_mean[supplier] + 0.5)).astype(np.int64)

    # --- Order constraints -----------------------------------------------------------
    limits = config.constraints
    pack_size = np.ones(n)
    wants_pack = rng.random(n) < limits.pack_share
    pack_choice = rng.random(n)
    for index in np.nonzero(wants_pack)[0].tolist():
        allowed = [
            size
            for size in limits.pack_sizes
            if size <= limits.pack_max_days_of_demand * base_mean[index]
        ]
        if allowed:
            pack_size[index] = allowed[int(pack_choice[index] * len(allowed))]
    wants_moq = rng.random(n) < limits.moq_share
    moq_days = _uniform(rng, limits.moq_days, n)
    moq = np.where(wants_moq, pack_size * np.ceil(moq_days * base_mean / pack_size), 0.0)
    wants_cap = rng.random(n) < limits.max_order_share
    cap = pack_size * np.floor(limits.max_order_days * base_mean / pack_size)
    cap = np.where(wants_cap, np.maximum(cap, np.maximum(moq, pack_size)), np.inf)

    # --- The company's ordering rules ------------------------------------------------
    rules = config.policy
    shares = np.array([rules.type_shares.get(name, 0.0) for name in _POLICY_TYPES])
    kind = rng.choice(len(_POLICY_TYPES), size=n, p=shares / shares.sum())
    review = np.where(rng.random(n) < rules.daily_review_share, 1, rules.periodic_review_days)
    review = np.where(kind == _ORDER_UP_TO, rules.periodic_review_days, review)
    safety_factor = _uniform(rng, rules.safety_factor, n)
    cycle_days = _log_uniform(rng, rules.cycle_days, n)

    protection = lead_mean + review
    protection_mean = base_mean * protection
    protection_std = np.sqrt(protection * base_std**2 + base_mean**2 * lead_std**2)
    target = np.maximum(0.0, np.floor(protection_mean + safety_factor * protection_std + 0.5))
    cycle_qty = np.floor(cycle_days * base_mean + 0.5)

    reorder_point = np.where(kind == _ORDER_UP_TO, np.nan, target)
    up_to = np.where(
        kind == _MIN_MAX,
        target + np.maximum(cycle_qty, np.maximum(pack_size, moq)),
        np.where(kind == _ORDER_UP_TO, np.maximum(target, 1.0), np.nan),
    )
    fixed_qty = np.minimum(
        np.maximum(moq, pack_size * np.ceil(np.maximum(cycle_qty, 1.0) / pack_size)),
        np.where(np.isinf(cap), np.inf, pack_size * np.floor(cap / pack_size)),
    )
    fixed_qty = np.where(kind == _FIXED_QTY, fixed_qty, np.nan)

    # --- History: receive, review and order, demand ----------------------------------
    backlog_mode = config.shortage_mode == "backlog"
    profiles = [
        ItemProfile(
            item_id=str(item_ids[index]),
            demand=models[index],
            lead_time_pmf=(0.0, *lead_pmfs[index]),
            holding_cost=float(unit_cost[index]) * config.holding_rate_per_year / 365.0,
            shortage_cost=max(float(unit_price[index] - unit_cost[index]), 0.0),
            shortage_mode=config.shortage_mode,
            pack_size=float(pack_size[index]),
            moq=float(moq[index]),
            max_order_qty=float(cap[index]),
            review_period_days=int(review[index]),
        )
        for index in range(n)
    ]
    opening_stock = np.where(
        kind == _FIXED_QTY, target + np.nan_to_num(fixed_qty), np.nan_to_num(up_to)
    )
    anomalies = config.anomalies
    anomaly_rng = np.random.default_rng(anomaly_seed)
    shrinkage: FloatArray | None = None
    if anomalies.shrinkage_events_per_year > 0:
        happens = anomaly_rng.random((n, total_days)) < anomalies.shrinkage_events_per_year / 365.0
        share = anomaly_rng.uniform(*anomalies.shrinkage_fraction, (n, total_days))
        shrinkage = -np.floor(happens * share * opening_stock[:, None] + 0.5)
    override: FloatArray | None = None
    if anomalies.override_share > 0:
        changed = anomaly_rng.random((n, total_days)) < anomalies.override_share
        low, high = anomalies.override_factor
        factor = np.exp(anomaly_rng.uniform(math.log(low), math.log(high), (n, total_days)))
        override = np.where(changed, factor, 1.0)
    company_rules = _CompanyRules(
        kind=kind,
        trigger=np.nan_to_num(reorder_point, nan=np.inf),
        up_to=up_to,
        fixed_qty=fixed_qty,
        override=override,
    )
    history = _run_history(
        profiles,
        demand,
        lead,
        first_day.date(),
        config.warmup_days,
        company_rules,
        opening_stock,
        stock_adjustment=shrinkage,
    )
    served, end_stock, shortfall = history.served, history.end_stock, history.shortfall

    # --- Canonical tables ------------------------------------------------------------
    window_dates = dates[window]
    supplier_ids = np.array([f"SUP{index:02d}" for index in range(1, config.n_suppliers + 1)])
    category_ids = np.array([f"CAT{index:02d}" for index in range(1, config.n_categories + 1)])
    tables: dict[str, pd.DataFrame] = {}
    tables["items"] = pd.DataFrame(
        {
            "item_id": item_ids,
            "unit_cost": unit_cost,
            "unit_price": unit_price,
            "pack_size": pack_size.astype(np.int64),
            "moq": moq.astype(np.int64),
            "max_order_qty": np.where(np.isinf(cap), np.nan, cap),
            "integer_units": True,
            "supplier_id": supplier_ids[supplier],
            "category": category_ids[category],
            "description": [f"Synthetic item {index}" for index in range(1, n + 1)],
        }
    )

    recorded = (demand if backlog_mode else served)[:, window]
    out_of_stock = end_stock[:, window] == 0
    keep = recorded > 0
    if config.outputs.stockout_flags:
        keep = keep | out_of_stock
    day_index, item_index = np.nonzero(keep.T)
    demand_table = pd.DataFrame(
        {
            "date": window_dates[day_index],
            "item_id": item_ids[item_index],
            "quantity": recorded[item_index, day_index].astype(np.int64),
        }
    )
    if config.outputs.stockout_flags:
        demand_table["stockout_flag"] = out_of_stock[item_index, day_index]
    tables["demand"] = demand_table

    placed_item, placed_qty = history.order_item, history.order_qty
    placed_day, arrival = history.order_day, history.order_arrival
    exported = arrival >= config.warmup_days
    placed_item, placed_qty = placed_item[exported], placed_qty[exported]
    placed_day, arrival = placed_day[exported], arrival[exported]
    received = arrival < total_days
    order_dates = pd.Series(dates[placed_day])
    tables["purchase_orders"] = pd.DataFrame(
        {
            "po_line_id": [f"PO{index:07d}" for index in range(1, len(placed_item) + 1)],
            "item_id": item_ids[placed_item],
            "order_date": order_dates,
            "receipt_date": pd.Series(dates[np.minimum(arrival, total_days - 1)]).where(received),
            "quantity_ordered": placed_qty.astype(np.int64),
            "quantity_received": pd.Series(placed_qty).where(received).astype("Int64"),
            "promised_date": order_dates + pd.to_timedelta(quoted_days[placed_item], unit="D"),
            "supplier_id": supplier_ids[supplier[placed_item]],
        }
    )

    if config.outputs.stock_snapshots:
        tables["stock_snapshots"] = pd.DataFrame(
            {
                "date": np.repeat(window_dates.to_numpy(), n),
                "item_id": np.tile(item_ids, config.history_days),
                "on_hand": end_stock[:, window].T.reshape(-1).astype(np.int64),
            }
        )
    if config.outputs.current_policy:
        tables["current_policy"] = pd.DataFrame(
            {
                "item_id": item_ids,
                "policy_type": np.array(_POLICY_TYPES, dtype=object)[kind],
                "min_qty": pd.Series(reorder_point).astype("Int64"),
                "max_qty": pd.Series(up_to).astype("Int64"),
                "order_qty": pd.Series(fixed_qty).astype("Int64"),
                "review_period_days": review,
            }
        )

    adjustments: pd.DataFrame | None = None
    if shrinkage is not None:
        change = history.stock_change[:, window]
        day_index, item_index = np.nonzero(change.T)
        adjustments = pd.DataFrame(
            {
                "date": window_dates[day_index],
                "item_id": item_ids[item_index],
                "quantity": change[item_index, day_index].astype(np.int64),
                "reason": "shrinkage",
            }
        )
        if config.outputs.stock_adjustments:
            tables["stock_adjustments"] = adjustments

    # --- Ground truth ----------------------------------------------------------------
    true_demand = demand[:, window]
    total_demand = true_demand.sum(axis=1)
    orders_in_window = np.bincount(
        history.order_item[history.order_day >= config.warmup_days], minlength=n
    )
    truth: dict[str, pd.DataFrame] = {}
    truth["items_truth"] = pd.DataFrame(
        {
            "item_id": item_ids,
            "demand_model": np.where(
                slow, "hurdle", np.where(np.isinf(dispersion), "poisson", "negative_binomial")
            ),
            "level": np.where(slow, np.nan, level),
            "dispersion": np.where(np.isinf(dispersion), np.nan, dispersion),
            "occurrence_probability": np.where(slow, occurrence, np.nan),
            "size_mean": np.where(slow, size_mean, np.nan),
            "size_dispersion": np.where(np.isinf(size_dispersion), np.nan, size_dispersion),
            "weekday_amplitude": weekday_amplitude,
            "yearly_amplitude": yearly_amplitude,
            "mean_daily_demand": mean_by_day[:, window].mean(axis=1),
            "std_daily_demand": np.sqrt(
                variance_by_day[:, window].mean(axis=1) + mean_by_day[:, window].var(axis=1)
            ),
            "adi": adi,
            "cv2": cv2,
            "demand_class": [demand_class(a, c) for a, c in zip(adi, cv2, strict=True)],
            "lead_time_mean": lead_mean,
            "lead_time_std": lead_std,
            "policy_type": np.array(_POLICY_TYPES, dtype=object)[kind],
            "safety_factor": safety_factor,
            "review_period_days": review,
            "realized_fill_rate": np.divide(
                served[:, window].sum(axis=1),
                total_demand,
                out=np.full(n, np.nan),
                where=total_demand > 0,
            ),
            "realized_average_stock": end_stock[:, window].mean(axis=1),
            "realized_orders": orders_in_window,
            "realized_unmet_units": shortfall[:, window].sum(axis=1),
            "realized_stockout_day_share": out_of_stock.mean(axis=1),
        }
    )
    truth["seasonal_factors"] = pd.DataFrame(
        {
            "item_id": np.repeat(item_ids, 19),
            "kind": np.tile(np.array(["weekday"] * 7 + ["month"] * 12, dtype=object), n),
            "index": np.tile(np.concatenate([np.arange(7), np.arange(1, 13)]), n),
            "factor": np.concatenate([weekday_factor, month_factor], axis=1).reshape(-1),
        }
    )
    truth["lead_time_pmf"] = pd.DataFrame(pmf_rows, columns=["item_id", "days", "probability"])
    if adjustments is not None:
        truth["stock_adjustments"] = adjustments
    if config.outputs.true_demand:
        day_index, item_index = np.nonzero((true_demand > 0).T)
        truth["true_demand"] = pd.DataFrame(
            {
                "date": window_dates[day_index],
                "item_id": item_ids[item_index],
                "demand": true_demand[item_index, day_index].astype(np.int64),
            }
        )

    dataset_config: dict[str, object] = {
        "dataset": {"name": config.name, "currency": config.currency},
        "costs": {
            "holding_rate_per_year": config.holding_rate_per_year,
            "fixed_order_cost": 0.0,
            "shortage": {"mode": config.shortage_mode, "method": "margin"},
        },
        "review_period_days": 1,
    }
    return SyntheticCompany(
        config=config,
        tables=tables,
        truth=truth,
        dataset_config=dataset_config,
        profiles=profiles,
    )


def _write_csv(frame: pd.DataFrame, path: Path) -> None:
    frame.to_csv(path, index=False, date_format="%Y-%m-%d", lineterminator="\n")


def write_company(
    company: SyntheticCompany, out_dir: Path, table_format: Literal["csv", "parquet"] = "csv"
) -> list[Path]:
    """Write a company to a folder and return the files written.

    Canonical tables and the dataset config go in ``out_dir``; the truth goes in
    ``out_dir/ground_truth``, which the loader never reads.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    truth_dir = out_dir / TRUTH_DIR
    truth_dir.mkdir(exist_ok=True)
    written: list[Path] = []
    for name, frame in company.tables.items():
        path = out_dir / f"{name}.{table_format}"
        if table_format == "csv":
            _write_csv(frame, path)
        else:
            frame.to_parquet(path, index=False)
        written.append(path)

    config_path = out_dir / CONFIG_FILE_NAME
    with config_path.open("w", encoding="utf-8", newline="\n") as handle:
        handle.write("# Written by `replenishlab synth`. Cost assumptions of this dataset.\n")
        yaml.safe_dump(company.dataset_config, handle, sort_keys=False)
    written.append(config_path)

    for name, frame in company.truth.items():
        path = truth_dir / f"{name}.csv"
        _write_csv(frame, path)
        written.append(path)

    manifest = {
        "generator": "replenishlab synth",
        "provenance": current_provenance().as_dict(),
        "seed": company.config.seed,
        "config": company.config.model_dump(mode="json"),
        "tables": {name: len(frame) for name, frame in company.tables.items()},
        "table_format": table_format,
    }
    manifest_path = truth_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8", newline="\n")
    written.append(manifest_path)
    return written
