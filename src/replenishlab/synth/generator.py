"""Generate a synthetic company: canonical tables with known ground truth (FR-ING-07).

The company is simulated day by day with the event order of the simulator
specification (receive, review and order, demand) and its constraint layer.
Until the ``sim`` module exists (milestone M2) this module carries its own
small implementation of both; it is replaced by calls to ``sim`` then.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np
import numpy.typing as npt
import pandas as pd
import yaml

from replenishlab.provenance import current_provenance
from replenishlab.schema.config import CONFIG_FILE_NAME
from replenishlab.synth.config import PolicyType, SynthConfig

FloatArray = npt.NDArray[np.float64]
IntArray = npt.NDArray[np.int64]

TRUTH_DIR = "ground_truth"

_POLICY_TYPES: tuple[PolicyType, ...] = ("min_max", "reorder_point_fixed_qty", "order_up_to")
_MIN_MAX, _FIXED_QTY, _ORDER_UP_TO = 0, 1, 2

# Syntetos-Boylan-Croston thresholds (calibration, section 1.3).
_ADI_THRESHOLD = 1.32
_CV2_THRESHOLD = 0.49


@dataclass
class SyntheticCompany:
    """Canonical tables, the truth behind them, and the dataset config to write beside them."""

    config: SynthConfig
    tables: dict[str, pd.DataFrame]
    truth: dict[str, pd.DataFrame]
    dataset_config: dict[str, object]


def apply_constraints(
    raw: FloatArray, pack_size: FloatArray, moq: FloatArray, max_order_qty: FloatArray
) -> FloatArray:
    """The constraint layer of the simulator specification, section 4.

    Clip to [0, max], round to the nearest pack, raise to the MOQ when at least
    half of it was asked for and drop to zero otherwise, then cap again.
    ``max_order_qty`` is infinite where an item has no maximum. For consistent
    constraints (MOQ a pack multiple, maximum at least the MOQ and one pack)
    the result is zero or a pack multiple between the MOQ and the maximum.
    """
    quantity = np.clip(raw, 0.0, max_order_qty)
    quantity = pack_size * np.floor(quantity / pack_size + 0.5)
    below_moq = (quantity > 0) & (quantity < moq)
    quantity = np.where(below_moq, np.where(quantity >= 0.5 * moq, moq, 0.0), quantity)
    capped = pack_size * np.floor(np.minimum(max_order_qty, quantity) / pack_size)
    return np.where(quantity > max_order_qty, capped, quantity)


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


def _counts(rng: np.random.Generator, mean: FloatArray, dispersion: float) -> FloatArray:
    """Negative binomial draws with the given means (Poisson when dispersion is infinite)."""
    if float(mean.max()) <= 0:
        return np.zeros(mean.shape)
    if math.isinf(dispersion):
        return rng.poisson(mean).astype(np.float64)
    return rng.negative_binomial(dispersion, dispersion / (dispersion + mean)).astype(np.float64)


def _shape(values: FloatArray) -> FloatArray:
    """Centre a pattern on zero and scale its largest absolute value to one."""
    centred = values - values.mean()
    return np.asarray(centred / np.abs(centred).max(), dtype=np.float64)


def _demand_class(adi: float, cv2: float) -> str:
    if adi < _ADI_THRESHOLD:
        return "smooth" if cv2 < _CV2_THRESHOLD else "erratic"
    return "intermittent" if cv2 < _CV2_THRESHOLD else "lumpy"


def generate_company(config: SynthConfig) -> SyntheticCompany:
    """Generate a company from a config. The same config gives the same company."""
    n = config.n_items
    total_days = config.warmup_days + config.history_days
    window = slice(config.warmup_days, total_days)
    first_day = pd.Timestamp(config.start_date) - pd.Timedelta(days=config.warmup_days)
    dates = pd.date_range(first_day, periods=total_days, freq="D", unit="s")
    weekday = dates.day_of_week.to_numpy()
    month = dates.month.to_numpy() - 1

    params_seed, demand_seed, lead_seed = np.random.SeedSequence(config.seed).spawn(3)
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
    for index, child in enumerate(demand_seed.spawn(n)):
        item_rng = np.random.default_rng(child)
        season = weekday_factor[index, weekday] * month_factor[index, month]
        if slow[index]:
            extra_mean = size_mean[index] - 1.0
            k = _dispersion(extra_mean, size_variance_to_mean[index])
            size_variance = extra_mean if math.isinf(k) else extra_mean + extra_mean**2 / k
            size_second_moment = size_variance + size_mean[index] ** 2
            probability = np.minimum(1.0, occurrence[index] * season)
            occurs = item_rng.random(total_days) < probability
            sizes = 1.0 + _counts(item_rng, np.full(total_days, extra_mean), k)
            demand[index] = occurs * sizes
            mean_by_day[index] = probability * size_mean[index]
            variance_by_day[index] = probability * size_second_moment - mean_by_day[index] ** 2
            base_mean[index] = occurrence[index] * size_mean[index]
            base_std[index] = math.sqrt(
                occurrence[index] * size_second_moment - base_mean[index] ** 2
            )
            adi[index] = 1.0 / occurrence[index]
            cv2[index] = size_variance / size_mean[index] ** 2
            size_dispersion[index] = k
        else:
            k = _dispersion(level[index], variance_to_mean[index])
            daily_mean = level[index] * season
            demand[index] = _counts(item_rng, daily_mean, k)
            mean_by_day[index] = daily_mean
            variance_by_day[index] = daily_mean if math.isinf(k) else daily_mean + daily_mean**2 / k
            base_mean[index] = level[index]
            base_variance = level[index] if math.isinf(k) else level[index] + level[index] ** 2 / k
            base_std[index] = math.sqrt(base_variance)
            zero = math.exp(-level[index]) if math.isinf(k) else (k / (k + level[index])) ** k
            adi[index] = 1.0 / (1.0 - zero)
            positive_mean = level[index] / (1.0 - zero)
            positive_second = (base_variance + level[index] ** 2) / (1.0 - zero)
            cv2[index] = positive_second / positive_mean**2 - 1.0
            dispersion[index] = k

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
    for index, child in enumerate(lead_seed.spawn(n)):
        mean, cv = float(lead_mean_parameter[index]), float(lead_cv_parameter[index])
        lead[index] = _sample_lead_times(np.random.default_rng(child), mean, cv, total_days)
        pmf = lead_time_pmf(mean, cv)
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
    on_hand = np.where(kind == _FIXED_QTY, target + np.nan_to_num(fixed_qty), np.nan_to_num(up_to))
    backlog = np.zeros(n)
    pipeline = np.zeros((n, int(lead.max())))  # slot k arrives k + 1 days from now
    served = np.zeros((n, total_days))
    end_stock = np.zeros((n, total_days))
    shortfall = np.zeros((n, total_days))
    order_item: list[IntArray] = []
    order_qty: list[FloatArray] = []
    order_day: list[IntArray] = []
    order_arrival: list[IntArray] = []
    trigger = np.nan_to_num(reorder_point, nan=np.inf)
    for day in range(total_days):
        on_hand += pipeline[:, 0]
        pipeline[:, :-1] = pipeline[:, 1:]
        pipeline[:, -1] = 0.0
        if backlog_mode:
            cleared = np.minimum(on_hand, backlog)
            on_hand -= cleared
            backlog -= cleared

        position = on_hand + pipeline.sum(axis=1) - backlog
        wanted = np.where(kind == _FIXED_QTY, fixed_qty, up_to - position)
        raw = np.where((day % review == 0) & (position <= trigger), wanted, 0.0)
        quantity = apply_constraints(np.nan_to_num(raw), pack_size, moq, cap)
        ordering = np.nonzero(quantity > 0)[0]
        if ordering.size:
            wait = lead[ordering, day]
            pipeline[ordering, wait - 1] += quantity[ordering]
            order_item.append(ordering)
            order_qty.append(quantity[ordering])
            order_day.append(np.full(ordering.size, day, dtype=np.int64))
            order_arrival.append(day + wait)

        sold = np.minimum(on_hand, demand[:, day])
        on_hand -= sold
        if backlog_mode:
            backlog += demand[:, day] - sold
        served[:, day] = sold
        shortfall[:, day] = demand[:, day] - sold
        end_stock[:, day] = on_hand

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

    if order_item:
        placed_item = np.concatenate(order_item)
        placed_qty = np.concatenate(order_qty)
        placed_day = np.concatenate(order_day)
        arrival = np.concatenate(order_arrival)
    else:
        placed_item = np.zeros(0, dtype=np.int64)
        placed_qty = np.zeros(0)
        placed_day = np.zeros(0, dtype=np.int64)
        arrival = np.zeros(0, dtype=np.int64)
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

    # --- Ground truth ----------------------------------------------------------------
    true_demand = demand[:, window]
    total_demand = true_demand.sum(axis=1)
    orders_in_window = np.bincount(
        np.concatenate(order_item)[np.concatenate(order_day) >= config.warmup_days]
        if order_item
        else np.zeros(0, dtype=np.int64),
        minlength=n,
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
            "demand_class": [_demand_class(a, c) for a, c in zip(adi, cv2, strict=True)],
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
        config=config, tables=tables, truth=truth, dataset_config=dataset_config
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
