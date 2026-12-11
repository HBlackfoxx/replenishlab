"""Calibration: from a validated dataset to one item profile per item-location.

Calibration specification, sections 1 to 4. The order of work:

1. daily series and stockout days;
2. seasonal factors and a first demand fit;
3. a second pass in which each stockout day is given the demand the first fit
   expects for it, so that seasonal factors are not flattened by the days on
   which the shelf was empty;
   on request, one more pass that follows the level of demand through the
   history, so that the fitted level is the one of the last day;
4. lead times, costs, and the item profile the simulator runs on;
5. two diagnostics per item: whether its censored history could show the
   demand level that matters, and how far a heavier-tailed assumption moves
   the stock level.
"""

from __future__ import annotations

import dataclasses
import math
from dataclasses import dataclass, field

import numpy as np
import numpy.typing as npt
import pandas as pd

from replenishlab.calibrate.costs import derive_costs
from replenishlab.calibrate.demand import (
    DemandFit,
    SeasonalFactors,
    expected_demand,
    fit_item,
    heavier_tail,
    seasonal_factors,
)
from replenishlab.calibrate.lead_time import LeadTimeFit, LeadTimeSummary, fit_lead_times
from replenishlab.calibrate.level import relative_level
from replenishlab.calibrate.series import DailySeries, build_series
from replenishlab.provenance import Provenance, current_provenance
from replenishlab.schema import Dataset, DatasetConfig
from replenishlab.schema.quality import MAX_CENSORED_SHARE
from replenishlab.sim import (
    DEMAND_CLASSES,
    ItemProfile,
    ScaledDemand,
    child_generator,
    ordinary_demand,
    safety_factor,
)

FloatArray = npt.NDArray[np.float64]
BoolArray = npt.NDArray[np.bool_]

EXOGENEITY_NOTE = (
    "Calibration assumes that demand and lead times would have been the same under a "
    "different ordering policy. This is false when stockouts drive customers away or "
    "when larger orders slow a supplier down."
)


class CalibrationError(ValueError):
    """The dataset cannot be calibrated at all."""


@dataclass(frozen=True)
class CalibratedItem:
    """One item-location: its profile and what the report says about the fit.

    ``target_quantile`` is the daily demand the cost trade-off asks stock to
    cover (the quantile of the fitted demand at p / (p + h)).
    ``max_observable`` is the largest demand the item's stock ever allowed to
    be seen in one day. ``stock_level_shift`` is the relative change of the
    reference stock level under a heavier-tailed fit, for flagged items.
    ``level_ratio`` is the level of demand the profile holds over the average
    level of the history: one unless the level at the end was asked for.
    """

    profile: ItemProfile
    demand: DemandFit
    lead_time: LeadTimeFit
    category: str
    target_quantile: float
    max_observable: float
    stock_level_shift: float | None
    flags: tuple[str, ...]
    level_ratio: float = 1.0

    @property
    def item_id(self) -> str:
        return self.profile.item_id

    @property
    def location_id(self) -> str:
        return self.profile.location_id

    def as_dict(self) -> dict[str, object]:
        fit, profile = self.demand, self.profile
        return {
            "item_id": self.item_id,
            "location_id": self.location_id,
            "demand_class": fit.demand_class,
            "adi": None if math.isinf(fit.adi) else fit.adi,
            "cv2": fit.cv2,
            "history_days": fit.history_days,
            "censored_share": fit.censored_share,
            "large_order_days": fit.large_days,
            "large_order_share": fit.large_share,
            "sales_per_day": fit.naive_mean,
            "fitted_mean_daily_demand": fit.fitted_mean,
            "level_ratio": self.level_ratio,
            "std_daily_demand": profile.std_daily_demand,
            "lead_time_mean": profile.lead_time_mean,
            "lead_time_std": profile.lead_time_std,
            "receipts": self.lead_time.receipts,
            "open_orders": self.lead_time.open_orders,
            "lead_time_own_weight": self.lead_time.own_weight,
            "lead_time_pool": self.lead_time.pool,
            "mean_yield": self.lead_time.mean_yield,
            "holding_cost": profile.holding_cost,
            "shortage_cost": profile.shortage_cost,
            "fixed_order_cost": profile.fixed_order_cost,
            "target_quantile": self.target_quantile,
            "max_observable": self.max_observable,
            "stock_level_shift": self.stock_level_shift,
            "observed": dict(zip(_GOODNESS_NAMES, fit.observed, strict=True)),
            "fitted": dict(zip(_GOODNESS_NAMES, fit.fitted, strict=True)),
            "flags": list(self.flags),
        }


_GOODNESS_NAMES = ("mean", "zero_share", "q50", "q90", "q99")


@dataclass
class Calibration:
    """Everything calibration produced for a dataset.

    ``factors[item, day]`` is the fitted seasonal factor of each day of the
    series, and ``censored[item, day]`` marks the days whose recorded sales are
    only a lower bound on demand. When the level at the end of the history
    was asked for, a day's factor also holds the level of that day relative
    to the last one.
    """

    dataset_name: str
    config: DatasetConfig
    series: DailySeries
    items: list[CalibratedItem]
    factors: FloatArray
    censored: BoolArray
    lead_times: LeadTimeSummary
    notes: list[str] = field(default_factory=list)
    provenance: Provenance = field(default_factory=current_provenance)

    @property
    def profiles(self) -> tuple[ItemProfile, ...]:
        return tuple(item.profile for item in self.items)

    @property
    def lost_sales(self) -> bool:
        return self.config.costs.shortage.mode == "lost_sales"

    def class_counts(self) -> dict[str, int]:
        """Items per demand class, in the usual order, classes without items left out."""
        found = [item.demand.demand_class for item in self.items]
        return {name: found.count(name) for name in DEMAND_CLASSES if name in found}

    def expected_demand(self, item: int) -> FloatArray:
        """Demand of each day of the series for one item: recorded, or expected when censored."""
        active = self.series.active[item]
        out = np.zeros(self.series.n_days)
        out[active] = expected_demand(
            self.items[item].demand,
            self.series.sales[item, active],
            self.censored[item, active],
            self.factors[item, active],
        )
        return out


def _daily_factors(factors: SeasonalFactors, series: DailySeries) -> FloatArray:
    calendar = series.calendar
    return np.asarray(
        factors.weekday[:, calendar.weekday] * factors.month[:, calendar.month], dtype=np.float64
    )


def _fit_all(
    series: DailySeries,
    censored: BoolArray,
    factors: SeasonalFactors,
    daily: FloatArray,
    integer_units: BoolArray,
    seed: int,
) -> list[DemandFit]:
    fits = []
    for row, (item_id, location_id) in enumerate(series.keys):
        active = series.active[row]
        fits.append(
            fit_item(
                series.sales[row, active],
                censored[row, active],
                daily[row, active],
                factors.of(row),
                rng=child_generator(seed, "goodness of fit", item_id, location_id),
                integer_units=bool(integer_units[row]),
                informed=bool(series.informed[row]),
            )
        )
    return fits


LEVEL_MOVED = 0.10
"""An item's level counts as moved when it stands this far from its average."""


def _ordinary(fits: list[DemandFit]) -> tuple[FloatArray, FloatArray]:
    """Per item, the mean of an ordinary day at factor one and its variance-to-mean ratio."""
    models = [ordinary_demand(fit.model) for fit in fits]
    mean = np.asarray([model.base_mean for model in models], dtype=np.float64)
    variance = np.asarray([model.base_variance for model in models], dtype=np.float64)
    index = np.maximum(np.divide(variance, mean, out=np.ones_like(mean), where=mean > 0), 1.0)
    return mean, index


def _reference_level(profile: ItemProfile) -> float:
    """The analytic newsvendor level: mean demand over the protection interval plus safety."""
    z = float(safety_factor(np.asarray([profile.critical_ratio]))[0])
    return profile.protection_interval_mean + z * profile.protection_interval_std


def _daily_quantile(profile: ItemProfile, share: float) -> float:
    """The ``share`` quantile of a day's demand at the base level."""
    model, unit = ordinary_demand(profile.demand), 1.0
    if isinstance(model, ScaledDemand):
        unit, model = model.unit, model.counts
    cumulative = np.cumsum(model.pmf())
    return float(min(int(np.searchsorted(cumulative, share)), cumulative.size - 1)) * unit


def calibrate(dataset: Dataset) -> Calibration:
    """Fit demand, lead times and costs of every usable item of a dataset."""
    if dataset.quality.blocked:
        raise CalibrationError("; ".join(dataset.quality.blocked))
    keys = dataset.usable_items()
    if not keys:
        raise CalibrationError("the data-quality report left no usable item")
    config = dataset.config
    settings = config.calibration
    lost_sales = config.costs.shortage.mode == "lost_sales"
    series = build_series(dataset, keys)
    n = series.n_items

    master = dataset.table("items").set_index("item_id")
    rows = master.loc[[item_id for item_id, _ in keys]]
    integer_units = rows["integer_units"].to_numpy(dtype=np.bool_)
    categories = [str(c) if isinstance(c, str) else "" for c in rows["category"]]

    # Under backlog the table records what customers asked for, so nothing is censored.
    censored = series.stockout if lost_sales else np.zeros_like(series.stockout)
    notes = [EXOGENEITY_NOTE]

    weights = (series.active & ~censored).astype(np.float64)
    factors = seasonal_factors(series.sales, weights, series, categories)
    daily = _daily_factors(factors, series)
    fits = _fit_all(series, censored, factors, daily, integer_units, settings.seed)
    if censored.any():
        # Second pass: give each stockout day the demand the first fit expects for it.
        values = series.sales.copy()
        for row in np.nonzero(censored.any(axis=1))[0].tolist():
            active = series.active[row]
            values[row, active] = expected_demand(
                fits[row], series.sales[row, active], censored[row, active], daily[row, active]
            )
        weights = (series.active & (~censored | (series.sales > 0))).astype(np.float64)
        factors = seasonal_factors(values, weights, series, categories)
        daily = _daily_factors(factors, series)
        fits = _fit_all(series, censored, factors, daily, integer_units, settings.seed)

    level_ratio = np.ones(n)
    if settings.level == "recent":
        # One more pass: follow the level through the history and fit the level of its end.
        average, index = _ordinary(fits)
        relative, pooled = relative_level(
            series.sales, average[:, None] * daily, series.active, censored, index
        )
        daily = daily * (relative / relative[:, -1:])
        fits = _fit_all(series, censored, factors, daily, integer_units, settings.seed)
        recent, _ = _ordinary(fits)
        level_ratio = np.divide(recent, average, out=np.ones(n), where=average > 0)
        moved = int((np.abs(level_ratio - 1.0) > LEVEL_MOVED).sum())
        notes.append(
            "The profiles hold the level of demand at the end of the history, not its "
            f"average (`calibration.level: recent`). {moved} of {n} items stand more than "
            f"{LEVEL_MOVED:.0%} away from their average level, and the dataset as a whole at "
            f"{float(pooled[-1]):.2f} times its own. Earlier days are compared with a level "
            "they did not have when the history is replayed or simulated with these profiles."
        )

    if lost_sales and not series.informed.any():
        notes.append(
            "No stockout information exists (no stockout flag, no stock snapshot): every day "
            "was treated as an ordinary day, so demand is probably underestimated."
        )
    elif lost_sales and not series.informed.all():
        notes.append(
            f"{int((~series.informed).sum())} item(s) have no stockout information: their "
            "demand is probably underestimated."
        )

    lead_fits, lead_summary = fit_lead_times(dataset, keys, pd.Timestamp(series.last_day))
    known_costs = master["unit_cost"].to_numpy(dtype=np.float64, na_value=np.nan)
    known_costs = known_costs[known_costs > 0]
    reference_cost = float(np.median(known_costs)) if known_costs.size else 1.0
    costs = derive_costs(rows, config.costs, reference_cost)

    review = np.full(n, config.review_period_days, dtype=np.int64)
    if "current_policy" in dataset.tables:
        stated = dataset.table("current_policy").set_index(["item_id", "location_id"])[
            "review_period_days"
        ]
        for row, key in enumerate(keys):
            if key in stated.index:
                review[row] = int(stated.loc[key])

    pack = rows["pack_size"].to_numpy(dtype=np.float64)
    moq = rows["moq"].to_numpy(dtype=np.float64)
    cap = rows["max_order_qty"].to_numpy(dtype=np.float64, na_value=np.inf)

    items: list[CalibratedItem] = []
    for row, (item_id, location_id) in enumerate(keys):
        fit, lead = fits[row], lead_fits[row]
        profile = ItemProfile(
            item_id=item_id,
            location_id=location_id,
            demand=fit.model,
            lead_time_pmf=lead.pmf,
            holding_cost=float(costs.holding[row]),
            shortage_cost=float(costs.shortage[row]),
            fixed_order_cost=float(costs.fixed[row]),
            shortage_mode=config.costs.shortage.mode,
            pack_size=float(pack[row]),
            moq=float(moq[row]),
            max_order_qty=float(cap[row]),
            integer_units=bool(integer_units[row]),
            review_period_days=int(review[row]),
            yield_values=lead.yield_values if settings.simulate_yield else (1.0,),
            yield_pmf=lead.yield_pmf if settings.simulate_yield else (1.0,),
        )
        active = series.active[row]
        sales = series.sales[row, active]
        stock = series.stock[row, active]
        available = np.where(np.isfinite(stock), stock + sales, sales)
        max_observable = float(available.max()) if available.size else 0.0
        target = _daily_quantile(profile, profile.critical_ratio)

        flags = [*fit.flags, *costs.flags[row]]
        if lead.receipts == 0:
            flags.append("lead_time_from_pool_only")
        uninformative = fit.censored_days > 0 and target > max_observable
        if uninformative:
            flags.append("censoring_uninformative")
        shift: float | None = None
        if uninformative or fit.censored_share > MAX_CENSORED_SHARE:
            heavier = heavier_tail(fit, sales, censored[row, active], daily[row, active])
            base_level = _reference_level(profile)
            other_level = _reference_level(dataclasses.replace(profile, demand=heavier))
            shift = other_level / base_level - 1.0 if base_level > 0 else None
        items.append(
            CalibratedItem(
                profile=profile,
                demand=fit,
                lead_time=lead,
                category=categories[row],
                target_quantile=target,
                max_observable=max_observable,
                stock_level_shift=shift,
                flags=tuple(flags),
                level_ratio=float(level_ratio[row]),
            )
        )

    return Calibration(
        dataset_name=dataset.name,
        config=config,
        series=series,
        items=items,
        factors=daily,
        censored=censored,
        lead_times=lead_summary,
        notes=notes,
    )
