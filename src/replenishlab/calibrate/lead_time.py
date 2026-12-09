"""Lead-time calibration: empirical distributions, pooled where data are thin.

Calibration specification, section 2 (FR-CAL-04, FR-CAL-09). The lead time of
a purchase order line is the number of days from order to receipt. Its
distribution is kept as it was observed (a probability per number of days),
not forced into a formula, because real lead times often have several peaks:
the weekly truck, the monthly container.

Two things keep the estimate honest:

- **Pooling.** An item with few receipts borrows from its supplier's other
  items, and a supplier with few receipts from the whole dataset.
- **Open orders.** A line not yet received says "the lead time is longer than
  the days elapsed so far". Leaving such lines out would make slow suppliers
  look fast, so they enter as right-censored observations (the Kaplan-Meier
  estimate).
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field

import numpy as np
import numpy.typing as npt
import pandas as pd

from replenishlab.schema import Dataset
from replenishlab.sim import constant_lead_time

FloatArray = npt.NDArray[np.float64]
IntArray = npt.NDArray[np.int64]
BoolArray = npt.NDArray[np.bool_]

KEYS = ["item_id", "location_id"]

POOL_PRIOR = 8.0
"""An item with n receipts trusts its own distribution with weight n / (n + 8)."""

OUTLIER_IQR_FACTOR = 3.0
YIELD_STEP = 0.01
MIN_YIELD_LINES = 8


def kaplan_meier(days: IntArray, observed: BoolArray) -> FloatArray | None:
    """Distribution of a duration from complete and right-censored observations.

    ``days[i]`` is a lead time when ``observed[i]`` is true, and otherwise the
    days an open order has waited so far (its lead time is longer). Returns
    probabilities for 0, 1, 2, ... days, or None without any complete
    observation. Probability the data cannot place (the longest waits are
    still open) goes to the day after the longest wait.
    """
    if not observed.any():
        return None
    longest = int(days.max())
    events = np.bincount(days[observed], minlength=longest + 1).astype(np.float64)
    leaving = np.bincount(days, minlength=longest + 1)
    at_risk = len(days) - np.concatenate(([0], np.cumsum(leaving)[:-1]))
    hazard = np.divide(events, at_risk, out=np.zeros(longest + 1), where=at_risk > 0)
    still_waiting = np.concatenate(([1.0], np.cumprod(1.0 - hazard)[:-1]))
    pmf = still_waiting * hazard
    unplaced = 1.0 - float(pmf.sum())
    if unplaced > 1e-12:
        pmf = np.concatenate((pmf, [unplaced]))
    return np.asarray(pmf / pmf.sum(), dtype=np.float64)


def _blend(own: FloatArray | None, pool: FloatArray, weight: float) -> FloatArray:
    if own is None or weight <= 0:
        return pool
    size = max(own.size, pool.size)
    mixed = np.zeros(size)
    mixed[: own.size] += weight * own
    mixed[: pool.size] += (1.0 - weight) * pool
    return mixed


def _tidy(pmf: FloatArray) -> tuple[float, ...]:
    last = int(np.nonzero(pmf > 1e-12)[0][-1])
    kept = pmf[: last + 1]
    return tuple(float(p) for p in kept / kept.sum())


def _upper_fence(days: FloatArray) -> float:
    low, high = np.quantile(days, [0.25, 0.75])
    return float(high + OUTLIER_IQR_FACTOR * max(high - low, 1.0))


@dataclass(frozen=True)
class LeadTimeFit:
    """The lead-time distribution of one item and where it came from."""

    pmf: tuple[float, ...]
    receipts: int
    open_orders: int
    own_weight: float
    pool: str
    yield_values: tuple[float, ...] = (1.0,)
    yield_pmf: tuple[float, ...] = (1.0,)

    @property
    def mean_days(self) -> float:
        return float(np.asarray(self.pmf) @ np.arange(len(self.pmf)))

    @property
    def mean_yield(self) -> float:
        return float(np.asarray(self.yield_values) @ np.asarray(self.yield_pmf))


@dataclass(frozen=True)
class SupplierLeadTime:
    supplier_id: str
    receipts: int
    open_orders: int
    mean_days: float
    late_share: float | None

    def as_dict(self) -> dict[str, object]:
        return {
            "supplier_id": self.supplier_id,
            "receipts": self.receipts,
            "open_orders": self.open_orders,
            "mean_days": self.mean_days,
            "late_share": self.late_share,
        }


@dataclass(frozen=True)
class LeadTimeSummary:
    """Dataset-level figures for the report."""

    receipts: int
    open_orders: int
    mean_days: float | None
    capped: int
    promised_lines: int
    late_share: float | None
    mean_days_late: float | None
    partial_share: float
    suppliers: tuple[SupplierLeadTime, ...] = field(default_factory=tuple)

    def as_dict(self) -> dict[str, object]:
        return {
            "receipts": self.receipts,
            "open_orders": self.open_orders,
            "mean_days": self.mean_days,
            "capped": self.capped,
            "promised_lines": self.promised_lines,
            "late_share": self.late_share,
            "mean_days_late": self.mean_days_late,
            "partial_share": self.partial_share,
            "suppliers": [supplier.as_dict() for supplier in self.suppliers],
        }


def _yield_distribution(ratios: FloatArray) -> tuple[tuple[float, ...], tuple[float, ...]]:
    values, counts = np.unique(np.round(ratios / YIELD_STEP) * YIELD_STEP, return_counts=True)
    if values.size == 1 and abs(float(values[0]) - 1.0) < 1e-9:
        return (1.0,), (1.0,)
    return tuple(float(v) for v in values), tuple(float(c) for c in counts / counts.sum())


def fit_lead_times(
    dataset: Dataset, keys: Sequence[tuple[str, str]], last_day: pd.Timestamp
) -> tuple[list[LeadTimeFit], LeadTimeSummary]:
    """Fit the lead-time (and yield) distribution of each item-location in ``keys``."""
    config = dataset.config.calibration
    orders = dataset.table("purchase_orders").reset_index(drop=True)
    items = dataset.table("items").set_index("item_id")
    item_supplier = items["supplier_id"]

    is_received = orders["receipt_date"].notna().to_numpy(dtype=np.bool_)
    closing = orders["receipt_date"].fillna(last_day)
    days = np.maximum((closing - orders["order_date"]).dt.days.to_numpy(dtype=np.float64), 0.0)
    supplier = (
        orders["supplier_id"]
        .fillna(orders["item_id"].map(item_supplier))
        .fillna("")
        .to_numpy(dtype=object)
    )

    capped = 0
    if config.lead_time_outliers == "cap" and is_received.sum() >= POOL_PRIOR:
        fence = np.full(len(orders), _upper_fence(days[is_received]))
        for name in set(supplier[is_received]) - {""}:
            group = is_received & (supplier == name)
            if group.sum() >= POOL_PRIOR:
                fence[supplier == name] = _upper_fence(days[group])
        over = is_received & (days > fence)
        capped = int(over.sum())
        days = np.where(over, np.floor(fence), days)
    whole_days = days.astype(np.int64)

    overall = kaplan_meier(whole_days, is_received)
    default_pool = "the dataset"
    if overall is None:
        assumed = config.assumed_lead_time_days
        overall = np.asarray(constant_lead_time(assumed))
        default_pool = (
            f"no receipt in the dataset: {assumed} day{'' if assumed == 1 else 's'} assumed"
        )

    received_ratio = np.divide(
        orders["quantity_received"].to_numpy(dtype=np.float64, na_value=np.nan),
        orders["quantity_ordered"].to_numpy(dtype=np.float64),
    )
    has_ratio = is_received & np.isfinite(received_ratio)
    overall_yield = (
        _yield_distribution(received_ratio[has_ratio]) if has_ratio.any() else ((1.0,), (1.0,))
    )

    promised = orders["promised_date"]
    late_days = (orders["receipt_date"] - promised).dt.days.to_numpy(
        dtype=np.float64, na_value=np.nan
    )
    has_promise = np.isfinite(late_days)

    supplier_pmf: dict[str, FloatArray] = {}
    supplier_yield: dict[str, tuple[tuple[float, ...], tuple[float, ...]]] = {}
    supplier_rows: list[SupplierLeadTime] = []
    for name in sorted(set(supplier) - {""}):
        group = supplier == name
        seen = int((group & is_received).sum())
        own = kaplan_meier(whole_days[group], is_received[group])
        supplier_pmf[name] = _blend(own, overall, seen / (seen + POOL_PRIOR))
        ratios = received_ratio[group & has_ratio]
        supplier_yield[name] = (
            _yield_distribution(ratios) if ratios.size >= MIN_YIELD_LINES else overall_yield
        )
        promises = group & has_promise
        supplier_rows.append(
            SupplierLeadTime(
                supplier_id=str(name),
                receipts=seen,
                open_orders=int((group & ~is_received).sum()),
                mean_days=float(days[group & is_received].mean()) if seen else float("nan"),
                late_share=float((late_days[promises] > 0).mean()) if promises.any() else None,
            )
        )

    lines_of = orders.groupby(KEYS, sort=False).indices
    fits: list[LeadTimeFit] = []
    for item_id, location_id in keys:
        lines = np.asarray(lines_of.get((item_id, location_id), []), dtype=np.int64)
        seen = int(is_received[lines].sum())
        own = kaplan_meier(whole_days[lines], is_received[lines]) if lines.size else None
        home = item_supplier.get(item_id)
        name = str(home) if isinstance(home, str) and home else ""
        if not name and lines.size:
            used = [s for s in supplier[lines] if s]
            name = max(set(used), key=used.count) if used else ""
        pool, pool_name = overall, default_pool
        if name in supplier_pmf:
            pool, pool_name = supplier_pmf[name], f"supplier {name}"
        weight = seen / (seen + POOL_PRIOR) if own is not None else 0.0
        ratios = received_ratio[lines][has_ratio[lines]] if lines.size else np.empty(0)
        yields = (
            _yield_distribution(ratios)
            if ratios.size >= MIN_YIELD_LINES
            else supplier_yield.get(name, overall_yield)
        )
        fits.append(
            LeadTimeFit(
                pmf=_tidy(_blend(own, pool, weight)),
                receipts=seen,
                open_orders=int(lines.size - seen),
                own_weight=weight,
                pool=pool_name,
                yield_values=yields[0],
                yield_pmf=yields[1],
            )
        )

    late = late_days[has_promise]
    summary = LeadTimeSummary(
        receipts=int(is_received.sum()),
        open_orders=int((~is_received).sum()),
        mean_days=float(days[is_received].mean()) if is_received.any() else None,
        capped=capped,
        promised_lines=int(has_promise.sum()),
        late_share=float((late > 0).mean()) if late.size else None,
        mean_days_late=float(late[late > 0].mean()) if (late > 0).any() else None,
        partial_share=float((received_ratio[has_ratio] < 1.0 - 1e-9).mean())
        if has_ratio.any()
        else 0.0,
        suppliers=tuple(supplier_rows),
    )
    return fits, summary
