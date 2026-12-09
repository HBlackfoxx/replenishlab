"""Twin validation: does the simulator behave like the company? (FR-CAL-06)

Calibration specification, section 5. A *twin* is the simulator set up with a
company's calibrated items. Before any policy comparison is shown, the twin
has to earn trust. Two checks, in increasing strength:

- **Level 1, dynamics** (needs stock snapshots). Start from a recorded stock
  level, apply the recorded receipts and sales, and compare with the recorded
  stock. No model and no policy is involved: this asks whether the tables
  explain the stock movement at all.
- **Level 2, policy** (needs the stated policy). Simulate the company's stated
  rule on demand and lead times sampled from the fitted models, many times,
  and see whether what really happened looks like one of those runs.

Level 2 judges two figures the records show directly: how often the shelf was
empty at the end of a day, and the average stock. The fill rate (the share of
demand served from stock) is reported too, but under lost sales it cannot be
read from the records: the demand of a stockout day is unknown and has to be
estimated with the very model under test.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

import numpy as np
import numpy.typing as npt
import pandas as pd

from replenishlab.calibrate.calibration import Calibration
from replenishlab.calibrate.replay import HistoryWindow, history_windows
from replenishlab.policies import CompanyPolicy
from replenishlab.schema import Dataset
from replenishlab.sim import ItemBatch, ScenarioSet, SimState, simulate

FloatArray = npt.NDArray[np.float64]
IntArray = npt.NDArray[np.int64]
BoolArray = npt.NDArray[np.bool_]

TwinStatus = Literal["validated", "partly validated", "failed", "unvalidated"]

DYNAMICS_TOLERANCE_SHARE = 0.02
"""Computed and recorded stock agree within one pack or this share of average stock."""

DYNAMICS_ITEM_AGREEMENT = 0.95
"""An item passes level 1 when its stock agrees on at least this share of days."""

PASSING_ITEM_SHARE = 0.90
"""A level passes when at least this share of items pass (success criterion S3)."""

INTERVAL = 0.90
"""Level 2: the central share of the simulated runs the recorded value must lie in."""

SERVICE_TOLERANCE = 0.02
STOCK_TOLERANCE = 0.10
"""Level 2: a recorded value this close to the simulated median also passes: two
points for a share of days or of demand, 10% for a stock level (the closeness
success criterion S3 asks for)."""

DAYS_PER_MONTH = 365.0 / 12.0

MAX_CELLS_PER_RUN = 20_000_000
"""Level 2 simulates at most this many item-scenario-days at once (about 0.5 GB)."""


# --------------------------------------------------------------------------------------
# Level 1
# --------------------------------------------------------------------------------------


@dataclass(frozen=True)
class DynamicsItem:
    """Level 1 for one item. ``unexplained_net`` is the sum of the stock changes
    between snapshots that no recorded movement accounts for."""

    item_id: str
    location_id: str
    days_compared: int
    agreement: float
    tolerance: float
    unexplained_days: int
    unexplained_net: float
    unexplained_total: float
    units_sold: float
    passed: bool

    def as_dict(self) -> dict[str, object]:
        return dict(self.__dict__)


@dataclass
class DynamicsCheck:
    items: list[DynamicsItem]
    passed: bool
    message: str

    @property
    def share_passed(self) -> float:
        return sum(item.passed for item in self.items) / len(self.items) if self.items else 0.0

    def worst(self, count: int = 10) -> list[DynamicsItem]:
        failing = [item for item in self.items if not item.passed]
        return sorted(failing, key=lambda item: item.agreement)[:count]

    def as_dict(self) -> dict[str, object]:
        return {
            "passed": self.passed,
            "message": self.message,
            "items_checked": len(self.items),
            "share_passed": self.share_passed,
            "items": [item.as_dict() for item in self.items],
        }


def check_dynamics(calibration: Calibration) -> DynamicsCheck | None:
    """Level 1. None when the dataset has no stock snapshots."""
    series = calibration.series
    if not series.has_snapshots.any():
        return None
    computed = series.net if calibration.lost_sales else np.maximum(series.net, 0.0)
    recorded = series.on_hand
    anchor = np.argmax(np.isfinite(computed), axis=1)
    after = np.arange(series.n_days)[None, :] > anchor[:, None]
    compared = np.isfinite(recorded) & np.isfinite(computed) & after

    items: list[DynamicsItem] = []
    for row in np.nonzero(compared.any(axis=1))[0].tolist():
        days = compared[row]
        profile = calibration.items[row].profile
        tolerance = max(
            profile.pack_size, DYNAMICS_TOLERANCE_SHARE * float(np.nanmean(recorded[row]))
        )
        gap = computed[row, days] - recorded[row, days]
        agreement = float((np.abs(gap) <= tolerance + 1e-9).mean())
        # The gap changes only when stock moved without a record: its steps are those movements.
        steps = np.diff(np.concatenate(([0.0], gap)))
        if not calibration.lost_sales:
            # Under backlog a recorded zero hides how much demand is waiting.
            steps = np.where(recorded[row, days] > 0, steps, 0.0)
        moved = np.abs(steps) > 1e-6
        items.append(
            DynamicsItem(
                item_id=profile.item_id,
                location_id=profile.location_id,
                days_compared=int(days.sum()),
                agreement=agreement,
                tolerance=tolerance,
                unexplained_days=int(moved.sum()),
                unexplained_net=-float(steps.sum()),
                unexplained_total=float(np.abs(steps).sum()),
                units_sold=float(series.sales[row, series.active[row]].sum()),
                passed=agreement >= DYNAMICS_ITEM_AGREEMENT,
            )
        )
    if not items:
        return None
    share = sum(item.passed for item in items) / len(items)
    passed = share >= PASSING_ITEM_SHARE
    failing = [item for item in items if not item.passed]
    if passed:
        message = (
            f"Recorded sales and receipts explain the recorded stock for {share:.0%} of "
            f"{len(items)} items."
        )
    else:
        net = sum(item.unexplained_net for item in failing)
        sold = sum(item.units_sold for item in failing)
        events = sum(item.unexplained_days for item in failing)
        direction = "left stock" if net < 0 else "entered stock"
        worst = ", ".join(
            f"{item.item_id} ({item.agreement:.0%} of days agree)"
            for item in sorted(failing, key=lambda item: item.agreement)[:5]
        )
        message = (
            f"For {len(failing)} of {len(items)} items the recorded stock cannot be explained "
            f"by the recorded sales and receipts. On {events} item-days stock changed without "
            f"a record; in total {abs(net):,.0f} units {direction} unrecorded"
            + (f" ({abs(net) / sold:.1%} of the units these items sold)" if sold > 0 else "")
            + f". Most affected: {worst}. Movements such as scrap, transfers, count corrections "
            "or returns to the supplier are probably missing: export them as the "
            "stock_adjustments table, or read stock-based results for these items with care."
        )
    return DynamicsCheck(items=items, passed=passed, message=message)


# --------------------------------------------------------------------------------------
# Level 2
# --------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Comparison:
    """One figure: what the records show against the central range of the simulated runs."""

    recorded: float
    low: float
    median: float
    high: float
    passed: bool

    def as_dict(self) -> dict[str, object]:
        return dict(self.__dict__)


def _compare(
    recorded: float, simulated: FloatArray, tolerance: float, relative: bool
) -> Comparison:
    tail = (1.0 - INTERVAL) / 2.0
    low, median, high = (float(q) for q in np.quantile(simulated, [tail, 0.5, 1.0 - tail]))
    allowed = tolerance * abs(median) if relative else tolerance
    inside = low - 1e-9 <= recorded <= high + 1e-9
    return Comparison(recorded, low, median, high, inside or abs(recorded - median) <= allowed)


@dataclass(frozen=True)
class PolicyItem:
    """Level 2 for one item.

    ``stockout_days`` is the share of days that ended with nothing on hand.
    ``fill_rate_estimated`` is true when part of the recorded demand had to be
    estimated (stockout days under lost sales). An item passes on the two
    figures the records show directly: stockout days and average stock.
    """

    item_id: str
    location_id: str
    days: int
    recorded_start: bool
    stockout_days: Comparison | None
    average_stock: Comparison | None
    fill_rate: Comparison | None
    fill_rate_estimated: bool
    orders_per_month: Comparison
    days_of_cover: float | None

    @property
    def passed(self) -> bool:
        checks = [check for check in (self.stockout_days, self.average_stock) if check is not None]
        return all(check.passed for check in checks)

    def as_dict(self) -> dict[str, object]:
        def shown(value: Comparison | None) -> dict[str, object] | None:
            return None if value is None else value.as_dict()

        return {
            "item_id": self.item_id,
            "location_id": self.location_id,
            "days": self.days,
            "recorded_start": self.recorded_start,
            "stockout_days": shown(self.stockout_days),
            "average_stock": shown(self.average_stock),
            "fill_rate": shown(self.fill_rate),
            "fill_rate_estimated": self.fill_rate_estimated,
            "orders_per_month": shown(self.orders_per_month),
            "days_of_cover": self.days_of_cover,
            "passed": self.passed,
        }


def _share(items: list[PolicyItem], name: str) -> float | None:
    checks = [getattr(item, name) for item in items]
    checks = [check for check in checks if check is not None]
    return sum(check.passed for check in checks) / len(checks) if checks else None


@dataclass
class PolicyCheck:
    items: list[PolicyItem]
    n_scenarios: int
    items_without_rule: int
    items_too_short: int
    passed: bool
    message: str

    @property
    def share_stockout_days(self) -> float | None:
        return _share(self.items, "stockout_days")

    @property
    def share_average_stock(self) -> float | None:
        return _share(self.items, "average_stock")

    @property
    def share_fill_rate(self) -> float | None:
        return _share(self.items, "fill_rate")

    @property
    def share_orders(self) -> float | None:
        return _share(self.items, "orders_per_month")

    def as_dict(self) -> dict[str, object]:
        return {
            "passed": self.passed,
            "message": self.message,
            "scenarios": self.n_scenarios,
            "interval": INTERVAL,
            "items_checked": len(self.items),
            "items_without_rule": self.items_without_rule,
            "items_too_short": self.items_too_short,
            "share_stockout_days": self.share_stockout_days,
            "share_average_stock": self.share_average_stock,
            "share_fill_rate": self.share_fill_rate,
            "share_orders_per_month": self.share_orders,
            "items": [item.as_dict() for item in self.items],
        }


def _simulate_stated_policy(
    calibration: Calibration, table: pd.DataFrame, window: HistoryWindow, keep: IntArray
) -> tuple[FloatArray, FloatArray, FloatArray, FloatArray]:
    """Run the stated rule of some items of a window on scenarios from the fitted models.

    ``keep`` indexes the window's items. Returns fill rate, average stock,
    orders per month and share of empty days, each items x scenarios. Items
    are simulated a group at a time so that memory stays bounded.
    """
    settings = calibration.config.calibration
    repeat = settings.twin_scenarios
    scenarios = ScenarioSet(
        name="twin",
        seed=settings.seed,
        n_scenarios=repeat,
        horizon_days=window.days,
        warmup_days=0 if window.recorded_start else None,
        start_date=calibration.series.day(window.first),
    )
    group_size = max(1, MAX_CELLS_PER_RUN // (repeat * window.days))
    results: list[tuple[FloatArray, ...]] = []
    for begin in range(0, keep.size, group_size):
        group = keep[begin : begin + group_size]
        profiles = tuple(calibration.items[int(row)].profile for row in window.rows[group])
        start: SimState | None = None
        if window.on_hand is not None and window.pipeline is not None:
            waiting = window.backlog if window.backlog is not None else np.zeros(window.rows.size)
            start = SimState(
                on_hand=np.repeat(window.on_hand[group], repeat),
                backlog=np.repeat(waiting[group], repeat),
                pipeline=np.repeat(window.pipeline[group], repeat, axis=0),
            )
        run = simulate(
            ItemBatch.from_profiles(profiles, repeat),
            scenarios.sample(profiles),
            CompanyPolicy.from_table(table, profiles),
            start=start,
        )
        shape = (group.size, repeat)
        results.append(
            (
                run.fill_rate.reshape(shape),
                run.average_stock.reshape(shape),
                run.orders_per_month.reshape(shape),
                run.empty_day_share.reshape(shape),
            )
        )
    fill, stock, orders, empty = (np.concatenate(parts) for parts in zip(*results, strict=True))
    return fill, stock, orders, empty


def check_policy(calibration: Calibration, dataset: Dataset) -> PolicyCheck | None:
    """Level 2. None when the dataset has no stated policy for any calibrated item."""
    if "current_policy" not in dataset.tables:
        return None
    table = dataset.table("current_policy")
    series = calibration.series
    stated = np.asarray(CompanyPolicy.stated(table, calibration.profiles), dtype=np.bool_)
    if not stated.any():
        return None
    net = series.net
    lost_sales = calibration.lost_sales

    items: list[PolicyItem] = []
    seen = np.zeros(series.n_items, dtype=np.bool_)
    for window in history_windows(calibration):
        rows = window.rows[stated[window.rows]]
        if rows.size == 0:
            continue
        seen[rows] = True
        keep = np.nonzero(stated[window.rows])[0]
        fill, stock, orders, empty = _simulate_stated_policy(calibration, table, window, keep)
        span = slice(window.first, series.n_days)
        for local, row in enumerate(rows.tolist()):
            item = calibration.items[row]
            sales = series.sales[row, span]
            fill_rate: Comparison | None = None
            estimated = False
            if lost_sales:
                demand = calibration.expected_demand(row)[span]
                estimated = bool(calibration.censored[row, span].any())
                if demand.sum() > 0:
                    fill_rate = _compare(
                        float(sales.sum() / demand.sum()), fill[local], SERVICE_TOLERANCE, False
                    )
            elif window.first > 0 and np.isfinite(net[row, window.first - 1]) and sales.sum() > 0:
                # Under backlog the table holds demand; what stock could serve at once
                # follows from yesterday's computed level and today's arrivals.
                before = net[row, window.first - 1 : series.n_days - 1]
                arrivals = series.receipts[row, span] + series.adjustments[row, span]
                served = np.minimum(sales, np.maximum(before + arrivals, 0.0))
                fill_rate = _compare(
                    float(served.sum() / sales.sum()), fill[local], SERVICE_TOLERANCE, False
                )
            snapshots = series.on_hand[row, span]
            average_stock: Comparison | None = None
            cover: float | None = None
            if np.isfinite(snapshots).any():
                recorded_stock = float(np.nanmean(snapshots))
                average_stock = _compare(recorded_stock, stock[local], STOCK_TOLERANCE, True)
                if item.demand.fitted_mean > 0:
                    cover = recorded_stock / item.demand.fitted_mean
            empty_days: Comparison | None = None
            if series.informed[row]:
                empty_days = _compare(
                    float(series.stockout[row, span].mean()), empty[local], SERVICE_TOLERANCE, False
                )
            placed = float(series.orders_placed[row, span].sum()) / window.days * DAYS_PER_MONTH
            items.append(
                PolicyItem(
                    item_id=item.item_id,
                    location_id=item.location_id,
                    days=window.days,
                    recorded_start=window.recorded_start,
                    stockout_days=empty_days,
                    average_stock=average_stock,
                    fill_rate=fill_rate,
                    fill_rate_estimated=estimated,
                    orders_per_month=_compare(placed, orders[local], STOCK_TOLERANCE, True),
                    days_of_cover=cover,
                )
            )
    if not items:
        return None
    check = PolicyCheck(
        items=items,
        n_scenarios=calibration.config.calibration.twin_scenarios,
        items_without_rule=int((~stated).sum()),
        items_too_short=int((stated & ~seen).sum()),
        passed=False,
        message="",
    )
    shares = [check.share_stockout_days, check.share_average_stock]
    known = [share for share in shares if share is not None]
    check.passed = bool(known) and all(share >= PASSING_ITEM_SHARE for share in known)

    def percent(share: float | None) -> str:
        return "not available" if share is None else f"{share:.0%}"

    figures = (
        f"stockout days {percent(check.share_stockout_days)}, average stock "
        f"{percent(check.share_average_stock)} of {len(items)} items (for information: "
        f"fill rate {percent(check.share_fill_rate)}, orders per month "
        f"{percent(check.share_orders)})"
    )
    if check.passed:
        check.message = (
            "Simulating the stated policy on the fitted models reproduces what was "
            f"recorded: {figures}."
        )
    elif not known:
        check.message = (
            "The stated policy was simulated, but the records hold neither stockout days nor "
            "stock levels to compare with."
        )
    else:
        check.message = (
            "Simulating the stated policy on the fitted models does not reproduce what was "
            f"recorded: {figures}. At least {PASSING_ITEM_SHARE:.0%} is needed on stockout "
            "days and on average stock. The usual cause is that planners do not follow the "
            "stated rule; unrecorded stock movements and a poor demand fit are the others. "
            "The current-policy baseline is the *stated* policy, not the actual one."
        )
    return check


# --------------------------------------------------------------------------------------
# Both levels
# --------------------------------------------------------------------------------------


@dataclass
class TwinReport:
    """The verdict every later result carries."""

    dynamics: DynamicsCheck | None
    policy: PolicyCheck | None
    notes: list[str] = field(default_factory=list)

    @property
    def status(self) -> TwinStatus:
        checks = [check for check in (self.dynamics, self.policy) if check is not None]
        if not checks:
            return "unvalidated"
        if not all(check.passed for check in checks):
            return "failed"
        return "validated" if len(checks) == 2 else "partly validated"

    def status_line(self) -> str:
        def word(check: DynamicsCheck | PolicyCheck | None) -> str:
            if check is None:
                return "not run"
            return "passed" if check.passed else "failed"

        return (
            f"Twin {self.status}: level 1 (dynamics) {word(self.dynamics)}, "
            f"level 2 (policy) {word(self.policy)}."
        )

    def as_dict(self) -> dict[str, object]:
        return {
            "status": self.status,
            "status_line": self.status_line(),
            "notes": list(self.notes),
            "dynamics": None if self.dynamics is None else self.dynamics.as_dict(),
            "policy": None if self.policy is None else self.policy.as_dict(),
        }


def validate_twin(calibration: Calibration, dataset: Dataset) -> TwinReport:
    """Run both levels of twin validation, each when its table exists."""
    report = TwinReport(
        dynamics=check_dynamics(calibration), policy=check_policy(calibration, dataset)
    )
    if report.dynamics is None:
        report.notes.append(
            "Level 1 was not run: the dataset has no stock snapshots to compare with."
        )
    if report.policy is None:
        report.notes.append(
            "Level 2 was not run: the dataset states no current policy for the calibrated items."
        )
    if report.status == "unvalidated":
        report.notes.append(
            "The twin is unvalidated: nothing in the data allows the simulator to be checked "
            "against what happened. Every later result carries this label."
        )
    return report
