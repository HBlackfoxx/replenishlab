"""The data-quality checks DQ-02 to DQ-16 and the per-item verdict (FR-ING-03).

DQ-01 (structure and cell values) is raised while files are parsed; the checks
here compare rows and tables with each other. Nothing in this module modifies
the files. It returns cleaned copies of the tables: rows hit by an error are
left out, and items hit by an item-level error are marked as excluded.
"""

from __future__ import annotations

from collections.abc import Hashable
from dataclasses import dataclass, field
from enum import StrEnum
from typing import cast

import numpy as np
import pandas as pd

from replenishlab.schema.issues import Issue, IssueLog, ItemFlags, Severity
from replenishlab.schema.parsing import ParsedTable

KEYS = ["item_id", "location_id"]

MIN_HISTORY_DAYS = 90
"""Below this many days of history an item is excluded (DQ-06, error)."""

FULL_HISTORY_DAYS = 365
"""Below this many days no yearly seasonality can be estimated (DQ-06, warning)."""

MAX_CENSORED_SHARE = 0.20
"""Share of stockout days above which an item is flagged (DQ-10)."""

MIN_RECEIPTS = 8
"""Receipts needed for an item to use its own lead-time distribution (DQ-14)."""

OUTLIER_IQR_FACTOR = 3.0
"""A lead time above the upper quartile plus this many interquartile ranges is an outlier."""

_WEEKDAYS = ("Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun")


class Verdict(StrEnum):
    USABLE = "usable"
    WARNINGS = "usable with warnings"
    EXCLUDED = "excluded"


@dataclass(frozen=True)
class ItemVerdict:
    """What the checks concluded about one item-location, with the numbers behind it."""

    item_id: str
    location_id: str | None
    verdict: Verdict
    reasons: tuple[str, ...]
    history_days: int = 0
    first_date: str | None = None
    last_date: str | None = None
    demand_days: int = 0
    zero_share: float | None = None
    censored_share: float | None = None
    receipts: int = 0
    open_orders: int = 0

    def as_dict(self) -> dict[str, object]:
        return {
            "item_id": self.item_id,
            "location_id": self.location_id,
            "verdict": self.verdict.value,
            "reasons": list(self.reasons),
            "history_days": self.history_days,
            "first_date": self.first_date,
            "last_date": self.last_date,
            "demand_days": self.demand_days,
            "zero_share": self.zero_share,
            "censored_share": self.censored_share,
            "receipts": self.receipts,
            "open_orders": self.open_orders,
        }


@dataclass
class QualityOutcome:
    """Cleaned tables and item verdicts produced by the checks."""

    tables: dict[str, pd.DataFrame] = field(default_factory=dict)
    items: list[ItemVerdict] = field(default_factory=list)


def aggregate_daily_demand(demand: pd.DataFrame) -> pd.DataFrame:
    """One row per item-location and day (calibration, section 1.1).

    Quantities of a day are summed, so returns are netted within the day, and
    the net is floored at zero. ``stockout`` is true when any row of the day is
    flagged; ``flag_known`` is true when any row of the day carries a flag value.
    """
    frame = demand.assign(
        stockout=demand["stockout_flag"].fillna(False).astype(bool),
        flag_known=demand["stockout_flag"].notna(),
    )
    daily = frame.groupby([*KEYS, "date"], sort=True, as_index=False).agg(
        quantity=("quantity", "sum"),
        stockout=("stockout", "max"),
        flag_known=("flag_known", "max"),
    )
    daily["quantity"] = daily["quantity"].clip(lower=0.0)
    return daily


def _kept_rows(parsed: ParsedTable, flags: ItemFlags) -> pd.DataFrame:
    """Rows without a DQ-01 problem; items that lost rows are flagged."""
    frame = parsed.frame
    if parsed.name != "items" and "item_id" in frame.columns:
        lost = frame.loc[~parsed.valid, "item_id"].dropna().value_counts()
        for item_id, count in lost.items():
            flags.warn(
                str(item_id), None, "DQ-01", f"{count} row(s) of {parsed.file} ignored (invalid)"
            )
    return frame.loc[parsed.valid].copy()


def _drop_duplicate_keys(
    parsed: ParsedTable, frame: pd.DataFrame, log: IssueLog, flags: ItemFlags
) -> pd.DataFrame:
    """DQ-02: keep the first row of each primary key, report and drop the others."""
    key = list(parsed.table.key)
    if not key or frame.empty:
        return frame
    duplicated = frame.duplicated(subset=key, keep="first")
    if not duplicated.any():
        return frame
    first_rows = frame.reset_index().groupby(key, sort=False, dropna=False)["row"].first()
    repeats = frame.loc[duplicated]
    for row, record in repeats.head(log.max_examples).iterrows():
        values = tuple(record[name] for name in key)
        first = first_rows.loc[values if len(key) > 1 else values[0]]
        shown = ", ".join(f"{name}={_show(value)}" for name, value in zip(key, values, strict=True))
        item = record.get("item_id")
        log.add(
            Issue(
                "DQ-02",
                Severity.ERROR,
                f"duplicate key ({shown}); first seen in row {first}, this row is ignored",
                table=parsed.name,
                file=parsed.file,
                row=_as_int(row),
                column=key[0] if len(key) == 1 else ", ".join(key),
                item_id=str(item) if isinstance(item, str) else None,
            )
        )
    log.bump("DQ-02", Severity.ERROR, len(repeats) - min(len(repeats), log.max_examples))
    if "item_id" in frame.columns:
        for item_id, count in repeats["item_id"].dropna().value_counts().items():
            flags.warn(
                str(item_id), None, "DQ-02", f"{count} duplicate row(s) in {parsed.file} ignored"
            )
    return frame.loc[~duplicated]


def _as_int(label: Hashable) -> int:
    """An index label known to be a whole number (a source row, a weekday)."""
    return int(cast("int", label))


def _pair(label: Hashable) -> tuple[str, str]:
    """The (item_id, location_id) carried by a two-level index label."""
    item_id, location_id = cast("tuple[object, object]", label)
    return str(item_id), str(location_id)


def _show(value: object) -> str:
    if isinstance(value, pd.Timestamp):
        return value.strftime("%Y-%m-%d")
    return str(value)


def _drop_unknown_items(
    parsed: ParsedTable, frame: pd.DataFrame, known_items: set[str], log: IssueLog
) -> pd.DataFrame:
    """DQ-03: rows whose item is not in ``items`` are reported per item and dropped."""
    if frame.empty:
        return frame
    unknown = ~frame["item_id"].isin(known_items)
    if not unknown.any():
        return frame
    strangers = frame.loc[unknown].reset_index()
    groups = strangers.groupby("item_id", sort=True)["row"].agg(["min", "size"])
    for item_id, group in groups.iterrows():
        count = int(group["size"])
        log.add(
            Issue(
                "DQ-03",
                Severity.ERROR,
                f"item {item_id!r} is not in the items table; {count} row(s) ignored, "
                f"the first is row {int(group['min'])}",
                table=parsed.name,
                file=parsed.file,
                row=int(group["min"]),
                column="item_id",
                item_id=str(item_id),
            )
        )
    return frame.loc[~unknown]


def _check_items(
    parsed: ParsedTable, log: IssueLog, flags: ItemFlags
) -> tuple[pd.DataFrame, set[str]]:
    """Items: DQ-01 consequences, DQ-02, DQ-04, DQ-16. Returns clean rows and all known ids."""
    frame = parsed.frame
    has_id = frame["item_id"].notna()
    known = {str(item_id) for item_id in frame.loc[has_id, "item_id"]}

    for row, item_id in frame.loc[has_id & ~parsed.valid, "item_id"].items():
        flags.exclude(str(item_id), None, "DQ-01", f"invalid value in {parsed.file} row {row}")

    clean = _drop_duplicate_keys(parsed, frame.loc[has_id & parsed.valid].copy(), log, flags)

    cost = clean["unit_cost"]
    for row, record in clean.loc[cost.isna() | (cost == 0)].iterrows():
        problem = "missing" if pd.isna(record["unit_cost"]) else "zero"
        log.add(
            Issue(
                "DQ-04",
                Severity.WARNING,
                f"unit cost is {problem}; holding cost cannot be derived for this item",
                table=parsed.name,
                file=parsed.file,
                row=_as_int(row),
                column="unit_cost",
                item_id=str(record["item_id"]),
            )
        )
        flags.warn(str(record["item_id"]), None, "DQ-04", f"unit cost is {problem}")

    pack, moq, cap = clean["pack_size"], clean["moq"], clean["max_order_qty"]
    packs = moq / pack
    problems = [
        (
            (moq > 0) & ((packs - packs.round()).abs() > 1e-9 * packs.clip(lower=1.0)),
            "moq",
            "moq {moq:g} is not a multiple of pack_size {pack:g}",
        ),
        (cap.notna() & (cap < moq), "max_order_qty", "max_order_qty {cap:g} is below moq {moq:g}"),
        (
            cap.notna() & (cap < pack),
            "max_order_qty",
            "max_order_qty {cap:g} is below pack_size {pack:g}",
        ),
    ]
    for mask, column, template in problems:
        for row, record in clean.loc[mask].iterrows():
            message = template.format(
                moq=record["moq"], pack=record["pack_size"], cap=record["max_order_qty"]
            )
            log.add(
                Issue(
                    "DQ-16",
                    Severity.ERROR,
                    f"{message}; no order can satisfy all constraints",
                    table=parsed.name,
                    file=parsed.file,
                    row=_as_int(row),
                    column=column,
                    item_id=str(record["item_id"]),
                )
            )
            flags.exclude(str(record["item_id"]), None, "DQ-16", message)
    return clean, known


def _check_returns(
    parsed: ParsedTable, demand: pd.DataFrame, log: IssueLog, flags: ItemFlags
) -> None:
    """DQ-05: negative quantities, with the share of volume they represent."""
    negative = demand.loc[demand["quantity"] < 0].reset_index()
    if negative.empty:
        return
    returned = negative.groupby(KEYS, sort=True).agg(
        rows=("row", "size"), first_row=("row", "min"), volume=("quantity", "sum")
    )
    sold = demand.loc[demand["quantity"] > 0].groupby(KEYS)["quantity"].sum()
    for key, group in returned.iterrows():
        item_id, location_id = _pair(key)
        gross = float(sold.get((item_id, location_id), 0.0))
        volume = -float(group["volume"])
        share = f"{volume / gross:.1%} of units sold" if gross > 0 else "no positive sales"
        message = f"{int(group['rows'])} negative quantities (returns), {share}"
        log.add(
            Issue(
                "DQ-05",
                Severity.WARNING,
                f"{message}; netted within the day, floored at zero",
                table=parsed.name,
                file=parsed.file,
                row=int(group["first_row"]),
                column="quantity",
                item_id=str(item_id),
                location_id=str(location_id),
            )
        )
        flags.warn(str(item_id), str(location_id), "DQ-05", message)


def _check_calendar(parsed: ParsedTable, daily: pd.DataFrame, log: IssueLog) -> None:
    """DQ-07: days on which no item has any record."""
    if daily.empty:
        return
    seen = pd.DatetimeIndex(daily["date"].unique())
    calendar = pd.date_range(seen.min(), seen.max(), freq="D")
    missing = calendar.difference(seen)
    if missing.empty:
        return
    by_weekday = pd.Series(missing.day_of_week).value_counts()
    weekdays = ", ".join(f"{_WEEKDAYS[_as_int(day)]} {count}" for day, count in by_weekday.items())
    examples = ", ".join(day.strftime("%Y-%m-%d") for day in missing[:5])
    log.add(
        Issue(
            "DQ-07",
            Severity.INFO,
            f"{len(missing)} of {len(calendar)} calendar days have no record for any item "
            f"(by weekday: {weekdays}; first: {examples}); closed days or a gap in the export",
            table=parsed.name,
            file=parsed.file,
            column="date",
        )
    )


def _censored_days(
    daily: pd.DataFrame, snapshots: pd.DataFrame | None, stats: pd.DataFrame
) -> pd.Series:
    """Number of stockout days per item-location, inside the item's history window."""
    sources = [daily.loc[daily["stockout"], [*KEYS, "date"]]]
    if snapshots is not None and not snapshots.empty:
        sources.append(snapshots.loc[snapshots["on_hand"] <= 0, [*KEYS, "date"]])
    days = pd.concat(sources, ignore_index=True).drop_duplicates()
    days = days.merge(stats[["first", "last"]].reset_index(), on=KEYS, how="inner")
    inside = (days["date"] >= days["first"]) & (days["date"] <= days["last"])
    return days.loc[inside].groupby(KEYS).size()


def _upper_fences(lead: pd.Series, by: list[pd.Series]) -> tuple[pd.Series, pd.Series]:
    """Per-row group size and outlier fence, for groups defined by ``by``."""
    grouped = lead.groupby(by, sort=False)
    size = grouped.transform("size")
    low = grouped.transform(lambda values: values.quantile(0.25))
    high = grouped.transform(lambda values: values.quantile(0.75))
    fence = high + OUTLIER_IQR_FACTOR * (high - low).clip(lower=1.0)
    return size, fence


def _check_lead_times(
    parsed: ParsedTable,
    orders: pd.DataFrame,
    items: pd.DataFrame,
    log: IssueLog,
    flags: ItemFlags,
) -> None:
    """DQ-13: lead times far above the usual ones of the item, its supplier or the dataset.

    The comparison group is the item-location when it has at least eight
    receipts, otherwise its supplier, otherwise all receipts. The interquartile
    range is taken as at least one day, so that a supplier who always delivers
    in exactly seven days does not turn an eight-day delivery into an outlier.
    """
    received = orders.loc[orders["receipt_date"].notna()]
    if len(received) < MIN_RECEIPTS:
        return
    lead = (received["receipt_date"] - received["order_date"]).dt.days.astype("float64")
    item_supplier = items.set_index("item_id")["supplier_id"]
    supplier = received["supplier_id"].fillna(received["item_id"].map(item_supplier))

    high = float(lead.quantile(0.75))
    spread = max(high - float(lead.quantile(0.25)), 1.0)
    fence = pd.Series(high + OUTLIER_IQR_FACTOR * spread, index=lead.index)

    with_supplier = supplier.notna()
    if with_supplier.any():
        size, group_fence = _upper_fences(lead[with_supplier], [supplier[with_supplier]])
        enough = size >= MIN_RECEIPTS
        fence.loc[enough.index[enough]] = group_fence[enough]

    size, group_fence = _upper_fences(lead, [received["item_id"], received["location_id"]])
    enough = size >= MIN_RECEIPTS
    fence.loc[enough.index[enough]] = group_fence[enough]

    outliers = received.loc[lead > fence]
    for row, record in outliers.head(log.max_examples).iterrows():
        days = int(lead.loc[_as_int(row)])
        log.add(
            Issue(
                "DQ-13",
                Severity.WARNING,
                f"lead time of {days} days is an outlier "
                f"(above {fence.loc[_as_int(row)]:.0f} days); kept by default",
                table=parsed.name,
                file=parsed.file,
                row=_as_int(row),
                column="receipt_date",
                item_id=str(record["item_id"]),
                location_id=str(record["location_id"]),
            )
        )
    log.bump("DQ-13", Severity.WARNING, len(outliers) - min(len(outliers), log.max_examples))
    counts = outliers.groupby(KEYS).size()
    for key, count in counts.items():
        item_id, location_id = _pair(key)
        flags.warn(str(item_id), str(location_id), "DQ-13", f"{count} lead-time outlier(s)")


def _check_orders(
    parsed: ParsedTable,
    known_items: set[str],
    items: pd.DataFrame,
    log: IssueLog,
    flags: ItemFlags,
) -> pd.DataFrame:
    """Purchase orders: DQ-02, DQ-03, DQ-11, DQ-12, DQ-13 and the received-quantity default."""
    orders = _kept_rows(parsed, flags)
    orders = _drop_duplicate_keys(parsed, orders, log, flags)
    orders = _drop_unknown_items(parsed, orders, known_items, log)

    reversed_dates = orders["receipt_date"].notna() & (
        orders["receipt_date"] < orders["order_date"]
    )
    for row, record in orders.loc[reversed_dates].head(log.max_examples).iterrows():
        log.add(
            Issue(
                "DQ-11",
                Severity.ERROR,
                f"receipt date {_show(record['receipt_date'])} is earlier than order date "
                f"{_show(record['order_date'])}; this row is ignored",
                table=parsed.name,
                file=parsed.file,
                row=_as_int(row),
                column="receipt_date",
                item_id=str(record["item_id"]),
                location_id=str(record["location_id"]),
            )
        )
    n_reversed = int(reversed_dates.sum())
    log.bump("DQ-11", Severity.ERROR, n_reversed - min(n_reversed, log.max_examples))
    for key, count in orders.loc[reversed_dates].groupby(KEYS).size().items():
        item_id, location_id = _pair(key)
        flags.warn(
            str(item_id), str(location_id), "DQ-11", f"{count} purchase order row(s) ignored"
        )
    orders = orders.loc[~reversed_dates].copy()

    received = orders["receipt_date"].notna()
    fill = received & orders["quantity_received"].isna()
    orders.loc[fill, "quantity_received"] = orders.loc[fill, "quantity_ordered"]

    still_open = orders.loc[~received].reset_index()
    if not still_open.empty:
        groups = still_open.groupby(KEYS, sort=True)["row"].agg(["min", "size"])
        for key, group in groups.iterrows():
            item_id, location_id = _pair(key)
            log.add(
                Issue(
                    "DQ-12",
                    Severity.INFO,
                    f"{int(group['size'])} open purchase order line(s) without a receipt",
                    table=parsed.name,
                    file=parsed.file,
                    row=int(group["min"]),
                    column="receipt_date",
                    item_id=str(item_id),
                    location_id=str(location_id),
                )
            )

    _check_lead_times(parsed, orders, items, log, flags)
    return orders


def _check_snapshots(
    parsed: ParsedTable, known_items: set[str], log: IssueLog, flags: ItemFlags
) -> pd.DataFrame:
    """Stock snapshots: DQ-02, DQ-03, DQ-15."""
    snapshots = _kept_rows(parsed, flags)
    snapshots = _drop_duplicate_keys(parsed, snapshots, log, flags)
    snapshots = _drop_unknown_items(parsed, snapshots, known_items, log)
    negative = snapshots.loc[snapshots["on_hand"] < 0].reset_index()
    if not negative.empty:
        groups = negative.groupby(KEYS, sort=True).agg(
            rows=("row", "size"), first_row=("row", "min"), lowest=("on_hand", "min")
        )
        for key, group in groups.iterrows():
            item_id, location_id = _pair(key)
            message = (
                f"{int(group['rows'])} snapshot(s) with negative stock, lowest {group['lowest']:g}"
            )
            log.add(
                Issue(
                    "DQ-15",
                    Severity.WARNING,
                    message,
                    table=parsed.name,
                    file=parsed.file,
                    row=int(group["first_row"]),
                    column="on_hand",
                    item_id=str(item_id),
                    location_id=str(location_id),
                )
            )
            flags.warn(str(item_id), str(location_id), "DQ-15", message)
    return snapshots


def _check_policy(
    parsed: ParsedTable, known_items: set[str], log: IssueLog, flags: ItemFlags
) -> pd.DataFrame:
    """Current policy: DQ-02, DQ-03, and the parameters each rule type needs (DQ-01)."""
    policy = _kept_rows(parsed, flags)
    policy = _drop_duplicate_keys(parsed, policy, log, flags)
    policy = _drop_unknown_items(parsed, policy, known_items, log)
    kind = policy["policy_type"]
    uses_min = kind.isin(["min_max", "reorder_point_fixed_qty"])
    uses_max = kind.isin(["min_max", "order_up_to"])
    problems = [
        (
            uses_min & policy["min_qty"].isna(),
            "min_qty",
            "min_qty is required for this policy type",
        ),
        (
            uses_max & policy["max_qty"].isna(),
            "max_qty",
            "max_qty is required for this policy type",
        ),
        (
            (kind == "reorder_point_fixed_qty") & policy["order_qty"].isna(),
            "order_qty",
            "order_qty is required for this policy type",
        ),
        (
            (kind == "min_max") & (policy["max_qty"] < policy["min_qty"]),
            "max_qty",
            "max_qty is below min_qty",
        ),
    ]
    broken = pd.Series(False, index=policy.index)
    for mask, column, message in problems:
        for row, record in policy.loc[mask & ~broken].iterrows():
            log.add(
                Issue(
                    "DQ-01",
                    Severity.ERROR,
                    f"{message} ({record['policy_type']}); this row is ignored",
                    table=parsed.name,
                    file=parsed.file,
                    row=_as_int(row),
                    column=column,
                    item_id=str(record["item_id"]),
                    location_id=str(record["location_id"]),
                )
            )
            flags.warn(
                str(record["item_id"]),
                str(record["location_id"]),
                "DQ-01",
                "stated policy is incomplete and ignored",
            )
        broken |= mask
    return policy.loc[~broken]


def _item_verdicts(
    stats: pd.DataFrame, items_without_demand: list[str], flags: ItemFlags
) -> list[ItemVerdict]:
    verdicts: list[ItemVerdict] = []
    for key, record in stats.iterrows():
        item_id, location_id = _pair(key)
        found = flags.for_item(item_id, location_id)
        if any(flag.excludes for flag in found):
            verdict = Verdict.EXCLUDED
        elif found:
            verdict = Verdict.WARNINGS
        else:
            verdict = Verdict.USABLE
        reasons = tuple(dict.fromkeys(f"{flag.check}: {flag.reason}" for flag in found))
        censored = record["censored_share"]
        verdicts.append(
            ItemVerdict(
                item_id=item_id,
                location_id=location_id,
                verdict=verdict,
                reasons=reasons,
                history_days=int(record["history_days"]),
                first_date=_show(record["first"]),
                last_date=_show(record["last"]),
                demand_days=int(record["demand_days"]),
                zero_share=float(record["zero_share"]),
                censored_share=None if pd.isna(censored) else float(censored),
                receipts=int(record["receipts"]),
                open_orders=int(record["open_orders"]),
            )
        )
    for item_id in items_without_demand:
        found = flags.for_item(item_id, None)
        reasons = ("no demand records", *(f"{flag.check}: {flag.reason}" for flag in found))
        verdicts.append(ItemVerdict(item_id, None, Verdict.EXCLUDED, tuple(dict.fromkeys(reasons))))
    return verdicts


def run_quality_checks(parsed: dict[str, ParsedTable], log: IssueLog) -> QualityOutcome:
    """Run DQ-02 to DQ-16 on parsed tables. The three required tables must be usable."""
    flags = ItemFlags()
    outcome = QualityOutcome()

    items, known_items = _check_items(parsed["items"], log, flags)
    outcome.tables["items"] = items

    demand_table = parsed["demand"]
    demand = _drop_unknown_items(demand_table, _kept_rows(demand_table, flags), known_items, log)
    outcome.tables["demand"] = demand
    _check_returns(demand_table, demand, log, flags)
    daily = aggregate_daily_demand(demand)

    stats = (
        daily.assign(sold=daily["quantity"] > 0)
        .groupby(KEYS, sort=True)
        .agg(first=("date", "min"), last=("date", "max"), demand_days=("sold", "sum"))
    )
    # An item's history runs from its first record to the last day of the dataset, not to
    # its own last record: the days after a slow item's last sale are days without demand.
    stats["last"] = daily["date"].max()
    stats["history_days"] = (stats["last"] - stats["first"]).dt.days + 1
    stats["zero_share"] = 1.0 - stats["demand_days"] / stats["history_days"]

    # DQ-06: too little history.
    for key, record in stats.iterrows():
        item_id, location_id = _pair(key)
        days = int(record["history_days"])
        if days >= FULL_HISTORY_DAYS:
            continue
        short = days < MIN_HISTORY_DAYS
        message = (
            f"history covers {days} day(s), fewer than {MIN_HISTORY_DAYS}: item excluded"
            if short
            else f"history covers {days} days, fewer than {FULL_HISTORY_DAYS}: "
            "no yearly seasonality can be estimated"
        )
        log.add(
            Issue(
                "DQ-06",
                Severity.ERROR if short else Severity.WARNING,
                message,
                table=demand_table.name,
                file=demand_table.file,
                column="date",
                item_id=str(item_id),
                location_id=str(location_id),
            )
        )
        if short:
            flags.exclude(str(item_id), str(location_id), "DQ-06", f"only {days} day(s) of history")
        else:
            flags.warn(str(item_id), str(location_id), "DQ-06", f"only {days} days of history")

    _check_calendar(demand_table, daily, log)

    # DQ-08: zero-demand days.
    for key, record in stats.loc[stats["zero_share"] > 0].iterrows():
        item_id, location_id = _pair(key)
        log.add(
            Issue(
                "DQ-08",
                Severity.INFO,
                f"{record['zero_share']:.0%} of {int(record['history_days'])} days "
                "have no recorded sales",
                table=demand_table.name,
                file=demand_table.file,
                column="quantity",
                item_id=str(item_id),
                location_id=str(location_id),
            )
        )
    with_demand = set(stats.index.get_level_values("item_id"))
    without_demand = sorted(known_items - with_demand)
    if without_demand:
        log.add(
            Issue(
                "DQ-08",
                Severity.INFO,
                f"{len(without_demand)} item(s) of the items table have no demand record at all "
                f"and are left out (first: {', '.join(without_demand[:5])})",
                table=demand_table.name,
                file=demand_table.file,
                column="item_id",
            )
        )

    orders = _check_orders(parsed["purchase_orders"], known_items, items, log, flags)
    outcome.tables["purchase_orders"] = orders

    snapshots: pd.DataFrame | None = None
    if "stock_snapshots" in parsed:
        snapshots = _check_snapshots(parsed["stock_snapshots"], known_items, log, flags)
        outcome.tables["stock_snapshots"] = snapshots
    if "current_policy" in parsed:
        outcome.tables["current_policy"] = _check_policy(
            parsed["current_policy"], known_items, log, flags
        )
    for name in ("stock_adjustments", "locations"):
        if name in parsed:
            kept = _kept_rows(parsed[name], flags)
            kept = _drop_duplicate_keys(parsed[name], kept, log, flags)
            if "item_id" in kept.columns:
                kept = _drop_unknown_items(parsed[name], kept, known_items, log)
            outcome.tables[name] = kept

    # DQ-09 and DQ-10: stockout information and censored share.
    has_flag = daily.groupby(KEYS)["flag_known"].max().reindex(stats.index, fill_value=False)
    has_snapshot = pd.Series(False, index=stats.index)
    if snapshots is not None and not snapshots.empty:
        has_snapshot = (
            (snapshots.groupby(KEYS).size() > 0).reindex(stats.index, fill_value=False).astype(bool)
        )
    informed = has_flag.astype(bool) | has_snapshot
    if not informed.any() and len(stats):
        log.add(
            Issue(
                "DQ-09",
                Severity.WARNING,
                "no stockout information at all (no stockout_flag values, no stock_snapshots): "
                "hidden demand on stockout days cannot be corrected, demand will be underestimated",
                table=demand_table.name,
                file=demand_table.file,
                column="stockout_flag",
            )
        )
    for item_id, location_id in stats.index[~informed.to_numpy()]:
        if informed.any():
            log.add(
                Issue(
                    "DQ-09",
                    Severity.WARNING,
                    "no stockout information for this item (no flag, no snapshot)",
                    table=demand_table.name,
                    file=demand_table.file,
                    column="stockout_flag",
                    item_id=str(item_id),
                    location_id=str(location_id),
                )
            )
        flags.warn(str(item_id), str(location_id), "DQ-09", "no stockout information")

    censored = _censored_days(daily, snapshots, stats).reindex(stats.index, fill_value=0)
    stats["censored_share"] = (censored / stats["history_days"]).where(informed, np.nan)
    heavy = stats["censored_share"] > MAX_CENSORED_SHARE
    for key, record in stats.loc[heavy].iterrows():
        item_id, location_id = _pair(key)
        message = f"{record['censored_share']:.0%} of days are stockout days"
        log.add(
            Issue(
                "DQ-10",
                Severity.WARNING,
                f"{message}, above {MAX_CENSORED_SHARE:.0%}: sales understate demand strongly",
                table=demand_table.name,
                file=demand_table.file,
                column="stockout_flag",
                item_id=str(item_id),
                location_id=str(location_id),
            )
        )
        flags.warn(str(item_id), str(location_id), "DQ-10", message)

    # DQ-14: receipts available for the lead-time fit.
    received = orders.loc[orders["receipt_date"].notna()]
    stats["receipts"] = received.groupby(KEYS).size().reindex(stats.index, fill_value=0)
    stats["open_orders"] = (
        orders.loc[orders["receipt_date"].isna()]
        .groupby(KEYS)
        .size()
        .reindex(stats.index, fill_value=0)
    )
    purchase_orders = parsed["purchase_orders"]
    for key, record in stats.loc[stats["receipts"] < MIN_RECEIPTS].iterrows():
        item_id, location_id = _pair(key)
        log.add(
            Issue(
                "DQ-14",
                Severity.INFO,
                f"{int(record['receipts'])} receipt(s), fewer than {MIN_RECEIPTS}: "
                "lead time will be pooled with the supplier or the dataset",
                table=purchase_orders.name,
                file=purchase_orders.file,
                column="receipt_date",
                item_id=str(item_id),
                location_id=str(location_id),
            )
        )

    outcome.items = _item_verdicts(stats, without_demand, flags)
    return outcome
