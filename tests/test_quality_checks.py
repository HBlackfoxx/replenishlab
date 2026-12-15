"""Every check DQ-01 to DQ-17 is triggered by a deliberately broken dataset.

Milestone M1 acceptance: each check is reported with file, row and column
(as precisely as the check allows: a check about an item as a whole has no
row). Requirements FR-ING-02 and FR-ING-03.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import pytest

from replenishlab.schema import CHECKS, Dataset, Issue, Severity, Verdict, load_dataset
from tests.builders import (
    DAYS,
    Tables,
    base_tables,
    day,
    demand_index,
    drop_column,
    file_row,
    write_tables,
)


def load(tmp_path: Path, tables: Tables) -> Dataset:
    return load_dataset(write_tables(tmp_path / "data", tables))


def verdict_of(dataset: Dataset, item_id: str) -> Verdict:
    (found,) = [item for item in dataset.quality.items if item.item_id == item_id]
    return found.verdict


def test_clean_dataset_has_no_finding(tmp_path: Path) -> None:
    dataset = load(tmp_path, base_tables())
    report = dataset.quality
    assert [issue for check in CHECKS for issue in report.log.issues(check.id)] == []
    assert report.exit_code == 0
    assert {item.verdict for item in report.items} == {Verdict.USABLE}
    assert dataset.usable_items() == [("A", "MAIN"), ("B", "MAIN")]


@dataclass(frozen=True)
class Case:
    """One way of breaking the clean dataset and the finding it must produce."""

    check: str
    name: str
    breakage: Callable[[Tables], None]
    severity: Severity
    file: str
    row: int | None
    column: str | None
    item_id: str | None = None
    verdict: Verdict | None = None
    """Expected verdict of ``item_id`` afterwards, when worth asserting."""


def _set(table: str, index: int, column: str, value: str) -> Callable[[Tables], None]:
    def breakage(tables: Tables) -> None:
        tables[table][index][column] = value

    return breakage


def _append(table: str, row: dict[str, str]) -> Callable[[Tables], None]:
    def breakage(tables: Tables) -> None:
        tables[table].append(row)

    return breakage


def _drop_column(table: str, column: str) -> Callable[[Tables], None]:
    def breakage(tables: Tables) -> None:
        drop_column(tables[table], column)

    return breakage


def _keep_days(days: int) -> Callable[[Tables], None]:
    """Make item A a recent item: only its last ``days`` days have records."""

    def breakage(tables: Tables) -> None:
        first = day(DAYS - days)
        tables["demand"] = [
            row for row in tables["demand"] if row["item_id"] != "A" or row["date"] >= first
        ]

    return breakage


def _remove_demand(item: str | None, first: int, last: int) -> Callable[[Tables], None]:
    """Remove demand rows of days ``first`` to ``last`` for one item, or for all."""

    def breakage(tables: Tables) -> None:
        tables["demand"] = [
            row
            for row in tables["demand"]
            if not (day(first) <= row["date"] <= day(last) and item in (None, row["item_id"]))
        ]

    return breakage


def _no_stockout_information(tables: Tables) -> None:
    drop_column(tables["demand"], "stockout_flag")
    del tables["stock_snapshots"]


def _flag_stockouts(tables: Tables) -> None:
    for offset in range(100):  # 100 of 400 days
        tables["demand"][demand_index(offset, "A")]["stockout_flag"] = "true"


def _few_receipts(tables: Tables) -> None:
    orders = tables["purchase_orders"]
    tables["purchase_orders"] = [row for row in orders if row["item_id"] == "A"] + [
        row for row in orders if row["item_id"] == "B"
    ][:3]


ORDER_A0, ORDER_B0 = 0, 10  # indices of the first purchase order line of each item

CASES = [
    # DQ-01: table or column missing, wrong type, value out of range.
    Case(
        "DQ-01",
        "required column missing",
        _drop_column("demand", "quantity"),
        Severity.ERROR,
        "demand.csv",
        None,
        "quantity",
    ),
    Case(
        "DQ-01",
        "text where a number is expected",
        _set("items", 0, "unit_cost", "abc"),
        Severity.ERROR,
        "items.csv",
        file_row(0),
        "unit_cost",
        "A",
        Verdict.EXCLUDED,
    ),
    Case(
        "DQ-01",
        "pack size of zero",
        _set("items", 1, "pack_size", "0"),
        Severity.ERROR,
        "items.csv",
        file_row(1),
        "pack_size",
        "B",
        Verdict.EXCLUDED,
    ),
    Case(
        "DQ-01",
        "date not understood",
        _set("demand", demand_index(5, "A"), "date", "14 March 2025"),
        Severity.ERROR,
        "demand.csv",
        file_row(demand_index(5, "A")),
        "date",
        "A",
        Verdict.WARNINGS,
    ),
    Case(
        "DQ-01",
        "empty cell in a required column",
        _set("purchase_orders", ORDER_A0 + 2, "order_date", ""),
        Severity.ERROR,
        "purchase_orders.csv",
        file_row(ORDER_A0 + 2),
        "order_date",
        "A",
    ),
    Case(
        "DQ-01",
        "identifier with surrounding whitespace",
        _set("demand", demand_index(9, "B"), "item_id", " B"),
        Severity.ERROR,
        "demand.csv",
        file_row(demand_index(9, "B")),
        "item_id",
        "B",
    ),
    Case(
        "DQ-01",
        "unknown policy type",
        _set("current_policy", 0, "policy_type", "magic"),
        Severity.ERROR,
        "current_policy.csv",
        file_row(0),
        "policy_type",
        "A",
    ),
    Case(
        "DQ-01",
        "policy parameter missing for its type",
        _set("current_policy", 0, "min_qty", ""),
        Severity.ERROR,
        "current_policy.csv",
        file_row(0),
        "min_qty",
        "A",
        Verdict.WARNINGS,
    ),
    Case(
        "DQ-01",
        "boolean not recognized",
        _set("demand", demand_index(3, "A"), "stockout_flag", "maybe"),
        Severity.ERROR,
        "demand.csv",
        file_row(demand_index(3, "A")),
        "stockout_flag",
        "A",
    ),
    # DQ-02: duplicate primary key.
    Case(
        "DQ-02",
        "item listed twice",
        _append("items", {"item_id": "A", "unit_cost": "9"}),
        Severity.ERROR,
        "items.csv",
        4,
        "item_id",
        "A",
        Verdict.WARNINGS,
    ),
    Case(
        "DQ-02",
        "purchase order line listed twice",
        _set("purchase_orders", ORDER_A0 + 1, "po_line_id", "PO-A-00"),
        Severity.ERROR,
        "purchase_orders.csv",
        file_row(ORDER_A0 + 1),
        "po_line_id",
        "A",
    ),
    Case(
        "DQ-02",
        "two snapshots for the same day",
        _set("stock_snapshots", 2, "date", day(0)),
        Severity.ERROR,
        "stock_snapshots.csv",
        file_row(2),
        "date, item_id, location_id",
        "A",
    ),
    # DQ-03: item not in the items table.
    Case(
        "DQ-03",
        "demand for an unknown item",
        _set("demand", demand_index(7, "B"), "item_id", "Z"),
        Severity.ERROR,
        "demand.csv",
        file_row(demand_index(7, "B")),
        "item_id",
        "Z",
    ),
    Case(
        "DQ-03",
        "purchase order for an unknown item",
        _set("purchase_orders", ORDER_B0, "item_id", "Z"),
        Severity.ERROR,
        "purchase_orders.csv",
        file_row(ORDER_B0),
        "item_id",
        "Z",
    ),
    # DQ-04: unit cost missing or zero.
    Case(
        "DQ-04",
        "unit cost missing",
        _set("items", 0, "unit_cost", ""),
        Severity.WARNING,
        "items.csv",
        file_row(0),
        "unit_cost",
        "A",
        Verdict.WARNINGS,
    ),
    Case(
        "DQ-04",
        "unit cost zero",
        _set("items", 1, "unit_cost", "0"),
        Severity.WARNING,
        "items.csv",
        file_row(1),
        "unit_cost",
        "B",
        Verdict.WARNINGS,
    ),
    # DQ-05: negative demand quantities.
    Case(
        "DQ-05",
        "a return",
        _set("demand", demand_index(20, "A"), "quantity", "-2"),
        Severity.WARNING,
        "demand.csv",
        file_row(demand_index(20, "A")),
        "quantity",
        "A",
        Verdict.WARNINGS,
    ),
    # DQ-06: history too short.
    Case(
        "DQ-06",
        "less than a year of history",
        _keep_days(200),
        Severity.WARNING,
        "demand.csv",
        None,
        "date",
        "A",
        Verdict.WARNINGS,
    ),
    Case(
        "DQ-06",
        "less than 90 days of history",
        _keep_days(60),
        Severity.ERROR,
        "demand.csv",
        None,
        "date",
        "A",
        Verdict.EXCLUDED,
    ),
    # DQ-07: days with no record for any item.
    Case(
        "DQ-07",
        "a week without any record",
        _remove_demand(None, 100, 106),
        Severity.INFO,
        "demand.csv",
        None,
        "date",
    ),
    # DQ-08: zero-demand days of an item.
    Case(
        "DQ-08",
        "days without sales for one item",
        _remove_demand("A", 100, 139),
        Severity.INFO,
        "demand.csv",
        None,
        "quantity",
        "A",
        Verdict.USABLE,
    ),
    # DQ-09: no stockout information.
    Case(
        "DQ-09",
        "no flag and no snapshot",
        _no_stockout_information,
        Severity.WARNING,
        "demand.csv",
        None,
        "stockout_flag",
        None,
    ),
    # DQ-10: too many censored days.
    Case(
        "DQ-10",
        "a quarter of the days are stockout days",
        _flag_stockouts,
        Severity.WARNING,
        "demand.csv",
        None,
        "stockout_flag",
        "A",
        Verdict.WARNINGS,
    ),
    # DQ-11: receipt before order.
    Case(
        "DQ-11",
        "receipt date before order date",
        _set("purchase_orders", ORDER_A0 + 4, "receipt_date", day(0)),
        Severity.ERROR,
        "purchase_orders.csv",
        file_row(ORDER_A0 + 4),
        "receipt_date",
        "A",
        Verdict.WARNINGS,
    ),
    # DQ-12: open purchase order lines.
    Case(
        "DQ-12",
        "a line without a receipt",
        _set("purchase_orders", ORDER_B0 + 9, "receipt_date", ""),
        Severity.INFO,
        "purchase_orders.csv",
        file_row(ORDER_B0 + 9),
        "receipt_date",
        "B",
        Verdict.USABLE,
    ),
    # DQ-13: lead-time outliers.
    Case(
        "DQ-13",
        "one delivery took two months",
        _set("purchase_orders", ORDER_A0 + 3, "receipt_date", day(3 * 30 + 60)),
        Severity.WARNING,
        "purchase_orders.csv",
        file_row(ORDER_A0 + 3),
        "receipt_date",
        "A",
        Verdict.WARNINGS,
    ),
    # DQ-14: too few receipts.
    Case(
        "DQ-14",
        "three receipts only",
        _few_receipts,
        Severity.INFO,
        "purchase_orders.csv",
        None,
        "receipt_date",
        "B",
        Verdict.USABLE,
    ),
    # DQ-15: negative stock.
    Case(
        "DQ-15",
        "a negative snapshot",
        _set("stock_snapshots", 40, "on_hand", "-4"),
        Severity.WARNING,
        "stock_snapshots.csv",
        file_row(40),
        "on_hand",
        "A",
        Verdict.WARNINGS,
    ),
    # DQ-16: inconsistent constraints.
    Case(
        "DQ-16",
        "MOQ not a multiple of the pack size",
        _set("items", 0, "moq", "10"),
        Severity.ERROR,
        "items.csv",
        file_row(0),
        "moq",
        "A",
        Verdict.EXCLUDED,
    ),
    Case(
        "DQ-16",
        "maximum order below the MOQ",
        _set("items", 0, "max_order_qty", "6"),
        Severity.ERROR,
        "items.csv",
        file_row(0),
        "max_order_qty",
        "A",
        Verdict.EXCLUDED,
    ),
    # DQ-17: a file read in another form than the documented one. A fact, not a defect.
    Case(
        "DQ-17",
        "decimal comma",
        _set("items", 0, "unit_cost", "2,5"),
        Severity.INFO,
        "items.csv",
        None,
        "unit_cost",
        None,
        Verdict.USABLE,
    ),
]


def test_every_check_has_a_case() -> None:
    assert {case.check for case in CASES} == {check.id for check in CHECKS}


@pytest.mark.parametrize("case", CASES, ids=lambda case: f"{case.check} {case.name}")
def test_broken_dataset_triggers_check(tmp_path: Path, case: Case) -> None:
    tables = base_tables()
    case.breakage(tables)
    dataset = load(tmp_path, tables)
    report = dataset.quality

    def matches(issue: Issue) -> bool:
        return (
            issue.severity is case.severity
            and issue.file == case.file
            and issue.row == case.row
            and issue.column == case.column
            and issue.item_id == case.item_id
        )

    found = report.log.issues(case.check)
    assert any(matches(issue) for issue in found), [issue.as_dict() for issue in found]

    # The breakage triggers nothing more severe than expected in other checks.
    if case.severity is not Severity.ERROR:
        assert report.n_errors == 0
    if case.verdict is not None and case.item_id is not None:
        assert verdict_of(dataset, case.item_id) is case.verdict


def test_missing_required_table_blocks(tmp_path: Path) -> None:
    tables = base_tables()
    del tables["demand"]
    report = load(tmp_path, tables).quality
    assert report.exit_code == 2
    assert report.blocked == ["required table demand is missing"]
    (issue,) = report.log.issues("DQ-01")
    assert issue.file == "demand.csv"
    assert report.items == []


def test_missing_required_column_blocks(tmp_path: Path) -> None:
    tables = base_tables()
    drop_column(tables["items"], "unit_cost")
    report = load(tmp_path, tables).quality
    assert report.exit_code == 2
    assert "items" in report.blocked[0]


def test_error_rows_are_left_out_of_the_tables(tmp_path: Path) -> None:
    tables = base_tables()
    tables["demand"][demand_index(5, "A")]["quantity"] = "many"
    tables["purchase_orders"][ORDER_A0]["receipt_date"] = "2020-01-01"
    dataset = load(tmp_path, tables)
    assert dataset.quality.exit_code == 1
    assert file_row(demand_index(5, "A")) not in dataset.table("demand").index
    assert file_row(ORDER_A0) not in dataset.table("purchase_orders").index
    assert len(dataset.table("demand")) == len(tables["demand"]) - 1


def test_returns_report_their_share_of_volume(tmp_path: Path) -> None:
    tables = base_tables()
    tables["demand"][demand_index(20, "A")]["quantity"] = "-12"
    (issue,) = load(tmp_path, tables).quality.log.issues("DQ-05")
    # 399 days at 3 units sold, 12 units returned.
    assert f"{12 / (399 * 3):.1%} of units sold" in issue.message


def test_item_without_demand_is_excluded_without_an_error(tmp_path: Path) -> None:
    tables = base_tables()
    tables["items"].append({"item_id": "DEAD", "unit_cost": "1"})
    dataset = load(tmp_path, tables)
    assert dataset.quality.n_errors == 0
    assert verdict_of(dataset, "DEAD") is Verdict.EXCLUDED
    assert ("DEAD", "MAIN") not in dataset.usable_items()


def test_history_runs_to_the_end_of_the_dataset(tmp_path: Path) -> None:
    """An item that stops selling keeps its window: the days after are days without demand."""
    tables = base_tables()
    tables["demand"] = [
        row for row in tables["demand"] if row["item_id"] != "A" or row["date"] < day(300)
    ]
    dataset = load(tmp_path, tables)
    (item,) = [item for item in dataset.quality.items if item.item_id == "A"]
    assert item.history_days == DAYS
    assert item.last_date == day(DAYS - 1)
    assert item.zero_share == pytest.approx(100 / DAYS)
    assert dataset.quality.log.count("DQ-06") == 0


def test_snapshot_at_zero_counts_as_a_stockout_day(tmp_path: Path) -> None:
    tables = base_tables()
    drop_column(tables["demand"], "stockout_flag")
    for index in range(0, 2 * 120, 2):  # item A, first 120 days
        tables["stock_snapshots"][index]["on_hand"] = "0"
    dataset = load(tmp_path, tables)
    (item,) = [item for item in dataset.quality.items if item.item_id == "A"]
    assert item.censored_share == pytest.approx(120 / 400)
    assert dataset.quality.log.count("DQ-10") == 1
    assert dataset.quality.log.count("DQ-09") == 0


def test_findings_are_counted_beyond_the_stored_examples(tmp_path: Path) -> None:
    tables = base_tables()
    for index in range(0, 100, 2):
        tables["demand"][index]["quantity"] = "x"
    folder = write_tables(tmp_path / "data", tables)
    report = load_dataset(folder, max_examples=10).quality
    assert report.log.count("DQ-01") == 50
    assert len(report.log.issues("DQ-01")) == 10
