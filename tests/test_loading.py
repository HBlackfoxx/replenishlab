"""Loading canonical tables: file formats, types, defaults, config (FR-ING-01, 02, 04, 07)."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

import pandas as pd
import pytest

from replenishlab.schema import Dataset, DatasetError, load_dataset
from tests.builders import base_tables, drop_column, write_tables


def test_typed_tables_are_indexed_by_file_row(tmp_path: Path) -> None:
    dataset = load_dataset(write_tables(tmp_path, base_tables()))
    items = dataset.table("items")
    assert list(items.index) == [2, 3]
    assert items.loc[2, "item_id"] == "A"
    assert items["unit_cost"].dtype == "float64"
    assert items["integer_units"].dtype == "boolean"
    demand = dataset.table("demand")
    assert demand["date"].dtype == "datetime64[s]"
    assert demand.loc[2, "date"] == pd.Timestamp("2025-01-01")
    assert dataset.table("current_policy")["review_period_days"].dtype == "Int64"


def test_documented_defaults_are_applied(tmp_path: Path) -> None:
    """FR-ING-04: pack size 1, no minimum order quantity, single location."""
    tables = base_tables()
    for column in ("pack_size", "moq", "max_order_qty", "integer_units", "supplier_id"):
        drop_column(tables["items"], column)
    drop_column(tables["purchase_orders"], "quantity_received")
    tables["purchase_orders"][0]["receipt_date"] = ""
    drop_column(tables["current_policy"], "review_period_days")
    dataset = load_dataset(write_tables(tmp_path, tables))

    assert dataset.quality.n_errors == 0
    items = dataset.table("items")
    assert (items["pack_size"] == 1).all()
    assert (items["moq"] == 0).all()
    assert items["max_order_qty"].isna().all()
    assert items["integer_units"].all()
    assert items["supplier_id"].isna().all()
    for name in ("demand", "purchase_orders", "stock_snapshots", "current_policy"):
        assert (dataset.table(name)["location_id"] == "MAIN").all()
    orders = dataset.table("purchase_orders")
    assert pd.isna(orders.loc[2, "quantity_received"])  # still open
    assert orders.loc[3, "quantity_received"] == orders.loc[3, "quantity_ordered"]
    assert (dataset.table("current_policy")["review_period_days"] == 1).all()


def test_unknown_columns_are_ignored_and_listed(tmp_path: Path) -> None:
    tables = base_tables()
    for row in tables["items"]:
        row["colour"] = "blue"
    dataset = load_dataset(write_tables(tmp_path, tables))
    (summary,) = [table for table in dataset.quality.tables if table.name == "items"]
    assert summary.ignored_columns == ("colour",)
    assert "colour" not in dataset.table("items").columns
    assert dataset.quality.n_errors == 0


def test_blank_lines_do_not_shift_row_numbers(tmp_path: Path) -> None:
    folder = write_tables(tmp_path, base_tables())
    lines = (folder / "items.csv").read_text(encoding="utf-8").splitlines()
    lines.insert(2, "")  # a blank line between item A and item B
    lines[3] = lines[3].replace("5.0", "five")
    (folder / "items.csv").write_text("\n".join(lines) + "\n\n", encoding="utf-8")
    dataset = load_dataset(folder)
    (issue,) = dataset.quality.log.issues("DQ-01")
    assert (issue.row, issue.column, issue.item_id) == (4, "unit_cost", "B")
    (summary,) = [table for table in dataset.quality.tables if table.name == "items"]
    assert summary.rows_read == 2


def test_file_written_by_excel_with_a_byte_order_mark(tmp_path: Path) -> None:
    folder = write_tables(tmp_path, base_tables())
    content = (folder / "items.csv").read_text(encoding="utf-8")
    (folder / "items.csv").write_text(content, encoding="utf-8-sig")
    assert load_dataset(folder).quality.n_errors == 0


def test_parquet_gives_the_same_tables_as_csv(tmp_path: Path) -> None:
    from_csv = load_dataset(write_tables(tmp_path / "csv", base_tables()))
    parquet_dir = tmp_path / "parquet"
    parquet_dir.mkdir()
    for name, frame in from_csv.tables.items():
        frame.reset_index(drop=True).to_parquet(parquet_dir / f"{name}.parquet", index=False)
    from_parquet = load_dataset(parquet_dir)

    assert from_parquet.quality.n_errors == 0
    assert from_parquet.quality.n_warnings == 0
    for name, frame in from_csv.tables.items():
        other = from_parquet.table(name)
        assert list(other.index) == list(range(1, len(frame) + 1))  # no header row
        pd.testing.assert_frame_equal(
            other.reset_index(drop=True), frame.reset_index(drop=True), check_dtype=False
        )


def test_csv_and_parquet_side_by_side_is_an_error(tmp_path: Path) -> None:
    folder = write_tables(tmp_path, base_tables())
    pd.DataFrame({"item_id": ["A"], "unit_cost": [1.0]}).to_parquet(folder / "items.parquet")
    report = load_dataset(folder).quality
    assert report.exit_code == 2
    assert "keep only one" in report.log.issues("DQ-01")[0].message


def test_dataset_name_and_costs_come_from_the_config_file(tmp_path: Path) -> None:
    folder = write_tables(tmp_path / "acme-export", base_tables())
    assert load_dataset(folder).name == "acme-export"
    assert load_dataset(folder).quality.config_file is None

    (folder / "replenishlab.yaml").write_text(
        "dataset:\n  name: acme-2026\n  currency: USD\n"
        "costs:\n  holding_rate_per_year: 0.3\n  shortage:\n    mode: backlog\n",
        encoding="utf-8",
    )
    dataset = load_dataset(folder)
    assert dataset.name == "acme-2026"
    assert dataset.config.dataset.currency == "USD"
    assert dataset.config.costs.holding_rate_per_year == 0.3
    assert dataset.config.costs.shortage.mode == "backlog"
    assert dataset.config.costs.shortage.target_service_level == 0.95
    assert dataset.quality.config_file == "replenishlab.yaml"


@pytest.mark.parametrize(
    ("content", "expected"),
    [
        ("costs:\n  holding_rate: 0.3\n", "costs.holding_rate"),
        ("costs:\n  shortage:\n    method: explicit\n", "explicit_cost"),
        ("review_period_days: 0\n", "review_period_days"),
        ("- just\n- a list\n", "mapping"),
        ("costs: [unclosed\n", "not valid YAML"),
    ],
)
def test_broken_config_names_the_problem(tmp_path: Path, content: str, expected: str) -> None:
    folder = write_tables(tmp_path, base_tables())
    (folder / "replenishlab.yaml").write_text(content, encoding="utf-8")
    with pytest.raises(DatasetError, match=expected):
        load_dataset(folder)


def test_missing_folder_is_a_dataset_error(tmp_path: Path) -> None:
    with pytest.raises(DatasetError, match="not a folder"):
        load_dataset(tmp_path / "nowhere")


# --------------------------------------------------------------------------------------
# Files as spreadsheets and ERPs really write them (FR-ING-07, check DQ-17)
# --------------------------------------------------------------------------------------


def exported(
    folder: Path,
    change: Callable[[str, pd.DataFrame], pd.DataFrame] | None = None,
    **how: Any,
) -> Path:
    """The clean dataset written another way: each table through ``change``, then ``to_csv``."""
    source = write_tables(folder / "clean", base_tables())
    out = folder / "export"
    out.mkdir()
    for path in sorted(source.glob("*.csv")):
        frame = pd.read_csv(path, dtype=str, keep_default_na=False)
        if change is not None:
            frame = change(path.stem, frame)
        frame.to_csv(out / path.name, index=False, **how)
    return out


def assert_same_tables(folder: Path, other: Path, *, but: tuple[str, ...] = ()) -> Dataset:
    clean, read = load_dataset(folder), load_dataset(other)
    assert read.quality.n_errors == 0, read.quality.log.issues("DQ-01")[:3]
    for name, frame in clean.tables.items():
        left_out = [column for column in but if column in frame.columns]
        pd.testing.assert_frame_equal(
            read.table(name).drop(columns=left_out), frame.drop(columns=left_out)
        )
    return read


def notes(dataset: Dataset) -> set[str]:
    return {issue.message for issue in dataset.quality.log.issues("DQ-17")}


def test_a_spreadsheet_set_to_a_decimal_comma_is_read_as_it_writes(tmp_path: Path) -> None:
    """Semicolons between columns, commas in numbers, Windows text: Excel in much of Europe."""

    def european(table: str, frame: pd.DataFrame) -> pd.DataFrame:
        for column in ("unit_cost", "unit_price"):
            if column in frame.columns:
                frame[column] = frame[column].str.replace(".", ",", regex=False)
        if "description" in frame.columns:
            frame["description"] = "Pièce détachée n° " + frame["item_id"]
        return frame

    folder = exported(tmp_path, european, sep=";", encoding="cp1252")
    dataset = assert_same_tables(tmp_path / "clean", folder, but=("description",))
    assert dataset.table("items").loc[2, "description"] == "Pièce détachée n° A"
    assert dataset.table("items").loc[2, "unit_cost"] == 2.0
    assert notes(dataset) == {
        "columns are separated by semicolons",
        "text read as Windows-1252: the file is not UTF-8",
        "numbers are written with a decimal comma",
    }
    # They are facts about the files, not defects: nothing is left out for them.
    assert dataset.quality.exit_code == 0
    assert dataset.usable_items() == [("A", "MAIN"), ("B", "MAIN")]


@pytest.mark.parametrize(
    ("written", "note"),
    [
        ("%d/%m/%Y", "dates are written day/month/year"),
        ("%d.%m.%Y", "dates are written day/month/year"),
        ("%d-%m-%Y %H:%M", "dates are written day/month/year"),
        ("%m/%d/%Y", "dates are written month/day/year"),
        ("%Y-%m-%d %H:%M:%S", None),
        ("%Y/%m/%d", None),
    ],
)
def test_dates_are_read_as_the_export_writes_them(
    tmp_path: Path, written: str, note: str | None
) -> None:
    def dated(table: str, frame: pd.DataFrame) -> pd.DataFrame:
        for column in frame.columns:
            if "date" in column:
                days = pd.to_datetime(frame[column].where(frame[column] != ""), format="%Y-%m-%d")
                frame[column] = days.dt.strftime(written).fillna("")
        return frame

    dataset = assert_same_tables(tmp_path / "clean", exported(tmp_path, dated))
    assert notes(dataset) == ({note} if note else set())


def test_dates_that_read_two_ways_are_not_guessed(tmp_path: Path) -> None:
    """03/04/2025 is the third of April or the fourth of March. With no day above the
    twelfth in the column there is no telling, and a wrong guess would go unnoticed."""

    def early_days(table: str, frame: pd.DataFrame) -> pd.DataFrame:
        if table != "demand":
            return frame
        days = pd.to_datetime(frame["date"])
        frame = frame[days.dt.day <= 12].copy()
        frame["date"] = days[days.dt.day <= 12].dt.strftime("%d/%m/%Y")
        return frame

    dataset = load_dataset(exported(tmp_path, early_days))
    issues = dataset.quality.log.issues("DQ-01")
    assert issues and all(issue.column == "date" for issue in issues)
    assert "reads two ways" in issues[0].message
    assert "YYYY-MM-DD" in issues[0].message
    assert notes(dataset) == set()


@pytest.mark.parametrize(
    ("separator", "first", "second", "values", "note"),
    [
        (",", "1,234.50", "5", (1234.5, 5.0), "thousands are separated by commas"),
        (",", "1,234", "5", (1234.0, 5.0), "thousands are separated by commas"),
        (",", "1.234,50", "5", (1234.5, 5.0), "numbers are written with a decimal comma"),
        (",", "0,125", "2,5", (0.125, 2.5), "numbers are written with a decimal comma"),
        (";", "1,234", "5", (1.234, 5.0), "numbers are written with a decimal comma"),
        (";", "12.5", "1.234", (12.5, 1.234), None),
        (",", "1 234.50", "5", (1234.5, 5.0), "thousands are separated by spaces"),
        (",", "1'234.50", "5", (1234.5, 5.0), "thousands are separated by spaces"),
    ],
)
def test_numbers_are_read_as_the_export_writes_them(
    tmp_path: Path,
    separator: str,
    first: str,
    second: str,
    values: tuple[float, float],
    note: str | None,
) -> None:
    def priced(table: str, frame: pd.DataFrame) -> pd.DataFrame:
        if table == "items":
            frame["unit_cost"] = [first, second]
        return frame

    dataset = load_dataset(exported(tmp_path, priced, sep=separator))
    assert dataset.quality.log.issues("DQ-01") == []
    assert tuple(dataset.table("items")["unit_cost"]) == pytest.approx(values)
    found = {message for message in notes(dataset) if "separated by semicolons" not in message}
    assert found == ({note} if note else set())


def test_a_decimal_comma_and_spaces_between_thousands_together(tmp_path: Path) -> None:
    def priced(table: str, frame: pd.DataFrame) -> pd.DataFrame:
        if table == "items":
            frame["unit_cost"] = ["1 234,50", "5,5"]
        return frame

    dataset = load_dataset(exported(tmp_path, priced, sep=";"))
    assert tuple(dataset.table("items")["unit_cost"]) == (1234.5, 5.5)
    assert {"thousands are separated by spaces", "numbers are written with a decimal comma"} <= (
        notes(dataset)
    )


def test_column_names_are_read_whatever_their_spelling(tmp_path: Path) -> None:
    def titled(table: str, frame: pd.DataFrame) -> pd.DataFrame:
        return frame.rename(columns=lambda name: name.replace("_", " ").title())

    folder = exported(tmp_path, titled)
    assert "Item Id" in (folder / "items.csv").read_text(encoding="utf-8").splitlines()[0]
    dataset = assert_same_tables(tmp_path / "clean", folder)
    assert notes(dataset) == set()


def test_a_missing_column_says_what_the_file_holds(tmp_path: Path) -> None:
    def french(table: str, frame: pd.DataFrame) -> pd.DataFrame:
        return frame.rename(columns={"item_id": "Article"}) if table == "items" else frame

    report = load_dataset(exported(tmp_path, french)).quality
    assert report.exit_code == 2
    (issue,) = [issue for issue in report.log.issues("DQ-01") if issue.column == "item_id"]
    assert issue.message.startswith("required column is missing (the file has: Article, unit_cost")


def test_a_missing_purchase_orders_table_says_what_to_do(tmp_path: Path) -> None:
    folder = write_tables(tmp_path, base_tables())
    (folder / "purchase_orders.csv").unlink()
    report = load_dataset(folder).quality
    assert report.exit_code == 2
    (issue,) = report.log.issues("DQ-01")
    assert "holding its header line only" in issue.message
    assert "assumed_lead_time_days" in issue.message


def test_the_status_says_so_when_no_item_is_left(tmp_path: Path) -> None:
    short = load_dataset(write_tables(tmp_path / "short", base_tables(days=50))).quality
    assert "no item is left that can be used" in short.status_line()
    tables = base_tables()
    tables["items"][0]["moq"] = "10"  # item A alone is excluded
    partly = load_dataset(write_tables(tmp_path / "partly", tables)).quality
    assert "the rest can be used" in partly.status_line()


# --------------------------------------------------------------------------------------
# Column names in another language (FR-ING-08)
# --------------------------------------------------------------------------------------

FRENCH = {
    "items": {"item_id": "Article", "unit_cost": "Prix d'achat"},
    "demand": {"item_id": "Article", "date": "Date de vente", "quantity": "Quantité"},
    "stock_snapshots": {"item_id": "Article", "on_hand": "Stock"},
}


def french(folder: Path, columns: dict[str, dict[str, str]] | None = None) -> Path:
    """The clean dataset with French column names, and a config that says where each is."""

    def renamed(table: str, frame: pd.DataFrame) -> pd.DataFrame:
        return frame.rename(columns=FRENCH.get(table, {}))

    out = exported(folder, renamed, sep=";")
    lines = ["columns:"]
    for table, names in (FRENCH if columns is None else columns).items():
        lines.append(f"  {table}:")
        lines.extend(f'    {column}: "{source}"' for column, source in names.items())
    (out / "replenishlab.yaml").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out


def test_the_config_says_where_an_export_keeps_each_column(tmp_path: Path) -> None:
    dataset = assert_same_tables(tmp_path / "clean", french(tmp_path))
    assert dataset.usable_items() == [("A", "MAIN"), ("B", "MAIN")]
    assert "column 'Article' read as item_id" in notes(dataset)
    assert "column 'Quantité' read as quantity" in notes(dataset)


def test_the_export_s_name_is_matched_whatever_its_case(tmp_path: Path) -> None:
    lower = {table: {c: s.upper() for c, s in names.items()} for table, names in FRENCH.items()}
    assert_same_tables(tmp_path / "clean", french(tmp_path, lower))


def test_a_dataset_written_back_by_the_tool_keeps_its_config(tmp_path: Path) -> None:
    """A cut of the dataset is written with the documented names and the same config:
    the mapping then finds nothing to rename, and that is not an error."""
    from replenishlab.calibrate import dataset_until

    dataset = load_dataset(french(tmp_path))
    last = dataset.table("demand")["date"].max().date()
    earlier = dataset_until(dataset, last, tmp_path / "cut")
    assert earlier.quality.n_errors == 0
    assert earlier.usable_items() == dataset.usable_items()
    assert not any("read as" in message for message in notes(earlier))


def test_a_mapped_column_the_file_lacks_is_named(tmp_path: Path) -> None:
    wrong = {**FRENCH, "items": {"item_id": "Référence", "unit_cost": "Prix d'achat"}}
    report = load_dataset(french(tmp_path, wrong)).quality
    assert report.exit_code == 2
    (issue,) = [issue for issue in report.log.issues("DQ-01") if issue.column == "item_id"]
    assert "replenishlab.yaml says it is in column 'Référence'" in issue.message
    assert "the file has: Article" in issue.message


def test_two_columns_for_one_is_an_error(tmp_path: Path) -> None:
    def both(table: str, frame: pd.DataFrame) -> pd.DataFrame:
        if table == "demand":
            frame["Menge"] = frame["quantity"]
        return frame

    out = exported(tmp_path, both)
    (out / "replenishlab.yaml").write_text(
        "columns:\n  demand:\n    quantity: Menge\n", encoding="utf-8"
    )
    report = load_dataset(out).quality
    assert report.exit_code == 2
    assert "two columns for one" in report.log.issues("DQ-01")[0].message


@pytest.mark.parametrize(
    ("content", "expected"),
    [
        ("columns:\n  articles:\n    item_id: Article\n", "no table is called 'articles'"),
        ("columns:\n  items:\n    reference: Article\n", "no column is called 'reference'"),
        ("columns:\n  items:\n    item_id: X\n    unit_cost: x\n", "given for two columns"),
        ("columns:\n  items:\n    item_id: ''\n", "column name is empty"),
    ],
)
def test_a_mapping_that_cannot_be_right_is_refused(
    tmp_path: Path, content: str, expected: str
) -> None:
    folder = write_tables(tmp_path, base_tables())
    (folder / "replenishlab.yaml").write_text(content, encoding="utf-8")
    with pytest.raises(DatasetError, match=expected):
        load_dataset(folder)
