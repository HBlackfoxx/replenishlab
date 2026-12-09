"""Loading canonical tables: file formats, types, defaults, config (FR-ING-01, 02, 04)."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from replenishlab.schema import DatasetError, load_dataset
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
