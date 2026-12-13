"""The State of Iowa liquor sales converter (FR-ING-05, FR-CLI-08)."""

from __future__ import annotations

import datetime as dt
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from typer.testing import CliRunner

from replenishlab.adapters import AdapterError, convert_iowa_liquor, read_iowa_sales
from replenishlab.adapters.iowa_liquor import STATE_MARKUP
from replenishlab.cli import app
from replenishlab.schema import load_dataset

runner = CliRunner()

COLUMNS = [
    "invoice_id",
    "ordered_on",
    "store_no",
    "store_name",
    "store_address",
    "category_name",
    "vendor_number",
    "item_no",
    "im_desc",
    "pack",
    "bottle_volume_ml",
    "state_bottle_cost",
    "state_bottle_retail",
    "sales_bottles",
    "sales_dollars",
]
PRODUCTS = {
    # item: (description, category, vendor, pack, price per bottle, bottles a line, first day)
    "11788": ("BLACK VELVET", "CANADIAN WHISKIES", "260", 12, 9.0, 12, "2022-01-03"),
    "26827": ("JACK DANIELS", "TENNESSEE WHISKIES", "85", 6, 30.0, 6, "2022-01-03"),
    "64870": ("NEW RELEASE", "STRAIGHT BOURBON", "65", 6, 200.0, 12, "2023-07-03"),
}


def sale_lines() -> pd.DataFrame:
    """Two years of weekday sales of three products to two shops; one product starts late."""
    rng = np.random.default_rng(3)
    rows: list[tuple[object, ...]] = []
    for day in pd.date_range("2022-01-03", "2023-12-29"):
        if day.weekday() >= 5:
            continue
        for item, (name, category, vendor, pack, price, size, first) in PRODUCTS.items():
            if day < pd.Timestamp(first):
                continue
            for shop in ("2190", "2191"):
                if rng.random() < 0.7:
                    bottles = size * int(rng.integers(1, 4))
                    stamp = day.strftime("%Y-%m-%d")
                    invoice = f"INV-{len(rows):08d}"
                    address = f"{shop} MAIN ST"
                    row = (invoice, stamp, shop, f"SHOP {shop}", address, category, vendor)
                    rows.append((*row, item, name, pack, 750, "", "", bottles, bottles * price))
    where = ("2190", "SHOP 2190", "2190 MAIN ST", "CANADIAN WHISKIES", "260")
    last = ("11788", "BLACK VELVET", 12, 750, "", "")
    rows.append(("INV-R1", "2022-01-03", *where, *last, -6, -54.0))  # a return
    rows.append(("INV-R2", "2022-01-08", *where, *last, -12, -108.0))  # a Saturday, returns only
    rows.append(("INV-X1", "2022-01-04", *where, *last, "", 0.0))  # no quantity
    return pd.DataFrame(rows, columns=COLUMNS)


@pytest.fixture(scope="module")
def lines() -> pd.DataFrame:
    return sale_lines()


@pytest.fixture
def source(lines: pd.DataFrame, tmp_path: Path) -> Path:
    path = tmp_path / "iowa_liquor_sales.csv"
    lines.to_csv(path, index=False)
    return path


def test_shops_are_added_up_and_dropped(lines: pd.DataFrame, source: Path) -> None:
    conversion = convert_iowa_liquor(read_iowa_sales(source), lead_time_days=5)
    items = conversion.tables["items"].set_index("item_id")
    demand = conversion.tables["demand"]
    assert list(items.index) == ["11788", "26827", "64870"]
    # The price is the amount invoiced per bottle; the cost is that less the State's markup.
    assert items.loc["26827", "unit_price"] == pytest.approx(30.0)
    assert items.loc["26827", "unit_cost"] == pytest.approx(30.0 / (1.0 + STATE_MARKUP))
    assert items.loc["11788", "pack_size"] == 12
    assert items.loc["11788", "category"] == "CANADIAN WHISKIES"
    assert items.loc["11788", "supplier_id"] == "260"
    assert items.loc["11788", "description"] == "BLACK VELVET"
    assert conversion.tables["purchase_orders"].empty
    assert conversion.config["calibration"]["assumed_lead_time_days"] == 5
    assert conversion.config["dataset"]["currency"] == "USD"
    for frame in conversion.tables.values():
        assert not {"store_no", "store_name", "store_address", "invoice_id"} & set(frame.columns)

    # One row per day and product: both shops together, the return netted in its day.
    assert not demand.duplicated(["date", "item_id"]).any()
    assert (demand["quantity"] > 0).all()
    readable = lines[pd.to_numeric(lines["sales_bottles"], errors="coerce").notna()]
    first = readable[(readable["ordered_on"] == "2022-01-03") & (readable["item_no"] == "11788")]
    row = demand[(demand["date"] == "2022-01-03") & (demand["item_id"] == "11788")]
    assert row["quantity"].iloc[0] == pd.to_numeric(first["sales_bottles"]).sum()
    # A day that nets to a return has no row.
    assert demand[(demand["date"] == "2022-01-08")].empty
    assert any("1 without a readable day" in note for note in conversion.notes)
    assert any(
        note.startswith("ASSUMED: unit cost = unit price / 1.5") for note in conversion.notes
    )
    assert any("12 bottles on days that net to a return" in note for note in conversion.notes)


def test_items_can_be_chosen_without_looking_at_later_days(source: Path) -> None:
    sales = read_iowa_sales(source)
    # Over the two years the late release earns most; by the end of 2022 it did not exist.
    assert list(convert_iowa_liquor(sales, top=1).tables["items"]["item_id"]) == ["64870"]
    early = convert_iowa_liquor(sales, top=1, select_until=dt.date(2022, 12, 31))
    assert list(early.tables["items"]["item_id"]) == ["26827"]
    # The items are chosen on the early days; their demand is that of the whole file.
    assert early.tables["demand"]["date"].max() == "2023-12-29"
    assert any("both counted up to 2022-12-31" in note for note in early.notes)
    both = convert_iowa_liquor(sales, min_days_sold=200, select_until=dt.date(2022, 12, 31))
    assert list(both.tables["items"]["item_id"]) == ["11788", "26827"]
    with pytest.raises(AdapterError, match="at least 900 days"):
        convert_iowa_liquor(sales, min_days_sold=900)


def test_a_yearly_archive_and_a_folder_read_like_one_file(
    lines: pd.DataFrame, source: Path, tmp_path: Path
) -> None:
    whole = convert_iowa_liquor(read_iowa_sales(source))
    folder = tmp_path / "years"
    folder.mkdir()
    for year in ("2022", "2023"):
        part = lines[lines["ordered_on"].str.startswith(year)]
        half = len(part) // 2
        with zipfile.ZipFile(folder / f"iowa_liquor_sales_{year}_rows.zip", "w") as archive:
            archive.writestr("rows_part_0001.csv", part.iloc[:half].to_csv(index=False))
            archive.writestr("rows_part_0002.csv", part.iloc[half:].to_csv(index=False))
    again = convert_iowa_liquor(read_iowa_sales(folder))
    for table in ("items", "demand"):
        pd.testing.assert_frame_equal(again.tables[table], whole.tables[table])
    assert again.notes == whole.notes


def test_other_files_are_refused(tmp_path: Path) -> None:
    other = tmp_path / "other.csv"
    other.write_text("a,b\n1,2\n", encoding="utf-8")
    with pytest.raises(AdapterError, match="column"):
        read_iowa_sales(other)
    with pytest.raises(AdapterError, match="no such file"):
        read_iowa_sales(tmp_path / "missing.csv")
    empty = tmp_path / "empty"
    empty.mkdir()
    with pytest.raises(AdapterError, match=r"no \.zip or \.csv"):
        read_iowa_sales(empty)
    broken = tmp_path / "broken.zip"
    broken.write_bytes(b"not an archive")
    with pytest.raises(AdapterError, match="not a readable archive"):
        read_iowa_sales(broken)


def test_convert_command_writes_tables_the_loader_accepts(source: Path, tmp_path: Path) -> None:
    tables = tmp_path / "tables"
    arguments = ["convert", "iowa-liquor-sales", str(source), "--out", str(tables)]
    made = runner.invoke(app, [*arguments, "--select-until", "2022-12-31", "--top", "2"])
    assert made.exit_code == 0, made.output
    assert "ASSUMED: unit cost = unit price / 1.5" in made.output
    assert "Written by `replenishlab convert iowa-liquor-sales`" in (
        tables / "replenishlab.yaml"
    ).read_text(encoding="utf-8")
    dataset = load_dataset(tables)
    assert dataset.name == "iowa-liquor-sales"
    assert sorted(item for item, _ in dataset.usable_items()) == ["11788", "26827"]
    assert dataset.quality.n_errors == 0

    bad_date = runner.invoke(app, [*arguments, "--select-until", "last year"])
    assert bad_date.exit_code == 2
    assert "is not a date" in bad_date.output
    wrong = ["convert", "uci-online-retail", str(source), "--out", str(tables)]
    refused = runner.invoke(app, [*wrong, "--select-until", "2022-12-31"])
    assert refused.exit_code == 2
    assert "applies to iowa-liquor-sales only" in refused.output
