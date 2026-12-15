"""An order list from a folder of tables alone (FR-SRV-07, FR-CLI-11)."""

from __future__ import annotations

import datetime as dt
import shutil
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
from typer.testing import CliRunner

from replenishlab.cli import app
from replenishlab.evaluate.study import SENSING
from replenishlab.schema import load_dataset
from replenishlab.serve import ItemState, OpenOrder, Recommender, ServingSettings, order_list
from replenishlab.serve.batch import COLUMNS, COMPANY, NO_STOCK
from replenishlab.sim import apply_constraints
from tests.test_backtest import synth

runner = CliRunner()
QUICK = ServingSettings(tune_scenarios=2, tune_days=120)


def with_company(columns: tuple[str, ...] = COLUMNS) -> list[str]:
    """The columns of a list made from data that holds the company's stated rules."""
    names = list(columns)
    names.insert(names.index("classical_qty") + 1, COMPANY)
    return names


def records(frame: pd.DataFrame) -> list[dict[str, Any]]:
    return [{str(key): value for key, value in row.items()} for row in frame.to_dict("records")]


@pytest.fixture(scope="module")
def company(tmp_path_factory: pytest.TempPathFactory) -> Path:
    return synth(tmp_path_factory.mktemp("company"), "name: tiny\nn_items: 12\nseed: 4\n")


@pytest.fixture(scope="module")
def run(company: Path, tmp_path_factory: pytest.TempPathFactory) -> Path:
    out = tmp_path_factory.mktemp("run")
    result = runner.invoke(app, ["calibrate", str(company), "--out", str(out)])
    assert result.exit_code in (0, 1), result.output
    return out


@pytest.fixture(scope="module")
def orders(company: Path, run: Path) -> pd.DataFrame:
    return order_list(load_dataset(company), Recommender.from_folder(run, settings=QUICK))


def test_the_list_reads_each_item_as_the_tables_leave_it(
    company: Path, orders: pd.DataFrame
) -> None:
    demand = pd.read_csv(company / "demand.csv", parse_dates=["date"])
    stock = pd.read_csv(company / "stock_snapshots.csv", parse_dates=["date"])
    bought = pd.read_csv(company / "purchase_orders.csv", parse_dates=["order_date"])
    last = demand["date"].max()
    assert list(orders.columns) == with_company()
    assert len(orders) == 12
    # "Now" is the day after the last day of sales.
    assert set(orders["as_of"]) == {(last + pd.Timedelta(days=1)).date().isoformat()}
    still_open = bought[bought["receipt_date"].isna()]
    left = still_open["quantity_ordered"] - still_open["quantity_received"].fillna(0)
    on_order = left.groupby(still_open["item_id"]).sum()
    oldest = still_open.groupby("item_id")["order_date"].min()
    assert len(on_order) > 0  # some items have an order under way
    for row in records(orders):
        item = row["item_id"]
        counted = stock[(stock["item_id"] == item) & (stock["date"] == last)]
        assert row["on_hand"] == counted["on_hand"].iloc[0]
        assert row["stock_counted_on"] == last.date().isoformat()
        assert row["on_order"] == pytest.approx(float(on_order.get(item, 0.0)))
        if row["on_order"] > 0:
            assert row["oldest_open_order"] == pd.Timestamp(oldest[item]).date().isoformat()
        assert row["recommended_qty"] >= 0
        assert row["source"] == "classical"
        assert row["explanation"].startswith("Order ")
        assert row["description"].startswith("Synthetic item")
    assert (orders["recommended_qty"] > 0).any()
    assert orders["explanation"].str.startswith("Order nothing").any()


def test_each_line_is_the_answer_the_server_would_give(
    company: Path, run: Path, orders: pd.DataFrame
) -> None:
    """The state sent for an item is its stock, its open orders, and its last 28 days of
    sales with the days that ended empty: built here by hand for the items whose shelf was
    never empty in that window, and answered by the same recommender."""
    demand = pd.read_csv(company / "demand.csv", parse_dates=["date"])
    stock = pd.read_csv(company / "stock_snapshots.csv", parse_dates=["date"])
    bought = pd.read_csv(
        company / "purchase_orders.csv", parse_dates=["order_date", "promised_date"]
    )
    last = demand["date"].max()
    window = pd.date_range(last - pd.Timedelta(days=27), last)
    recommender = Recommender.from_folder(run, settings=QUICK)
    compared = 0
    for row in records(orders):
        item = row["item_id"]
        levels = stock[stock["item_id"] == item].set_index("date")["on_hand"]
        sold = demand[demand["item_id"] == item].set_index("date")
        if (levels.reindex(window) <= 0).any() or sold["stockout_flag"].reindex(window).any():
            continue
        lines = records(bought[(bought["item_id"] == item) & bought["receipt_date"].isna()])
        state = ItemState(
            item_id=item,
            as_of=(last + pd.Timedelta(days=1)).date(),
            on_hand=float(levels[last]),
            open_orders=[
                OpenOrder(
                    quantity=float(line["quantity_ordered"]),
                    expected=pd.Timestamp(line["promised_date"]).date(),
                )
                for line in lines
            ],
            recent_sales=[float(v) for v in sold["quantity"].reindex(window).fillna(0.0)],
        )
        answer = recommender.recommend([state])[0]
        assert answer.recommended_qty == row["recommended_qty"]
        assert answer.explanation == row["explanation"]
        compared += 1
    assert compared >= 3


def test_the_company_s_own_rule_is_shown_beside_each_line(
    company: Path, run: Path, orders: pd.DataFrame, tmp_path: Path
) -> None:
    """Requirement FR-SRV-08: what the stated rule would order in the very same state."""
    rules = pd.read_csv(company / "current_policy.csv").set_index("item_id")
    items = pd.read_csv(company / "items.csv").set_index("item_id")
    differing = 0
    for row in records(orders):
        rule, item = rules.loc[row["item_id"]], items.loc[row["item_id"]]
        position = row["on_hand"] + row["on_order"]
        if rule["policy_type"] == "min_max":
            wanted = rule["max_qty"] - position if position <= rule["min_qty"] else 0.0
        elif rule["policy_type"] == "reorder_point_fixed_qty":
            wanted = rule["order_qty"] if position <= rule["min_qty"] else 0.0
        else:
            wanted = rule["max_qty"] - position
        limit = item.get("max_order_qty", float("nan"))
        expected = apply_constraints(
            np.asarray([max(float(wanted), 0.0)]),
            np.asarray([float(item["pack_size"])]),
            np.asarray([float(item["moq"])]),
            np.asarray([float("inf") if pd.isna(limit) else float(limit)]),
        )[0]
        assert row[COMPANY] == pytest.approx(float(expected)), row["item_id"]
        differing += row[COMPANY] != row["recommended_qty"]
    assert differing > 0  # the list says something the company's rules do not

    # Data without stated rules: the list simply has no such column.
    copy = tmp_path / "data"
    shutil.copytree(company, copy)
    (copy / "current_policy.csv").unlink()
    plain = order_list(load_dataset(copy), Recommender.from_folder(run, settings=QUICK))
    assert list(plain.columns) == list(COLUMNS)
    pd.testing.assert_series_equal(plain["recommended_qty"], orders["recommended_qty"])


def test_an_item_without_a_stock_level_gets_no_recommendation(
    company: Path, run: Path, tmp_path: Path
) -> None:
    copy = tmp_path / "data"
    shutil.copytree(company, copy)
    stock = pd.read_csv(copy / "stock_snapshots.csv")
    first = sorted(stock["item_id"].unique())[0]
    stock[stock["item_id"] != first].to_csv(copy / "stock_snapshots.csv", index=False)
    orders = order_list(load_dataset(copy), Recommender.from_folder(run, settings=QUICK))
    unknown = orders.set_index("item_id").loc[first]
    assert pd.isna(unknown["recommended_qty"])
    assert pd.isna(unknown["on_hand"])
    assert unknown["flags"] == NO_STOCK
    assert "no stock level" in unknown["explanation"]
    assert orders["recommended_qty"].notna().sum() == len(orders) - 1


def test_recommend_command_writes_the_file(company: Path, run: Path, tmp_path: Path) -> None:
    out = tmp_path / "orders.csv"
    made = runner.invoke(app, ["recommend", str(company), "--run", str(run), "--out", str(out)])
    assert made.exit_code == 0, made.output
    assert "Order list for tiny on" in made.output
    assert "12 items" in made.output
    assert f"policy: {SENSING}:" in made.output
    written = pd.read_csv(out)
    assert list(written.columns) == with_company()
    assert "your stated rules, in the same state:" in made.output
    assert len(written) == 12
    assert dt.date.fromisoformat(written["as_of"].iloc[0])
    # Without --out the file lands beside the profiles.
    again = runner.invoke(app, ["recommend", str(company), "--run", str(run)])
    assert again.exit_code == 0, again.output
    assert (run / "order_list.csv").is_file()


def test_recommend_command_says_what_is_missing(company: Path, tmp_path: Path) -> None:
    empty = tmp_path / "nothing"
    empty.mkdir()
    no_profiles = runner.invoke(app, ["recommend", str(company), "--run", str(empty)])
    assert no_profiles.exit_code == 2
    assert "holds no profiles.json" in no_profiles.output
    assert "replenishlab calibrate" in no_profiles.output
    no_data = runner.invoke(app, ["recommend", str(tmp_path / "nowhere")])
    assert no_data.exit_code == 2


def test_the_templates_hold_columns_the_loader_knows() -> None:
    """A tester fills in ``examples/templates``: its headers must be the schema's."""
    from replenishlab.schema.tables import TABLES_BY_NAME

    folder = Path("examples") / "templates"
    found = sorted(path.stem for path in folder.glob("*.csv"))
    assert found == ["current_policy", "demand", "items", "purchase_orders", "stock_snapshots"]
    for name in found:
        table = TABLES_BY_NAME[name]
        header = list(pd.read_csv(folder / f"{name}.csv", nrows=0).columns)
        known = [column.name for column in table.columns]
        assert set(header) <= set(known), name
        assert {column.name for column in table.columns if column.required} <= set(header), name
    dataset = load_dataset(folder)
    assert dataset.name == "my-company"
    assert dataset.quality.exit_code != 2
