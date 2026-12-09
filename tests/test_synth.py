"""The synthetic company generator (FR-ING-07, NFR-01)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from hypothesis import example, given, settings
from hypothesis import strategies as st

from replenishlab.schema import ConfigError, Verdict, load_dataset
from replenishlab.sim import apply_constraints
from replenishlab.synth import (
    SynthConfig,
    SyntheticCompany,
    generate_company,
    lead_time_pmf,
    load_synth_config,
    write_company,
)
from replenishlab.synth.config import AnomalyConfig, OutputConfig

SMALL = SynthConfig(n_items=40, history_days=400, seed=7)


@pytest.fixture(scope="module")
def company() -> SyntheticCompany:
    return generate_company(SMALL)


@pytest.mark.parametrize("table_format", ["csv", "parquet"])
def test_generated_company_passes_validation(
    tmp_path: Path, company: SyntheticCompany, table_format: str
) -> None:
    """Milestone M1 acceptance: a generated company passes validation with no errors."""
    write_company(company, tmp_path, "parquet" if table_format == "parquet" else "csv")
    dataset = load_dataset(tmp_path)
    report = dataset.quality
    assert report.n_errors == 0
    assert report.exit_code == 0
    assert len(report.items) == SMALL.n_items
    assert all(item.verdict is not Verdict.EXCLUDED for item in report.items)
    assert dataset.name == SMALL.name
    assert {table.name for table in report.tables} == set(company.tables)
    for name, frame in company.tables.items():
        assert len(dataset.table(name)) == len(frame)


def test_same_seed_gives_the_same_company() -> None:
    again = generate_company(SMALL)
    other = generate_company(SMALL.model_copy(update={"seed": 8}))
    first = generate_company(SMALL)
    for name, frame in first.tables.items():
        pd.testing.assert_frame_equal(frame, again.tables[name])
    for name, frame in first.truth.items():
        pd.testing.assert_frame_equal(frame, again.truth[name])
    assert not first.tables["demand"].equals(other.tables["demand"])


def test_written_files_are_reproducible(tmp_path: Path, company: SyntheticCompany) -> None:
    write_company(company, tmp_path / "one")
    write_company(generate_company(SMALL), tmp_path / "two")
    for path in sorted((tmp_path / "one").rglob("*.csv")):
        other = tmp_path / "two" / path.relative_to(tmp_path / "one")
        assert path.read_bytes() == other.read_bytes(), path.name


def test_stock_is_conserved(company: SyntheticCompany) -> None:
    """Each day: stock = stock of the day before + receipts - sales."""
    tables = company.tables
    stock = tables["stock_snapshots"].pivot(index="date", columns="item_id", values="on_hand")
    sales = (
        tables["demand"]
        .pivot(index="date", columns="item_id", values="quantity")
        .reindex(index=stock.index, columns=stock.columns)
        .fillna(0)
    )
    orders = tables["purchase_orders"]
    receipts = (
        orders.dropna(subset=["receipt_date"])
        .groupby(["receipt_date", "item_id"])["quantity_received"]
        .sum()
        .unstack("item_id")
        .reindex(index=stock.index, columns=stock.columns)
        .fillna(0)
        .astype("float64")
    )
    expected = stock.shift(1) + receipts - sales
    difference = (stock - expected).iloc[1:]
    assert float(difference.abs().to_numpy().max()) == 0.0
    assert float(stock.to_numpy().min()) >= 0.0


def test_orders_respect_the_constraints(company: SyntheticCompany) -> None:
    orders = company.tables["purchase_orders"].merge(company.tables["items"], on="item_id")
    quantity = orders["quantity_ordered"]
    assert (quantity > 0).all()
    assert (quantity % orders["pack_size"] == 0).all()
    assert (quantity >= orders["moq"]).all()
    capped = orders["max_order_qty"].notna()
    assert (quantity[capped] <= orders.loc[capped, "max_order_qty"]).all()


def test_items_satisfy_their_own_consistency_check(company: SyntheticCompany) -> None:
    items = company.tables["items"]
    assert (items["moq"] % items["pack_size"] == 0).all()
    capped = items["max_order_qty"].notna()
    assert (
        items.loc[capped, "max_order_qty"] >= items.loc[capped, ["moq", "pack_size"]].max(axis=1)
    ).all()
    assert (items["unit_price"] > items["unit_cost"]).all()


def test_stockout_flags_mark_the_days_that_end_empty(company: SyntheticCompany) -> None:
    demand = company.tables["demand"]
    stock = company.tables["stock_snapshots"]
    merged = demand.merge(stock, on=["date", "item_id"])
    assert ((merged["on_hand"] == 0) == merged["stockout_flag"]).all()
    # Every day that ends empty has a demand row, even without sales.
    assert int((stock["on_hand"] == 0).sum()) == int(demand["stockout_flag"].sum())


def test_recorded_sales_never_exceed_true_demand(company: SyntheticCompany) -> None:
    sold = company.tables["demand"].set_index(["date", "item_id"])["quantity"]
    true = company.truth["true_demand"].set_index(["date", "item_id"])["demand"]
    joined = sold.to_frame().join(true, how="left").fillna({"demand": 0})
    assert (joined["quantity"] <= joined["demand"]).all()
    truth = company.truth["items_truth"].set_index("item_id")
    lost = (true.groupby("item_id").sum() - sold.groupby("item_id").sum()).reindex(truth.index)
    np.testing.assert_allclose(lost.to_numpy(), truth["realized_unmet_units"].to_numpy())
    assert float(truth["realized_unmet_units"].sum()) > 0  # some demand is censored


def test_truth_matches_the_generated_demand(company: SyntheticCompany) -> None:
    truth = company.truth["items_truth"].set_index("item_id")
    true = company.truth["true_demand"].groupby("item_id")["demand"].sum()
    observed_mean = true.reindex(truth.index).fillna(0) / SMALL.history_days
    # Sample mean of 400 days against the model mean: within five standard errors.
    standard_error = truth["std_daily_demand"] / np.sqrt(SMALL.history_days)
    assert ((observed_mean - truth["mean_daily_demand"]).abs() <= 5 * standard_error).all()
    assert set(truth["demand_class"]) <= {"smooth", "erratic", "intermittent", "lumpy"}
    assert truth["realized_fill_rate"].between(0, 1).all()


def test_seasonal_factors_average_one(company: SyntheticCompany) -> None:
    factors = company.truth["seasonal_factors"]
    means = factors.groupby(["item_id", "kind"])["factor"].mean()
    np.testing.assert_allclose(means.to_numpy(), 1.0)
    assert (factors["factor"] > 0).all()
    assert factors.groupby("item_id").size().eq(19).all()


def test_lead_times_follow_the_stated_distribution(company: SyntheticCompany) -> None:
    pmf = company.truth["lead_time_pmf"]
    np.testing.assert_allclose(pmf.groupby("item_id")["probability"].sum().to_numpy(), 1.0)
    orders = company.tables["purchase_orders"].dropna(subset=["receipt_date"])
    lead = (orders["receipt_date"] - orders["order_date"]).dt.days
    assert int(lead.min()) >= 1
    allowed = pmf.groupby("item_id")["days"].agg(["min", "max"])
    bounds = orders[["item_id"]].join(allowed, on="item_id")
    assert lead.between(bounds["min"], bounds["max"]).all()
    truth = company.truth["items_truth"].set_index("item_id")
    observed = lead.groupby(orders["item_id"]).agg(["mean", "size"])
    busy = observed[observed["size"] >= 30]
    assert len(busy) > 0
    error = (busy["mean"] - truth.loc[busy.index, "lead_time_mean"]).abs()
    tolerance = 5 * truth.loc[busy.index, "lead_time_std"] / np.sqrt(busy["size"]) + 1e-9
    assert (error <= tolerance).all()


@pytest.mark.parametrize(("mean", "cv"), [(1.0, 0.0), (7.4, 0.0), (2.0, 0.5), (12.0, 0.3)])
def test_lead_time_pmf_is_a_distribution_with_the_right_mean(mean: float, cv: float) -> None:
    pmf = lead_time_pmf(mean, cv)
    days = np.arange(1, len(pmf) + 1)
    assert pmf.min() >= 0
    assert pmf.sum() == pytest.approx(1.0)
    # Rounding to whole days and the one-day floor move the mean by less than half a day.
    assert float(pmf @ days) == pytest.approx(max(mean, 1.0), abs=0.5)


def test_current_policy_has_the_parameters_its_type_needs(company: SyntheticCompany) -> None:
    policy = company.tables["current_policy"]
    kinds = policy["policy_type"]
    assert set(kinds) == {"min_max", "reorder_point_fixed_qty", "order_up_to"}
    min_max = policy[kinds == "min_max"]
    assert (min_max["max_qty"] > min_max["min_qty"]).all()
    assert policy.loc[kinds == "reorder_point_fixed_qty", "order_qty"].gt(0).all()
    assert policy.loc[kinds == "order_up_to", "max_qty"].gt(0).all()
    assert policy.loc[kinds == "order_up_to", "min_qty"].isna().all()


def test_poorer_data_options(tmp_path: Path) -> None:
    config = SMALL.model_copy(
        update={
            "n_items": 10,
            "outputs": OutputConfig(
                stockout_flags=False, stock_snapshots=False, current_policy=False, true_demand=False
            ),
        }
    )
    company = generate_company(config)
    assert set(company.tables) == {"items", "demand", "purchase_orders"}
    assert "stockout_flag" not in company.tables["demand"].columns
    assert (company.tables["demand"]["quantity"] > 0).all()
    assert "true_demand" not in company.truth
    write_company(company, tmp_path)
    report = load_dataset(tmp_path).quality
    assert report.n_errors == 0
    assert report.log.count("DQ-09") == 1  # censoring cannot be corrected


def test_backlog_company_records_full_demand(tmp_path: Path) -> None:
    config = SMALL.model_copy(update={"n_items": 15, "shortage_mode": "backlog"})
    company = generate_company(config)
    sold = company.tables["demand"]["quantity"].sum()
    assert sold == company.truth["true_demand"]["demand"].sum()
    write_company(company, tmp_path)
    dataset = load_dataset(tmp_path)
    assert dataset.quality.n_errors == 0
    assert dataset.config.costs.shortage.mode == "backlog"


def test_truth_is_kept_out_of_the_data_folder(tmp_path: Path, company: SyntheticCompany) -> None:
    written = write_company(company, tmp_path)
    top = sorted(path.name for path in tmp_path.iterdir())
    assert top == sorted(
        [*(f"{name}.csv" for name in company.tables), "ground_truth", "replenishlab.yaml"]
    )
    truth_files = {path.name for path in (tmp_path / "ground_truth").iterdir()}
    assert truth_files == {
        "items_truth.csv",
        "seasonal_factors.csv",
        "lead_time_pmf.csv",
        "true_demand.csv",
        "manifest.json",
    }
    assert all(path.is_file() for path in written)


def test_config_file_and_its_errors(tmp_path: Path) -> None:
    assert load_synth_config(None) == SynthConfig()
    path = tmp_path / "synth.yaml"
    path.write_text("n_items: 12\nseed: 3\ndemand:\n  slow_mover_share: 1.0\n", encoding="utf-8")
    config = load_synth_config(path)
    assert (config.n_items, config.seed, config.demand.slow_mover_share) == (12, 3, 1.0)
    truth = generate_company(config).truth["items_truth"]
    assert set(truth["demand_model"]) == {"hurdle"}

    path.write_text("n_item: 12\n", encoding="utf-8")
    with pytest.raises(ConfigError, match="n_item"):
        load_synth_config(path)
    path.write_text("demand:\n  fast_level: [50, 5]\n", encoding="utf-8")
    with pytest.raises(ConfigError, match=r"demand.fast_level"):
        load_synth_config(path)


@st.composite
def _constraint_cases(draw: st.DrawFn) -> tuple[float, float, float, float]:
    """A raw quantity with consistent constraints (the ones check DQ-16 accepts)."""
    pack = float(draw(st.integers(1, 50)))
    moq = pack * draw(st.integers(0, 20))
    has_cap = draw(st.booleans())
    cap = max(moq, pack) + draw(st.floats(0, 500)) if has_cap else float("inf")
    raw = draw(st.floats(-1e4, 1e4, allow_nan=False))
    return raw, pack, moq, cap


@settings(max_examples=500, deadline=None)
@given(_constraint_cases())
# A maximum one rounding error below three packs is a maximum of three packs.
@example((3.0, 1.0, 0.0, 2.999999999999943))
def test_constraint_layer_guarantees(case: tuple[float, float, float, float]) -> None:
    """Success criterion S4: zero, or a pack multiple between the MOQ and the maximum.

    Limits are met up to the slack the layer uses to recognise a whole number
    of packs (a billionth of a pack), so that a limit of 0.3 with packs of 0.1
    allows three packs although 0.3 / 0.1 is slightly less than 3 in floating
    point.
    """
    raw, pack, moq, cap = case
    (quantity,) = apply_constraints(
        np.array([raw]), np.array([pack]), np.array([moq]), np.array([cap])
    )
    slack = 2e-9 * pack
    assert quantity >= 0
    assert quantity % pack == 0
    if quantity > 0:
        assert moq - slack <= quantity <= cap + slack
    if raw <= 0:
        assert quantity == 0
    elif cap == float("inf") and moq == 0:
        assert abs(quantity - raw) <= pack / 2


def test_anomalies_are_off_by_default_and_leave_the_rest_untouched() -> None:
    """Shrinkage and overrides draw from their own random stream: demand, lead times
    and item parameters of a company do not change when they are switched on."""
    plain = generate_company(SMALL)
    leaky = generate_company(
        SMALL.model_copy(update={"anomalies": AnomalyConfig(shrinkage_events_per_year=8.0)})
    )
    assert "stock_adjustments" not in plain.truth
    assert "stock_adjustments" not in plain.tables
    pd.testing.assert_frame_equal(plain.tables["items"], leaky.tables["items"])
    pd.testing.assert_frame_equal(plain.truth["true_demand"], leaky.truth["true_demand"])
    pd.testing.assert_frame_equal(plain.tables["current_policy"], leaky.tables["current_policy"])

    lost = leaky.truth["stock_adjustments"]
    assert (lost["quantity"] < 0).all()
    assert set(lost["reason"]) == {"shrinkage"}
    # About eight events per item and year, over 400 days and 40 items.
    assert 200 < len(lost) < 500
    assert "stock_adjustments" not in leaky.tables  # unrecorded unless asked for
    assert not plain.tables["stock_snapshots"].equals(leaky.tables["stock_snapshots"])


def test_recorded_adjustments_are_a_valid_table(tmp_path: Path) -> None:
    config = SMALL.model_copy(
        update={
            "anomalies": AnomalyConfig(shrinkage_events_per_year=8.0),
            "outputs": OutputConfig(stock_adjustments=True),
        }
    )
    company = generate_company(config)
    pd.testing.assert_frame_equal(
        company.tables["stock_adjustments"], company.truth["stock_adjustments"]
    )
    write_company(company, tmp_path)
    dataset = load_dataset(tmp_path)
    assert dataset.quality.n_errors == 0
    assert len(dataset.table("stock_adjustments")) == len(company.tables["stock_adjustments"])


def test_overrides_change_the_orders_but_not_the_demand() -> None:
    plain = generate_company(SMALL)
    overridden = generate_company(
        SMALL.model_copy(update={"anomalies": AnomalyConfig(override_share=0.5)})
    )
    pd.testing.assert_frame_equal(plain.truth["true_demand"], overridden.truth["true_demand"])
    assert not plain.tables["purchase_orders"]["quantity_ordered"].equals(
        overridden.tables["purchase_orders"]["quantity_ordered"]
    )
    # The stated rules are the same: it is the planner who departs from them.
    pd.testing.assert_frame_equal(
        plain.tables["current_policy"], overridden.tables["current_policy"]
    )


def test_the_true_profiles_are_kept_with_the_company(company: SyntheticCompany) -> None:
    truth = company.truth["items_truth"].set_index("item_id")
    assert [profile.item_id for profile in company.profiles] == list(truth.index)
    for profile in company.profiles[:10]:
        assert profile.lead_time_mean == pytest.approx(truth.loc[profile.item_id, "lead_time_mean"])
