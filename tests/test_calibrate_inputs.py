"""Daily series, lead times and costs (FR-CAL-01, FR-CAL-04, FR-CAL-05, FR-CAL-09).

Built on the small two-item dataset of ``tests.builders``: items A and B, 400
days, every order delivered after exactly seven days.
"""

from __future__ import annotations

import datetime as dt
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from replenishlab.calibrate import build_series, calibrate, fit_lead_times, kaplan_meier
from replenishlab.calibrate.costs import derive_costs
from replenishlab.schema import Dataset, load_dataset
from replenishlab.schema.config import CostConfig, ShortageConfig
from tests.builders import DAYS, START, Tables, base_tables, day, drop_column, write_tables

A, B = 0, 1
ORDERS_A, ORDERS_B = 0, 10  # index of each item's first purchase order line


def load(tmp_path: Path, tables: Tables, config: str = "") -> Dataset:
    folder = write_tables(tmp_path / "data", tables)
    if config:
        (folder / "replenishlab.yaml").write_text(config, encoding="utf-8")
    return load_dataset(folder)


# --------------------------------------------------------------------------------------
# Daily series
# --------------------------------------------------------------------------------------


def test_series_puts_every_table_on_one_date_axis(tmp_path: Path) -> None:
    series = build_series(load(tmp_path, base_tables()))
    assert series.keys == (("A", "MAIN"), ("B", "MAIN"))
    assert series.first_day == START
    assert series.last_day == START + dt.timedelta(days=DAYS - 1)
    assert series.sales.shape == (2, DAYS)
    assert (series.sales[A] == 3).all()
    assert (series.sales[B] == 1).all()
    assert series.active.all()
    assert not series.stockout.any()
    assert series.informed.all()
    assert (series.on_hand == 10).all()
    assert series.receipts[A, 7] == 90
    assert series.receipts[A].sum() == 900
    assert series.orders_placed[B, 30] == 1
    assert series.orders_placed.sum() == 20
    assert len(series.lines.row) == 20
    assert not series.lines.is_open.any()
    assert series.history_days.tolist() == [DAYS, DAYS]
    assert len(series.calendar) == DAYS


def test_history_starts_at_the_first_record_and_ends_with_the_dataset(tmp_path: Path) -> None:
    tables = base_tables()
    tables["demand"] = [
        row
        for row in tables["demand"]
        if row["item_id"] != "A" or day(50) <= row["date"] < day(300)
    ]
    series = build_series(load(tmp_path, tables))
    assert series.first_active.tolist() == [50, 0]
    assert not series.active[A, :50].any()
    assert series.active[A, 50:].all()  # the 100 days after its last sale are history too
    assert series.sales[A, 300:].sum() == 0
    assert series.history_days.tolist() == [350, DAYS]


def test_stockout_days_come_from_flags_and_from_snapshots(tmp_path: Path) -> None:
    tables = base_tables()
    tables["demand"][2 * 5 + A]["stockout_flag"] = "true"
    tables["stock_snapshots"][2 * 9 + B]["on_hand"] = "0"
    series = build_series(load(tmp_path, tables))
    assert np.nonzero(series.stockout[A])[0].tolist() == [5]
    assert np.nonzero(series.stockout[B])[0].tolist() == [9]


def test_stock_is_reconstructed_between_snapshots(tmp_path: Path) -> None:
    """One snapshot of 10 units on the first day, then 3 sold a day and 90 received on day 7."""
    tables = base_tables()
    tables["stock_snapshots"] = [
        row for row in tables["stock_snapshots"] if row["item_id"] != "A" or row["date"] == day(0)
    ]
    series = build_series(load(tmp_path, tables))
    assert series.stock[A, :9].tolist() == [10, 7, 4, 1, 0, 0, 0, 87, 84]
    assert np.isnan(series.on_hand[A, 1:]).all()
    # Days 4 to 6 ended with an empty shelf, although no flag and no snapshot says so.
    assert np.nonzero(series.stockout[A, :10])[0].tolist() == [4, 5, 6]
    # The computed series is never floored: it shows the nine units that cannot have been sold.
    assert series.net[A, :8].tolist() == [10, 7, 4, 1, -2, -5, -8, 79]


def test_adjustments_enter_the_series(tmp_path: Path) -> None:
    tables = base_tables()
    tables["stock_adjustments"] = [
        {"date": day(3), "item_id": "A", "quantity": "-4", "reason": "scrap"},
        {"date": day(3), "item_id": "A", "quantity": "-1", "reason": "count"},
    ]
    series = build_series(load(tmp_path, tables))
    assert series.adjustments[A, 3] == -5
    assert series.adjustments.sum() == -5


def test_items_without_any_stockout_information_are_marked(tmp_path: Path) -> None:
    tables = base_tables()
    drop_column(tables["demand"], "stockout_flag")
    tables["stock_snapshots"] = [row for row in tables["stock_snapshots"] if row["item_id"] == "B"]
    series = build_series(load(tmp_path, tables))
    assert series.informed.tolist() == [False, True]
    assert series.has_snapshots.tolist() == [False, True]


# --------------------------------------------------------------------------------------
# Lead times
# --------------------------------------------------------------------------------------


def test_kaplan_meier_without_open_orders_is_the_observed_distribution() -> None:
    pmf = kaplan_meier(np.array([2, 2, 3, 5]), np.ones(4, dtype=bool))
    assert pmf is not None
    np.testing.assert_allclose(pmf, [0, 0, 0.5, 0.25, 0, 0.25])


def test_kaplan_meier_counts_open_orders_as_longer_than_their_wait() -> None:
    """Received after 2 and 4 days; still open after 3 and after 5 days.

    Day 2: one of four arrives, three in four still wait. Day 4: of the two
    still followed, one arrives. The rest, 3/8, is known only to exceed five days.
    """
    pmf = kaplan_meier(np.array([2, 3, 4, 5]), np.array([True, False, True, False]))
    assert pmf is not None
    np.testing.assert_allclose(pmf, [0, 0, 0.25, 0, 0.375, 0, 0.375])
    received_only = kaplan_meier(np.array([2, 4]), np.ones(2, dtype=bool))
    assert received_only is not None
    assert pmf @ np.arange(7) > received_only @ np.arange(5)


def test_kaplan_meier_needs_one_complete_observation() -> None:
    assert kaplan_meier(np.array([3, 9]), np.zeros(2, dtype=bool)) is None


def last_day() -> pd.Timestamp:
    return pd.Timestamp(START) + pd.Timedelta(days=DAYS - 1)


def test_lead_time_fit_of_a_regular_supplier(tmp_path: Path) -> None:
    dataset = load(tmp_path, base_tables())
    fits, summary = fit_lead_times(dataset, dataset.usable_items(), last_day())
    for fit in fits:
        assert fit.pmf == (0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0)
        assert fit.receipts == 10
        assert fit.open_orders == 0
        assert fit.own_weight == pytest.approx(10 / 18)
        assert fit.pool == "supplier S1"
        assert fit.mean_days == 7
        assert fit.mean_yield == 1
    assert summary.receipts == 20
    assert summary.mean_days == 7
    assert summary.late_share == 0
    assert summary.partial_share == 0
    assert [supplier.supplier_id for supplier in summary.suppliers] == ["S1"]


def test_an_item_with_few_receipts_borrows_from_its_supplier(tmp_path: Path) -> None:
    tables = base_tables()
    del tables["purchase_orders"][ORDERS_B + 1 :]  # B keeps one line...
    tables["purchase_orders"][ORDERS_B]["receipt_date"] = day(2)  # ...received after 2 days
    dataset = load(tmp_path, tables)
    fits, _ = fit_lead_times(dataset, dataset.usable_items(), last_day())
    pmf = np.asarray(fits[B].pmf)
    # Own distribution (always 2 days) with weight 1/9; the supplier's eleven
    # receipts (ten of 7 days, one of 2) for the rest.
    assert fits[B].own_weight == pytest.approx(1 / 9)
    assert pmf[2] == pytest.approx(1 / 9 + 8 / 9 * 1 / 11)
    assert pmf[7] == pytest.approx(8 / 9 * 10 / 11)
    # A, with ten receipts of its own, moves much less.
    assert np.asarray(fits[A].pmf)[7] == pytest.approx(10 / 18 + 8 / 18 * 10 / 11)


def test_an_open_order_pushes_the_distribution_out(tmp_path: Path) -> None:
    tables = base_tables()
    tables["purchase_orders"][ORDERS_A + 9]["receipt_date"] = ""  # placed on day 270
    tables["purchase_orders"][ORDERS_A + 9]["quantity_received"] = ""
    dataset = load(tmp_path, tables)
    fits, summary = fit_lead_times(dataset, dataset.usable_items(), last_day())
    waited = DAYS - 1 - 270
    pmf = np.asarray(fits[A].pmf)
    assert fits[A].open_orders == 1
    assert summary.open_orders == 1
    assert len(pmf) == waited + 2
    # A's own record: nine in ten arrived after 7 days, one has waited 129 days so far.
    # The supplier's: nineteen in twenty. Mixed with weights 9/17 and 8/17.
    assert pmf[waited + 1] == pytest.approx(9 / 17 * 0.1 + 8 / 17 * 0.05)
    assert fits[A].mean_days > 7


def test_outlying_lead_times_are_kept_unless_the_config_caps_them(tmp_path: Path) -> None:
    tables = base_tables()
    tables["purchase_orders"][ORDERS_A + 3]["receipt_date"] = day(3 * 30 + 60)
    kept, summary = fit_lead_times(
        load(tmp_path / "kept", tables), [("A", "MAIN"), ("B", "MAIN")], last_day()
    )
    assert len(kept[A].pmf) == 61
    assert summary.capped == 0
    capped_data = load(tmp_path / "capped", tables, "calibration:\n  lead_time_outliers: cap\n")
    capped, summary = fit_lead_times(capped_data, capped_data.usable_items(), last_day())
    # The fence: upper quartile (7) plus three times an interquartile range of at least a day.
    assert len(capped[A].pmf) == 11
    assert summary.capped == 1


def test_short_deliveries_give_a_yield_distribution(tmp_path: Path) -> None:
    tables = base_tables()
    for line in range(5):
        tables["purchase_orders"][ORDERS_A + line]["quantity_received"] = "45"
    dataset = load(tmp_path, tables)
    fits, summary = fit_lead_times(dataset, dataset.usable_items(), last_day())
    assert fits[A].yield_values == (0.5, 1.0)
    assert fits[A].yield_pmf == (0.5, 0.5)
    assert fits[A].mean_yield == pytest.approx(0.75)
    assert fits[B].yield_values == (1.0,)
    assert summary.partial_share == pytest.approx(0.25)
    # The yield reaches the item profile only when the config asks for it.
    assert not calibrate(dataset).items[A].profile.has_random_yield
    with_yield = load(tmp_path / "yield", tables, "calibration:\n  simulate_yield: true\n")
    assert calibrate(with_yield).items[A].profile.yield_values == (0.5, 1.0)


def test_lateness_is_measured_against_the_promised_date(tmp_path: Path) -> None:
    tables = base_tables()
    for line in range(4):
        tables["purchase_orders"][ORDERS_B + line]["promised_date"] = day(line * 30 + 5)
    dataset = load(tmp_path, tables)
    _, summary = fit_lead_times(dataset, dataset.usable_items(), last_day())
    assert summary.promised_lines == 20
    assert summary.late_share == pytest.approx(4 / 20)
    assert summary.mean_days_late == pytest.approx(2.0)
    assert summary.suppliers[0].late_share == pytest.approx(0.2)


def test_an_item_without_purchase_orders_uses_the_pool(tmp_path: Path) -> None:
    tables = base_tables()
    del tables["purchase_orders"][ORDERS_B:]
    dataset = load(tmp_path, tables)
    calibration = calibrate(dataset)
    item = calibration.items[B]
    assert item.lead_time.receipts == 0
    assert item.lead_time.own_weight == 0
    assert item.profile.lead_time_mean == 7
    assert "lead_time_from_pool_only" in item.flags


# --------------------------------------------------------------------------------------
# Costs
# --------------------------------------------------------------------------------------

ITEMS = pd.DataFrame(
    {
        "item_id": ["priced", "no_price", "sold_at_cost", "no_cost"],
        "unit_cost": [2.0, 4.0, 5.0, np.nan],
        "unit_price": [3.0, np.nan, 5.0, 9.0],
    }
)


def test_costs_from_the_margin() -> None:
    config = CostConfig(
        holding_rate_per_year=0.365,
        fixed_order_cost=12.0,
        shortage=ShortageConfig(method="margin", goodwill_factor=0.5),
    )
    costs = derive_costs(ITEMS, config, reference_cost=4.0)
    np.testing.assert_allclose(costs.holding, [0.002, 0.004, 0.005, 0.004])
    assert costs.fixed.tolist() == [12.0] * 4
    # Priced item: the margin of 1 plus half of it for goodwill.
    assert costs.shortage[0] == pytest.approx(1.5)
    # No usable margin: the cost under which the 95% target would be the cheapest choice.
    assert costs.shortage[1] == pytest.approx(0.004 * 0.95 / 0.05)
    assert costs.shortage[2] == pytest.approx(0.005 * 0.95 / 0.05)
    # No unit cost: the reference cost stands in, and the margin follows from it.
    assert costs.shortage[3] == pytest.approx((9.0 - 4.0) * 1.5)
    assert costs.flags == (
        (),
        ("shortage_cost_from_service_level",),
        ("shortage_cost_from_service_level",),
        ("unit_cost_assumed",),
    )


def test_costs_from_a_service_level_or_an_explicit_number() -> None:
    by_service = derive_costs(
        ITEMS,
        CostConfig(
            holding_rate_per_year=0.365,
            shortage=ShortageConfig(method="service_level", target_service_level=0.9),
        ),
        reference_cost=4.0,
    )
    np.testing.assert_allclose(by_service.shortage, by_service.holding * 9.0)
    # The critical ratio p / (p + h) is then the target itself.
    np.testing.assert_allclose(
        by_service.shortage / (by_service.shortage + by_service.holding), 0.9
    )
    explicit = derive_costs(
        ITEMS,
        CostConfig(shortage=ShortageConfig(method="explicit", explicit_cost=7.0)),
        reference_cost=4.0,
    )
    assert explicit.shortage.tolist() == [7.0] * 4


def test_profiles_carry_costs_constraints_and_the_stated_review_period(tmp_path: Path) -> None:
    dataset = load(tmp_path, base_tables())
    calibration = calibrate(dataset)
    a, b = (item.profile for item in calibration.items)
    assert (a.item_id, a.location_id) == ("A", "MAIN")
    assert a.holding_cost == pytest.approx(2.0 * 0.25 / 365)
    assert a.shortage_cost == pytest.approx(1.0)
    assert (a.pack_size, a.moq, a.max_order_qty) == (6, 12, 120)
    assert (b.pack_size, b.moq) == (1, 0)
    assert np.isinf(b.max_order_qty)
    assert (a.review_period_days, b.review_period_days) == (1, 7)  # from current_policy
    assert a.shortage_mode == "lost_sales"
    assert a.mean_daily_demand == pytest.approx(3.0)
    assert b.mean_daily_demand == pytest.approx(1.0)
    assert a.lead_time_mean == 7
