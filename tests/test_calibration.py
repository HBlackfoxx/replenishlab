"""Calibration and twin validation on synthetic companies, where the truth is known.

Milestone M3 acceptance (FR-CAL-01 to FR-CAL-09, FR-POL-05, FR-EVA-06, FR-CLI-03,
success criterion S3).
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from typer.testing import CliRunner

from replenishlab.calibrate import (
    Calibration,
    CalibrationError,
    TwinReport,
    bootstrap_streams,
    calibrate,
    history_replays,
    history_windows,
    load_profiles,
    render_json,
    render_markdown,
    save_profiles,
    validate_twin,
    write_calibration,
)
from replenishlab.cli import app
from replenishlab.evaluate import backtest
from replenishlab.policies import BaseStock, CompanyPolicy
from replenishlab.schema import Dataset, load_dataset
from replenishlab.sim import ItemBatch, simulate
from replenishlab.synth import SynthConfig, SyntheticCompany, generate_company, write_company
from replenishlab.synth.config import AnomalyConfig, OutputConfig
from tests.builders import base_tables, day, write_tables

runner = CliRunner()

FEWER_SCENARIOS = "calibration:\n  twin_scenarios: 60\n"


@dataclass
class Case:
    """A synthetic company, written, loaded, calibrated and checked."""

    company: SyntheticCompany
    folder: Path
    dataset: Dataset
    calibration: Calibration
    twin: TwinReport

    @property
    def truth(self) -> pd.DataFrame:
        ids = [item.item_id for item in self.calibration.items]
        return self.company.truth["items_truth"].set_index("item_id").loc[ids]


def build(folder: Path, config: SynthConfig) -> Case:
    company = generate_company(config)
    write_company(company, folder)
    with (folder / "replenishlab.yaml").open("a", encoding="utf-8") as handle:
        handle.write(FEWER_SCENARIOS)
    dataset = load_dataset(folder)
    calibration = calibrate(dataset)
    return Case(company, folder, dataset, calibration, validate_twin(calibration, dataset))


@pytest.fixture(scope="module")
def clean(tmp_path_factory: pytest.TempPathFactory) -> Case:
    return build(tmp_path_factory.mktemp("clean"), SynthConfig(n_items=120, seed=1))


@pytest.fixture(scope="module")
def backlog(tmp_path_factory: pytest.TempPathFactory) -> Case:
    config = SynthConfig(n_items=80, seed=2, shortage_mode="backlog")
    return build(tmp_path_factory.mktemp("backlog"), config)


SHRINKAGE = AnomalyConfig(shrinkage_events_per_year=6.0)


@pytest.fixture(scope="module")
def shrinking(tmp_path_factory: pytest.TempPathFactory) -> Case:
    """Stock disappears a few times a year and no table records it."""
    config = SynthConfig(n_items=60, seed=3, anomalies=SHRINKAGE)
    return build(tmp_path_factory.mktemp("shrinking"), config)


@pytest.fixture(scope="module")
def overridden(tmp_path_factory: pytest.TempPathFactory) -> Case:
    """Planners change three orders in ten; the stated rule is not what happens."""
    config = SynthConfig(n_items=80, seed=4, anomalies=AnomalyConfig(override_share=0.3))
    return build(tmp_path_factory.mktemp("overridden"), config)


# --------------------------------------------------------------------------------------
# Demand, lead times, profiles
# --------------------------------------------------------------------------------------


def test_fitted_mean_demand_is_close_to_the_truth_for_fast_movers(clean: Case) -> None:
    """Acceptance: within 10% of the truth for at least 90% of smooth and erratic items."""
    truth = clean.truth
    fitted = np.array([item.demand.fitted_mean for item in clean.calibration.items])
    error = fitted / truth["mean_daily_demand"].to_numpy() - 1.0
    fast = truth["demand_class"].isin(["smooth", "erratic"]).to_numpy()
    assert fast.sum() >= 50
    assert (np.abs(error[fast]) <= 0.10).mean() >= 0.90
    # Slow movers sell too rarely for that precision, but they are not biased.
    assert abs(float(np.median(error[~fast]))) < 0.05


def test_censoring_correction_reduces_the_bias_on_items_that_ran_out_often(clean: Case) -> None:
    """Acceptance: on items with frequent stockouts the corrected fit beats the plain mean."""
    truth = clean.truth["mean_daily_demand"].to_numpy()
    items = clean.calibration.items
    often = np.array([item.demand.censored_share > 0.10 for item in items])
    assert often.sum() >= 8
    fitted = np.array([item.demand.fitted_mean for item in items])[often] / truth[often] - 1.0
    naive = np.array([item.demand.naive_mean for item in items])[often] / truth[often] - 1.0
    assert naive.mean() < -0.08  # sales understate demand
    assert abs(fitted.mean()) < 0.4 * abs(naive.mean())
    assert np.abs(fitted).mean() < 0.6 * np.abs(naive).mean()


def test_lead_times_are_close_to_the_truth(clean: Case) -> None:
    truth = clean.truth["lead_time_mean"].to_numpy()
    fitted = np.array([item.profile.lead_time_mean for item in clean.calibration.items])
    error = np.abs(fitted / truth - 1.0)
    assert float(np.median(error)) < 0.05
    assert (error <= 0.15).mean() >= 0.90
    assert all(item.lead_time.pool.startswith("supplier") for item in clean.calibration.items)


def test_calibration_states_its_limit_and_covers_every_usable_item(clean: Case) -> None:
    calibration = clean.calibration
    assert len(calibration.items) == len(clean.dataset.usable_items()) == 120
    assert "would have been the same under a different ordering policy" in calibration.notes[0]
    assert sum(calibration.class_counts().values()) == 120
    assert calibration.lost_sales
    assert calibration.censored.any()
    row = int(np.argmax(calibration.censored.sum(axis=1)))
    filled = calibration.expected_demand(row)
    assert filled.sum() > calibration.series.sales[row].sum()


def test_under_backlog_nothing_is_censored(backlog: Case) -> None:
    """The table then records what customers asked for, whether or not it was in stock."""
    calibration = backlog.calibration
    assert not calibration.lost_sales
    assert not calibration.censored.any()
    assert calibration.series.stockout.any()
    fitted = np.array([item.demand.fitted_mean for item in calibration.items])
    naive = np.array([item.demand.naive_mean for item in calibration.items])
    # With nothing to correct, the fitted demand is the recorded demand.
    assert float(np.median(np.abs(fitted / naive - 1.0))) < 0.01
    np.testing.assert_allclose(fitted, naive, rtol=0.06)


def test_profiles_survive_being_written_and_read(clean: Case, tmp_path: Path) -> None:
    path = tmp_path / "profiles.json"
    save_profiles(path, clean.calibration.profiles, dataset="clean")
    again = load_profiles(path)
    assert again == list(clean.calibration.profiles)
    content = json.loads(path.read_text(encoding="utf-8"))
    assert content["dataset"] == "clean"
    content["format"] = 99
    path.write_text(json.dumps(content), encoding="utf-8")
    with pytest.raises(ValueError, match="profiles format"):
        load_profiles(path)


def test_uninformative_histories_are_flagged_with_their_sensitivity(clean: Case) -> None:
    flagged = [item for item in clean.calibration.items if "censoring_uninformative" in item.flags]
    assert flagged
    for item in flagged:
        assert item.target_quantile > item.max_observable
        assert item.stock_level_shift is not None
        assert item.stock_level_shift > 0  # a heavier tail asks for more stock
    untouched = [item for item in clean.calibration.items if item.demand.censored_days == 0]
    assert all(item.stock_level_shift is None for item in untouched)


def test_a_dataset_with_no_usable_item_cannot_be_calibrated(tmp_path: Path) -> None:
    tables = base_tables(days=60)  # too short: both items are excluded
    with pytest.raises(CalibrationError, match="no usable item"):
        calibrate(load_dataset(write_tables(tmp_path, tables)))


# --------------------------------------------------------------------------------------
# Twin validation
# --------------------------------------------------------------------------------------


def test_twin_validation_passes_on_a_synthetic_company(clean: Case) -> None:
    """Acceptance: both levels pass when the tables tell the whole story."""
    twin = clean.twin
    assert twin.status == "validated"
    assert twin.dynamics is not None
    assert twin.policy is not None
    assert twin.dynamics.share_passed == 1.0
    assert all(item.agreement == 1.0 for item in twin.dynamics.items)
    assert all(item.unexplained_days == 0 for item in twin.dynamics.items)
    assert twin.policy.share_stockout_days is not None
    assert twin.policy.share_average_stock is not None
    assert twin.policy.share_stockout_days >= 0.95
    assert twin.policy.share_average_stock >= 0.95
    assert len(twin.policy.items) == 120
    assert all(item.recorded_start for item in twin.policy.items)
    assert "passed" in twin.status_line()


def test_the_twin_reproduces_fill_rate_and_average_stock(clean: Case) -> None:
    """Success criterion S3, against figures only the generator knows.

    Average stock: within 10% for at least 90% of all items. Fill rate: within
    two points for at least 90% of the smooth and erratic items. The fill rate
    of a slow mover over two years is too noisy for that: even the true model
    misses it by more than two points for a third of them.
    """
    assert clean.twin.policy is not None
    truth = clean.truth
    checks = clean.twin.policy.items
    assert [check.item_id for check in checks] == list(truth.index)
    stock = np.array([c.average_stock.median for c in checks if c.average_stock is not None])
    fill = np.array([c.fill_rate.median for c in checks if c.fill_rate is not None])
    assert len(stock) == len(fill) == len(checks)
    stock_gap = np.abs(stock / truth["realized_average_stock"].to_numpy() - 1.0)
    fill_gap = np.abs(fill - truth["realized_fill_rate"].to_numpy())
    fast = truth["demand_class"].isin(["smooth", "erratic"]).to_numpy()
    assert (stock_gap <= 0.10).mean() >= 0.90
    assert (fill_gap[fast] <= 0.02).mean() >= 0.90
    assert ((fill_gap <= 0.02) & (stock_gap <= 0.10))[fast].mean() >= 0.90


def test_recorded_fill_rate_is_an_estimate_only_where_there_were_stockouts(clean: Case) -> None:
    assert clean.twin.policy is not None
    truth = clean.truth["realized_fill_rate"].to_numpy()
    items = clean.calibration.items
    for check, item, real in zip(clean.twin.policy.items, items, truth, strict=True):
        assert check.fill_rate is not None
        assert check.fill_rate_estimated == (item.demand.censored_days > 0)
        if not check.fill_rate_estimated:
            assert check.fill_rate.recorded == pytest.approx(real)
    estimates = np.array([check.fill_rate.recorded for check in clean.twin.policy.items])  # type: ignore[union-attr]
    assert np.abs(estimates - truth).mean() < 0.02


def test_twin_validation_passes_under_backlog(backlog: Case) -> None:
    twin = backlog.twin
    assert twin.status == "validated"
    assert twin.dynamics is not None
    assert twin.policy is not None
    assert twin.dynamics.share_passed >= 0.98
    assert not any(item.fill_rate_estimated for item in twin.policy.items)


def test_unrecorded_stock_movements_fail_level_one_with_a_useful_message(
    shrinking: Case,
) -> None:
    """Acceptance: the twin fails, and says why, when stock moves without a record."""
    twin = shrinking.twin
    assert twin.status == "failed"
    assert twin.dynamics is not None
    assert not twin.dynamics.passed
    assert twin.dynamics.share_passed < 0.2
    message = twin.dynamics.message
    assert "cannot be explained by the recorded sales and receipts" in message
    assert "left stock unrecorded" in message
    assert "stock_adjustments" in message
    # What the check found is what the generator took away.
    lost = shrinking.company.truth["stock_adjustments"]
    after_first_day = lost[lost["date"] > lost["date"].min()]
    found = sum(item.unexplained_net for item in twin.dynamics.items)
    assert found < 0
    assert found == pytest.approx(lost["quantity"].sum(), rel=0.02)
    assert sum(item.unexplained_days for item in twin.dynamics.items) >= 0.98 * len(after_first_day)
    assert twin.dynamics.worst(3)[0].agreement <= twin.dynamics.worst(3)[-1].agreement


def test_recorded_adjustments_explain_the_stock_again(tmp_path: Path) -> None:
    config = SynthConfig(
        n_items=30,
        seed=3,
        anomalies=SHRINKAGE,
        outputs=OutputConfig(stock_adjustments=True),
    )
    case = build(tmp_path, config)
    assert "stock_adjustments" in case.dataset.tables
    assert case.twin.dynamics is not None
    assert case.twin.dynamics.passed
    assert case.twin.dynamics.share_passed == 1.0


def test_planner_overrides_fail_level_two(overridden: Case) -> None:
    twin = overridden.twin
    assert twin.status == "failed"
    assert twin.dynamics is not None
    assert twin.dynamics.passed  # the tables still explain the stock
    assert twin.policy is not None
    assert not twin.policy.passed
    assert twin.policy.share_average_stock is not None
    assert twin.policy.share_average_stock < 0.75
    assert "planners do not follow the stated rule" in twin.policy.message
    assert "*stated* policy" in twin.policy.message


def test_without_snapshots_and_policy_the_twin_is_unvalidated(tmp_path: Path) -> None:
    outputs = OutputConfig(stockout_flags=False, stock_snapshots=False, current_policy=False)
    case = build(tmp_path, SynthConfig(n_items=25, seed=5, outputs=outputs))
    assert case.twin.status == "unvalidated"
    assert case.twin.dynamics is None
    assert case.twin.policy is None
    assert any("unvalidated" in note for note in case.twin.notes)
    assert any("No stockout information" in note for note in case.calibration.notes)
    assert all("no_stockout_information" in item.flags for item in case.calibration.items)
    assert not case.calibration.censored.any()


def test_level_two_alone_gives_a_partly_validated_twin(tmp_path: Path) -> None:
    outputs = OutputConfig(stock_snapshots=False)
    case = build(tmp_path, SynthConfig(n_items=40, seed=6, outputs=outputs))
    assert case.twin.dynamics is None
    assert case.twin.policy is not None
    assert case.twin.status == "partly validated"
    # No recorded stock: the simulation starts from a random state and discards a warm-up.
    assert not any(item.recorded_start for item in case.twin.policy.items)
    assert all(item.average_stock is None for item in case.twin.policy.items)
    assert case.twin.policy.share_stockout_days is not None


# --------------------------------------------------------------------------------------
# History replay
# --------------------------------------------------------------------------------------


@pytest.mark.parametrize("name", ["clean", "backlog"])
def test_replaying_the_stated_policy_reproduces_the_recorded_stock(
    name: str, request: pytest.FixtureRequest
) -> None:
    """The strongest check of the whole chain: tables, series, starting state,
    recorded lead times, the company's rule and the simulator. Fed with what
    was recorded, the stated rule must lead to the stock that was recorded,
    for every item and every day.

    One limit under backlog: when the first snapshot shows an empty shelf, the
    demand already waiting on that day is not on record, so such items are
    left out of the comparison.
    """
    case: Case = request.getfixturevalue(name)
    (replay,) = history_replays(case.calibration)
    assert replay.window.recorded_start
    assert len(replay.profiles) == len(case.calibration.items)
    policy = CompanyPolicy.from_table(case.dataset.table("current_policy"), replay.profiles)
    run = simulate(
        ItemBatch.from_profiles(replay.profiles),
        replay.streams,
        policy,
        start=replay.start,
        record=True,
    )
    series = case.calibration.series
    recorded = series.on_hand[:, replay.window.first :]
    known = np.ones(series.n_items, dtype=bool)
    if name == "backlog":
        known = series.on_hand[:, 0] > 0
        assert 0.8 < known.mean() < 1.0
    else:
        assert run.unmet.sum() == 0  # recorded sales never exceed the stock there was
    np.testing.assert_array_equal(run.records["on_hand"][known], recorded[known])
    assert replay.censored.shape == recorded.shape


def test_another_policy_can_be_replayed_on_the_same_history(clean: Case) -> None:
    (replay,) = history_replays(clean.calibration)
    levels = np.array([profile.protection_interval_mean * 1.5 + 5 for profile in replay.profiles])
    run = simulate(
        ItemBatch.from_profiles(replay.profiles),
        replay.streams,
        BaseStock(levels),
        start=replay.start,
    )
    assert run.n_days == replay.window.days
    assert np.isfinite(run.cost).all()
    assert (run.cost > 0).all()
    np.testing.assert_allclose(run.demand, replay.streams.demand.sum(axis=1))


def test_backtest_compares_policies_on_the_recorded_history(clean: Case) -> None:
    """FR-EVA-06: one row per item and policy; the company's rule reproduces its own past."""
    table = clean.dataset.table("current_policy")
    replays = history_replays(clean.calibration)
    result = backtest(
        {
            "company": lambda profiles: CompanyPolicy.from_table(table, profiles),
            "generous": lambda profiles: BaseStock(
                [3 * profile.protection_interval_mean + 10 for profile in profiles]
            ),
        },
        replays,
    )
    assert len(result) == 2 * 120
    assert set(result["policy"]) == {"company", "generous"}
    assert (result["days"] == 729).all()
    company = result[result["policy"] == "company"].set_index("item_id")
    generous = result[result["policy"] == "generous"].set_index("item_id")
    assert list(company.index) == [item.item_id for item in clean.calibration.items]
    # Replaying the company's rule on its own recorded sales, nothing goes unserved,
    # and the stock is the stock that was recorded.
    assert (company["unmet"] == 0).all()
    assert (company["fill_rate"] == 1.0).all()
    recorded = clean.calibration.series.on_hand[:, 1:].mean(axis=1)
    np.testing.assert_allclose(company["average_stock"].to_numpy(), recorded)
    censored = clean.calibration.censored[:, 1:].sum(axis=1)
    np.testing.assert_array_equal(company["censored_days"].to_numpy(), censored)
    assert generous["average_stock"].sum() > company["average_stock"].sum()
    with pytest.raises(ValueError, match="nothing to evaluate"):
        backtest({}, replays)


def test_stockout_days_can_be_filled_with_the_demand_the_model_expects(clean: Case) -> None:
    """Recorded sales are a lower bound on demand; the filled replay is the other bracket."""
    (recorded,) = history_replays(clean.calibration)
    (filled,) = history_replays(clean.calibration, fill_censored=True)
    low, high = recorded.streams.demand, filled.streams.demand
    censored = recorded.censored
    np.testing.assert_array_equal(high[~censored], low[~censored])
    assert (high >= low).all()
    assert (high[censored] > low[censored]).mean() > 0.5
    np.testing.assert_array_equal(high, np.round(high))  # whole units stay whole
    # The filled total is close to the demand that really occurred.
    truth = clean.company.truth["true_demand"]["demand"].sum()
    first_day = truth_first_day_total(clean)
    assert abs(high.sum() - (truth - first_day)) < abs(low.sum() - (truth - first_day))
    assert high.sum() == pytest.approx(truth - first_day, rel=0.01)


def truth_first_day_total(case: Case) -> float:
    """True demand of the first exported day, which a replay starting the day after leaves out."""
    table = case.company.truth["true_demand"]
    return float(table.loc[table["date"] == table["date"].min(), "demand"].sum())


def test_items_introduced_later_get_their_own_window(tmp_path: Path) -> None:
    tables = base_tables()
    tables["demand"] = [
        row for row in tables["demand"] if row["item_id"] != "A" or row["date"] >= day(45)
    ]
    tables["stock_snapshots"] = [
        row for row in tables["stock_snapshots"] if row["item_id"] != "A" or row["date"] >= day(45)
    ]
    calibration = calibrate(load_dataset(write_tables(tmp_path, tables)))
    windows = history_windows(calibration)
    assert [window.rows.tolist() for window in windows] == [[1], [0]]
    early, late = windows
    assert early.first == 1  # the day after the first snapshot
    assert late.first == 59  # 1 March 2025, the first month start after A's first snapshot
    assert late.days == 400 - 59
    assert late.on_hand is not None
    assert late.on_hand.tolist() == [10.0]
    assert late.pipeline is not None
    # A's order of day 30 was received on day 37; the one of day 60 is not yet placed.
    assert late.pipeline.sum() == 0
    # A window shorter than the minimum is left out.
    only_long = history_windows(calibration, min_days=380)
    assert [window.rows.tolist() for window in only_long] == [[1]]


def test_bootstrap_scenarios_are_made_of_recorded_weeks(clean: Case) -> None:
    (replay,) = history_replays(clean.calibration)
    scenarios = bootstrap_streams(replay, 5, seed=1)
    source = replay.streams
    assert scenarios.demand.shape == (source.n_items * 5, source.n_days)
    assert scenarios.n_scenarios == 5
    assert scenarios.start_date == source.start_date
    start = replay.start_for(5)
    assert start.on_hand.shape == (source.n_items * 5,)
    assert start.pipeline.shape[0] == source.n_items * 5

    item = int(np.argmax(source.demand.sum(axis=1)))
    weeks = source.n_days // 7
    recorded = {tuple(week) for week in source.demand[item, : weeks * 7].reshape(weeks, 7)}
    for scenario in range(5):
        drawn = scenarios.demand[item * 5 + scenario, : weeks * 7].reshape(weeks, 7)
        assert all(tuple(week) in recorded for week in drawn)
    assert not np.array_equal(scenarios.demand[item * 5], scenarios.demand[item * 5 + 1])
    assert not np.array_equal(scenarios.demand[item * 5], source.demand[item])
    # Same seed, same scenarios; and the totals stay close to the recorded ones.
    np.testing.assert_array_equal(scenarios.demand, bootstrap_streams(replay, 5, seed=1).demand)
    ratio = scenarios.demand.sum() / (5 * source.demand.sum())
    assert ratio == pytest.approx(1.0, abs=0.03)
    anywhere = bootstrap_streams(replay, 2, seed=1, season_blocks=None)
    assert anywhere.demand.shape == (source.n_items * 2, source.n_days)
    with pytest.raises(ValueError, match="shorter than one block"):
        bootstrap_streams(replay, 1, block_days=10_000)


# --------------------------------------------------------------------------------------
# Report and command
# --------------------------------------------------------------------------------------


def test_report_is_readable_and_complete(clean: Case, tmp_path: Path) -> None:
    markdown = render_markdown(clean.calibration, clean.twin)
    for heading in (
        "# Calibration report: synthetic-company",
        "## 1. Demand",
        "## 2. Lead times",
        "## 3. Costs",
        "## 4. Twin validation",
        "### Level 1, dynamics: passed",
        "### Level 2, policy: passed",
        "## 5. Items",
        "Twin validated",
        "would have been the same under a different ordering policy",
        "censoring_uninformative",
        "### Tail sensitivity",
    ):
        assert heading in markdown
    content = json.loads(render_json(clean.calibration, clean.twin))
    assert content["twin"]["status"] == "validated"
    assert len(content["items"]) == 120
    assert content["history"]["days"] == 730
    assert content["twin"]["policy"]["scenarios"] == 60
    assert set(content["classes"]) <= {"smooth", "erratic", "intermittent", "lumpy"}
    paths = write_calibration(clean.calibration, clean.twin, tmp_path / "run")
    assert [path.name for path in paths] == [
        "calibration_report.md",
        "calibration_report.json",
        "profiles.json",
    ]
    assert len(load_profiles(paths[2])) == 120


def test_failed_checks_show_in_the_report(shrinking: Case) -> None:
    markdown = render_markdown(shrinking.calibration, shrinking.twin)
    assert "**Twin failed" in markdown
    assert "### Level 1, dynamics: failed" in markdown
    assert "Net unrecorded units" in markdown


def synth(folder: Path, text: str) -> Path:
    config = folder / "synth.yaml"
    config.write_text(text, encoding="utf-8")
    data = folder / "data"
    made = runner.invoke(app, ["synth", "--config", str(config), "--out", str(data)])
    assert made.exit_code == 0, made.output
    with (data / "replenishlab.yaml").open("a", encoding="utf-8") as handle:
        handle.write(FEWER_SCENARIOS)
    return data


def test_calibrate_command(tmp_path: Path) -> None:
    data = synth(tmp_path, "name: tiny\nn_items: 30\nseed: 2\n")
    out = tmp_path / "run"
    result = runner.invoke(app, ["calibrate", str(data), "--out", str(out)])
    assert result.exit_code == 0, result.output
    assert "Dataset tiny: 30 items calibrated" in result.output
    assert "Twin validated: level 1 (dynamics) passed, level 2 (policy) passed." in result.output
    assert (out / "calibration_report.md").is_file()
    assert (out / "calibration_report.json").is_file()
    assert len(load_profiles(out / "profiles.json")) == 30


def test_calibrate_command_exits_with_one_when_the_twin_fails(tmp_path: Path) -> None:
    data = synth(
        tmp_path,
        "name: leaky\nn_items: 20\nseed: 3\nanomalies:\n  shrinkage_events_per_year: 6\n",
    )
    result = runner.invoke(app, ["calibrate", str(data), "--out", str(tmp_path / "run")])
    assert result.exit_code == 1, result.output
    assert "Twin failed: level 1 (dynamics) failed" in result.output
    assert "stock_adjustments" in result.output
    assert (tmp_path / "run" / "profiles.json").is_file()  # the profiles are still written


def test_calibrate_command_exits_with_two_when_the_data_cannot_be_used(tmp_path: Path) -> None:
    missing = runner.invoke(app, ["calibrate", str(tmp_path / "nowhere")])
    assert missing.exit_code == 2
    assert "not a folder" in missing.output
    tables = base_tables()
    del tables["purchase_orders"]
    blocked = runner.invoke(app, ["calibrate", str(write_tables(tmp_path / "data", tables))])
    assert blocked.exit_code == 2
    assert "purchase_orders" in blocked.output
