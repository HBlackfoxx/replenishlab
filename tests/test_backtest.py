"""The ``evaluate``, ``backtest`` and ``convert`` commands and what they run.

Requirements FR-CLI-05, FR-CLI-06, FR-ING-05, FR-EVA-06, FR-EVA-07, FR-EVA-10
and FR-CAL-11; success criteria S5, S6 and S8.
"""

from __future__ import annotations

import dataclasses
import datetime as dt
import itertools
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from typer.testing import CliRunner

from replenishlab.adapters import AdapterError, convert, read_source
from replenishlab.calibrate import (
    build_series,
    calibrate,
    dataset_until,
    history_replays,
    level_spread,
)
from replenishlab.cli import app
from replenishlab.evaluate import (
    StudyConfig,
    load_evaluate_config,
    render_markdown,
    run_backtest,
)
from replenishlab.evaluate.pipeline import company_rule, history_gap, recommended_policy
from replenishlab.evaluate.report import periods_table
from replenishlab.schema import ConfigError, load_dataset
from tests.test_evaluate_study import SECTIONS

runner = CliRunner()

QUICK = ["--scenarios", "4", "--horizon-days", "120"]


def synth(folder: Path, text: str) -> Path:
    config = folder / "synth.yaml"
    config.write_text(text, encoding="utf-8")
    data = folder / "data"
    made = runner.invoke(app, ["synth", "--config", str(config), "--out", str(data)])
    assert made.exit_code == 0, made.output
    with (data / "replenishlab.yaml").open("a", encoding="utf-8") as handle:
        handle.write("calibration:\n  twin_scenarios: 40\n")
    return data


@pytest.fixture(scope="module")
def company(tmp_path_factory: pytest.TempPathFactory) -> Path:
    return synth(tmp_path_factory.mktemp("company"), "name: tiny\nn_items: 12\nseed: 4\n")


@pytest.fixture(scope="module")
def run(company: Path, tmp_path_factory: pytest.TempPathFactory) -> Path:
    out = tmp_path_factory.mktemp("run")
    result = runner.invoke(app, ["backtest", str(company), "--out", str(out), *QUICK])
    assert result.exit_code == 0, result.output
    assert "12 items calibrated" in result.output
    assert "Company's stated rule" in result.output
    return out


def test_backtest_turns_a_folder_into_every_report(run: Path) -> None:
    for name in (
        "quality_report.md",
        "calibration_report.md",
        "profiles.json",
        "evaluation_report.md",
        "evaluation_report.json",
    ):
        assert (run / name).is_file(), name
    markdown = (run / "evaluation_report.md").read_text(encoding="utf-8")
    positions = [markdown.index(section) for section in SECTIONS]
    assert positions == sorted(positions)
    assert "from the dataset `tiny`" in markdown
    assert "**Twin " in markdown
    assert "### On the recorded history" in markdown
    assert "The replay is in-sample" in markdown
    assert "--holdout-days" in markdown
    assert "## Appendix: what a recommendation looks like" in markdown
    assert "The company's stated rule would order" in markdown
    assert "The item profiles are estimates from" in markdown
    assert "demand there is estimated by the censoring correction" in markdown


def test_every_report_is_also_a_page(run: Path) -> None:
    """Requirement FR-EVA-11: an HTML page beside each Markdown report."""
    for name in ("quality_report", "calibration_report", "evaluation_report"):
        markdown = (run / f"{name}.md").read_text(encoding="utf-8")
        page = (run / f"{name}.html").read_text(encoding="utf-8")
        assert page.startswith("<!DOCTYPE html>")
        title = markdown.splitlines()[0].removeprefix("# ")
        assert f"<title>{title}</title>" in page
        assert page.count("<table>") == page.count("</table>") > 0
        assert "<script" not in page


def test_backtest_report_holds_the_company_rule_and_both_history_brackets(run: Path) -> None:
    data = json.loads((run / "evaluation_report.json").read_text(encoding="utf-8"))
    assert data["focus"] == "company"
    assert data["items"] == 12
    assert {row["policy"] for row in data["headline"]} >= {"company", "newsvendor", "base_stock"}
    history = pd.DataFrame(data["history"])
    assert set(history["demand"]) == {"recorded", "filled"}
    assert set(history["policy"]) == {row["policy"] for row in data["headline"]}
    recorded = history[history["demand"] == "recorded"].set_index("policy")
    filled = history[history["demand"] == "filled"].set_index("policy")
    # The company's own rule cannot lose a sale that is not in the data; once the
    # stockout days are filled with the demand the model expects, it can.
    assert float(recorded["fill_rate"]["company"]) == pytest.approx(1.0, abs=1e-6)
    assert float(filled["fill_rate"]["company"]) <= 1.0
    assert len(data["explanations"]) >= 1
    assert sum(data["classes"].values()) == 12
    # Beside each replay, what the fitted models give for the same items and days. On a
    # company whose models are right the two are of the same order, whatever the policy
    # (its own rule apart, which cannot lose a sale on recorded sales).
    for name, row in filled.iterrows():
        ratio = float(row["cost_per_day"]) / float(row["simulated_cost_per_day"])
        assert 0.5 < ratio < 2.0, name
    assert (recorded["simulated_cost_per_day"] > 0).all()


def test_a_replay_far_from_the_simulation_is_named_in_the_limits() -> None:
    def history(replayed: float, company: float = 1.0) -> pd.DataFrame:
        rows = [
            ("newsvendor", "recorded", replayed, 100.0),
            ("base_stock", "recorded", replayed * 1.1, 100.0),
            ("company", "recorded", company, 100.0),
            ("newsvendor", "filled", 5000.0, 100.0),
        ]
        columns = ["policy", "demand", "cost_per_day", "simulated_cost_per_day"]
        return pd.DataFrame(rows, columns=columns)

    # The median over the policies on recorded sales; the company's own rule does not count.
    assert history_gap(history(300.0)) == pytest.approx(3.15)
    assert history_gap(history(100.0, company=900.0)) == pytest.approx(1.05)
    assert history_gap(None) is None
    assert history_gap(history(300.0).iloc[2:]) is None
    # When days were held out, they are what counts.
    held = history(100.0)
    held.loc[len(held)] = ("newsvendor", "held out", 450.0, 100.0)
    assert history_gap(held) == pytest.approx(4.5)
    # Refits do not change what is judged: the profiles handed over are those of the cut.
    held.loc[len(held)] = ("newsvendor", "held out, refitted", 200.0, 100.0)
    assert history_gap(held) == pytest.approx(4.5)


def test_a_dataset_can_be_cut_at_a_day(company: Path, tmp_path: Path) -> None:
    dataset = load_dataset(company)
    orders = dataset.table("purchase_orders")
    cut = dt.date(2025, 9, 30)
    stamp = pd.Timestamp(cut)
    crossing = int(((orders["order_date"] <= stamp) & (orders["receipt_date"] > stamp)).sum())
    assert crossing > 0
    earlier = dataset_until(dataset, cut, tmp_path / "cut")
    assert earlier.name == dataset.name
    assert earlier.table("demand")["date"].max() <= stamp
    assert earlier.table("stock_snapshots")["date"].max() <= stamp
    cut_orders = earlier.table("purchase_orders")
    assert cut_orders["order_date"].max() <= stamp
    # An order placed by then and received later was still open that evening.
    assert int(cut_orders["receipt_date"].isna().sum()) >= crossing
    assert cut_orders["receipt_date"].dropna().max() <= stamp
    assert len(earlier.table("items")) == len(dataset.table("items"))
    assert earlier.config == dataset.config


def test_the_days_held_out_are_replayed_with_profiles_fitted_before(company: Path) -> None:
    dataset = load_dataset(company)
    everything = calibrate(dataset)
    first = everything.series.n_days - 60
    fitted = {
        (item.item_id, item.location_id): dataclasses.replace(item.profile, holding_cost=123.0)
        for item in everything.items[:8]
    }
    replays = history_replays(everything, not_before=first, profiles=fitted, min_days=14)
    assert sum(len(replay.profiles) for replay in replays) == 8  # the others have no profile
    for replay in replays:
        assert replay.window.first == first
        assert replay.streams.n_days == 60
        assert replay.streams.start_date == everything.series.day(first)
        assert all(profile.holding_cost == 123.0 for profile in replay.profiles)
        rows = replay.window.rows
        assert np.array_equal(replay.streams.demand, everything.series.sales[rows, first:])
        # They start from the stock that was on record the evening before.
        assert replay.start.on_hand.shape == (len(rows),)
    assert history_replays(everything, not_before=first, min_days=90) == []


def test_backtest_can_hold_the_last_days_out(company: Path, tmp_path: Path) -> None:
    out = tmp_path / "run"
    arguments = ["backtest", str(company), "--out", str(out), *QUICK, "--no-stress"]
    result = runner.invoke(app, [*arguments, "--holdout-days", "60"])
    assert result.exit_code == 0, result.output
    assert "setting the last 60 days aside" in result.output
    data = json.loads((out / "evaluation_report.json").read_text(encoding="utf-8"))
    history = pd.DataFrame(data["history"])
    assert {"recorded", "held out"} <= set(history["demand"])
    held = history[history["demand"] == "held out"]
    assert set(held["policy"]) == {row["policy"] for row in data["headline"]}
    assert (held["cost_per_day"] > 0).all()
    assert (held["simulated_cost_per_day"] > 0).all()
    markdown = (out / "evaluation_report.md").read_text(encoding="utf-8")
    assert '"Held out" is the test that counts' in markdown
    assert "The last 60 days of the history were set aside" in markdown
    # The profiles written are those fitted before the cut.
    calibration = json.loads((out / "calibration_report.json").read_text(encoding="utf-8"))
    assert calibration["history"]["days"] <= 730 - 60

    too_much = runner.invoke(app, [*arguments, "--holdout-days", "700"])
    assert too_much.exit_code == 2
    assert "leaves fewer than 180 days to fit on" in too_much.output


def test_the_days_held_out_can_be_replayed_with_refits(company: Path, tmp_path: Path) -> None:
    """Requirement FR-EVA-09."""
    config = StudyConfig(
        name="tiny",
        scenarios=4,
        horizon_days=120,
        tune_scenarios=2,
        tune_horizon_days=120,
        resamples=100,
        stress=False,
        policies=("newsvendor_tuned", "base_stock", "sensing_newsvendor"),
    )
    said: list[str] = []
    result = run_backtest(
        load_dataset(company), config, holdout_days=60, refit_days=20, progress=said.append
    )
    # Sixty days set aside, a refit every twenty: before the 21st and the 41st day.
    assert sum(line.startswith("fitting again on what was known before") for line in said) == 2
    assert sum(line == "tuning Base-stock, tuned again ..." for line in said) == 2
    history = result.context.history
    assert history is not None
    assert {"recorded", "held out", "held out, refitted"} <= set(history["demand"])
    held = history[history["demand"] == "held out"].set_index("policy")
    refitted = history[history["demand"] == "held out, refitted"].set_index("policy")
    assert list(refitted.index) == list(held.index)
    assert (refitted["items"] == held["items"]).all()
    assert (refitted["cost_per_day"] > 0).all()
    assert (refitted["simulated_cost_per_day"] > 0).all()
    # The company's stated rule is the same before and after a refit; tuned levels are not.
    assert refitted.loc["company", "cost_per_day"] == held.loc["company", "cost_per_day"]
    assert refitted.loc["base_stock", "cost_per_day"] != held.loc["base_stock", "cost_per_day"]
    assert (
        refitted.loc["newsvendor", "simulated_cost_per_day"]
        != held.loc["newsvendor", "simulated_cost_per_day"]
    )
    markdown = render_markdown(result.study, result.context)
    assert '"Held out, refitted" is those same days' in markdown
    assert "every 20 days the profiles are fitted again" in markdown
    assert "tuned again 2 times, every 20 days" in markdown

    # Asked for through the command, refits need days set aside, and more than one stretch.
    arguments = ["backtest", str(company), "--out", str(tmp_path), *QUICK, "--no-stress"]
    alone = runner.invoke(app, [*arguments, "--refit-days", "20"])
    assert alone.exit_code == 2
    assert "needs more than 20 days set aside" in alone.output
    too_long = runner.invoke(app, [*arguments, "--holdout-days", "60", "--refit-days", "60"])
    assert too_long.exit_code == 2


def test_the_held_out_test_can_be_repeated_on_several_periods(
    company: Path, run: Path, tmp_path: Path
) -> None:
    """Requirement FR-EVA-10: one season is not a verdict."""
    out = tmp_path / "run"
    common = ["backtest", str(company), "--out", str(out), *QUICK, "--no-stress"]
    result = runner.invoke(app, [*common, "--holdout-days", "60", "--periods", "3"])
    assert result.exit_code == 0, result.output
    assert result.output.count("fitting, tuning and replaying") == 2  # the two earlier periods
    data = json.loads((out / "evaluation_report.json").read_text(encoding="utf-8"))
    (table,) = data["periods"]
    assert table["kind"] == "held out"
    ends = [dt.date.fromisoformat(period["end"]) for period in table["periods"]]
    assert len(ends) == 3 and ends == sorted(ends)
    assert all(0 < (later - earlier).days <= 60 for earlier, later in itertools.pairwise(ends))
    for period, end in zip(table["periods"], ends, strict=True):
        # Each period is fitted on the days before its own 60.
        assert (end - dt.date.fromisoformat(period["fitted_until"])).days == 60
        assert period["items"] > 0
        assert period["recorded_over_predicted"] > 0
    # The last period is the held-out test of the report itself.
    held = {
        row["policy"]: row["cost_per_day"] for row in data["history"] if row["demand"] == "held out"
    }
    assert {rule["policy"] for rule in table["rules"]} == set(held)
    for rule in table["rules"]:
        assert len(rule["cost_per_day"]) == 3
        assert rule["cost_per_day"][-1] == pytest.approx(held[rule["policy"]])
        assert rule["total"] == pytest.approx(sum(rule["cost_per_day"]))
        assert rule["worst_distance"] >= 0
    labels = {rule["label"] for rule in table["rules"]}
    assert {period["cheapest"] for period in table["periods"]} <= labels

    # How far demand strays is measured on the days just before the earliest cut.
    spread = data["level_spread"]
    earliest = min(dt.date.fromisoformat(period["fitted_until"]) for period in table["periods"])
    assert dt.date.fromisoformat(spread["fitted_until"]) == earliest - dt.timedelta(days=60)
    assert spread["days"] == 60
    assert spread["value"] == round((spread["plain"] + spread["robust"]) / 2, 1)
    markdown = (out / "evaluation_report.md").read_text(encoding="utf-8")
    assert "### On several held-out periods" in markdown
    assert "Worst distance to the cheapest" in markdown
    assert "### How far demand strays from a fit" in markdown

    # A plain backtest compares no periods, and measures the figure on its last 90 days.
    plain = json.loads((run / "evaluation_report.json").read_text(encoding="utf-8"))
    assert plain["periods"] is None
    assert plain["level_spread"]["days"] == 90
    assert "### On several held-out periods" not in (run / "evaluation_report.md").read_text(
        encoding="utf-8"
    )

    alone = runner.invoke(app, [*common, "--periods", "2"])
    assert alone.exit_code == 2
    assert "--holdout-days" in alone.output
    too_many = runner.invoke(app, [*common, "--holdout-days", "60", "--periods", "12"])
    assert too_many.exit_code == 2
    assert "it allows" in too_many.output


def test_periods_are_compared_rule_by_rule() -> None:
    def rows(end: str, costs: dict[str, float], kind: str = "held out") -> list[dict[str, object]]:
        return [
            {
                "period_end": end,
                "fitted_until": "2024-01-01",
                "calibrated_items": 10,
                "policy": policy,
                "label": policy.title(),
                "demand": kind,
                "cost_per_day": cost,
                "simulated_cost_per_day": 100.0,
            }
            for policy, cost in costs.items()
        ]

    frame = pd.DataFrame(
        [
            *rows("2024-03-31", {"steady": 110.0, "nimble": 100.0, "company": 300.0}),
            *rows(
                "2024-06-29", {"steady": 100.0, "nimble": 150.0, "company": 90.0, "learned": 95.0}
            ),
        ]
    )
    table = periods_table(frame)
    assert table is not None
    by_policy = {rule["policy"]: rule for rule in table["rules"]}
    assert by_policy["steady"]["total"] == 210.0
    assert by_policy["steady"]["worst_distance"] == pytest.approx(100.0 / 90.0 - 1.0)
    assert by_policy["nimble"]["worst_distance"] == pytest.approx(150.0 / 90.0 - 1.0)
    # A rule that was not replayed everywhere has a gap and no total.
    assert by_policy["learned"]["cost_per_day"] == [None, 95.0]
    assert by_policy["learned"]["total"] is None
    assert by_policy["learned"]["worst_distance"] is None
    first, second = table["periods"]
    assert (first["cheapest"], second["cheapest"]) == ("Nimble", "Company")
    # The company's own rule is left out of recorded over predicted, as in the limits.
    assert first["recorded_over_predicted"] == pytest.approx(1.05)
    assert periods_table(frame, "held out, refitted") is None


def test_how_far_demand_strays_needs_history_and_days_no_test_holds(company: Path) -> None:
    """Requirement FR-CAL-11."""
    dataset = load_dataset(company)
    series = build_series(dataset)
    last = series.last_day
    spread = level_spread(dataset, series, last, 90)
    assert spread is not None
    assert spread.fitted_until == last - dt.timedelta(days=90)
    assert (spread.days, spread.items) == (90, 12)
    assert spread.plain > 0 and spread.robust > 0
    assert 0.5 < spread.median_ratio < 2.0
    assert spread.as_dict()["value"] == spread.value
    # Too little history before the window, or a window past the data: no figure.
    assert level_spread(dataset, series, series.first_day + dt.timedelta(days=200), 90) is None
    assert level_spread(dataset, series, last + dt.timedelta(days=1), 90) is None


def test_backtest_repeats_with_the_same_seed(company: Path, run: Path, tmp_path: Path) -> None:
    again = runner.invoke(app, ["backtest", str(company), "--out", str(tmp_path), *QUICK])
    assert again.exit_code == 0, again.output
    first, second = (
        json.loads((folder / "evaluation_report.json").read_text(encoding="utf-8"))
        for folder in (run, tmp_path)
    )
    first.pop("timing"), second.pop("timing")
    assert first == second


def test_backtest_exit_codes(tmp_path: Path) -> None:
    missing = runner.invoke(app, ["backtest", str(tmp_path / "nowhere")])
    assert missing.exit_code == 2
    leaky = synth(
        tmp_path, "name: leaky\nn_items: 10\nseed: 3\nanomalies:\n  shrinkage_events_per_year: 6\n"
    )
    failed = runner.invoke(
        app, ["backtest", str(leaky), "--out", str(tmp_path / "run"), *QUICK, "--no-stress"]
    )
    assert failed.exit_code == 1, failed.output
    assert "Twin failed" in failed.output
    markdown = (tmp_path / "run" / "evaluation_report.md").read_text(encoding="utf-8")
    assert "treat every figure here as indicative only" in markdown
    assert "The stress suite was switched off" in markdown


def test_items_without_a_stated_rule_follow_the_newsvendor_rule(
    company: Path, tmp_path: Path
) -> None:
    folder = tmp_path / "partial"
    folder.mkdir()
    for file in company.iterdir():
        if file.is_file():
            (folder / file.name).write_bytes(file.read_bytes())
    rules = pd.read_csv(folder / "current_policy.csv")
    rules.iloc[::2].to_csv(folder / "current_policy.csv", index=False)
    dataset = load_dataset(folder)
    profiles = calibrate(dataset).profiles
    policy, stated = company_rule(dataset, profiles)
    assert policy is not None
    assert 0 < stated.sum() < len(profiles)

    result = run_backtest(dataset, StudyConfig(scenarios=4, horizon_days=120, stress=False))
    assert any("have no stated rule" in line for line in result.context.limits)
    company_cost = result.study.outcomes["company"].cost
    newsvendor = result.study.outcomes["newsvendor"].cost
    assert company_cost[~stated] == pytest.approx(newsvendor[~stated])
    assert recommended_policy(result.study) in result.study.classical()


# --------------------------------------------------------------------------- evaluate


def test_evaluate_command_writes_the_report(tmp_path: Path) -> None:
    config = tmp_path / "evaluate.yaml"
    config.write_text(
        "name: quick\nitems:\n  suite: fixed_cost\nscenarios: 4\nhorizon_days: 120\n"
        "tune_scenarios: 2\ntune_horizon_days: 120\nresamples: 100\nstress: false\n"
        "policies: [base_stock, min_max]\n",
        encoding="utf-8",
    )
    out = tmp_path / "run"
    result = runner.invoke(
        app, ["evaluate", "--config", str(config), "--out", str(out), "--seed", "3"]
    )
    assert result.exit_code == 0, result.output
    assert "Evaluation quick: 16 items, seed 3" in result.output
    data = json.loads((out / "evaluation_report.json").read_text(encoding="utf-8"))
    assert data["config"]["seed"] == 3
    assert [row["policy"] for row in data["headline"]] == ["newsvendor", "base_stock", "min_max"]
    assert "the reference suite `fixed_cost`" in (out / "evaluation_report.md").read_text(
        encoding="utf-8"
    )


def test_evaluate_command_reads_a_profiles_file(run: Path, tmp_path: Path) -> None:
    config = tmp_path / "evaluate.yaml"
    profiles = (run / "profiles.json").as_posix()
    config.write_text(
        f"name: own\nitems:\n  profiles: {profiles}\nscenarios: 4\nhorizon_days: 120\n"
        "tune_scenarios: 2\ntune_horizon_days: 120\nresamples: 100\nstress: false\n"
        "policies: [base_stock]\n",
        encoding="utf-8",
    )
    result = runner.invoke(app, ["evaluate", "--config", str(config), "--out", str(tmp_path / "o")])
    assert result.exit_code == 0, result.output
    assert "Evaluation own: 12 items" in result.output


def test_evaluate_config_errors_name_the_key(tmp_path: Path) -> None:
    config = tmp_path / "bad.yaml"
    config.write_text("items:\n  suite: nowhere\nscenarios: 1\nextra: 1\n", encoding="utf-8")
    with pytest.raises(ConfigError) as caught:
        load_evaluate_config(config)
    message = str(caught.value)
    assert "unknown suite 'nowhere'" in message
    assert "scenarios" in message
    assert "extra" in message
    result = runner.invoke(app, ["evaluate", "--config", str(config)])
    assert result.exit_code == 2
    config.write_text("items:\n  suite: fixed_cost\npolicies: [magic]\n", encoding="utf-8")
    refused = runner.invoke(app, ["evaluate", "--config", str(config)])
    assert refused.exit_code == 2
    assert "unknown policy name" in refused.output


# --------------------------------------------------------------------------- adapter


def invoice_lines(seed: int = 3) -> pd.DataFrame:
    """A small file in the layout of UCI Online Retail, with its usual oddities."""
    rng = np.random.default_rng(seed)
    days = [day for day in pd.date_range("2010-12-01", "2011-06-30") if day.weekday() != 5]
    rows: list[tuple[object, ...]] = []
    for code, mean, price in (("85123A", 6.0, 2.55), ("22423", 2.0, 12.75), ("47566", 0.3, 4.95)):
        for day in days:
            for _ in range(int(rng.poisson(0.9 if mean > 1 else 0.05))):
                quantity = int(rng.poisson(mean)) + 1
                shown = code.lower() if rng.random() < 0.1 else code
                stamp = day.strftime("%m/%d/%Y") + " 8:26"
                rows.append(("536365", shown, f"ITEM {code}", quantity, stamp, price, 17850, "UK"))
    rows.append(("C536379", "85123A", "ITEM 85123A", -4, "12/01/2010 9:41", 2.55, 17850, "UK"))
    rows.append(("536380", "POST", "POSTAGE", 1, "12/01/2010 9:41", 18.0, 12583, "France"))
    rows.append(("536381", "22423", "damaged", -300, "12/02/2010 9:41", 0.0, None, "UK"))
    rows.append(("536382", "22423", "ITEM 22423", "many", "12/02/2010 9:41", 12.75, None, "UK"))
    columns = [
        "InvoiceNo",
        "StockCode",
        "Description",
        "Quantity",
        "InvoiceDate",
        "UnitPrice",
        "CustomerID",
        "Country",
    ]
    return pd.DataFrame(rows, columns=columns)


def test_adapter_keeps_goods_and_drops_people(tmp_path: Path) -> None:
    source = tmp_path / "online_retail.csv"
    lines = invoice_lines()
    lines.to_csv(source, index=False)
    conversion = convert(read_source(source), lead_time_days=5, gross_margin=0.5)
    items, demand = conversion.tables["items"], conversion.tables["demand"]
    assert list(items["item_id"]) == ["22423", "85123A"]  # 47566 sold on too few days
    assert items.set_index("item_id").loc["85123A", "unit_price"] == pytest.approx(2.55)
    assert items.set_index("item_id").loc["85123A", "unit_cost"] == pytest.approx(1.275)
    assert conversion.tables["purchase_orders"].empty
    assert conversion.config["calibration"]["assumed_lead_time_days"] == 5
    for frame in conversion.tables.values():
        assert not {"CustomerID", "Country", "InvoiceNo"} & set(frame.columns)
    assert (demand["quantity"] > 0).all()
    assert not demand.duplicated(["date", "item_id"]).any()

    goods = lines[lines["StockCode"].str.upper() == "85123A"]
    sold = pd.to_numeric(goods["Quantity"]).sum()
    first_day = demand[(demand["item_id"] == "85123A") & (demand["date"] == "2010-12-01")]
    assert demand.loc[demand["item_id"] == "85123A", "quantity"].sum() >= sold  # one day floored
    assert len(first_day) <= 1
    assert any(note.startswith("ASSUMED: unit cost") for note in conversion.notes)
    assert any("1 unreadable" in note for note in conversion.notes)


def test_adapter_reads_the_second_edition_columns_and_refuses_other_files(tmp_path: Path) -> None:
    lines = invoice_lines().rename(
        columns={"InvoiceNo": "Invoice", "UnitPrice": "Price", "CustomerID": "Customer ID"}
    )
    source = tmp_path / "online_retail_II.csv"
    lines.to_csv(source, index=False)
    assert len(convert(read_source(source), top=1).tables["items"]) == 1
    other = tmp_path / "other.csv"
    other.write_text("a,b\n1,2\n", encoding="utf-8")
    with pytest.raises(AdapterError, match="column"):
        read_source(other)
    with pytest.raises(AdapterError, match="no such file"):
        read_source(tmp_path / "missing.csv")
    with pytest.raises(AdapterError, match="at least 500 days"):
        convert(read_source(source), min_days_sold=500)


def test_convert_then_backtest_on_sales_only_data(tmp_path: Path) -> None:
    source = tmp_path / "online_retail.csv"
    invoice_lines().to_csv(source, index=False)
    tables = tmp_path / "tables"
    made = runner.invoke(
        app,
        ["convert", "uci-online-retail", str(source), "--out", str(tables), "--name", "gifts"],
    )
    assert made.exit_code == 0, made.output
    assert "ASSUMED: a lead time of 7 days" in made.output
    assert (tables / "CONVERSION.md").is_file()

    out = tmp_path / "run"
    result = runner.invoke(app, ["backtest", str(tables), "--out", str(out), *QUICK, "--no-stress"])
    assert result.exit_code == 0, result.output
    assert "Twin unvalidated" in result.output
    markdown = (out / "evaluation_report.md").read_text(encoding="utf-8")
    assert "from the dataset `gifts`" in markdown
    assert "a lead time of 7 days is assumed for every item" in markdown
    assert "The simulator is unvalidated against the recorded history" in markdown
    # Without stock levels or flags nothing is known about stockouts: one bracket only.
    assert "No stockout day is known in this data" in markdown
    assert "The data has no stockout flag and no stock level" in markdown
    data = json.loads((out / "evaluation_report.json").read_text(encoding="utf-8"))
    assert data["focus"] == "newsvendor"
    assert {row["demand"] for row in data["history"]} == {"recorded"}

    refused = runner.invoke(
        app, ["convert", "uci-online-retail", str(tmp_path / "none.csv"), "--out", str(tables)]
    )
    assert refused.exit_code == 2
