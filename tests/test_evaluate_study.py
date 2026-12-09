"""Statistics, detailed metrics, stress suite, foresight bound, the study and its report.

Requirements FR-EVA-02 to FR-EVA-05 and FR-EVA-07, FR-XAI; evaluation protocol
sections 2 to 6.
"""

from __future__ import annotations

import dataclasses
import json
from typing import ClassVar

import numpy as np
import pytest

from replenishlab.evaluate import (
    SHOCKS,
    ReportContext,
    Study,
    StudyConfig,
    bootstrap_mean,
    bootstrap_ratio,
    default_policies,
    interquartile_mean,
    perfect_foresight_bound,
    render_json,
    render_markdown,
    run_study,
    stratified_bootstrap_iqm,
)
from replenishlab.evaluate.report import classical_wins, headline, sensitivity, win_tie_loss
from replenishlab.evaluate.suites import fixed_cost_suite, instance, lost_sales_testbed
from replenishlab.policies import BaseStock, Fallback, Newsvendor, Policy, explain
from replenishlab.policies.base import FloatArray
from replenishlab.sim import (
    ItemBatch,
    ItemProfile,
    Observation,
    ScenarioSet,
    Simulation,
    simulate,
)

SECTIONS = (
    "## 1. Header",
    "## 2. Data quality and twin validation",
    "## 3. Headline",
    "## 4. By demand class",
    "## 5. Win/tie/loss table",
    "## 6. Where classical wins",
    "## 7. Stress results",
    "## 8. Sensitivity to costs",
    "## 9. Budgets",
    "## 10. Limits",
)
SMALL = StudyConfig(
    scenarios=4, horizon_days=120, tune_scenarios=2, tune_horizon_days=120, resamples=100
)


class Fixed(Policy):
    """Asks for the same quantity at every review."""

    name: ClassVar[str] = "fixed"

    def __init__(self, quantity: float) -> None:
        self.quantity = quantity

    def act(self, observation: Observation) -> FloatArray:
        return np.full(observation.batch.size, self.quantity)


def items() -> list[ItemProfile]:
    return lost_sales_testbed()[:5] + fixed_cost_suite()[:2]


# --------------------------------------------------------------------------- statistics


def test_interquartile_mean_is_the_mean_of_the_middle_half() -> None:
    assert interquartile_mean([1, 2, 3, 4, 5, 6, 7, 8]) == pytest.approx(4.5)
    # Five scores: the cut points fall inside the second and fourth, which count for 3/4.
    assert interquartile_mean([0, 1, 2, 3, 100]) == pytest.approx(2.0)
    assert np.isnan(interquartile_mean([]))


def test_bootstrap_intervals_contain_the_estimate_and_repeat_with_the_seed() -> None:
    values = np.random.default_rng(0).normal(10.0, 2.0, size=40)
    first = bootstrap_mean(values, n_resamples=500, seed=3)
    assert first == bootstrap_mean(values, n_resamples=500, seed=3)
    assert first.low < first.value < first.high
    assert first.value == pytest.approx(values.mean())
    constant = bootstrap_mean(np.full(10, 2.5), n_resamples=200)
    assert constant.low == pytest.approx(2.5)
    assert constant.high == pytest.approx(2.5)


def test_bootstrap_ratio_is_a_ratio_of_totals() -> None:
    sold = np.asarray([9.0, 10.0, 5.0, 8.0])
    demanded = np.asarray([10.0, 10.0, 10.0, 10.0])
    estimate = bootstrap_ratio(sold, demanded, n_resamples=500)
    assert estimate.value == pytest.approx(0.8)
    assert 0.5 <= estimate.low <= estimate.value <= estimate.high <= 1.0


def test_stratified_bootstrap_resamples_runs_within_each_task() -> None:
    rng = np.random.default_rng(1)
    scores = 1.0 + 0.1 * rng.standard_normal((5, 12))
    estimate = stratified_bootstrap_iqm(scores, n_resamples=300, seed=2)
    assert estimate == stratified_bootstrap_iqm(scores, n_resamples=300, seed=2)
    assert estimate.low <= estimate.value <= estimate.high
    same = stratified_bootstrap_iqm(np.tile(scores[:1], (5, 1)), n_resamples=100)
    assert same.low == pytest.approx(same.value)
    assert same.high == pytest.approx(same.value)


# --------------------------------------------------------------------------- detailed metrics


def test_detailed_metrics_tell_a_policy_that_starves_from_one_that_floods() -> None:
    profiles = lost_sales_testbed()[:3]
    batch = ItemBatch.from_profiles(profiles, 4)
    streams = ScenarioSet("test", 0, 4, horizon_days=200).sample(profiles)
    starved = simulate(batch, streams, Fixed(0.0), detailed=True)
    flooded = simulate(batch, streams, Fixed(50.0), detailed=True)
    assert (starved.cycle_service_level < 0.05).all()
    assert (flooded.cycle_service_level == 1.0).all()
    assert (flooded.violations == 0).all()
    # Without the flag the detailed figures are not collected.
    plain = simulate(batch, streams, Fixed(50.0))
    assert plain.details == {}
    assert plain.cost_per_day == pytest.approx(flooded.cost_per_day)


def test_base_stock_under_backlog_passes_demand_on_unchanged() -> None:
    profiles = [instance("poisson", 9, 2, shortage_mode="backlog")]
    batch = ItemBatch.from_profiles(profiles, 8)
    streams = ScenarioSet("test", 1, 8, horizon_days=400).sample(profiles)
    run = simulate(batch, streams, BaseStock([25.0]), detailed=True)
    # Each order replaces the demand of the day before: same variance.
    assert run.order_variability_ratio == pytest.approx(1.0, abs=0.05)


# --------------------------------------------------------------------------- stress and bound


def test_each_shock_changes_what_it_says_and_leaves_the_scenarios_alone() -> None:
    profiles = lost_sales_testbed()[:4]
    batch = ItemBatch.from_profiles(profiles, 6)
    streams = ScenarioSet("test", 0, 6, horizon_days=200).sample(profiles)
    demand, lead_time = streams.demand.copy(), streams.lead_time.copy()
    shocked = {shock.id: shock.apply(streams, batch) for shock in SHOCKS}
    assert set(shocked) == {"X1", "X2", "X3", "X4", "X5", "X6-", "X6+"}
    assert np.array_equal(streams.demand, demand)
    assert np.array_equal(streams.lead_time, lead_time)

    middle = streams.warmup_days + streams.measured_days // 2
    assert np.array_equal(shocked["X1"].demand[:, :middle], demand[:, :middle])
    after = shocked["X1"].demand[:, middle:].sum() / demand[:, middle:].sum()
    assert after == pytest.approx(1.5, rel=0.02)
    assert shocked["X2"].demand[:, middle:].sum() / demand[:, middle:].sum() == pytest.approx(
        0.5, rel=0.05
    )
    spread = shocked["X3"].demand.var(axis=1).mean() / demand.var(axis=1).mean()
    assert spread == pytest.approx(2.0, rel=0.15)
    assert np.array_equal(shocked["X4"].lead_time, lead_time * 2)
    due = np.arange(streams.n_days)[None, :] + shocked["X5"].lead_time
    assert not ((due >= middle) & (due < middle + 14)).any()
    assert shocked["X6-"].demand.sum() / demand.sum() == pytest.approx(1 / 0.7, rel=0.02)
    assert shocked["X6+"].demand.sum() / demand.sum() == pytest.approx(1 / 1.3, rel=0.02)


def test_no_policy_is_cheaper_than_the_perfect_foresight_bound() -> None:
    weekly = [
        dataclasses.replace(profile, review_period_days=7) for profile in lost_sales_testbed()[:4]
    ]
    weekly.append(dataclasses.replace(weekly[0], item_id="waits", shortage_mode="backlog"))
    batch = ItemBatch.from_profiles(weekly, 6)
    streams = ScenarioSet("test", 4, 6, horizon_days=300).sample(weekly)
    bound = perfect_foresight_bound(batch, streams)
    assert (bound > 0).all()  # stock must be held between two reviews
    for policy in (Newsvendor(), Fixed(0.0), Fixed(35.0), BaseStock([60.0] * 5)):
        assert (bound <= simulate(batch, streams, policy).cost_per_day + 1e-9).all()


# --------------------------------------------------------------------------- the study


@pytest.fixture(scope="module")
def study() -> Study:
    return run_study(items(), SMALL)


def test_default_policies_add_min_max_where_ordering_has_a_fixed_cost() -> None:
    assert "min_max" not in default_policies(lost_sales_testbed()[:3])
    assert "min_max" in default_policies(items())


def test_a_study_measures_every_policy_on_the_same_scenarios(study: Study) -> None:
    assert study.focus == "newsvendor"
    assert set(study.outcomes) == set(default_policies(items()))
    for outcome in study.outcomes.values():
        assert outcome.cost.shape == (7, 4)
        assert outcome.metrics["violations"].sum() == 0
        assert set(outcome.stress) == {shock.id for shock in SHOCKS}
    demands = [outcome.metrics["demand"] for outcome in study.outcomes.values()]
    assert all(np.array_equal(demands[0], other) for other in demands[1:])
    tuned = study.outcomes["base_stock"]
    assert tuned.tuning_item_days > 0
    assert study.outcomes["newsvendor"].tuning_item_days == 0
    assert study.bound.shape == (7, 4)


def test_the_same_seed_gives_the_same_report(study: Study) -> None:
    again = run_study(items(), SMALL)
    context = ReportContext(source="a test")
    first, second = (json.loads(render_json(run, context)) for run in (study, again))
    first.pop("timing"), second.pop("timing")
    assert first == second
    other = json.loads(
        render_json(run_study(items(), SMALL.model_copy(update={"seed": 1})), context)
    )
    assert other["headline"] != first["headline"]


def test_the_report_has_every_section_in_order(study: Study) -> None:
    markdown = render_markdown(study, ReportContext(source="a test"))
    positions = [markdown.index(section) for section in SECTIONS]
    assert positions == sorted(positions)
    assert "No learned policy was evaluated" in markdown
    assert (
        "Demand and lead times are assumed to be the same whatever the ordering policy" in markdown
    )
    assert "No shock" in markdown
    data = json.loads(render_json(study, ReportContext()))
    assert data["classical_wins"] is None
    assert len(data["limits"]) >= 4
    assert len(data["sensitivity"]) == 9


def test_headline_scores_run_from_the_newsvendor_rule_to_the_bound(study: Study) -> None:
    rows = {row["policy"]: row for row in headline(study)}
    assert rows["newsvendor"]["score"] == pytest.approx(0.0, abs=1e-9)
    assert rows["newsvendor"]["difference_to_focus"]["value"] == pytest.approx(0.0)
    for row in rows.values():
        estimate = row["cost_per_day"]
        assert estimate["low"] <= estimate["value"] <= estimate["high"]
        assert 0.0 < row["fill_rate"]["value"] <= 1.0
    unchanged = next(
        cell
        for cell in sensitivity(study)
        if cell["holding_factor"] == cell["shortage_factor"] == 1
    )
    for name, row in rows.items():
        assert unchanged["cost_per_day"][name] == pytest.approx(row["cost_per_day"]["value"])


def test_win_tie_loss_counts_every_item_once(study: Study) -> None:
    for entry in win_tie_loss(study):
        assert sum(entry["items"].values()) == study.n_items
        assert sum(sum(counts.values()) for counts in entry["by_class"].values()) == study.n_items
        assert "beats" in entry["verdict"] or "indistinguishable" in entry["verdict"]


def test_unknown_policy_names_are_refused() -> None:
    with pytest.raises(ValueError, match="unknown policy name"):
        run_study(items(), SMALL.model_copy(update={"policies": ("magic",)}))
    with pytest.raises(ValueError, match="no item"):
        run_study([], SMALL)


def test_a_learned_method_is_averaged_over_its_runs_and_set_against_classical() -> None:
    config = SMALL.model_copy(update={"stress": False})
    # Two stand-ins for training runs: one sensible, one that starves every item.
    study = run_study(items(), config, learned=[Newsvendor(), Fixed(0.0)])
    assert study.focus == "learned"
    assert len(study.runs) == 2
    learned = study.outcomes["learned"].cost
    assert learned == pytest.approx((study.runs[0] + study.runs[1]) / 2)
    assert study.runs[0] == pytest.approx(study.outcomes["newsvendor"].cost)

    wins = classical_wins(study)
    assert wins is not None
    assert wins["lost"] == study.n_items  # starving half the time loses everywhere
    assert wins["worst"][0]["gap"] >= wins["worst"][-1]["gap"] > 0
    markdown = render_markdown(study, ReportContext())
    assert f"On **{study.n_items} of {study.n_items} items** the best classical policy" in markdown
    assert "The learned method was trained 2 time(s)" in markdown
    assert "at least 5 training runs" in markdown
    assert "The stress suite was switched off" in markdown


def test_items_outside_the_training_range_keep_the_classical_rule() -> None:
    outside = np.asarray([True, False, False, True, False, False, False])
    study = run_study(
        items(),
        SMALL.model_copy(update={"stress": False}),
        learned=[Fixed(0.0)],
        outside_range=outside,
    )
    learned, fallback = study.outcomes["learned"].cost, study.outcomes["capped_base_stock"].cost
    assert learned[outside] == pytest.approx(fallback[outside])
    # Elsewhere the stand-in starves the item; on the lost-sales items that costs far more.
    assert (learned[1:3] > 2 * fallback[1:3]).all()
    assert "2 of 7 items lie outside" in render_markdown(study, ReportContext())


def test_the_company_rule_becomes_the_reference_when_given() -> None:
    study = run_study(
        items(), SMALL.model_copy(update={"stress": False}), company=BaseStock([20.0] * 7)
    )
    assert study.focus == "company"
    assert "**Company's stated rule** against each other policy" in render_markdown(
        study, ReportContext()
    )


# --------------------------------------------------------------------------- policies


def test_fallback_and_subset_follow_the_items() -> None:
    profiles = lost_sales_testbed()[:4]
    levels = BaseStock([10.0, 20.0, 30.0, 40.0])
    mixed = Fallback(levels, Fixed(0.0), [False, True, False, True])
    part = mixed.subset(np.asarray([3, 2], dtype=np.int64))
    batch = ItemBatch.from_profiles([profiles[3], profiles[2]], 2)
    streams = ScenarioSet("test", 0, 2, horizon_days=60).sample([profiles[3], profiles[2]])
    simulation = Simulation(batch, streams)
    part.reset(batch)
    observation = simulation.observe()
    asked = part.act(observation)
    assert (asked[:2] == 0.0).all()  # item 3 follows the fallback
    assert asked[2:] == pytest.approx(30.0 - observation.position[2:])


def test_an_explanation_gives_the_figures_and_a_sentence() -> None:
    profile = dataclasses.replace(lost_sales_testbed()[0], pack_size=6.0)
    batch = ItemBatch.from_profiles([profile], 1)
    streams = ScenarioSet("test", 0, 1, horizon_days=60).sample([profile])
    simulation = Simulation(batch, streams)
    observation = simulation.observe()
    policy = BaseStock([float(observation.position[0]) + 20.0])
    policy.reset(batch)
    (explanation,) = explain(policy, observation, reference_name="The newsvendor rule")
    assert explanation.raw_quantity == pytest.approx(20.0)
    assert explanation.quantity % 6 == 0
    assert explanation.target == pytest.approx(observation.position[0] + 20.0)
    assert explanation.text.startswith(f"Order {explanation.quantity:.0f} (")
    assert "rounded to whole packs" in explanation.text
    assert "The newsvendor rule would order" in explanation.text

    idle = BaseStock([0.0])
    idle.reset(batch)
    (nothing,) = explain(idle, observation)
    assert nothing.quantity == 0
    assert nothing.text.startswith("Order nothing.")
    assert "already covers" in nothing.text
    (alone,) = explain(policy, observation, reference_name=None)
    assert "would order" not in alone.text
    assert alone.text.endswith(".")
