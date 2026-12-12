"""Learned policies: features, action heads, the differentiable rollout, training, saving.

Requirements FR-LRN-01 to FR-LRN-03, FR-LRN-06, FR-LRN-09 to FR-LRN-12 and
FR-CAL-07. Skipped where PyTorch is not installed.
"""

from __future__ import annotations

import dataclasses
import datetime as dt
from pathlib import Path

import numpy as np
import pytest

from replenishlab.evaluate.suites import (
    SUITES,
    fixed_cost_suite,
    instance,
    known_optimum_suite,
    lost_sales_testbed,
)
from replenishlab.policies import Fallback, Newsvendor, Sensing, explain
from replenishlab.sim import (
    BulkDemand,
    HurdleDemand,
    ItemBatch,
    ItemProfile,
    NegativeBinomialDemand,
    Observation,
    ScenarioSet,
    Seasonality,
    Streams,
    simulate,
)
from replenishlab.sim.snapshot import snapshot_observation

torch = pytest.importorskip("torch")

from replenishlab.learn import (  # noqa: E402
    ITEM_FEATURES,
    N_FEATURES,
    STATE_FEATURES,
    ArtifactError,
    GradientCheckError,
    HeadConfig,
    ItemFamily,
    ItemsConfig,
    LearnedPolicy,
    PolicyNet,
    RolloutSettings,
    ShiftConfig,
    TrainConfig,
    check_policy_range,
    check_training_range,
    load_policy,
    load_train_config,
    log_level_paths,
    rollout,
    run_gradient_checks,
    save_policy,
    train,
    write_training,
)
from replenishlab.learn import trainer as trainer_module  # noqa: E402
from replenishlab.learn.family import lead_time_distribution  # noqa: E402
from replenishlab.learn.features import (  # noqa: E402
    ItemTensors,
    average_demand_interval,
    item_features,
    review_demand,
    sales_factor,
)
from replenishlab.learn.gradcheck import GradientCheck  # noqa: E402
from replenishlab.learn.heads import apply_gate  # noqa: E402
from replenishlab.learn.trainer import as_metadata, default_tail_days, sample_streams  # noqa: E402
from replenishlab.schema import ConfigError  # noqa: E402

CPU = torch.device("cpu")
HEADS = ("capped", "safety_factor", "min_max", "quantity")


def perturbed(head: HeadConfig, seed: int = 0, scale: float = 0.05) -> PolicyNet:
    """A network that is no longer the classical rule: every weight nudged at random."""
    torch.manual_seed(seed)
    net = PolicyNet(N_FEATURES, head.n_outputs).double()
    with torch.no_grad():
        for parameter in net.parameters():
            parameter.add_(scale * torch.randn_like(parameter))
    return net


def mixed_items() -> list[ItemProfile]:
    """A few different items: lost sales and backlog, weekly review, a pack, a season."""
    season = Seasonality(
        (0.7, 0.9, 1.0, 1.0, 1.1, 1.2, 1.1),
        (0.8, 0.8, 0.9, 1.0, 1.0, 1.1, 1.2, 1.2, 1.1, 1.0, 1.0, 0.9),
    )
    return [
        instance("poisson", 9, 2),
        instance("geometric", 19, 4, shortage_mode="backlog"),
        ItemProfile(
            "seasonal",
            NegativeBinomialDemand(30.0, 5.0, season),
            (0.0, 0.2, 0.5, 0.3),
            holding_cost=0.2,
            shortage_cost=6.0,
            pack_size=6.0,
            review_period_days=7,
        ),
        ItemProfile(
            "slow",
            HurdleDemand(0.2, 4.0, 2.0),
            (0.0, 0.0, 0.0, 1.0),
            holding_cost=0.05,
            shortage_cost=3.0,
        ),
    ]


# --------------------------------------------------------------------------------------
# Features and heads
# --------------------------------------------------------------------------------------


def test_feature_list_is_what_the_vector_holds() -> None:
    assert N_FEATURES == len(ITEM_FEATURES) + len(STATE_FEATURES) == 33
    profile = instance("poisson", 9, 2)
    vector = item_features(profile)
    assert vector.shape == (len(ITEM_FEATURES),)
    named = dict(zip(ITEM_FEATURES, vector, strict=True))
    assert named["critical_ratio"] == pytest.approx(0.9)
    assert named["backlog"] == 0.0
    assert named["log_fixed_cost_ratio"] == 0.0
    assert item_features(dataclasses.replace(profile, shortage_mode="backlog"))[-1] == 1.0


def test_item_scales() -> None:
    poisson = instance("poisson", 9, 2)
    # Poisson with mean 5: no sale on a day with probability exp(-5).
    assert average_demand_interval(poisson) == pytest.approx(1 / (1 - np.exp(-5)))
    assert average_demand_interval(mixed_items()[3]) == pytest.approx(5.0)
    assert review_demand(poisson) == pytest.approx(5 + 2 * np.sqrt(5))
    weekly = dataclasses.replace(poisson, review_period_days=7)
    assert review_demand(weekly) == pytest.approx(35 + 2 * np.sqrt(35))
    items = ItemTensors.from_profiles(
        [poisson, fixed_cost_suite()[0]], np.array([0, 0, 1]), CPU, torch.float64
    )
    assert items.needs_gate.tolist() == [False, False, True]
    assert items.quantity_scale.tolist() == [15.0, 15.0, 10.0]


@pytest.mark.parametrize("head_name", HEADS)
def test_head_sizes(head_name: str) -> None:
    head = HeadConfig(head_name)  # type: ignore[arg-type]
    assert head.n_outputs == (1 if head_name in ("safety_factor", "quantity") else 2)
    assert dataclasses.replace(head, gate=True).n_outputs == head.n_outputs + 1
    assert HeadConfig(**head.as_dict()) == head


def test_an_untrained_network_is_the_analytic_newsvendor_rule() -> None:
    """The last layer starts at zero: training begins at the classical rule (FR-LRN-02)."""
    profiles = mixed_items()
    streams = ScenarioSet("tune", seed=1, n_scenarios=8, horizon_days=200).sample(profiles)
    batch = ItemBatch.from_profiles(profiles, 8)
    head = HeadConfig("safety_factor")
    learned = simulate(batch, streams, LearnedPolicy(PolicyNet(N_FEATURES, 1).double(), head))
    classical = simulate(batch, streams, Newsvendor())
    np.testing.assert_allclose(learned.cost, classical.cost, rtol=1e-12)
    # The default head adds a cap that binds now and then, so it starts close, not equal.
    capped = simulate(
        batch, streams, LearnedPolicy(PolicyNet(N_FEATURES, 2).double(), HeadConfig("capped"))
    )
    assert not np.array_equal(capped.cost, classical.cost)
    assert capped.cost.sum() == pytest.approx(classical.cost.sum(), rel=0.1)


def test_gate_orders_at_least_the_minimum_or_nothing() -> None:
    profiles = [instance("poisson", 9, 2, moq=20.0, max_order_qty=60.0), instance("poisson", 9, 2)]
    items = ItemTensors.from_profiles(profiles, np.array([0, 0, 0, 1, 1]), CPU, torch.float64)
    raw = torch.tensor([5.0, 5.0, 80.0, 5.0, 5.0], dtype=torch.float64)
    order = torch.tensor([True, False, True, True, False])
    # The gated item: raised to its minimum, nothing, clipped to its maximum.
    # The item without a gate keeps its proposal whatever the gate says.
    assert apply_gate(raw, order, items).tolist() == [20.0, 0.0, 60.0, 5.0, 5.0]


# --------------------------------------------------------------------------------------
# The differentiable rollout
# --------------------------------------------------------------------------------------


@pytest.mark.parametrize("head_name", HEADS)
@pytest.mark.parametrize("gate", [False, True])
def test_a_learned_policy_costs_the_same_in_both_simulators(head_name: str, gate: bool) -> None:
    """What training simulates is what evaluation simulates: same features, same orders."""
    profiles = [*mixed_items(), *fixed_cost_suite()[:2]]
    head = HeadConfig(head_name, gate=gate)  # type: ignore[arg-type]
    net = perturbed(head)
    streams = ScenarioSet("tune", seed=2, n_scenarios=6, horizon_days=150).sample(profiles)
    batch = ItemBatch.from_profiles(profiles, 6)
    reference = simulate(batch, streams, LearnedPolicy(net, head))
    with torch.no_grad():
        ours = rollout(
            net,
            head,
            batch,
            streams,
            device=CPU,
            dtype=torch.float64,
            settings=RolloutSettings(training=False),
        )
    np.testing.assert_allclose(ours.cost.numpy(), reference.cost_per_day, rtol=1e-10)
    np.testing.assert_allclose(ours.order_rate.numpy(), reference.orders / 150, rtol=1e-12)


def test_a_rollout_can_continue_where_another_stopped() -> None:
    """Two rollouts of 40 days, the second from the first's final state, cost what one
    rollout of 80 days costs: nothing is lost or counted twice at the join."""
    profiles = mixed_items()
    head = HeadConfig("capped")
    net = perturbed(head, seed=3)
    rng = np.random.default_rng(5)
    whole = sample_streams(profiles, 4, 80, 0, rng, dt.date(2025, 3, 1))
    batch = ItemBatch.from_profiles(profiles, 4)

    def part(first: int, last: int) -> Streams:
        return Streams(
            demand=whole.demand[:, first:last],
            lead_time=whole.lead_time[:, first:last],
            start_date=whole.start_date + dt.timedelta(days=first),
            warmup_days=0,
            n_items=whole.n_items,
            n_scenarios=whole.n_scenarios,
            initial=whole.initial,
        )

    evaluate = RolloutSettings(training=False)
    arguments = {"device": CPU, "dtype": torch.float64, "settings": evaluate}
    with torch.no_grad():
        full = rollout(net, head, batch, whole, **arguments)
        first = rollout(net, head, batch, part(0, 40), **arguments)
        second = rollout(net, head, batch, part(40, 80), start=first.state, **arguments)
    np.testing.assert_allclose(
        (first.cost + second.cost).numpy() / 2, full.cost.numpy(), rtol=1e-10
    )
    # The same holds when the first rollout learns from 25 days and looks on for 15 more:
    # the state it hands over is the one after the learned days.
    with torch.no_grad():
        learned = rollout(net, head, batch, part(0, 40), learn_days=25, **arguments)
        rest = rollout(net, head, batch, part(25, 80), start=learned.state, **arguments)
        head_part = rollout(net, head, batch, part(0, 25), **arguments)
    np.testing.assert_allclose(
        (head_part.cost * 25 + rest.cost * 55).numpy() / 80, full.cost.numpy(), rtol=1e-10
    )


def test_days_after_the_learned_ones_send_no_gradient_to_the_network() -> None:
    profiles = [instance("poisson", 9, 2)]
    head = HeadConfig("capped")
    batch = ItemBatch.from_profiles(profiles, 16)
    streams = sample_streams(profiles, 16, 30, 0, np.random.default_rng(0), dt.date(2025, 1, 1))

    def gradient_size(learn_days: int | None) -> float:
        net = perturbed(head, seed=1)
        result = rollout(
            net, head, batch, streams, device=CPU, dtype=torch.float64, learn_days=learn_days
        )
        result.loss.backward()
        return float(sum(p.grad.abs().sum() for p in net.parameters() if p.grad is not None))

    assert gradient_size(None) > gradient_size(10) > 0
    nothing_learned = rollout(
        perturbed(head, seed=1), head, batch, streams, device=CPU, dtype=torch.float64, learn_days=0
    )
    assert not nothing_learned.loss.requires_grad


@pytest.mark.parametrize("head_name", ["capped", "min_max"])
def test_gradients_match_brute_force(head_name: str) -> None:
    """Milestone M4 acceptance: the gradient check passes with and without a fixed order cost."""
    checks = run_gradient_checks(HeadConfig(head_name))  # type: ignore[arg-type]
    assert {check.name for check in checks} == {
        "pathwise",
        "pathwise with a fixed order cost",
        "score function with a fixed order cost",
    }
    for check in checks:
        assert check.passed, check.describe()
        assert "ok" in check.describe()
    pathwise = [check for check in checks if check.name.startswith("pathwise")]
    assert all(abs(check.analytic / check.numeric - 1) < 0.01 for check in pathwise)


def test_a_wrong_gradient_fails_the_check() -> None:
    wrong = GradientCheck("pathwise", "cap", analytic=0.24, numeric=0.47, error=0.0, tolerance=0.05)
    assert not wrong.passed
    assert "FAILED" in wrong.describe()
    noisy = GradientCheck("score", "gate", analytic=-1.13, numeric=-1.15, error=0.02, tolerance=0.1)
    assert noisy.passed
    assert not GradientCheck("x", "y", float("nan"), 1.0, 0.0, 0.05).passed


def test_charging_the_fixed_cost_through_the_gate_makes_the_cost_continuous() -> None:
    """With a fixed order cost, an order that is barely positive pays the whole cost: a
    jump no derivative sees. In training the gate decision pays it instead."""
    profile = dataclasses.replace(fixed_cost_suite()[0], integer_units=False)
    batch = ItemBatch.from_profiles([profile], 256)
    streams = ScenarioSet("tune", seed=4, n_scenarios=256, horizon_days=40, warmup_days=0).sample(
        [profile]
    )
    head = HeadConfig("capped", gate=True)
    uniforms = torch.rand(
        (256, 40), dtype=torch.float64, generator=torch.Generator().manual_seed(1)
    )

    def cost(z: float) -> float:
        outputs = torch.tensor([z, 0.0, 0.0], dtype=torch.float64)
        result = rollout(
            lambda seen: outputs.expand(seen.shape[0], -1),
            head,
            batch,
            streams,
            device=CPU,
            dtype=torch.float64,
            settings=RolloutSettings(project=False),
            gate_uniforms=uniforms,
        )
        return float(result.normalized.mean())

    # Halving the step halves the change: no jump hides between the two points.
    wide, narrow = cost(0.302) - cost(0.3), cost(0.301) - cost(0.3)
    assert narrow == pytest.approx(wide / 2, rel=0.02)


# --------------------------------------------------------------------------------------
# Training
# --------------------------------------------------------------------------------------


def quick(**changes: object) -> TrainConfig:
    settings: dict[str, object] = {
        "items": ItemsConfig(suite="lost_sales_testbed"),
        "steps": 40,
        "scenarios_per_item": 16,
        "validate_every": 20,
        "validation_scenarios": 8,
        "validation_days": 200,
        "device": "cpu",
        "gradient_check": False,
        **changes,
    }
    return TrainConfig(**settings)


@pytest.fixture(scope="module")
def trained() -> trainer_module.TrainingResult:
    return train(quick(steps=120))


def test_training_lowers_the_cost_below_the_classical_rule(
    trained: trainer_module.TrainingResult,
) -> None:
    """A short run on the lost-sales test bed already beats the analytic newsvendor rule."""
    validation = trained.validation
    assert validation["learned"] < 0.97 * validation["newsvendor"]
    assert validation["relative_to_newsvendor"] == pytest.approx(
        validation["learned"] / validation["newsvendor"]
    )
    assert [row["step"] for row in trained.history] == [20, 40, 60, 80, 100, 120]
    assert trained.history[-1]["validation_cost"] < trained.history[0]["validation_cost"]
    assert trained.item_days > 0
    assert trained.device == "cpu"
    assert trained.trained_items[0] == "poisson-p4-L1"
    assert trained.family is None


def test_training_is_reproducible() -> None:
    first, second = train(quick(steps=6)), train(quick(steps=6))
    other = train(quick(steps=6, seed=1))
    for ours, theirs in zip(
        first.policy.net.parameters(), second.policy.net.parameters(), strict=True
    ):
        assert torch.equal(ours, theirs)
    assert any(
        not torch.equal(ours, theirs)
        for ours, theirs in zip(
            first.policy.net.parameters(), other.policy.net.parameters(), strict=True
        )
    )


def test_training_refuses_to_start_when_the_gradient_check_fails(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def broken(head: HeadConfig) -> list[GradientCheck]:
        return [GradientCheck("pathwise", "cap", 0.24, 0.47, 0.0, 0.05)]

    monkeypatch.setattr(trainer_module, "run_gradient_checks", broken)
    messages: list[str] = []
    with pytest.raises(GradientCheckError, match="gradient check failed"):
        train(quick(gradient_check=True), progress=messages.append)
    assert any("FAILED" in message for message in messages)


@pytest.mark.parametrize(
    "changes",
    [
        {"head": "min_max"},
        {"head": "quantity"},
        {"train_projection": False},
        {"items": ItemsConfig(suite="fixed_cost")},
        {"items": ItemsConfig(suite="fixed_cost"), "order_indicator": "smooth", "gate": False},
        {"items": ItemsConfig(suite="known_optimum"), "precision": "float64"},
    ],
)
def test_every_training_variant_runs(changes: dict[str, object]) -> None:
    result = train(quick(steps=4, validate_every=4, **changes))
    assert np.isfinite(result.validation["learned"])
    expects_gate = changes.get("items") == ItemsConfig(suite="fixed_cost") and "gate" not in changes
    assert result.policy.head.gate == expects_gate


def test_training_on_a_randomized_family_draws_new_items() -> None:
    family = ItemFamily(mean_daily_demand=(1.0, 50.0), lead_time_mean=(1.0, 6.0))
    config = quick(
        items=ItemsConfig(family=family, per_step=12),
        steps=5,
        refresh_every=2,
        validate_every=5,
        validation_items=10,
        scenarios_per_item=4,
    )
    result = train(config)
    assert result.family == family
    assert result.trained_items == []
    assert np.isfinite(result.validation["learned"])


def test_training_on_given_profiles() -> None:
    profiles = mixed_items()
    result = train(quick(steps=4, validate_every=4), profiles=profiles)
    assert result.trained_items == [profile.item_id for profile in profiles]


def test_tail_days_follow_the_longest_lead_time() -> None:
    assert default_tail_days(lost_sales_testbed()) == 15  # three times (4 + 1)
    assert default_tail_days([instance("poisson", 9, 1)]) == 10  # never fewer than ten
    slow = dataclasses.replace(instance("poisson", 9, 1), lead_time_pmf=(*[0.0] * 60, 1.0))
    assert default_tail_days([slow]) == 120  # nor more than 120


def test_config_is_validated(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="exactly one"):
        ItemsConfig()
    with pytest.raises(ValueError, match="exactly one"):
        ItemsConfig(suite="known_optimum", profiles=Path("p.json"))
    with pytest.raises(ValueError, match="unknown suite"):
        ItemsConfig(suite="nonsense")
    path = tmp_path / "train.yaml"
    path.write_text("items:\n  suite: known_optimum\nstepz: 3\n", encoding="utf-8")
    with pytest.raises(ConfigError, match="stepz"):
        load_train_config(path)
    path.write_text("items:\n  suite: known_optimum\nsteps: 3\n", encoding="utf-8")
    assert load_train_config(path).steps == 3
    assert set(SUITES) == {"lost_sales_testbed", "known_optimum", "fixed_cost"}
    assert len(known_optimum_suite()) == 18
    assert (
        len({profile.item_id for profile in [*known_optimum_suite(), *lost_sales_testbed()]}) == 50
    )


# --------------------------------------------------------------------------------------
# Saving, loading, and the training range
# --------------------------------------------------------------------------------------


def test_a_policy_is_saved_with_its_metadata_and_loads_back(
    trained: trainer_module.TrainingResult, tmp_path: Path
) -> None:
    paths = write_training(trained, tmp_path / "run")
    assert [path.name for path in paths] == [
        "policy.pt",
        "training_report.md",
        "training_report.json",
        "training_history.csv",
    ]
    again = load_policy(paths[0])
    assert again.head == trained.policy.head
    assert again.metadata["config"]["steps"] == 120
    assert again.metadata["provenance"]["package_version"]
    assert again.metadata["validation"]["learned"] == trained.validation["learned"]
    profiles = lost_sales_testbed()[:4]
    streams = ScenarioSet("tune", seed=1, n_scenarios=4, horizon_days=100).sample(profiles)
    batch = ItemBatch.from_profiles(profiles, 4)
    np.testing.assert_array_equal(
        simulate(batch, streams, again).cost, simulate(batch, streams, trained.policy).cost
    )
    report = paths[1].read_text(encoding="utf-8")
    assert "# Training report: policy" in report
    assert "Analytic newsvendor rule" in report
    assert "| 120 |" in report


def test_a_policy_file_without_metadata_is_refused(
    trained: trainer_module.TrainingResult, tmp_path: Path
) -> None:
    with pytest.raises(ArtifactError, match="metadata lacks"):
        save_policy(tmp_path / "bare.pt", trained.policy, {"config": {}})
    good = tmp_path / "good.pt"
    save_policy(good, trained.policy, {"config": {}, "validation": {}})
    content = torch.load(good, weights_only=True)

    def saved(**changes: object) -> Path:
        path = tmp_path / "changed.pt"
        torch.save({**content, **changes}, path)
        return path

    with pytest.raises(ArtifactError, match="no config"):
        load_policy(saved(metadata={"validation": {}, "provenance": {}}))
    with pytest.raises(ArtifactError, match="another feature list"):
        load_policy(saved(features=[*content["features"][:-1], "something_else"]))
    with pytest.raises(ArtifactError, match="policy format"):
        load_policy(saved(format=99))
    del content["weights"]
    with pytest.raises(ArtifactError, match="lacks weights"):
        load_policy(saved())
    (tmp_path / "junk.pt").write_text("not a policy", encoding="utf-8")
    with pytest.raises(ArtifactError, match="not a policy file"):
        load_policy(tmp_path / "junk.pt")


def test_family_samples_valid_items_inside_its_own_ranges() -> None:
    family = ItemFamily()
    items = family.sample(np.random.default_rng(0), 300)
    assert len({item.item_id for item in items}) == 300
    means = np.array([item.mean_daily_demand for item in items])
    assert means.min() >= 0.02 * 0.999
    assert means.max() <= 500 * 1.001
    assert {item.review_period_days for item in items} == {1, 7, 14}
    assert {item.shortage_mode for item in items} == {"lost_sales", "backlog"}
    assert any(isinstance(item.demand, HurdleDemand) for item in items)
    assert all(item.fixed_order_cost == 0 and item.moq == 0 for item in items)
    checks = check_training_range(items, family)
    inside = np.mean([check.in_range for check in checks])
    assert inside >= 0.97, [check.outside for check in checks if not check.in_range][:5]

    constrained = ItemFamily(constrained=True).sample(np.random.default_rng(1), 200)
    assert all(item.fixed_order_cost > 0 or item.moq > 0 for item in constrained)
    assert all(item.moq % item.pack_size == 0 for item in constrained)
    assert all(
        check.in_range
        for check in check_training_range(constrained[:50], ItemFamily(constrained=True))
    )


def test_items_outside_the_family_are_flagged_with_the_reason() -> None:
    family = ItemFamily(mean_daily_demand=(1.0, 50.0), lead_time_mean=(1.0, 10.0))
    inside = instance("poisson", 9, 2)
    assert family.check(inside).in_range
    too_fast = dataclasses.replace(inside, demand=NegativeBinomialDemand(900.0))
    slow_supplier = dataclasses.replace(inside, lead_time_pmf=(*[0.0] * 40, 1.0))
    cheap_shortage = dataclasses.replace(inside, shortage_cost=1.0)
    with_fixed_cost = dataclasses.replace(inside, fixed_order_cost=50.0)
    odd_review = dataclasses.replace(inside, review_period_days=3)
    assert family.check(too_fast).outside == ("mean_daily_demand",)
    assert family.check(slow_supplier).outside == ("lead_time_mean",)
    assert family.check(cheap_shortage).outside == ("shortage_to_holding",)
    assert "fixed cost" in family.check(with_fixed_cost).outside[0]
    assert family.check(odd_review).outside == ("review_period_days",)
    assert family.check(odd_review).as_dict()["in_training_range"] is False
    assert ItemFamily(constrained=True).check(with_fixed_cost).in_range
    # No policy was trained on occasional large orders: such an item keeps a classical rule.
    wholesale = dataclasses.replace(inside, demand=BulkDemand(inside.demand, 0.01, (300.0,)))
    assert "occasional large orders" in family.check(wholesale).outside[-1]


def test_range_check_of_a_saved_policy(trained: trainer_module.TrainingResult) -> None:
    """A policy trained on a fixed list has no range: only those items count as inside."""
    metadata = trainer_module.as_metadata(trained)
    policy = LearnedPolicy(trained.policy.net, trained.policy.head, metadata=metadata)
    known, unknown = lost_sales_testbed()[4], mixed_items()[2]
    checks = check_policy_range(policy, [known, unknown])
    assert [check.in_range for check in checks] == [True, False]
    assert "not one of the items" in checks[1].outside[0]
    family = ItemFamily(mean_daily_demand=(1.0, 50.0))
    by_family = LearnedPolicy(
        trained.policy.net,
        trained.policy.head,
        metadata={**metadata, "family": family.model_dump(mode="json")},
    )
    assert [check.in_range for check in check_policy_range(by_family, [known, unknown])] == [
        True,
        True,
    ]


def test_lead_time_distribution_has_the_asked_mean_and_spread() -> None:
    assert lead_time_distribution(3.0, 0.0) == (0.0, 0.0, 0.0, 1.0)
    assert lead_time_distribution(0.0, 0.5) == (1.0,)
    pmf = np.asarray(lead_time_distribution(12.0, 0.4))
    days = np.arange(pmf.size)
    mean = float(pmf @ days)
    spread = float(np.sqrt(pmf @ days**2 - mean**2))
    assert pmf.sum() == pytest.approx(1.0)
    assert mean == pytest.approx(12.0, rel=0.03)
    assert spread / mean == pytest.approx(0.4, rel=0.08)


def test_fine_tuning_starts_from_the_saved_policy(
    trained: trainer_module.TrainingResult, tmp_path: Path
) -> None:
    """FR-LRN-07: the network, its head and its gate come from the file, not the config."""
    source = write_training(trained, tmp_path / "source")[0]
    tuned = train(quick(steps=2, validate_every=2, init=source, head="quantity", hidden=(8,)))
    assert tuned.policy.head == trained.policy.head
    assert tuned.policy.net.hidden == trained.policy.net.hidden
    # Two more steps leave it where the first run ended: well below the classical rule.
    assert tuned.validation["learned"] < 0.98 * tuned.validation["newsvendor"]
    assert tuned.validation["learned"] == pytest.approx(trained.validation["learned"], rel=0.02)
    assert tuned.config.init == source


def test_evaluate_sets_trained_policies_against_the_classical_ones(
    trained: trainer_module.TrainingResult, tmp_path: Path
) -> None:
    """FR-EVA-03, FR-EVA-05: several training runs, and the list of where classical wins."""
    import json

    from typer.testing import CliRunner

    from replenishlab.cli import app

    policy = write_training(trained, tmp_path / "train")[0].as_posix()
    quick_study = [
        "scenarios: 4",
        "horizon_days: 120",
        "tune_scenarios: 2",
        "tune_horizon_days: 120",
        "resamples: 100",
        "stress: false",
        "policies: [capped_base_stock]",
    ]
    config = tmp_path / "evaluate.yaml"
    lines = ["name: learned", "items:", "  suite: lost_sales_testbed", "learned:"]
    lines += [f"  - {policy}", f"  - {policy}", *quick_study]
    config.write_text("\n".join(lines) + "\n", encoding="utf-8")
    out = tmp_path / "run"
    arguments = ["evaluate", "--config", str(config), "--out", str(out)]
    result = CliRunner().invoke(app, arguments)
    assert result.exit_code == 0, result.output
    data = json.loads((out / "evaluation_report.json").read_text(encoding="utf-8"))
    assert data["focus"] == "learned"
    assert data["training_runs"]["runs"] == 2
    assert not data["training_runs"]["enough"]
    assert data["classical_wins"]["items"] == 32
    assert [run["item_days"] > 0 for run in data["budgets"]["training"]] == [True, True]
    markdown = (out / "evaluation_report.md").read_text(encoding="utf-8")
    assert "Reference policy for the comparisons: **Learned policy**" in markdown
    assert "at least 5 training runs" in markdown
    assert "Learned policy, run 2" in markdown

    # On other items than it was trained on, the policy hands every item to the fallback.
    lines = ["items:", "  suite: fixed_cost", "learned:", f"  - {policy}", *quick_study]
    config.write_text("\n".join(lines) + "\n", encoding="utf-8")
    result = CliRunner().invoke(app, arguments)
    assert result.exit_code == 0, result.output
    markdown = (out / "evaluation_report.md").read_text(encoding="utf-8")
    assert "16 of 16 items lie outside what the learned policy was trained on" in markdown

    junk = tmp_path / "junk.pt"
    junk.write_text("no", encoding="utf-8")
    lines = ["items:", "  suite: fixed_cost", f"learned: [{junk.as_posix()}]"]
    config.write_text("\n".join(lines) + "\n", encoding="utf-8")
    refused = CliRunner().invoke(app, arguments)
    assert refused.exit_code == 2
    assert "not a policy file" in refused.output


# --------------------------------------------------------------------------------------
# The train command
# --------------------------------------------------------------------------------------

TINY = """name: tiny
items:
  suite: known_optimum
steps: 6
scenarios_per_item: 4
validate_every: 3
validation_scenarios: 4
validation_days: 100
device: cpu
gradient_check: false
"""


def test_train_command(tmp_path: Path) -> None:
    from typer.testing import CliRunner

    from replenishlab.cli import app

    runner = CliRunner()
    config = tmp_path / "train.yaml"
    config.write_text(TINY, encoding="utf-8")
    out = tmp_path / "run"
    arguments = ["train", "--config", str(config), "--out", str(out), "--steps", "3", "--seed", "2"]
    result = runner.invoke(app, arguments)
    assert result.exit_code == 0, result.output
    assert "Policy tiny: validation cost" in result.output
    assert "against the analytic newsvendor rule" in result.output
    policy = load_policy(out / "policy.pt")
    assert policy.metadata["config"]["steps"] == 3
    assert policy.metadata["config"]["seed"] == 2
    assert len(policy.metadata["trained_items"]) == 18
    assert (out / "training_report.md").is_file()
    assert (out / "training_history.csv").read_text(encoding="utf-8").startswith("step,")

    config.write_text("items:\n  suite: nonsense\n", encoding="utf-8")
    broken = runner.invoke(app, ["train", "--config", str(config), "--out", str(out)])
    assert broken.exit_code == 2
    assert "unknown suite" in broken.output


def test_the_example_config_is_the_measured_run() -> None:
    example = load_train_config(Path("configs") / "train_lost_sales.yaml")
    default = TrainConfig(
        name="lost-sales-testbed",
        items=ItemsConfig(suite="lost_sales_testbed"),
        steps=2000,
        scenarios_per_item=128,
    )
    assert example == default


def test_calibrate_reports_which_items_a_policy_may_serve(
    trained: trainer_module.TrainingResult, tmp_path: Path
) -> None:
    """FR-CAL-07: per item, whether it lies inside what the policy was trained on."""
    import json

    from typer.testing import CliRunner

    from replenishlab.cli import app
    from tests.builders import base_tables, write_tables

    runner = CliRunner()
    data = write_tables(tmp_path / "data", base_tables())
    family = ItemFamily(mean_daily_demand=(0.5, 50.0), shortage_to_holding=(5.0, 5000.0))
    metadata = {**trainer_module.as_metadata(trained), "family": family.model_dump(mode="json")}
    policy_file = tmp_path / "policy.pt"
    save_policy(policy_file, trained.policy, metadata)
    out = tmp_path / "run"
    arguments = ["calibrate", str(data), "--out", str(out), "--policy", str(policy_file)]
    result = runner.invoke(app, arguments)
    # Exit code 1: this hand-made dataset does not pass twin validation. The range
    # report is written all the same.
    assert result.exit_code == 1, result.output
    assert "training range: 1 of 2 items lie inside" in result.output
    report = json.loads((out / "training_range.json").read_text(encoding="utf-8"))
    assert report["in_training_range"] == 1
    by_item = {check["item_id"]: check for check in report["checks"]}
    assert by_item["B"]["in_training_range"]
    # Item A has a minimum order quantity; this policy's family has none.
    assert "minimum order quantity" in by_item["A"]["outside"][0]

    # A policy trained on a fixed list of other items may serve none of these.
    fixed_list = tmp_path / "fixed.pt"
    save_policy(fixed_list, trained.policy, trainer_module.as_metadata(trained))
    result = runner.invoke(app, [*arguments[:-1], str(fixed_list)])
    assert "training range: 0 of 2 items" in result.output
    junk = tmp_path / "junk.pt"
    junk.write_text("no", encoding="utf-8")
    assert runner.invoke(app, [*arguments[:-1], str(junk)]).exit_code == 2


# --------------------------------------------------------------------------------------
# Demand that shifts, and a forecast that follows recent sales (FR-LRN-12)
# --------------------------------------------------------------------------------------


def shifted_streams(profiles: list[ItemProfile], scenarios: int, days: int, seed: int) -> Streams:
    """Streams whose level of demand has left the profiles, each row its own way."""
    rng = np.random.default_rng(seed)
    paths = log_level_paths(rng, len(profiles) * scenarios, days, ShiftConfig(spread=0.5))
    return sample_streams(profiles, scenarios, days, 0, rng, dt.date(2025, 2, 1), np.exp(paths))


def test_the_level_of_demand_wanders_and_comes_back() -> None:
    shift = ShiftConfig(spread=0.4, half_life_days=90)
    paths = log_level_paths(np.random.default_rng(0), 20_000, 271, shift)
    assert paths.shape == (20_000, 271)
    # The same spread on the first day as on the last, and as often above one as below.
    np.testing.assert_allclose(paths.std(axis=0), 0.4, rtol=0.03)
    assert np.median(np.exp(paths)) == pytest.approx(1.0, abs=0.02)
    # After one half-life half of a departure is left, after three an eighth.
    assert np.corrcoef(paths[:, 0], paths[:, 90])[0, 1] == pytest.approx(0.5, abs=0.02)
    assert np.corrcoef(paths[:, 0], paths[:, 270])[0, 1] == pytest.approx(0.125, abs=0.02)
    # A run that continues starts from where it stopped.
    rng = np.random.default_rng(1)
    onwards = log_level_paths(rng, 2000, 90, shift, np.full(2000, 1.0))
    assert onwards[:, 0].mean() == pytest.approx(shift.persistence, abs=0.01)
    assert onwards[:, 89].mean() == pytest.approx(0.5, abs=0.04)
    with pytest.raises(ValueError, match="one value per row"):
        log_level_paths(rng, 5, 10, shift, np.zeros(4))


class ComparingFactors:
    """The newsvendor rule on a following forecast; each day it checks that the factor
    a learned policy computes is the one ``Sensing`` computes."""

    def __init__(self) -> None:
        self.sensing = Sensing(Newsvendor())
        self.history_days = self.sensing.history_days
        self.factors: list[np.ndarray] = []
        self.empty_days = 0

    def reset(self, batch: ItemBatch) -> None:
        self.sensing.reset(batch)
        self.index = ItemTensors.from_batch(batch, CPU, torch.float64).dispersion_index

    def act(self, observation: Observation) -> np.ndarray:
        sold, expected, empty = observation.recent(self.history_days)
        ours = sales_factor(
            torch.as_tensor(sold), torch.as_tensor(expected), torch.as_tensor(empty), self.index
        )
        theirs = self.sensing.factor(observation)
        np.testing.assert_allclose(ours.numpy(), theirs, rtol=1e-12)
        self.factors.append(theirs)
        self.empty_days += int(empty.sum())
        return self.sensing.act(observation)


def test_a_learned_policy_reads_the_factor_of_the_following_forecast() -> None:
    """One rule, written for arrays and for tensors: section 11 of the policies specification."""
    wholesale = ItemProfile(
        "wholesale",
        BulkDemand(NegativeBinomialDemand(6.0, 2.0), 0.03, (80.0, 150.0)),
        (0.0, 0.0, 1.0),
        holding_cost=0.1,
        shortage_cost=2.0,
    )
    profiles = [*mixed_items(), wholesale]
    streams = shifted_streams(profiles, 8, 200, seed=7)
    controller = ComparingFactors()
    simulate(ItemBatch.from_profiles(profiles, 8), streams, controller)
    factors = np.concatenate(controller.factors)
    # The comparison met every case: moved up, moved down, left alone, empty shelves.
    assert (factors == 1.0).mean() > 0.1
    assert (factors > 1.25).mean() > 0.05
    assert (factors < 0.8).mean() > 0.05
    assert controller.empty_days > 100


@pytest.mark.parametrize("head_name", HEADS)
def test_a_following_policy_costs_the_same_in_both_simulators(head_name: str) -> None:
    """What training simulates is what evaluation simulates, the following forecast included."""
    profiles = [*mixed_items(), *fixed_cost_suite()[:2]]
    head = HeadConfig(head_name, gate=True)  # type: ignore[arg-type]
    net = perturbed(head)
    streams = shifted_streams(profiles, 6, 150, seed=11)
    batch = ItemBatch.from_profiles(profiles, 6)
    reference = simulate(batch, streams, LearnedPolicy(net, head, follow=True))
    with torch.no_grad():
        ours = rollout(
            net,
            head,
            batch,
            streams,
            device=CPU,
            dtype=torch.float64,
            settings=RolloutSettings(training=False, follow=True),
        )
    np.testing.assert_allclose(ours.cost.numpy(), reference.cost_per_day, rtol=1e-10)
    # And it is not the policy that reads the forecast as given.
    plain = simulate(batch, streams, LearnedPolicy(net, head))
    assert not np.allclose(plain.cost_per_day, reference.cost_per_day, rtol=1e-3)


def test_a_following_rollout_can_continue_where_another_stopped() -> None:
    """At the join the recent sales are still compared with what was expected of the days
    before it, so two rollouts of 40 days cost what one of 80 costs."""
    profiles = mixed_items()
    head = HeadConfig("capped")
    net = perturbed(head, seed=3)
    whole = shifted_streams(profiles, 4, 80, seed=5)
    batch = ItemBatch.from_profiles(profiles, 4)

    def part(first: int, last: int) -> Streams:
        return Streams(
            demand=whole.demand[:, first:last],
            lead_time=whole.lead_time[:, first:last],
            start_date=whole.start_date + dt.timedelta(days=first),
            warmup_days=0,
            n_items=whole.n_items,
            n_scenarios=whole.n_scenarios,
            initial=whole.initial,
        )

    settings = RolloutSettings(training=False, follow=True)
    arguments = {"device": CPU, "dtype": torch.float64, "settings": settings}
    with torch.no_grad():
        full = rollout(net, head, batch, whole, **arguments)
        first = rollout(net, head, batch, part(0, 40), **arguments)
        second = rollout(net, head, batch, part(40, 80), start=first.state, **arguments)
    np.testing.assert_allclose(
        (first.cost + second.cost).numpy() / 2, full.cost.numpy(), rtol=1e-10
    )


def selling_twice_the_expected() -> tuple[ItemBatch, Observation]:
    """An item that sold ten a day for four weeks where five were expected, shelf empty."""
    batch = ItemBatch.from_profiles([instance("poisson", 9, 2)], 1)
    sales = np.full((1, 28), 10.0)
    return batch, snapshot_observation(batch, dt.date(2026, 12, 10), on_hand=[0.0], sales=sales)


def test_the_order_cap_of_a_following_policy_rises_with_the_forecast() -> None:
    batch, observation = selling_twice_the_expected()
    head = HeadConfig("capped")
    net = PolicyNet(N_FEATURES, head.n_outputs).double()
    plain, following = LearnedPolicy(net, head), LearnedPolicy(net, head, follow=True)
    plain.reset(batch)
    following.reset(batch)
    factor = (280.0 + 4.0) / (140.0 + 4.0)  # section 11: sold and expected, each plus the prior
    assert plain.forecast_factor(observation)[0] == 1.0
    assert following.forecast_factor(observation)[0] == pytest.approx(factor)
    # With nothing on hand the cap decides the order. Fixed at the fitted level it would
    # be below what the item now sells in a day.
    cap = review_demand(batch.profiles[0])
    assert plain.act(observation)[0] == pytest.approx(cap)
    assert cap < 10.0 < factor * cap
    assert following.act(observation)[0] == pytest.approx(factor * cap)
    # It applies the correction itself: a second one on top is refused.
    assert isinstance(Sensing(plain), Sensing)
    with pytest.raises(ValueError, match="already follows recent sales"):
        Sensing(following)


def test_the_explanation_of_a_following_policy_shows_the_forecast_it_used() -> None:
    batch, observation = selling_twice_the_expected()
    head = HeadConfig("capped")
    following = LearnedPolicy(PolicyNet(N_FEATURES, head.n_outputs).double(), head, follow=True)
    following.reset(batch)
    told = explain(following, observation)[0]
    assert told.forecast_factor == pytest.approx(284.0 / 144.0)
    assert "Expected demand follows recent sales: 1.97 times the fitted forecast" in told.text
    # Behind a fallback, each item shows the factor of the policy that serves it.
    for use_fallback, expected in ((False, 284.0 / 144.0), (True, 1.0)):
        guarded = Fallback(following, Newsvendor(), [use_fallback])
        guarded.reset(batch)
        assert explain(guarded, observation)[0].forecast_factor == pytest.approx(expected)


@pytest.fixture(scope="module")
def shifted() -> trainer_module.TrainingResult:
    return train(quick(steps=120, shift=ShiftConfig(), follow=True))


def test_training_on_demand_that_shifts(
    shifted: trainer_module.TrainingResult, trained: trainer_module.TrainingResult
) -> None:
    validation = shifted.validation
    assert shifted.policy.follow
    assert not trained.policy.follow
    assert "following_newsvendor" not in trained.validation
    # The validation scenarios drift too. On them following recent sales pays, and a
    # short training on top of it pays again.
    assert validation["following_newsvendor"] < 0.95 * validation["newsvendor"]
    assert validation["learned"] < 0.98 * validation["following_newsvendor"]
    assert validation["relative_to_newsvendor"] == pytest.approx(
        validation["learned"] / validation["newsvendor"]
    )
    assert as_metadata(shifted)["follow"] is True
    assert as_metadata(shifted)["config"]["shift"] == {"spread": 0.4, "half_life_days": 90.0}


def test_training_on_demand_that_shifts_is_reproducible() -> None:
    settings = quick(steps=6, shift=ShiftConfig(spread=0.3), follow=True)
    first, second = train(settings), train(settings)
    for ours, theirs in zip(
        first.policy.net.parameters(), second.policy.net.parameters(), strict=True
    ):
        assert torch.equal(ours, theirs)
    assert first.validation == second.validation


@pytest.mark.parametrize(
    "changes",
    [
        {"shift": ShiftConfig()},
        {"follow": True},
        {"shift": ShiftConfig(), "follow": True, "head": "min_max"},
        {"shift": ShiftConfig(), "follow": True, "items": ItemsConfig(suite="fixed_cost")},
    ],
)
def test_shift_and_follow_are_two_switches(changes: dict[str, object]) -> None:
    result = train(quick(steps=4, validate_every=4, **changes))
    assert np.isfinite(result.validation["learned"])
    assert result.policy.follow == bool(changes.get("follow", False))
    assert ("following_newsvendor" in result.validation) == ("shift" in changes)


def test_shifts_reach_a_randomized_family_too() -> None:
    family = ItemFamily(mean_daily_demand=(1.0, 50.0), lead_time_mean=(1.0, 6.0))
    config = quick(
        items=ItemsConfig(family=family, per_step=12),
        steps=5,
        refresh_every=2,
        validate_every=5,
        validation_items=10,
        scenarios_per_item=4,
        shift=ShiftConfig(),
        follow=True,
    )
    assert np.isfinite(train(config).validation["learned"])


def test_shift_and_follow_are_read_from_the_config(tmp_path: Path) -> None:
    assert quick().shift is None
    assert not quick().follow
    path = tmp_path / "train.yaml"
    text = "items:\n  suite: known_optimum\nshift:\n  spread: 0.3\n  half_life_days: 60\n"
    path.write_text(text + "follow: true\n", encoding="utf-8")
    config = load_train_config(path)
    assert config.shift == ShiftConfig(spread=0.3, half_life_days=60.0)
    assert config.follow
    path.write_text("items:\n  suite: known_optimum\nshift:\n  spread: 0\n", encoding="utf-8")
    with pytest.raises(ConfigError, match="spread"):
        load_train_config(path)
    path.write_text("items:\n  suite: known_optimum\nshift:\n  speed: 2\n", encoding="utf-8")
    with pytest.raises(ConfigError, match="speed"):
        load_train_config(path)


def test_a_policy_file_says_whether_the_policy_follows(
    shifted: trainer_module.TrainingResult, trained: trainer_module.TrainingResult, tmp_path: Path
) -> None:
    paths = write_training(shifted, tmp_path / "run")
    again = load_policy(paths[0])
    assert again.follow
    assert again.metadata["follow"] is True
    profiles = lost_sales_testbed()[:4]
    streams = shifted_streams(profiles, 4, 100, seed=3)
    batch = ItemBatch.from_profiles(profiles, 4)
    np.testing.assert_array_equal(
        simulate(batch, streams, again).cost, simulate(batch, streams, shifted.policy).cost
    )
    report = paths[1].read_text(encoding="utf-8")
    assert "Demand shifts in training" in report
    assert "reads a forecast that follows recent sales" in report
    assert "Analytic newsvendor rule on a forecast that follows recent sales" in report
    # A policy trained the plain way says nothing of the kind, and loads as it always did.
    plain = write_training(trained, tmp_path / "plain")
    assert not load_policy(plain[0]).follow
    assert "follows recent sales" not in plain[1].read_text(encoding="utf-8")
    # So does a file written before policies could follow.
    content = torch.load(plain[0], weights_only=True)
    del content["follow"]
    older = tmp_path / "older.pt"
    torch.save(content, older)
    assert not load_policy(older).follow


def test_fine_tuning_a_following_policy_keeps_it_following(
    shifted: trainer_module.TrainingResult, trained: trainer_module.TrainingResult, tmp_path: Path
) -> None:
    source = write_training(shifted, tmp_path / "source")[0]
    assert train(quick(steps=2, validate_every=2, init=source)).policy.follow
    # And a plain one starts following when the config asks for it.
    plain = write_training(trained, tmp_path / "plain")[0]
    assert not train(quick(steps=2, validate_every=2, init=plain)).policy.follow
    assert train(quick(steps=2, validate_every=2, init=plain, follow=True)).policy.follow


def test_the_server_explains_a_following_policy(
    shifted: trainer_module.TrainingResult, tmp_path: Path
) -> None:
    from replenishlab.calibrate import save_profiles
    from replenishlab.serve import ItemState, Recommender, ServingSettings
    from replenishlab.serve.recommender import PROFILES_FILE

    items = lost_sales_testbed()[:2]
    save_profiles(tmp_path / PROFILES_FILE, items, dataset="test")
    policy = write_training(shifted, tmp_path / "run")[0]
    settings = ServingSettings(tune_scenarios=2, tune_days=120)
    recommender = Recommender.from_folder(tmp_path, policy=policy, settings=settings)
    name, usual = items[0].item_id, items[0].mean_daily_demand

    def answer(sales: float) -> tuple[float, str]:
        state = ItemState(
            item_id=name, as_of=dt.date(2026, 12, 10), on_hand=0.0, recent_sales=[sales] * 28
        )
        told = recommender.recommend([state])[0]
        assert told.source == "learned"
        assert told.recommended_qty is not None
        return told.recommended_qty, told.explanation

    steady, sentence = answer(usual)
    assert "follows recent sales" not in sentence
    more, sentence = answer(3 * usual)
    assert "follows recent sales" in sentence
    assert more > steady
