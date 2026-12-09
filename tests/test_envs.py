"""The Gymnasium environments and the trial-and-error agents on them.

Simulator specification, section 9; requirements FR-LRN-04 and FR-LRN-05.
Skipped where Gymnasium, PyTorch or Stable-Baselines3 is not installed.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from replenishlab.evaluate.suites import fixed_cost_suite, instance, lost_sales_testbed
from replenishlab.policies import Newsvendor
from replenishlab.sim import ItemBatch, ScenarioSet, Simulation, simulate

gym = pytest.importorskip("gymnasium")
pytest.importorskip("torch")

from gymnasium.utils.env_checker import check_env  # noqa: E402

from replenishlab.envs import (  # noqa: E402
    ACTION_SCALE,
    ReplenishmentEnv,
    ReplenishmentVectorEnv,
    action_to_outputs,
)
from replenishlab.learn import N_FEATURES, HeadConfig, LearnedPolicy, PolicyNet  # noqa: E402

ITEMS = lost_sales_testbed()


def test_environment_passes_the_gymnasium_checker() -> None:
    """Milestone M4 acceptance."""
    check_env(ReplenishmentEnv(ITEMS, horizon_days=40), skip_render_check=True)
    gated = ReplenishmentEnv(
        fixed_cost_suite(), head=HeadConfig("capped", gate=True), horizon_days=40
    )
    check_env(gated, skip_render_check=True)


def test_spaces_follow_the_action_head() -> None:
    env = ReplenishmentEnv(ITEMS)
    assert env.observation_space.shape == (N_FEATURES,)
    assert env.action_space.shape == (2,)
    assert isinstance(env.action_space, gym.spaces.Box)
    assert float(env.action_space.low.min()) == -1.0
    assert ReplenishmentEnv(ITEMS, head=HeadConfig("quantity")).action_space.shape == (1,)
    assert ReplenishmentEnv(ITEMS, head=HeadConfig("capped", gate=True)).action_space.shape == (3,)
    outputs = action_to_outputs(np.array([0.5, -2.0]))
    assert outputs.tolist() == [[0.5 * ACTION_SCALE, -ACTION_SCALE]]  # clipped to [-1, 1] first


def test_an_episode_is_cut_at_its_horizon_and_never_terminates() -> None:
    env = ReplenishmentEnv(ITEMS, horizon_days=50)
    observation, info = env.reset(seed=3)
    assert info["item_id"] in {item.item_id for item in ITEMS}
    assert observation.dtype == np.float32
    steps, truncated, total_reward, total_cost = 0, False, 0.0, 0.0
    while not truncated:
        observation, reward, terminated, truncated, info = env.step(np.zeros(2, dtype=np.float32))
        assert not terminated
        assert reward <= 0
        steps += 1
        total_reward += reward
        total_cost += info["cost"]
    assert steps == 50  # daily review: one step a day
    # The reward is minus the cost, in units of h x sigma over the protection interval.
    item = next(item for item in ITEMS if item.item_id == env._episodes.chosen[0].item_id)
    scale = item.holding_cost * item.protection_interval_std
    assert total_reward == pytest.approx(-total_cost / scale)


def test_one_step_is_one_review_period() -> None:
    weekly = [instance("poisson", 9, 2, review_period_days=7)]
    env = ReplenishmentEnv(weekly, horizon_days=70)
    env.reset(seed=0)
    steps, truncated = 0, False
    while not truncated:
        _, _, _, truncated, _ = env.step(env.action_space.sample())
        steps += 1
    assert steps == 10


def test_same_seed_same_episode() -> None:
    env = ReplenishmentEnv(ITEMS, horizon_days=30)
    action = np.array([0.2, -0.1], dtype=np.float32)

    def play(seed: int) -> tuple[np.ndarray, float]:
        first, _ = env.reset(seed=seed)
        rewards = [env.step(action)[1] for _ in range(10)]
        return first, float(np.sum(rewards))

    one, again, other = play(11), play(11), play(12)
    np.testing.assert_array_equal(one[0], again[0])
    assert one[1] == again[1]
    assert one[1] != other[1]


def test_a_zero_action_is_the_untrained_policy() -> None:
    """The environment and the simulator agree: acting with zeros in the environment
    costs what the untrained network costs on the same demand and lead times."""
    item = instance("geometric", 9, 3)
    env = ReplenishmentEnv([item], horizon_days=120)
    env.reset(seed=5)
    run = env._episodes.run
    streams, start = run.streams, run.state()
    cost, truncated = 0.0, False
    while not truncated:
        _, _, _, truncated, info = env.step(np.zeros(2, dtype=np.float32))
        cost += info["cost"]
    policy = LearnedPolicy(PolicyNet(N_FEATURES, 2).double(), HeadConfig("capped"))
    reference = Simulation(ItemBatch.from_profiles([item]), streams, history_days=28, start=start)
    policy.reset(reference.batch)
    expected = 0.0
    for _ in range(120):
        reference.begin_day()
        reference.advance(policy.act(reference.observation()))
        expected += float(reference.cost_today[0])
    assert cost == pytest.approx(expected)


def test_vector_environment_steps_many_rows_and_resets_on_the_next_step() -> None:
    env = ReplenishmentVectorEnv(ITEMS, 16, horizon_days=20)
    assert env.metadata["autoreset_mode"] == gym.vector.AutoresetMode.NEXT_STEP
    assert env.observation_space.shape == (16, N_FEATURES)
    assert env.action_space.shape == (16, 2)
    observation, _ = env.reset(seed=1)
    assert observation.shape == (16, N_FEATURES)
    seen = [observation]
    for step in range(1, 21):
        observation, reward, terminated, truncated, info = env.step(env.action_space.sample())
        assert reward.shape == (16,)
        assert not terminated.any()
        assert truncated.all() == (step == 20)
        assert info["cost"].shape == (16,)
        assert all(observation is not earlier for earlier in seen)  # a fresh array every step
        seen.append(observation)
    # The step after the horizon starts new episodes and ignores the actions.
    observation, reward, _, truncated, info = env.step(env.action_space.sample())
    assert not truncated.any()
    assert (reward == 0).all()
    assert info == {}
    _, reward, _, _, _ = env.step(env.action_space.sample())
    assert (reward < 0).any()


def test_vector_environment_needs_one_review_period() -> None:
    mixed = [instance("poisson", 9, 2), instance("poisson", 9, 2, review_period_days=7)]
    with pytest.raises(ValueError, match="one review period"):
        ReplenishmentVectorEnv(mixed, 4)
    ReplenishmentEnv(mixed)  # one row at a time, any mix is fine
    with pytest.raises(ValueError, match="at least one item"):
        ReplenishmentEnv([])


def test_simulation_can_be_advanced_day_by_day() -> None:
    """The steppable form behind the environment gives exactly what ``simulate`` gives."""
    profiles = ITEMS[:6]
    streams = ScenarioSet("tune", seed=2, n_scenarios=5, horizon_days=90).sample(profiles)
    batch = ItemBatch.from_profiles(profiles, 5)
    policy = Newsvendor()
    whole = simulate(batch, streams, policy, record=True)

    run = Simulation(batch, streams, record=True)
    policy.reset(batch)
    costs = []
    while not run.done:
        observation = run.observe()
        assert observation.received is not None
        run.advance(policy.act(observation))
        costs.append(run.cost_today.copy())
    result = run.result()
    np.testing.assert_array_equal(result.cost, whole.cost)
    np.testing.assert_array_equal(result.records["on_hand"], whole.records["on_hand"])
    np.testing.assert_array_equal(np.stack(costs, axis=1), whole.records["cost"])
    np.testing.assert_array_equal(run.state().on_hand, whole.final_state.on_hand)


# --------------------------------------------------------------------------------------
# Agents
# --------------------------------------------------------------------------------------


def test_agents_train_act_in_the_simulator_and_load_back(tmp_path: Path) -> None:
    pytest.importorskip("stable_baselines3")
    from replenishlab.learn.agents import (
        AgentConfig,
        load_agent,
        save_agent,
        td3_configurations,
        train_agent,
        tune_agent,
        validation_cost,
    )

    profiles = [instance("poisson", 9, 2)]
    scenarios = ScenarioSet("tune", seed=1, n_scenarios=4, horizon_days=100)
    for algorithm, head in (("td3", "capped"), ("ppo", "quantity")):
        config = AgentConfig(
            algorithm=algorithm,
            head=head,
            total_steps=400,
            n_envs=2,
            horizon_days=60,
            learning_starts=100,
            n_steps=64,
            batch_size=32,
        )
        result = train_agent(config, profiles)
        cost = validation_cost(result.policy, profiles, scenarios)
        assert np.isfinite(cost)
        assert cost > 0
        save_agent(tmp_path / algorithm, result)
        again = load_agent(tmp_path / algorithm)
        assert again.head == result.policy.head
        assert validation_cost(again, profiles, scenarios) == pytest.approx(cost)
    with pytest.raises(FileNotFoundError, match="without its metadata"):
        load_agent(tmp_path / "nowhere")

    base = AgentConfig(total_steps=300, n_envs=2, horizon_days=40, learning_starts=50)
    configurations = td3_configurations(base)
    assert len(configurations) >= 10  # the tuning budget the specification asks for
    assert len({config.model_dump_json() for config in configurations}) == len(configurations)
    ranked = tune_agent(configurations[:2], profiles, scenarios)
    assert len(ranked) == 2
    assert ranked[0][1] <= ranked[1][1]
    with pytest.raises(ValueError, match="never on the test set"):
        tune_agent(configurations[:1], profiles, ScenarioSet("test", seed=1, n_scenarios=2))
