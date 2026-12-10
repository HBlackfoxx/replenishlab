"""The InventoryBench adapter: its game, its score, and our policies as players (FR-EVA-08).

The benchmark itself is not needed: the tests write small instances in its
file layout.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pytest

from replenishlab.evaluate.inventorybench import (
    BenchmarkError,
    Game,
    Instance,
    Recalibrated,
    _Supply,
    load_instances,
    play,
    read_orders,
    score_orders,
    summary,
    write_submission,
)


def write_instance(
    root: Path,
    path: str,
    demand: list[float],
    lead_time: Sequence[object],
    *,
    history: tuple[float, ...] = (10, 12, 9, 11, 8),
    profit: float = 4.0,
    holding: float = 1.0,
    item: str = "chips(Regular)",
) -> None:
    folder = root / path
    folder.mkdir(parents=True)
    train = [f"exact_dates_{item},demand_{item}"]
    train += [f"Period_{number},{value:g}" for number, value in enumerate(history, start=1)]
    (folder / "train.csv").write_text("\n".join(train) + "\n", encoding="utf-8")
    header = ",".join(f"{name}_{item}" for name in ("exact_dates", "demand", "lead_time"))
    test = [f"{header},profit_{item},holding_cost_{item}"]
    test += [
        f"Period_{number},{value:g},{lead},{profit:g},{holding:g}"
        for number, (value, lead) in enumerate(zip(demand, lead_time, strict=True), start=1)
    ]
    (folder / "test.csv").write_text("\n".join(test) + "\n", encoding="utf-8")


def instance(
    demand: list[float],
    lead_time: list[float],
    *,
    promised: int = 0,
    profit: float = 2.0,
    holding: float = 1.0,
    history: tuple[float, ...] = (10, 12, 9, 11, 8),
    path: str = "synthetic_trajectory/lead_time_0/a",
) -> Instance:
    periods = len(demand)
    return Instance(
        path=path,
        batch="/".join(path.split("/")[:2]),
        item_id="x",
        promised_lead_time=promised,
        history=np.asarray(history, dtype=np.float64),
        dates=tuple(f"Period_{number + 1}" for number in range(periods)),
        demand=np.asarray(demand, dtype=np.float64),
        lead_time=np.asarray(lead_time, dtype=np.float64),
        profit=np.full(periods, profit),
        holding_cost=np.full(periods, holding),
    )


@pytest.fixture
def benchmark(tmp_path: Path) -> Path:
    rng = np.random.default_rng(0)
    steady = [float(value) for value in rng.poisson(10, 30)]
    write_instance(tmp_path, "synthetic_trajectory/lead_time_0/p01/v1/r1", steady, [0] * 30)
    write_instance(tmp_path, "synthetic_trajectory/lead_time_4/p01/v1/r1", steady, [4] * 30)
    leads = [str(value) for value in rng.choice(["1", "2", "3", "inf"], 30)]
    write_instance(tmp_path, "synthetic_trajectory/lead_time_stochastic/p01/v1/r1", steady, leads)
    write_instance(
        tmp_path, "real_trajectory/lead_time_0/108775044", steady[:27], [0] * 27, item="108775044"
    )
    return tmp_path


def test_instances_are_read_with_their_promised_lead_time(benchmark: Path) -> None:
    instances = load_instances(benchmark)
    assert [item.path for item in instances] == [
        "real_trajectory/lead_time_0/108775044",
        "synthetic_trajectory/lead_time_0/p01/v1/r1",
        "synthetic_trajectory/lead_time_4/p01/v1/r1",
        "synthetic_trajectory/lead_time_stochastic/p01/v1/r1",
    ]
    assert [item.promised_lead_time for item in instances] == [0, 0, 4, 2]
    assert [item.n_periods for item in instances] == [27, 30, 30, 30]
    assert instances[0].item_id == "108775044"
    assert list(instances[1].history) == [10, 12, 9, 11, 8]
    random = instances[3].lead_time
    assert np.isinf(random).any()
    assert set(random[np.isfinite(random)]) <= {1.0, 2.0, 3.0}
    only = load_instances(benchmark, ["synthetic_trajectory/lead_time_4"])
    assert [item.batch for item in only] == ["synthetic_trajectory/lead_time_4"]
    with pytest.raises(BenchmarkError, match="unknown batch"):
        load_instances(benchmark, ["nowhere"])
    with pytest.raises(BenchmarkError, match="no instance found"):
        load_instances(benchmark / "real_trajectory" / "lead_time_0" / "108775044")


def test_the_game_follows_the_benchmark_rules() -> None:
    # Lead time zero: an order arrives before the demand of its own period.
    scores = score_orders([instance([5, 5, 5], [0, 0, 0])], [[5, 10, 0]])
    row = scores.iloc[0]
    # Sold 5 each period (profit 2 each); 5 left over after the second period (holding 1).
    assert row["reward"] == pytest.approx(2 * 15 - 5)
    assert row["perfect_foresight"] == pytest.approx(30)
    assert row["normalized_reward"] == pytest.approx(25 / 30)
    assert row["service_level"] == pytest.approx(1.0)

    # Lead time two: nothing can be sold in the first two periods.
    late = score_orders([instance([5, 5, 5, 5], [2, 2, 2, 2], promised=4)], [[5, 5, 0, 0]])
    assert late.iloc[0]["service_level"] == pytest.approx(0.5)
    assert late.iloc[0]["reward"] == pytest.approx(2 * 10)

    # Ordering far too much costs more than it earns: the score stops at zero.
    flooded = score_orders([instance([1, 1, 1], [0, 0, 0])], [[100, 0, 0]])
    assert flooded.iloc[0]["reward"] < 0
    assert flooded.iloc[0]["normalized_reward"] == 0.0
    with pytest.raises(BenchmarkError, match="2 orders for 3 periods"):
        score_orders([instance([1, 1, 1], [0, 0, 0])], [[1, 1]])


def test_orders_are_cut_to_whole_units_and_lost_orders_never_show() -> None:
    game = Game([instance([4, 4, 4, 4], [1, np.inf, 1, 1], promised=2)])
    game.step([7.9])
    first = game.view()
    assert game.orders[0, 0] == 7
    assert first.in_transit[0] == 7
    assert first.previous_order[0] == 7
    game.step([-3.0])  # refused: nothing is ordered, and this period's order would be lost
    assert game.orders[0, 1] == 0
    game.step([6.0])
    view = game.view()
    assert view.previous_arrivals[0] == 0  # the order of period 2 was nothing
    assert view.on_hand[0] == 0  # 7 arrived in period 2, sold 4 then 3
    assert view.in_transit[0] == 6

    lost = Game([instance([4, 4, 4], [np.inf, 1, 1], promised=2)])
    lost.step([9.0])
    assert lost.view().in_transit[0] == 0  # never on its way
    assert lost.view().previous_order[0] == 9


def test_instances_of_different_lengths_play_side_by_side() -> None:
    short = instance([5, 5], [0, 0], path="real_trajectory/lead_time_0/a")
    long = instance([5, 5, 5, 5], [0, 0, 0, 0], path="synthetic_trajectory/lead_time_0/b")
    together = score_orders([short, long], [[5, 9], [5, 5, 5, 5]])
    alone = score_orders([short], [[5, 9]])
    assert together.iloc[0]["reward"] == pytest.approx(alone.iloc[0]["reward"])
    # The four units left over in the short game cost one period of holding, not three.
    assert together.iloc[0]["reward"] == pytest.approx(2 * 10 - 4)
    assert together.iloc[1]["normalized_reward"] == pytest.approx(1.0)
    report = summary(together)
    assert report["total_instances"] == 2
    assert set(report["batches"]) == {
        "real_trajectory/lead_time_0",
        "synthetic_trajectory/lead_time_0",
    }
    assert report["overall_score"] == pytest.approx(together["normalized_reward"].mean())


def test_supply_is_learned_from_arrivals_alone() -> None:
    supply = _Supply(promised=2)
    assert supply.lead_time_pmf() == (0.0, 0.0, 1.0)
    # Period 0: order 10, nothing arrives, 10 on its way. Period 1: order 8 is lost.
    supply.observe(1, order=10, arrived=0, in_transit=10)
    supply.observe(2, order=8, arrived=0, in_transit=10)
    assert (supply.placed, supply.lost) == (2, 1)
    # Period 2: order 5; the 10 of period 0 arrives (two periods), 5 on its way.
    supply.observe(3, order=5, arrived=10, in_transit=5)
    # Period 3: no order; the 5 of period 2 arrives after one period.
    supply.observe(4, order=0, arrived=5, in_transit=0)
    assert supply.lead_counts == {2: 1.0, 1: 1.0}
    assert supply.open_orders == []
    # Two observed lead times, and the promised one with the weight of two orders.
    assert supply.lead_time_pmf() == pytest.approx((0.0, 0.25, 0.75))

    # An order with lead time zero is matched in its own period.
    instant = _Supply(promised=0)
    instant.observe(1, order=6, arrived=6, in_transit=0)
    assert instant.lead_counts == {0: 1.0}
    assert instant.lost == 0
    assert instant.lead_time_pmf() == (1.0,)


def test_a_policy_of_the_framework_plays_and_the_play_repeats(benchmark: Path) -> None:
    instances = load_instances(benchmark)
    game = play(instances, Recalibrated("newsvendor"))
    scores = game.scores().set_index("path")["normalized_reward"]
    assert scores["synthetic_trajectory/lead_time_0/p01/v1/r1"] > 0.8
    # Four periods pass before the first delivery, and a quarter of the orders are lost.
    assert 0.3 < scores["synthetic_trajectory/lead_time_4/p01/v1/r1"] < 0.85
    assert 0.3 < scores["synthetic_trajectory/lead_time_stochastic/p01/v1/r1"] < 0.85
    assert (game.orders == np.trunc(game.orders)).all()
    again = play(instances, Recalibrated("newsvendor"))
    assert np.array_equal(game.orders, again.orders)


def test_refitting_follows_a_demand_that_shifts() -> None:
    rng = np.random.default_rng(1)
    demand = [float(value) for value in np.concatenate([rng.poisson(10, 20), rng.poisson(40, 20)])]
    shifting = [instance(demand, [0.0] * 40, profit=4.0)]
    recent = play(shifting, Recalibrated("newsvendor", window=5)).scores()
    everything = play(shifting, Recalibrated("newsvendor", window=1000)).scores()
    assert recent.iloc[0]["normalized_reward"] > everything.iloc[0]["normalized_reward"] + 0.05


def test_a_tuned_policy_plays_too() -> None:
    rng = np.random.default_rng(2)
    games = [
        instance(
            [float(v) for v in rng.poisson(8, 8)], [1.0] * 8, promised=2, profit=4.0, path=path
        )
        for path in ("synthetic_trajectory/lead_time_4/a", "synthetic_trajectory/lead_time_4/b")
    ]
    player = Recalibrated("base_stock", tune_scenarios=2, tune_days=60)
    scores = play(games, player).scores()
    assert (scores["normalized_reward"] > 0.3).all()
    assert player.tuning_item_days > 0
    with pytest.raises(ValueError, match="unknown policy"):
        Recalibrated("magic")
    with pytest.raises(ValueError, match="window"):
        Recalibrated("newsvendor", window=1)


def test_a_submission_can_be_scored_again_from_its_files(benchmark: Path, tmp_path: Path) -> None:
    instances = load_instances(benchmark)
    game = play(instances, Recalibrated("newsvendor"))
    out = tmp_path / "submission"
    path = write_submission(out, game)
    written = json.loads(path.read_text(encoding="utf-8"))
    assert written["total_instances"] == 4
    assert set(written["batches"]) == {item.batch for item in instances}
    first = (out / "results" / instances[0].path / "results.csv").read_text(encoding="utf-8")
    assert first.splitlines()[0] == "period,order_quantity"
    assert len(first.splitlines()) == 1 + instances[0].n_periods
    again = summary(score_orders(instances, read_orders(out / "results", instances)))
    assert again == written
    with pytest.raises(BenchmarkError, match="missing"):
        read_orders(tmp_path / "nothing", instances)
