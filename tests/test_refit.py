"""Refitting during a replay: profiles and policies change, the run goes on.

Requirement FR-EVA-09; evaluation protocol, section 7.
"""

from __future__ import annotations

import dataclasses
import datetime as dt
from collections.abc import Sequence

import numpy as np
import numpy.typing as npt
import pytest

from replenishlab.evaluate import PolicyFactory, Refit, StudyConfig, backtest, run_study
from replenishlab.evaluate.harness import stages
from replenishlab.evaluate.study import FALLBACK, SENSING, retune
from replenishlab.policies import BaseStock, Fallback, Newsvendor, Policy, Sensing
from replenishlab.policies.sensing import WINDOW_DAYS
from replenishlab.sim import (
    ItemBatch,
    ItemProfile,
    NegativeBinomialDemand,
    Observation,
    SimState,
    Simulation,
    Streams,
    constant_lead_time,
    replay_streams,
    simulate,
)

START = dt.date(2025, 1, 1)
DAYS = 40
REFIT_DAY = 20


def item(mean: float = 3.0, name: str = "A") -> ItemProfile:
    return ItemProfile(name, NegativeBinomialDemand(mean), constant_lead_time(2), 1.0, 10.0)


def recorded(sales: float, items: int = 1, days: int = DAYS) -> Streams:
    return replay_streams(np.full((items, days), sales), np.full((items, days), 2), START)


def stocked(on_hand: float, items: int = 1) -> SimState:
    return SimState(np.full(items, on_hand), np.zeros(items), np.zeros((items, 3)))


class Watching:
    """Orders three units a day and notes what it is shown."""

    history_days = WINDOW_DAYS

    def __init__(self) -> None:
        self.days: list[int] = []
        self.forecast: list[float] = []
        self.on_hand: list[float] = []
        self.expected: list[npt.NDArray[np.float64]] = []

    def reset(self, batch: ItemBatch) -> None:
        self.batch = batch

    def act(self, observation: Observation) -> npt.NDArray[np.float64]:
        self.days.append(observation.day)
        self.forecast.append(float(observation.mu_pi[0]))
        self.on_hand.append(float(observation.on_hand[0]))
        self.expected.append(observation.recent(WINDOW_DAYS)[1][0].copy())
        return np.full(len(observation.on_hand), 3.0)


# --------------------------------------------------------------------------- the simulator


def test_a_refit_changes_what_is_known_and_nothing_that_happened() -> None:
    old, new = ItemBatch.from_profiles([item(3.0)]), ItemBatch.from_profiles([item(6.0)])
    streams, start = recorded(3.0), stocked(20.0)
    alone = Watching()
    plain = simulate(old, streams, alone, start=start, record=True)
    first, second = Watching(), Watching()
    refitted = simulate(
        old, streams, first, start=start, record=True, refits={REFIT_DAY: (new, second)}
    )
    # The second controller takes over on the day of the refit, with the new profiles.
    assert first.days == list(range(REFIT_DAY))
    assert second.days == list(range(REFIT_DAY, DAYS))
    assert second.batch is new
    assert first.forecast[-1] == pytest.approx(item(3.0).protection_interval_mean)
    assert second.forecast[0] == pytest.approx(item(6.0).protection_interval_mean)
    # Both order the same, so stock and cost are those of the run without a refit.
    assert second.on_hand[0] == alone.on_hand[REFIT_DAY]
    assert np.array_equal(refitted.records["on_hand"], plain.records["on_hand"])
    assert refitted.cost_per_day == pytest.approx(plain.cost_per_day)
    # What was expected of the days already past is now what the new profiles expect.
    assert first.expected[-1].tolist() == [3.0] * (REFIT_DAY - 1)
    assert second.expected[0].tolist() == [6.0] * REFIT_DAY
    assert second.expected[-1].tolist() == [6.0] * WINDOW_DAYS


def test_refits_outside_the_run_or_for_other_rows_are_refused() -> None:
    old, new = ItemBatch.from_profiles([item()]), ItemBatch.from_profiles([item(6.0)])
    for day in (0, DAYS):
        with pytest.raises(ValueError, match="outside 1 to 39"):
            simulate(old, recorded(3.0), Watching(), refits={day: (new, Watching())})
    two = ItemBatch.from_profiles([item(), item(name="B")])
    with pytest.raises(ValueError, match="2 rows"):
        simulate(old, recorded(3.0), Watching(), refits={5: (two, Watching())})
    run = Simulation(old, recorded(3.0), start=stocked(20.0))
    run.observe()
    with pytest.raises(RuntimeError, match="between two days"):
        run.refit(new)


def test_after_a_refit_the_following_forecast_compares_sales_with_the_new_fit() -> None:
    """Decision D82: a rise the new fit has taken in is not counted a second time."""
    old, new = ItemBatch.from_profiles([item(3.0)]), ItemBatch.from_profiles([item(6.0)])
    factors = []
    for refit in (False, True):
        run = Simulation(old, recorded(6.0), history_days=WINDOW_DAYS, start=stocked(1000.0))
        policy = Sensing(Newsvendor())
        policy.reset(old)
        for _ in range(30):
            run.advance(policy.act(run.observe()))
        if refit:
            run.refit(new)
            policy.reset(new)
        factors.append(float(policy.factor(run.observe())[0]))
    assert factors[0] > 1.8  # twice the sales the old fit expected
    assert factors[1] == 1.0  # exactly what the new fit expects


# --------------------------------------------------------------------------- the replay


@dataclasses.dataclass
class Recorded:
    profiles: tuple[ItemProfile, ...]
    streams: Streams
    start: SimState
    censored: npt.NDArray[np.bool_]


def replay() -> Recorded:
    return Recorded(
        (item(3.0, "A"), item(3.0, "B")),
        recorded(3.0, items=2),
        stocked(10.0, items=2),
        np.zeros((2, DAYS), dtype=np.bool_),
    )


def level(days_of_demand: float) -> dict[str, PolicyFactory]:
    """A base-stock rule that keeps so many days of each item's fitted demand."""

    def build(profiles: Sequence[ItemProfile]) -> Policy:
        return BaseStock([days_of_demand * p.mean_daily_demand for p in profiles])

    return {"level": build}


def known(profile: ItemProfile) -> dict[tuple[str, str], ItemProfile]:
    return {(profile.item_id, profile.location_id): profile}


def test_refits_cut_a_replay_into_stretches() -> None:
    day = dt.timedelta(days=1)
    early = Refit(START - 5 * day, known(item(5.0, "A")), level(4.0))
    middle = Refit(START + 10 * day, known(item(7.0, "B")), level(5.0))
    late = Refit(START + DAYS * day, known(item(9.0, "A")), level(6.0))
    plan = stages(replay(), [late, middle, early])
    # Dated before the first day: the replay starts with it. Dated after the last: left out.
    assert [stage.day for stage in plan] == [0, 10]
    assert [p.mean_daily_demand for p in plan[0].profiles] == [5.0, 3.0]
    assert [p.mean_daily_demand for p in plan[1].profiles] == [5.0, 7.0]
    assert plan[0].policies is early.policies and plan[1].policies is middle.policies
    alone = stages(replay(), [])
    assert len(alone) == 1 and alone[0].policies is None
    assert alone[0].profiles == replay().profiles


def test_a_replay_goes_on_through_a_refit() -> None:
    day = dt.timedelta(days=1)
    plain = backtest(level(4.0), [replay()])
    # A refit that changes nothing leaves every figure as it was.
    same = Refit(START + 10 * day, {}, level(4.0))
    assert backtest(level(4.0), [replay()], refits=[same]).equals(plain)
    # One that doubles what is known of A's demand raises A's level from that day on.
    newer = Refit(START + 10 * day, known(item(6.0, "A")), level(4.0))
    refitted = backtest(level(4.0), [replay()], refits=[newer])
    stock = refitted.set_index("item_id")["average_stock"]
    before = plain.set_index("item_id")["average_stock"]
    assert stock["A"] > before["A"] + 5
    assert stock["B"] == before["B"]
    assert (refitted["days"] == DAYS).all()


# --------------------------------------------------------------------------- the policies

SMALL = StudyConfig(
    scenarios=4,
    horizon_days=120,
    tune_scenarios=2,
    tune_horizon_days=120,
    resamples=100,
    stress=False,
    policies=("base_stock", SENSING),
)


def test_tuned_policies_are_tuned_again_and_the_others_kept() -> None:
    items = [item(3.0, "A"), item(5.0, "B")]
    doubled = [item(6.0, "A"), item(10.0, "B")]
    study = run_study(items, SMALL)
    newer = retune(study, doubled)
    assert set(newer) == set(study.policies)
    assert newer["newsvendor"] is study.policies["newsvendor"]
    before, after = study.policies["base_stock"], newer["base_stock"]
    assert isinstance(before, BaseStock) and isinstance(after, BaseStock)
    assert (after.level > 1.5 * before.level).all()
    assert isinstance(newer[SENSING], Sensing)
    # The same profiles and the same seed give the same parameters again.
    again = retune(study, items)["base_stock"]
    assert isinstance(again, BaseStock) and np.array_equal(again.level, before.level)
    with pytest.raises(ValueError, match="the 2 items of the study"):
        retune(study, doubled[:1])


def test_a_learned_policy_is_kept_and_falls_back_on_the_newly_tuned_rule() -> None:
    items = [item(3.0, "A"), item(5.0, "B")]
    network = Newsvendor()  # stands in for a trained network
    study = run_study(items, SMALL, learned=[network], outside_range=[True, False])
    newer = retune(study, [item(6.0, "A"), item(10.0, "B")])
    learned = newer["learned#1"]
    assert isinstance(learned, Fallback)
    assert learned.primary is network
    assert learned.fallback is newer[FALLBACK]
    assert learned.fallback is not study.policies[FALLBACK]
    assert learned.use_fallback.tolist() == [True, False]
