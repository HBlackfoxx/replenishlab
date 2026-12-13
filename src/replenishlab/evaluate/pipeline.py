"""From a config, or from a folder of tables, to an evaluation (FR-CLI-05, FR-CLI-06).

``run_evaluation`` serves the ``evaluate`` command: items from a reference
suite or a profiles file, classical policies tuned on them, and optionally
trained policy files.

``run_backtest`` serves the ``backtest`` command: validate, calibrate, check
the simulator against the recorded history, evaluate, and replay the recorded
history, in one call.
"""

from __future__ import annotations

import dataclasses
import datetime as dt
import tempfile
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt
import pandas as pd
from pydantic import BaseModel, ConfigDict, ValidationError, model_validator

from replenishlab.calibrate import (
    Calibration,
    HistoryReplay,
    TwinReport,
    calibrate,
    dataset_until,
    history_replays,
    level_spread,
    load_profiles,
    validate_twin,
)
from replenishlab.evaluate.harness import PolicyFactory, Refit, backtest, stages
from replenishlab.evaluate.report import ReportContext
from replenishlab.evaluate.study import Study, StudyConfig, retune, run_study
from replenishlab.evaluate.suites import SUITES
from replenishlab.policies import CompanyPolicy, Fallback, Newsvendor, Policy, explain
from replenishlab.schema import ConfigError, Dataset, Verdict
from replenishlab.schema.config import format_validation_error, read_yaml_mapping
from replenishlab.sim import ItemBatch, ItemProfile, ScenarioSet, Simulation, simulate

BoolArray = npt.NDArray[np.bool_]

EXPLAINED_ITEMS = 5
EXPLAIN_AFTER_DAYS = 60
HISTORY_GAP = 1.5
"""A replay that costs this many times the simulation, or its inverse, goes to the limits."""
REPLAY_SCENARIOS = 16
HELD_OUT = "held out"
REFITTED = "held out, refitted"
HOLDOUT_MIN_DAYS = 14
"""A held-out replay needs at least this many days."""
HOLDOUT_MIN_FIT_DAYS = 180
"""And at least this many days must be left to fit on."""


class EvaluationError(ValueError):
    """An evaluation that cannot run: a policy file that cannot be read, for instance."""


class ItemSource(BaseModel):
    """Which items to evaluate on: a reference suite, or a profiles file from ``calibrate``."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    suite: str | None = None
    profiles: Path | None = None

    @model_validator(mode="after")
    def _exactly_one_source(self) -> ItemSource:
        if (self.suite is None) == (self.profiles is None):
            raise ValueError("give exactly one of items.suite, items.profiles")
        if self.suite is not None and self.suite not in SUITES:
            raise ValueError(f"unknown suite {self.suite!r}; known: {', '.join(SUITES)}")
        return self


class EvaluateConfig(StudyConfig):
    """The config file of ``replenishlab evaluate``.

    ``learned`` lists policy files of one learned method, one per training
    run (the protocol asks for at least five before a claim is made).
    """

    items: ItemSource
    learned: tuple[Path, ...] = ()

    def study(self) -> StudyConfig:
        return StudyConfig(**self.model_dump(exclude={"items", "learned"}))


def load_evaluate_config(path: Path) -> EvaluateConfig:
    try:
        return EvaluateConfig.model_validate(read_yaml_mapping(path))
    except ValidationError as error:
        raise ConfigError(format_validation_error(error, str(path))) from error


@dataclass
class LearnedSet:
    """Trained policies read from files, and which items they must not serve."""

    policies: list[Policy] = field(default_factory=list)
    outside: BoolArray | None = None
    training: list[dict[str, Any]] = field(default_factory=list)


def load_learned(paths: Sequence[Path], profiles: Sequence[ItemProfile]) -> LearnedSet:
    """Read policy files and check each item against what the policies were trained on.

    An item is outside the range as soon as one of the policies says so.
    Needs PyTorch; raises ImportError without it.
    """
    if not paths:
        return LearnedSet()
    from replenishlab.learn import ArtifactError, check_policy_range, load_policy

    learned = LearnedSet(outside=np.zeros(len(profiles), dtype=np.bool_))
    assert learned.outside is not None
    for path in paths:
        try:
            policy = load_policy(path)
        except ArtifactError as error:
            raise EvaluationError(str(error)) from error
        learned.policies.append(policy)
        learned.outside |= np.asarray(
            [not check.in_range for check in check_policy_range(policy, profiles)], dtype=np.bool_
        )
        learned.training.append(
            {
                "policy": str(path),
                "item_days": int(policy.metadata.get("item_days", 0)),
                "seconds": float(policy.metadata.get("seconds", 0.0)),
            }
        )
    return learned


def run_evaluation(
    config: EvaluateConfig, *, progress: Callable[[str], None] | None = None
) -> tuple[Study, ReportContext]:
    """Evaluate on the items a config names."""
    if config.items.suite is not None:
        profiles = SUITES[config.items.suite]()
        source = f"the reference suite `{config.items.suite}`"
    else:
        assert config.items.profiles is not None
        profiles = load_profiles(config.items.profiles)
        source = f"the profiles file `{config.items.profiles}`"
    learned = load_learned(config.learned, profiles)
    study = run_study(
        profiles,
        config.study(),
        learned=learned.policies,
        outside_range=learned.outside,
        progress=progress,
    )
    return study, ReportContext(source=source, training=learned.training)


# --------------------------------------------------------------------------------------
# The one-command backtest
# --------------------------------------------------------------------------------------


@dataclass
class Backtest:
    """What ``run_backtest`` produced, ready to be written."""

    calibration: Calibration
    twin: TwinReport
    study: Study
    context: ReportContext


def company_rule(
    dataset: Dataset, profiles: Sequence[ItemProfile]
) -> tuple[Policy | None, BoolArray]:
    """The company's stated rule for these items, and which of them have one.

    An item without a stated rule follows the analytic newsvendor rule inside
    the returned policy, so that the policy covers every item. None when no
    item has a stated rule.
    """
    stated = np.zeros(len(profiles), dtype=np.bool_)
    if "current_policy" not in dataset.tables:
        return None, stated
    table = dataset.table("current_policy")
    stated = np.asarray(CompanyPolicy.stated(table, profiles), dtype=np.bool_)
    if not stated.any():
        return None, stated
    known = CompanyPolicy.from_table(
        table, [profile for profile, has in zip(profiles, stated, strict=True) if has]
    )
    if stated.all():
        return known, stated
    position = np.maximum(np.cumsum(stated) - 1, 0)
    fixed = known.fixed_quantity[position]
    trigger = known.trigger[position]
    complete = CompanyPolicy(
        [
            known.policy_type[int(position[item])] if stated[item] else "order_up_to"
            for item in range(len(profiles))
        ],
        np.where(stated & np.isfinite(trigger), trigger, np.nan),
        np.where(stated, np.where(fixed, np.nan, known.up_to[position]), 0.0),
        np.where(stated & fixed, known.quantity[position], np.nan),
    )
    return Fallback(complete, Newsvendor(), ~stated), stated


def recommended_policy(study: Study) -> str:
    """The policy a report explains: the learned one, else the cheapest classical one."""
    if "learned" in study.outcomes:
        return "learned"
    names = study.classical()
    costs = [float(study.outcomes[name].cost.mean(axis=1).sum()) for name in names]
    return names[int(np.argmin(costs))]


def _item_index(study: Study, profiles: Sequence[ItemProfile]) -> npt.NDArray[np.int64]:
    position = {(p.item_id, p.location_id): row for row, p in enumerate(study.profiles)}
    return np.asarray([position[p.item_id, p.location_id] for p in profiles], dtype=np.int64)


def _factories(study: Study, policies: Mapping[str, Policy]) -> dict[str, PolicyFactory]:
    """Per outcome of a study, a function that builds its policy for some of the items."""

    def factory(policy: Policy) -> PolicyFactory:
        return lambda profiles: policy.subset(_item_index(study, profiles))

    return {
        name: factory(policies["learned#1" if name == "learned" else name])
        for name in study.outcomes
    }


def simulated_replays(
    study: Study,
    replays: Sequence[HistoryReplay],
    seed: int,
    refits: Sequence[Refit] = (),
) -> dict[str, float]:
    """What the fitted models give for the items, days and starting stock of some replays.

    Per policy, the cost per day summed over the items, averaged over
    ``REPLAY_SCENARIOS`` scenarios drawn from the item profiles for the very
    days of each replay. This, not the yearly average of the study, is what a
    replay has to be compared with: it shares the season of the days replayed
    and the stock they started from.

    With ``refits`` the demand of each stretch is drawn from the profiles in
    force during it, and the policies change on the same days as in the
    replay.
    """
    totals = dict.fromkeys(study.outcomes, 0.0)
    own = _factories(study, study.policies)
    for replay in replays:
        plan = stages(replay, refits)
        scenarios = ScenarioSet(
            "replay",
            seed,
            REPLAY_SCENARIOS,
            horizon_days=replay.streams.n_days,
            warmup_days=0,
            start_date=replay.streams.start_date,
        )
        drawn = scenarios.sample(plan[0].profiles)
        demand = drawn.demand
        for stage in plan[1:]:
            demand[:, stage.day :] = scenarios.sample(stage.profiles).demand[:, stage.day :]
        streams = dataclasses.replace(
            drawn,
            demand=demand,
            lead_time=np.repeat(replay.streams.lead_time, REPLAY_SCENARIOS, axis=0),
        )
        streams._forecast = None
        batches = [ItemBatch.from_profiles(stage.profiles, REPLAY_SCENARIOS) for stage in plan]
        for name in study.outcomes:
            controllers = [
                (own if stage.policies is None else stage.policies)[name](stage.profiles)
                for stage in plan
            ]
            run = simulate(
                batches[0],
                streams,
                controllers[0],
                start=replay.start_for(REPLAY_SCENARIOS),
                refits={
                    stage.day: (batches[number], controllers[number])
                    for number, stage in enumerate(plan)
                    if number > 0
                },
            )
            totals[name] += float(run.cost_per_day.sum()) / REPLAY_SCENARIOS
    return totals


def refits_during(
    dataset: Dataset,
    study: Study,
    later: Calibration,
    first: int,
    every: int,
    *,
    progress: Callable[[str], None] | None = None,
) -> list[Refit]:
    """Fit and tune again every ``every`` days of the days set aside (FR-EVA-09).

    ``later`` is the calibration of the whole history and ``first`` the
    column of its first day set aside. For each refit the tables are cut on
    the evening before, the profiles fitted on what was known then and the
    tuned policies of the study tuned again on them. The items are those of
    the study: one a later fit cannot fit keeps the profile it had.
    """
    say = progress or (lambda message: None)
    series = later.series
    known = {(profile.item_id, profile.location_id): profile for profile in study.profiles}
    refits: list[Refit] = []
    for column in range(first + every, series.n_days, every):
        day = series.day(column)
        say(f"fitting again on what was known before {day.isoformat()} ...")
        with tempfile.TemporaryDirectory() as folder:
            earlier = dataset_until(dataset, day - dt.timedelta(days=1), Path(folder))
        newer = {
            (profile.item_id, profile.location_id): profile
            for profile in calibrate(earlier).profiles
        }
        known = {key: newer.get(key, profile) for key, profile in known.items()}
        policies = retune(study, tuple(known.values()), progress=progress)
        refits.append(Refit(day, known, _factories(study, policies)))
    return refits


def replay_history(
    study: Study,
    calibration: Calibration,
    seed: int,
    *,
    held_out: tuple[Calibration, int] | None = None,
    refits: Sequence[Refit] = (),
) -> pd.DataFrame | None:
    """Every policy of a study against the recorded history.

    One row per policy and kind of replay: summed cost per day, fill rate in
    units, summed average stock, and what the fitted models give for the same
    items and days (``simulated_cost_per_day``). The kinds are "recorded" (the
    sales as they are), "filled" (stockout days given the demand the model
    expects; left out when no stockout day is known) and, with ``held_out``,
    "held out": the days from a column of a later calibration on, which the
    profiles of the study never saw. With ``refits``, those days are replayed
    once more, "held out, refitted", with the profiles and policies changing
    on the day of each refit. None when nothing can be replayed.
    """
    factories = _factories(study, study.policies)
    kinds: list[tuple[str, list[HistoryReplay], Sequence[Refit]]] = [
        ("recorded", history_replays(calibration, seed=seed), ())
    ]
    if calibration.censored.any():
        kinds.append(("filled", history_replays(calibration, seed=seed, fill_censored=True), ()))
    if held_out is not None:
        later, first = held_out
        fitted = {(p.item_id, p.location_id): p for p in study.profiles}
        aside = history_replays(
            later, seed=seed, not_before=first, profiles=fitted, min_days=HOLDOUT_MIN_DAYS
        )
        kinds.append((HELD_OUT, aside, ()))
        if refits:
            kinds.append((REFITTED, aside, refits))
    rows: list[dict[str, Any]] = []
    for kind, replays, changes in kinds:
        if not replays:
            continue
        frame = backtest(factories, replays, refits=changes)
        expected = simulated_replays(study, replays, seed, changes)
        for name, outcome in study.outcomes.items():
            part = frame[frame["policy"] == name]
            demand = float(part["demand"].sum())
            rows.append(
                {
                    "policy": name,
                    "label": outcome.label,
                    "demand": kind,
                    "items": len(part),
                    "cost_per_day": float(part["cost_per_day"].sum()),
                    "simulated_cost_per_day": expected[name],
                    "fill_rate": float(part["sales"].sum()) / demand if demand > 0 else None,
                    "average_stock": float(part["average_stock"].sum()),
                }
            )
    return pd.DataFrame(rows) if rows else None


def _period_rows(
    history: pd.DataFrame | None, ends: dt.date, fitted_until: dt.date, items: int
) -> pd.DataFrame:
    """The held-out rows of a replay, marked with the period they belong to."""
    if history is None:
        return pd.DataFrame()
    rows = history[history["demand"].isin([HELD_OUT, REFITTED])].copy()
    rows.insert(0, "period_end", ends.isoformat())
    rows.insert(1, "fitted_until", fitted_until.isoformat())
    rows.insert(2, "calibrated_items", items)
    return rows


def earlier_periods(
    dataset: Dataset,
    config: StudyConfig,
    last_day: dt.date,
    *,
    holdout_days: int,
    periods: int,
    refit_days: int = 0,
    progress: Callable[[str], None] | None = None,
) -> pd.DataFrame:
    """The held-out test repeated on the periods before the last one (FR-EVA-10).

    For k = ``periods`` - 1 down to 1: the tables as they were known k x
    ``holdout_days`` days before ``last_day``, their last ``holdout_days``
    days set aside, profiles fitted and classical rules tuned on the days
    before, and those days replayed (a second time with refits, when asked).
    The steps of ``run_backtest`` for the last period, on older tables.

    No learned policy is replayed here: a policy file given to a backtest was
    trained on profiles that have seen the days these periods hold out.
    Returns the held-out rows of every period, oldest first.
    """
    say = progress or (lambda message: None)
    light = config.model_copy(update={"scenarios": 2, "stress": False})
    frames: list[pd.DataFrame] = []
    for back in range(periods - 1, 0, -1):
        end = last_day - dt.timedelta(days=back * holdout_days)
        say(f"the period ending on {end.isoformat()}: fitting, tuning and replaying ...")
        # The cut tables stay on disk while the period is worked on: later cuts of
        # them read their config from that folder.
        with tempfile.TemporaryDirectory() as folder:
            earlier = dataset_until(dataset, end, Path(folder) / "known")
            everything = calibrate(earlier)
            whole = everything.series
            cut = whole.last_day - dt.timedelta(days=holdout_days)
            first = (cut - whole.first_day).days + 1
            if first < HOLDOUT_MIN_FIT_DAYS:
                raise EvaluationError(
                    f"the period ending on {end.isoformat()} leaves {first} days to fit on, "
                    f"fewer than {HOLDOUT_MIN_FIT_DAYS}: ask for fewer periods"
                )
            calibration = calibrate(dataset_until(earlier, cut, Path(folder) / "fitted"))
            company, _ = company_rule(earlier, calibration.profiles)
            study = run_study(
                calibration.profiles,
                light,
                company=company,
                classes=[item.demand.demand_class for item in calibration.items],
            )
            refits = (
                refits_during(earlier, study, everything, first, refit_days)
                if refit_days > 0
                else []
            )
            history = replay_history(
                study, calibration, config.seed, held_out=(everything, first), refits=refits
            )
        frames.append(_period_rows(history, whole.last_day, cut, len(calibration.profiles)))
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def history_gap(history: pd.DataFrame | None) -> float | None:
    """Cost on the recorded history over simulated cost, median over the policies.

    On the held-out days when there are some, otherwise on the recorded
    sales. The company's own rule is left out: on recorded sales it cannot
    lose a sale, so its replay cost is low by construction.
    """
    if history is None or history.empty:
        return None
    kind = HELD_OUT if (history["demand"] == HELD_OUT).any() else "recorded"
    rows = history[(history["demand"] == kind) & (history["policy"] != "company")]
    rows = rows[rows["simulated_cost_per_day"] > 0]
    if rows.empty:
        return None
    return float((rows["cost_per_day"] / rows["simulated_cost_per_day"]).median())


def sample_explanations(
    study: Study, calibration: Calibration, seed: int, company: bool
) -> tuple[str, list[str]]:
    """A few recommendations of the recommended policy, each with its sentence.

    The policy runs the recorded history of the largest replay window for
    ``EXPLAIN_AFTER_DAYS`` days, and the state it has reached then is the one
    explained. Returns a note saying so and the sentences.
    """
    replays = history_replays(calibration, seed=seed)
    if not replays:
        return "", []
    replay = max(replays, key=lambda candidate: len(candidate.profiles))
    index = _item_index(study, replay.profiles)
    name = recommended_policy(study)
    policy = study.policy(name).subset(index)
    batch = ItemBatch.from_profiles(replay.profiles)
    simulation = Simulation(
        batch, replay.streams, history_days=policy.history_days, start=replay.start
    )
    policy.reset(batch)
    for _ in range(min(EXPLAIN_AFTER_DAYS, replay.streams.n_days - 1)):
        simulation.advance(policy.act(simulation.observe()))
    observation = simulation.observe()
    reviewing = np.nonzero(observation.reviewing)[0][:EXPLAINED_ITEMS]
    reference = study.policy("company").subset(index) if company and name != "company" else None
    explanations = explain(
        policy,
        observation,
        rows=[int(row) for row in reviewing],
        reference=reference,
        reference_name="The company's stated rule"
        if reference is not None
        else None
        if name == "newsvendor"
        else "The newsvendor rule",
    )
    day = replay.streams.start_date + pd.Timedelta(days=simulation.day).to_pytimedelta()
    note = (
        f"Recommendations of **{study.outcomes[name].label}** on {day.isoformat()}, in the "
        f"state it reaches after running the recorded history for {simulation.day} days, "
        "with the sentence that goes with each."
    )
    return note, [f"**{e.item_id}**: {e.text}" for e in explanations]


def run_backtest(
    dataset: Dataset,
    config: StudyConfig,
    *,
    learned: Sequence[Path] = (),
    holdout_days: int = 0,
    refit_days: int = 0,
    periods: int = 1,
    progress: Callable[[str], None] | None = None,
) -> Backtest:
    """Calibrate a dataset, validate the twin, evaluate, and replay the recorded history.

    With ``holdout_days``, the last days of the history are set aside: the
    profiles are fitted and the policies tuned on what came before, and the
    days set aside are replayed as a test none of them has seen. With
    ``refit_days`` as well, they are replayed a second time with the
    profiles fitted and the policies tuned again every so many days, as a
    company that keeps its figures up to date would live them. With
    ``periods`` above one, the same test is repeated on that many periods:
    the tables cut ``holdout_days`` days earlier each time (FR-EVA-10). The
    report is about the last period; one table compares them all.

    Raises ``CalibrationError`` when the data cannot be calibrated and
    ``EvaluationError`` when a policy file cannot be used, too little
    history is left to fit on, or the refits asked for cannot happen.
    """
    say = progress or (lambda message: None)
    if refit_days > 0 and not 0 < refit_days < holdout_days:
        raise EvaluationError(
            f"refitting every {refit_days} days needs more than {refit_days} days set aside "
            f"(--holdout-days is {holdout_days})"
        )
    if periods > 1 and holdout_days <= 0:
        raise EvaluationError(
            "--periods repeats the held-out test: give the days of a period with --holdout-days"
        )
    held_out: tuple[Calibration, int] | None = None
    fitted_on = dataset
    cut: dt.date | None = None
    if holdout_days > 0:
        say(f"setting the last {holdout_days} days aside ...")
        everything = calibrate(dataset)
        whole = everything.series
        cut = whole.last_day - dt.timedelta(days=holdout_days)
        if (cut - whole.first_day).days + 1 < HOLDOUT_MIN_FIT_DAYS:
            raise EvaluationError(
                f"setting {holdout_days} days aside leaves fewer than {HOLDOUT_MIN_FIT_DAYS} "
                "days to fit on"
            )
        left = (cut - whole.first_day).days + 1 - (periods - 1) * holdout_days
        if periods > 1 and left < HOLDOUT_MIN_FIT_DAYS:
            fit_days = (cut - whole.first_day).days + 1
            possible = 1 + (fit_days - HOLDOUT_MIN_FIT_DAYS) // holdout_days
            raise EvaluationError(
                f"{periods} periods of {holdout_days} days need more history than this: "
                f"it allows {possible}"
            )
        with tempfile.TemporaryDirectory() as folder:
            fitted_on = dataset_until(dataset, cut, Path(folder))
        held_out = (everything, (cut - whole.first_day).days + 1)
    say("calibrating ...")
    calibration = calibrate(fitted_on)
    say("checking the simulator against the recorded history ...")
    twin = validate_twin(calibration, fitted_on)
    profiles = calibration.profiles
    policies = load_learned(learned, profiles)
    company, stated = company_rule(dataset, profiles)
    study = run_study(
        profiles,
        config,
        learned=policies.policies,
        outside_range=policies.outside,
        company=company,
        classes=[item.demand.demand_class for item in calibration.items],
        progress=progress,
    )
    refits: list[Refit] = []
    if held_out is not None and refit_days > 0:
        refits = refits_during(dataset, study, *held_out, refit_days, progress=progress)
    say("replaying the recorded history ...")
    history = replay_history(study, calibration, config.seed, held_out=held_out, refits=refits)
    note, sentences = sample_explanations(study, calibration, config.seed, company is not None)
    compared: pd.DataFrame | None = None
    earliest = cut if cut is not None else calibration.series.last_day
    if periods > 1 and held_out is not None and cut is not None:
        whole = held_out[0].series
        before = earlier_periods(
            dataset,
            config,
            whole.last_day,
            holdout_days=holdout_days,
            periods=periods,
            refit_days=refit_days,
            progress=progress,
        )
        compared = pd.concat(
            [before, _period_rows(history, whole.last_day, cut, len(profiles))], ignore_index=True
        )
        earliest = dt.date.fromisoformat(str(compared["fitted_until"].min()))
    say("measuring how far demand strays from a fit ...")
    known = held_out[0].series if held_out is not None else calibration.series
    spread = level_spread(dataset, known, earliest, holdout_days if holdout_days > 0 else 90)

    quality = dataset.quality
    counts = quality.verdict_counts
    series = calibration.series
    censored = float(calibration.censored[series.active].mean()) if series.active.any() else 0.0
    limits = [
        f"The item profiles are estimates from {series.n_days} days of history. Their "
        "uncertainty is not carried into the intervals above, which reflect the randomness "
        "of the scenarios only.",
        f"On {censored:.1%} of the item-days the shelf was empty or flagged as such: demand "
        "there is estimated by the censoring correction, not observed."
        if calibration.censored.any()
        else "The data has no stockout flag and no stock level: a day on which an item was out "
        "of stock cannot be told from a day without demand. Recorded sales were taken as "
        "demand, which understates it.",
    ]
    if calibration.config.calibration.level == "recent":
        limits.append(
            "The item profiles hold the level of demand at the end of the fitted history "
            "(`calibration.level: recent`), not its average. The replay rows on the fitted "
            "period compare earlier days with that level: read the held-out rows."
        )
    if held_out is not None:
        limits.insert(
            0,
            f"The last {holdout_days} days of the history were set aside. The profiles here "
            "were fitted on the days before, so they are a little older than profiles fitted "
            "on everything would be.",
        )
    if refits:
        limits.insert(
            1,
            f"In the refitted replay the profiles were fitted and the classical policies "
            f"tuned again {len(refits)} time{'' if len(refits) == 1 else 's'}, every "
            f"{refit_days} days. Every other figure of this report comes from the profiles "
            "fitted before the days set aside."
            + (
                " The learned policy was not trained again: it read the newer profiles."
                if "learned" in study.outcomes
                else ""
            ),
        )
    gap = history_gap(history)
    if gap is not None and not 1.0 / HISTORY_GAP <= gap <= HISTORY_GAP:
        where = "On the days set aside" if held_out is not None else "On the recorded history"
        limits.insert(
            0,
            f"{where} the policies cost {gap:.1f} times what the fitted models give for the "
            "same items and days. The models miss something that was in the real demand (a "
            "trend, a season seen only once, large orders, runs of busy days): "
            + (
                "the simulated costs are too low, and the ranking of the policies may not hold."
                if gap > 1
                else "the simulated costs are too high, and the ranking of the policies may "
                "not hold."
            ),
        )
    if twin.status != "validated":
        limits.append(
            f"The simulator is {twin.status} against the recorded history. "
            + (
                "A check failed: treat every figure here as indicative only."
                if twin.status == "failed"
                else "The checks that could not run need stock snapshots (level 1) and the "
                "company's stated rule (level 2)."
            )
        )
    if calibration.lead_times.receipts == 0:
        days = dataset.config.calibration.assumed_lead_time_days
        limits.append(
            f"The data holds no received purchase order: a lead time of {days} "
            f"day{'' if days == 1 else 's'} is assumed for every item. Every cost here depends "
            "on that assumption."
        )
    if company is not None and not stated.all():
        limits.append(
            f"{int((~stated).sum())} of {len(profiles)} items have no stated rule. In the "
            "row of the company's rule they follow the analytic newsvendor rule."
        )
    context = ReportContext(
        source=f"the dataset `{dataset.name}`",
        quality=[
            f"Data quality: {quality.status_line()}",
            f"Findings: {quality.n_errors} error, {quality.n_warnings} warning, "
            f"{quality.n_infos} info. Items: {counts[Verdict.USABLE]} usable, "
            f"{counts[Verdict.WARNINGS]} usable with warnings, {counts[Verdict.EXCLUDED]} "
            f"excluded; {len(profiles)} calibrated.",
        ],
        twin=twin.status_line(),
        twin_messages=[
            check.message
            for check in (twin.dynamics, twin.policy)
            if check is not None and check.message
        ]
        + list(twin.notes),
        history=history,
        periods=compared,
        spread=None if spread is None else spread.as_dict(),
        refit_days=refit_days if refits else 0,
        explanations=sentences,
        explanations_note=note,
        training=policies.training,
        limits=limits,
    )
    return Backtest(calibration=calibration, twin=twin, study=study, context=context)
