"""From the state of some items to order recommendations (FR-SRV-01, FR-SRV-02, FR-SRV-06).

The server holds no inventory: a caller sends what is on hand, on order and
recently sold, and gets one recommendation per item. Each goes through the
safety chain of the policy specification, section 4:

1. **Range check.** An item the learned policy was not trained for keeps the
   tuned classical policy, and the answer is flagged.
2. **Constraint layer.** Always: pack size, minimum and maximum order.
3. **Guard band** (optional). The quantity is kept within a band around the
   ERP's own suggestion.
4. **Failure fallback.** Whatever goes wrong with the learned policy, the
   tuned classical policy answers, flagged. A recommendation is never missing
   for an item that has a profile.

One rule comes before the chain: what customers are already owed beyond the
stock on hand and on order is always ordered, whatever the policy says.

Nothing here needs a web framework; ``replenishlab.serve.app`` puts HTTP
around it.
"""

from __future__ import annotations

import datetime as dt
import hashlib
import json
import uuid
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, ClassVar, Literal, Self

import numpy as np
import numpy.typing as npt
from pydantic import BaseModel, ConfigDict, Field, model_validator

from replenishlab.calibrate import load_profiles
from replenishlab.calibrate.store import profile_to_dict
from replenishlab.evaluate.study import SENSING, TUNABLE, sensing_newsvendor, tune_named
from replenishlab.policies import Newsvendor, Policy, explain
from replenishlab.provenance import current_provenance
from replenishlab.schema.tables import DEFAULT_LOCATION
from replenishlab.sim import ItemBatch, ItemProfile, Observation, ScenarioSet, apply_constraints
from replenishlab.sim.snapshot import snapshot_observation

FloatArray = npt.NDArray[np.float64]
BoolArray = npt.NDArray[np.bool_]

PROFILES_FILE = "profiles.json"
CALIBRATION_FILE = "calibration_report.json"
CLASSICAL_FILE = "classical_policy.json"

LEARNED = "learned"
CLASSICAL = "classical"
FALLBACK = "classical_fallback"
CLIPPED = "guard_band_clipped"
NONE = "no_recommendation"

OUT_OF_RANGE = "out_of_training_range"
POLICY_UNAVAILABLE = "learned_policy_unavailable"
POLICY_FAILED = "learned_policy_failed"
STALE = "stale_profile"
UNKNOWN_ITEM = "unknown_item"
INTERNAL_ERROR = "internal_error"
COVERS_OWED = "covers_owed_demand"


class _Model(BaseModel):
    model_config = ConfigDict(extra="forbid")


class OpenOrder(_Model):
    """A purchase order line not yet received."""

    quantity: float = Field(gt=0)
    expected: dt.date | None = None


class ItemState(_Model):
    """What the caller knows about one item on the day it asks.

    ``recent_sales`` are daily quantities, oldest first, ending the day before
    ``as_of``; ``recent_empty`` says, for the same days, whether the day ended
    with nothing on hand (its sales are then only a lower bound on demand).
    ``erp_suggested_qty`` is what the ERP itself would order; it is logged,
    and it is the centre of the guard band when one is set.
    """

    item_id: str
    location_id: str = DEFAULT_LOCATION
    as_of: dt.date
    on_hand: float = Field(ge=0)
    backlog: float = Field(default=0.0, ge=0)
    open_orders: list[OpenOrder] = []
    recent_sales: list[float] = []
    recent_empty: list[bool] = []
    erp_suggested_qty: float | None = Field(default=None, ge=0)

    @model_validator(mode="after")
    def _same_days(self) -> Self:
        if self.recent_empty and len(self.recent_empty) != len(self.recent_sales):
            raise ValueError("recent_empty must cover the same days as recent_sales")
        return self


class Recommendation(_Model):
    """The answer for one item. ``recommended_qty`` is None only without a profile."""

    recommendation_id: str
    item_id: str
    location_id: str
    recommended_qty: float | None
    target_level: float | None
    raw_qty: float | None
    reference_qty: float | None
    learned_qty: float | None
    source: str
    flags: list[str]
    explanation: str
    policy_version: str


@dataclass(frozen=True)
class GuardBand:
    """Keep a recommendation between ``low`` and ``high`` times the ERP's suggestion.

    The upper end is never below the suggestion plus one orderable step (a
    pack, or the minimum order quantity), so that a suggestion of zero still
    leaves room for the smallest order.
    """

    low: float = 0.5
    high: float = 2.0

    def __post_init__(self) -> None:
        if not 0.0 <= self.low <= 1.0 <= self.high:
            raise ValueError("a guard band needs 0 <= low <= 1 <= high")


@dataclass(frozen=True)
class ServingSettings:
    """Choices of a server. ``classical`` names the tuned policy that is the fallback.

    By default the newsvendor rule on a forecast that follows the recent
    sales a caller sends: over four held-out periods of each of two public
    sales files it stayed within 5% of the cheapest rule, where the capped
    base-stock rule, the default before, cost about 20% more on both.
    """

    classical: str = SENSING
    guard_band: GuardBand | None = None
    stale_after_days: int = 45
    tune_scenarios: int = 16
    tune_days: int = 365
    seed: int = 0


class _Given(Policy):
    """Quantities already decided, wrapped so that ``explain`` can put them into words."""

    name: ClassVar[str] = "given"

    def __init__(self, quantities: FloatArray) -> None:
        self.quantities = quantities

    def act(self, observation: Observation) -> FloatArray:
        return self.quantities


def _key(item_id: str, location_id: str) -> tuple[str, str]:
    return item_id, location_id


def file_version(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()[:12]


def tuned_classical(
    folder: Path,
    profiles: Sequence[ItemProfile],
    settings: ServingSettings,
    progress: Callable[[str], None] | None = None,
) -> tuple[Policy, str]:
    """The tuned classical policy of a serving folder, tuned once and kept beside the profiles.

    Returns the policy and its version. The kept parameters are reused as long
    as the profiles file and the settings they were tuned for are the same.
    """
    name = settings.classical
    if name == "newsvendor":
        return Newsvendor(), "newsvendor"
    if name not in TUNABLE and name != SENSING:
        known = ", ".join(["newsvendor", *TUNABLE, SENSING])
        raise ValueError(f"unknown classical policy {name!r}; known: {known}")
    build = sensing_newsvendor if name == SENSING else TUNABLE[name].from_theta
    made_for = {
        "policy": name,
        "profiles": file_version(folder / PROFILES_FILE),
        "tune_scenarios": settings.tune_scenarios,
        "tune_days": settings.tune_days,
        "seed": settings.seed,
    }
    kept = folder / CLASSICAL_FILE
    if kept.is_file():
        try:
            content = json.loads(kept.read_text(encoding="utf-8"))
            if content.get("made_for") == made_for:
                theta = np.asarray(content["theta"], dtype=np.float64)
                if theta.shape[0] == len(profiles):
                    return build(theta), f"{name}:{content['version']}"
        except (ValueError, KeyError, TypeError):
            pass  # an unreadable file is tuned again
    if progress is not None:
        progress(f"tuning {name} on {len(profiles)} items ...")
    scenarios = ScenarioSet(
        "tune", settings.seed, settings.tune_scenarios, horizon_days=settings.tune_days
    )
    tuned = tune_named(name, profiles, scenarios)
    version = hashlib.sha256(np.ascontiguousarray(tuned.theta).tobytes()).hexdigest()[:12]
    content = {"made_for": made_for, "version": version, "theta": tuned.theta.tolist()}
    kept.write_text(json.dumps(content) + "\n", encoding="utf-8", newline="\n")
    return tuned.policy, f"{name}:{version}"


@dataclass
class Recommender:
    """Item profiles, the tuned classical policy and, when there is one, the learned policy.

    ``outside[row]`` marks the items the learned policy must not serve.
    ``learned_problem`` says why a learned policy that was asked for is not
    there (a missing or damaged file); every answer then carries a flag.
    ``item_flags`` are the calibration's remarks per item, passed on as flags.
    """

    profiles: tuple[ItemProfile, ...]
    classical: Policy
    classical_version: str
    learned: Policy | None = None
    learned_version: str | None = None
    outside: BoolArray | None = None
    learned_problem: str | None = None
    item_flags: dict[tuple[str, str], tuple[str, ...]] = field(default_factory=dict)
    profiles_date: dt.date | None = None
    settings: ServingSettings = field(default_factory=ServingSettings)

    def __post_init__(self) -> None:
        self._row = {
            _key(profile.item_id, profile.location_id): row
            for row, profile in enumerate(self.profiles)
        }
        # Looked up once: the code version comes from git, which is slow to ask.
        package = current_provenance().describe()
        self._version = f"{self.learned_version or self.classical_version} ({package})"

    # ------------------------------------------------------------------ loading

    @classmethod
    def from_folder(
        cls,
        folder: Path,
        *,
        policy: Path | None = None,
        settings: ServingSettings | None = None,
        progress: Callable[[str], None] | None = None,
    ) -> Recommender:
        """Load what ``calibrate`` or ``backtest`` wrote to a folder, and a policy file.

        The profiles must be readable: without them nothing can be
        recommended. A learned policy that cannot be read is not an error: the
        server starts on the classical policy and says so in every answer.
        """
        chosen = settings or ServingSettings()
        profiles_path = folder / PROFILES_FILE
        profiles = load_profiles(profiles_path)
        classical, classical_version = tuned_classical(folder, profiles, chosen, progress)
        learned: Policy | None = None
        learned_version = outside = problem = None
        if policy is not None:
            try:
                from replenishlab.learn import check_policy_range, load_policy

                loaded = load_policy(policy)
                outside = np.asarray(
                    [not check.in_range for check in check_policy_range(loaded, profiles)],
                    dtype=np.bool_,
                )
                learned, learned_version = loaded, f"learned:{file_version(policy)}"
            except Exception as error:  # a damaged file, a missing library: serve classical
                problem = f"{type(error).__name__}: {error}"
        flags: dict[tuple[str, str], tuple[str, ...]] = {}
        report = folder / CALIBRATION_FILE
        if report.is_file():
            try:
                for item in json.loads(report.read_text(encoding="utf-8")).get("items", []):
                    remarks = tuple(str(flag) for flag in item.get("flags", []))
                    if remarks:
                        flags[_key(str(item["item_id"]), str(item["location_id"]))] = remarks
            except (ValueError, KeyError, TypeError):
                flags = {}
        modified = dt.datetime.fromtimestamp(profiles_path.stat().st_mtime, tz=dt.UTC).date()
        return cls(
            profiles=tuple(profiles),
            classical=classical,
            classical_version=classical_version,
            learned=learned,
            learned_version=learned_version,
            outside=outside,
            learned_problem=problem,
            item_flags=flags,
            profiles_date=modified,
            settings=chosen,
        )

    # ------------------------------------------------------------------ describing

    @property
    def policy_version(self) -> str:
        return self._version

    def describe(self) -> dict[str, Any]:
        return {
            "items": len(self.profiles),
            "learned_policy": self.learned is not None,
            "learned_problem": self.learned_problem,
            "classical_policy": self.settings.classical,
            "policy_version": self.policy_version,
            "guard_band": None
            if self.settings.guard_band is None
            else {"low": self.settings.guard_band.low, "high": self.settings.guard_band.high},
        }

    def item(self, item_id: str, location_id: str = DEFAULT_LOCATION) -> dict[str, Any] | None:
        """The profile of an item and whether the learned policy may serve it."""
        row = self._row.get(_key(item_id, location_id))
        if row is None:
            return None
        return {
            "profile": profile_to_dict(self.profiles[row]),
            "in_training_range": None if self.outside is None else not bool(self.outside[row]),
            "flags": list(self.item_flags.get(_key(item_id, location_id), ())),
        }

    # ------------------------------------------------------------------ recommending

    def recommend(self, states: Sequence[ItemState]) -> list[Recommendation]:
        """One recommendation per state, in order. Never raises for a state it was given."""
        answers: dict[int, Recommendation] = {}
        by_day: dict[dt.date, list[int]] = {}
        for position, state in enumerate(states):
            if _key(state.item_id, state.location_id) in self._row:
                by_day.setdefault(state.as_of, []).append(position)
            else:
                answers[position] = self._nothing(
                    state, UNKNOWN_ITEM, "No recommendation: this item has no profile yet."
                )
        for day, positions in by_day.items():
            group = [states[position] for position in positions]
            try:
                made = self._recommend_day(day, group)
            except Exception:  # never a missing answer: say that nothing could be computed
                made = [
                    self._nothing(
                        state, INTERNAL_ERROR, "No recommendation: an internal error occurred."
                    )
                    for state in group
                ]
            answers.update(zip(positions, made, strict=True))
        return [answers[position] for position in range(len(states))]

    def would_order(
        self, states: Sequence[ItemState], profiles: Sequence[ItemProfile], policy: Policy
    ) -> list[float]:
        """What another policy would order in the very states a recommendation reads.

        ``policy`` holds one rule per item of ``profiles``, in their order (the
        company's stated rules, for instance), and every state is one of those
        items. Each quantity goes through the order constraints, as a
        recommendation does. One figure per state, in order.
        """
        position = {_key(p.item_id, p.location_id): row for row, p in enumerate(profiles)}
        quantities = [0.0] * len(states)
        by_day: dict[dt.date, list[int]] = {}
        for at, state in enumerate(states):
            by_day.setdefault(state.as_of, []).append(at)
        for day, where in by_day.items():
            group = [states[at] for at in where]
            index = np.asarray(
                [position[_key(state.item_id, state.location_id)] for state in group],
                dtype=np.int64,
            )
            batch = ItemBatch.from_profiles([profiles[int(row)] for row in index], 1)
            rule = policy.subset(index)
            rule.reset(batch)
            observation = self._observation(day, group, batch, rule.history_days)
            raw = np.asarray(rule.act(observation), dtype=np.float64)
            raw = np.where(np.isfinite(raw), np.maximum(raw, 0.0), 0.0)
            feasible = apply_constraints(raw, batch.pack_size, batch.moq, batch.max_order_qty)
            for at, quantity in zip(where, feasible, strict=True):
                quantities[at] = float(quantity)
        return quantities

    def _nothing(self, state: ItemState, flag: str, text: str) -> Recommendation:
        return Recommendation(
            recommendation_id=uuid.uuid4().hex,
            item_id=state.item_id,
            location_id=state.location_id,
            recommended_qty=None,
            target_level=None,
            raw_qty=None,
            reference_qty=None,
            learned_qty=None,
            source=NONE,
            flags=[flag],
            explanation=text,
            policy_version=self.policy_version,
        )

    def _observation(
        self, day: dt.date, states: Sequence[ItemState], batch: ItemBatch, history_days: int
    ) -> Observation:
        rows = len(states)
        longest = 1
        offsets: list[list[tuple[int, float]]] = []
        for state, profile in zip(states, batch.profiles, strict=True):
            typical = max(round(profile.lead_time_mean), 1)
            entries = []
            for order in state.open_orders:
                # What was due today or earlier has not arrived: count it for tomorrow.
                ahead = typical if order.expected is None else max((order.expected - day).days, 1)
                entries.append((ahead, order.quantity))
                longest = max(longest, ahead)
            offsets.append(entries)
        due = np.zeros((rows, longest))
        for row, entries in enumerate(offsets):
            for ahead, quantity in entries:
                due[row, ahead - 1] += quantity
        sales = empty = reported = None
        if history_days:
            sales = np.empty((rows, history_days))
            empty = np.zeros((rows, history_days), dtype=np.bool_)
            reported = np.zeros((rows, history_days), dtype=np.bool_)
            for row, (state, profile) in enumerate(zip(states, batch.profiles, strict=True)):
                known = np.asarray(state.recent_sales[-history_days:], dtype=np.float64)
                # Days the caller did not send count as an average day.
                filler = float(known.mean()) if known.size else profile.mean_daily_demand
                sales[row] = filler
                if known.size:
                    sales[row, -known.size :] = known
                    reported[row, -known.size :] = True
                    if state.recent_empty:
                        empty[row, -known.size :] = state.recent_empty[-known.size :]
        return snapshot_observation(
            batch,
            day,
            on_hand=[state.on_hand for state in states],
            backlog=[state.backlog for state in states],
            due=due,
            sales=sales,
            empty=empty,
            reported=reported,
            days_since_stockout=[0.0 if state.on_hand <= 0 else 365.0 for state in states],
        )

    def _recommend_day(self, day: dt.date, states: Sequence[ItemState]) -> list[Recommendation]:
        index = np.asarray(
            [self._row[_key(state.item_id, state.location_id)] for state in states],
            dtype=np.int64,
        )
        profiles = [self.profiles[int(row)] for row in index]
        batch = ItemBatch.from_profiles(profiles, 1)
        classical = self.classical.subset(index)
        classical.reset(batch)
        history = max(classical.history_days, self.learned.history_days if self.learned else 0)
        observation = self._observation(day, states, batch, history)

        def feasible(raw: FloatArray) -> FloatArray:
            return apply_constraints(raw, batch.pack_size, batch.moq, batch.max_order_qty)

        def cleaned(values: npt.ArrayLike) -> FloatArray:
            raw = np.asarray(values, dtype=np.float64)
            return np.where(np.isfinite(raw), np.maximum(raw, 0.0), 0.0)

        # What customers are already owed beyond stock on hand and on order is always
        # ordered. A rule with an order cap is tuned for steady selling, where that
        # never happens, and would otherwise answer a large shortfall with a small order.
        owed = np.maximum(-observation.position, 0.0)
        classical_raw = np.maximum(cleaned(classical.act(observation)), owed)
        reference = feasible(classical_raw)

        rows = len(states)
        served = np.zeros(rows, dtype=np.bool_)
        learned_raw = np.full(rows, np.nan)
        learned_factor = np.ones(rows)
        common: list[str] = []
        if self.learned_problem is not None:
            common.append(POLICY_UNAVAILABLE)
        if self.learned is not None:
            try:
                learned = self.learned.subset(index)
                learned.reset(batch)
                proposal = np.asarray(learned.act(observation), dtype=np.float64).reshape(rows)
                inside = (
                    np.ones(rows, dtype=np.bool_) if self.outside is None else ~self.outside[index]
                )
                served = inside & np.isfinite(proposal)
                learned_raw = np.where(np.isfinite(proposal), np.maximum(proposal, 0.0), np.nan)
                learned_factor = np.asarray(learned.forecast_factor(observation), dtype=np.float64)
            except Exception:  # the learned policy failed: the classical policy answers
                served = np.zeros(rows, dtype=np.bool_)
                common.append(POLICY_FAILED)
        chosen = np.where(served, np.nan_to_num(learned_raw), classical_raw)
        raw = np.maximum(chosen, owed)
        covering = raw > chosen + 1e-9
        quantity = feasible(raw)
        learned_qty = np.where(
            np.isfinite(learned_raw), feasible(np.nan_to_num(learned_raw)), np.nan
        )

        raised = np.zeros(rows, dtype=np.bool_)
        lowered = np.zeros(rows, dtype=np.bool_)
        band = self.settings.guard_band
        if band is not None:
            ceiling = np.full(rows, np.inf)
            for row, state in enumerate(states):
                suggested = state.erp_suggested_qty
                if suggested is None:
                    continue
                step = max(float(batch.pack_size[row]), float(batch.moq[row]), 1.0)
                low, high = band.low * suggested, max(band.high * suggested, suggested + step)
                kept = float(np.clip(quantity[row], low, high))
                raised[row] = kept > quantity[row] + 1e-9
                lowered[row] = kept < quantity[row] - 1e-9
                quantity[row], ceiling[row] = kept, high
            # Back to a feasible quantity, staying in the band: a raised one is rounded up
            # to whole packs, a lowered one down. Where rounding up would leave the band
            # (a pack larger than the band is wide), it is rounded down instead.

            def rounded(mode: Literal["up", "down"]) -> FloatArray:
                return apply_constraints(
                    quantity, batch.pack_size, batch.moq, batch.max_order_qty, rounding=mode
                )

            up, down = rounded("up"), rounded("down")
            quantity = np.where(
                raised & (up <= ceiling), up, np.where(raised | lowered, down, quantity)
            )
        clipped = raised | lowered

        position = observation.position
        # Where the rule that answers follows recent sales, the sentence shows the
        # forecast it really used.
        followed = np.where(served, learned_factor, classical.forecast_factor(observation))
        with_reference = explain(
            _Given(raw),
            observation,
            reference=classical,
            reference_name="The classical rule",
            forecast_factor=followed,
        )
        without = explain(_Given(raw), observation, reference_name=None, forecast_factor=followed)
        stale = (
            self.profiles_date is not None
            and (day - self.profiles_date).days > self.settings.stale_after_days
        )
        asked_for_learned = self.learned is not None or self.learned_problem is not None
        answers = []
        for row, state in enumerate(states):
            flags = list(common)
            if self.learned is not None and self.outside is not None and self.outside[index[row]]:
                flags.append(OUT_OF_RANGE)
            if stale:
                flags.append(STALE)
            flags.extend(self.item_flags.get(_key(state.item_id, state.location_id), ()))
            if covering[row] or (not served[row] and owed[row] > 0):
                flags.append(COVERS_OWED)
            text = (with_reference if served[row] else without)[row].text
            if owed[row] > 0:
                text += (
                    f" At least {owed[row]:g} is ordered, to cover what customers are "
                    "already owed beyond the stock on hand and on order."
                )
            source = LEARNED if served[row] else FALLBACK if asked_for_learned else CLASSICAL
            if clipped[row]:
                source = CLIPPED
                text += (
                    f" {'Raised' if raised[row] else 'Lowered'} to {quantity[row]:g} by the "
                    f"guard band around the ERP's suggestion of {state.erp_suggested_qty:g}."
                )
            answers.append(
                Recommendation(
                    recommendation_id=uuid.uuid4().hex,
                    item_id=state.item_id,
                    location_id=state.location_id,
                    recommended_qty=float(quantity[row]),
                    target_level=float(position[row] + raw[row]),
                    raw_qty=float(raw[row]),
                    reference_qty=float(reference[row]),
                    learned_qty=None if np.isnan(learned_qty[row]) else float(learned_qty[row]),
                    source=source,
                    flags=flags,
                    explanation=text,
                    policy_version=self.policy_version,
                )
            )
        return answers
