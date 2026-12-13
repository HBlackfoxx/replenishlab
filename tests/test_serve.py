"""The policy server: recommendations, the safety chain, the decision log, HTTP.

Requirements FR-SRV-01 to FR-SRV-04 and FR-SRV-06; policy specification,
section 4; architecture specification, section 7.
"""

from __future__ import annotations

import contextlib
import datetime as dt
import json
import threading
import time
import urllib.error
import urllib.request
from collections.abc import Iterator
from pathlib import Path
from typing import Any, ClassVar

import numpy as np
import pandas as pd
import pytest
from pydantic import ValidationError
from typer.testing import CliRunner

from replenishlab.calibrate import save_profiles
from replenishlab.cli import app as cli
from replenishlab.evaluate.study import SENSING
from replenishlab.evaluate.suites import instance, lost_sales_testbed
from replenishlab.policies import BaseStock, CappedBaseStock, Newsvendor, Policy
from replenishlab.policies.base import FloatArray
from replenishlab.policies.sensing import WINDOW_DAYS
from replenishlab.serve import (
    DecisionLog,
    GuardBand,
    ItemState,
    OpenOrder,
    Recommender,
    ServingSettings,
    export_log,
)
from replenishlab.serve.recommender import CLASSICAL_FILE, PROFILES_FILE
from replenishlab.sim import ItemBatch, ItemProfile, Observation
from replenishlab.sim.snapshot import snapshot_observation

TODAY = dt.date(2026, 12, 10)
QUICK = ServingSettings(tune_scenarios=2, tune_days=120)


def profiles() -> list[ItemProfile]:
    packed = instance("poisson", 9, 2, pack_size=6.0, moq=12.0)
    packed = ItemProfile(**{**packed.__dict__, "item_id": "packed"})
    return [*lost_sales_testbed()[:4], packed]


def state(item_id: str, on_hand: float = 0.0, **more: Any) -> ItemState:
    return ItemState(item_id=item_id, as_of=TODAY, on_hand=on_hand, **more)


class Broken(Policy):
    name: ClassVar[str] = "broken"

    def act(self, observation: Observation) -> FloatArray:
        raise RuntimeError("the network is on fire")


class Partly(Policy):
    """Answers for every row but the first, where it has no number."""

    name: ClassVar[str] = "partly"

    def act(self, observation: Observation) -> FloatArray:
        quantity = np.full(observation.batch.size, 7.0)
        quantity[0] = np.nan
        return quantity


@pytest.fixture(scope="module")
def folder(tmp_path_factory: pytest.TempPathFactory) -> Path:
    path = tmp_path_factory.mktemp("serving")
    save_profiles(path / PROFILES_FILE, profiles(), dataset="test")
    return path


@pytest.fixture(scope="module")
def recommender(folder: Path) -> Recommender:
    return Recommender.from_folder(folder, settings=QUICK)


# --------------------------------------------------------------------------- snapshot


def test_a_reported_state_reads_like_a_simulated_day() -> None:
    items = profiles()[:2]
    batch = ItemBatch.from_profiles(items, 1)
    observation = snapshot_observation(
        batch,
        TODAY,
        on_hand=[10, 0],
        backlog=[0, 2],
        due=[[0, 5, 0], [4, 0, 1]],
        sales=[[1, 2, 3, 4], [0, 0, 8, 0]],
    )
    assert list(observation.on_order) == [5, 5]
    assert list(observation.position) == [15, 3]
    assert observation.arrivals().tolist() == [[0, 0, 5, 0], [0, 4, 0, 1]]
    assert list(observation.arriving_within(1)) == [0, 4]
    assert list(observation.mean_sales(2)) == [3.5, 4.0]
    assert list(observation.mean_sales(4)) == [2.5, 2.0]
    assert observation.weekday == TODAY.weekday()
    assert observation.day_of_year == TODAY.timetuple().tm_yday - 1
    assert (observation.mu_pi > 0).all()
    plain = snapshot_observation(batch, TODAY, on_hand=[1, 2])
    assert list(plain.on_order) == [0, 0]
    with pytest.raises(RuntimeError, match="sales history"):
        plain.mean_sales(7)


# --------------------------------------------------------------------------- recommender


def test_the_classical_policy_answers_when_there_is_no_learned_one(
    recommender: Recommender,
) -> None:
    first, packed, unknown = recommender.recommend(
        [state("poisson-p4-L1", 3), state("packed", 0), state("nowhere", 5)]
    )
    assert first.source == "classical"
    assert first.recommended_qty == first.reference_qty
    assert first.recommended_qty is not None and first.recommended_qty > 0
    assert first.target_level == pytest.approx(3 + (first.raw_qty or 0))
    assert first.learned_qty is None
    assert first.flags == []
    assert first.explanation.startswith("Order ")
    assert "would order" not in first.explanation  # nothing to compare the classical rule with
    assert packed.recommended_qty is not None
    assert packed.recommended_qty % 6 == 0 and packed.recommended_qty >= 12
    assert unknown.recommended_qty is None
    assert unknown.source == "no_recommendation"
    assert unknown.flags == ["unknown_item"]
    assert len({first.recommendation_id, packed.recommendation_id, unknown.recommendation_id}) == 3
    # The default classical rule follows recent sales (decision D100); a caller that
    # sends none, as here, gets the tuned newsvendor rule it is built on.
    assert ServingSettings().classical == SENSING
    assert f"{SENSING}:" in first.policy_version
    assert recommender.recommend([]) == []


def test_stock_on_hand_and_on_order_lower_the_order(recommender: Recommender) -> None:
    empty, stocked, incoming = recommender.recommend(
        [
            state("poisson-p4-L1", 0),
            state("poisson-p4-L1", 4),
            state("poisson-p4-L1", 0, open_orders=[OpenOrder(quantity=4)]),
        ]
    )
    assert empty.recommended_qty is not None and stocked.recommended_qty is not None
    assert stocked.recommended_qty <= empty.recommended_qty
    assert incoming.recommended_qty == stocked.recommended_qty
    # States of different days are answered together, each with its own calendar.
    later = ItemState(item_id="poisson-p4-L1", as_of=TODAY + dt.timedelta(days=3), on_hand=0)
    both = recommender.recommend([state("poisson-p4-L1", 0), later])
    assert [answer.item_id for answer in both] == ["poisson-p4-L1"] * 2


def test_what_customers_are_owed_is_always_ordered(recommender: Recommender) -> None:
    capped = Recommender(
        profiles=recommender.profiles,
        classical=CappedBaseStock([20.0] * 5, [6.0] * 5),
        classical_version="c:1",
    )
    usual, short, covered = capped.recommend(
        [
            state("poisson-p4-L1", 2),
            state("poisson-p4-L1", 2, backlog=60),
            state("poisson-p4-L1", 2, backlog=60, open_orders=[OpenOrder(quantity=80)]),
        ]
    )
    assert (usual.recommended_qty, usual.flags) == (6, [])  # the cap binds, as tuned
    # 58 short: the cap of 6 must not stand between customers and their orders.
    assert short.recommended_qty == 58
    assert short.reference_qty == 58
    assert short.flags == ["covers_owed_demand"]
    assert "At least 58 is ordered" in short.explanation
    # Once enough is on its way the usual rule applies again.
    assert covered.flags == []
    assert covered.recommended_qty == 0


def test_the_tuned_policy_is_kept_beside_the_profiles(folder: Path) -> None:
    said: list[str] = []
    first = Recommender.from_folder(folder, settings=QUICK, progress=said.append)
    assert (folder / CLASSICAL_FILE).is_file()
    assert said == []  # the module fixture tuned it already
    other = ServingSettings(tune_scenarios=3, tune_days=120)
    again = Recommender.from_folder(folder, settings=other, progress=said.append)
    assert said == [f"tuning {SENSING} on 5 items ..."]
    assert again.classical_version.startswith(f"{SENSING}:")
    assert first.classical_version.startswith(f"{SENSING}:")
    former = ServingSettings(classical="capped_base_stock", tune_scenarios=2, tune_days=120)
    kept = Recommender.from_folder(folder, settings=former)
    assert kept.classical_version.startswith("capped_base_stock:")
    Recommender.from_folder(folder, settings=QUICK)  # leave the folder as the fixture made it
    with pytest.raises(ValueError, match="unknown classical policy"):
        Recommender.from_folder(folder, settings=ServingSettings(classical="magic"))
    plain = Recommender.from_folder(folder, settings=ServingSettings(classical="newsvendor"))
    assert plain.recommend([state("poisson-p4-L1")])[0].source == "classical"


def test_the_classical_rule_can_follow_the_sales_the_caller_sends(tmp_path: Path) -> None:
    """Requirement FR-POL-12 through the server, with the days that ended empty."""
    items = lost_sales_testbed()[:2]
    save_profiles(tmp_path / PROFILES_FILE, items, dataset="test")
    settings = ServingSettings(classical=SENSING, tune_scenarios=2, tune_days=120)
    following = Recommender.from_folder(tmp_path, settings=settings)
    name, usual = items[0].item_id, items[0].mean_daily_demand

    def quantity(sales: float, corrected: bool, **more: Any) -> float:
        answer = following.recommend([state(name, recent_sales=[sales] * WINDOW_DAYS, **more)])[0]
        assert answer.policy_version.startswith(SENSING)
        assert answer.recommended_qty is not None
        # The sentence says that the forecast was corrected when it was, and only then.
        assert ("follows recent sales" in answer.explanation) == corrected
        return answer.recommended_qty

    as_usual = quantity(usual, corrected=False)
    assert quantity(3 * usual, corrected=True) > as_usual > quantity(0.0, corrected=True)
    # With the shelf empty on those days, selling nothing does not lower the order.
    assert quantity(0.0, corrected=False, recent_empty=[True] * WINDOW_DAYS) == as_usual
    # A week of sales alone: the three weeks nobody sent are evidence of nothing.
    week = state(name, recent_sales=[usual] * 7)
    assert following.recommend([week])[0].recommended_qty == as_usual

    with pytest.raises(ValidationError, match="recent_empty"):
        state(name, recent_empty=[True])


def test_the_safety_chain_keeps_out_of_range_items_on_the_classical_policy(
    recommender: Recommender,
) -> None:
    outside = np.asarray([False, True, False, False, False], dtype=np.bool_)
    served = Recommender(
        profiles=recommender.profiles,
        classical=recommender.classical,
        classical_version="c:1",
        learned=BaseStock([30.0] * 5),
        learned_version="learned:abc",
        outside=outside,
    )
    inside, out = served.recommend([state("poisson-p4-L1", 2), state("poisson-p4-L2", 2)])
    assert inside.source == "learned"
    assert inside.recommended_qty == 28
    assert inside.learned_qty == 28
    assert inside.flags == []
    assert "The classical rule would order" in inside.explanation
    assert out.source == "classical_fallback"
    assert out.flags == ["out_of_training_range"]
    assert out.recommended_qty == out.reference_qty
    assert out.learned_qty == 28  # what it would have said is still logged
    assert served.item("poisson-p4-L2") is not None
    assert served.item("poisson-p4-L2")["in_training_range"] is False  # type: ignore[index]
    assert served.item("nowhere") is None
    assert inside.policy_version.startswith("learned:abc (")


def test_a_failing_learned_policy_never_costs_a_recommendation(recommender: Recommender) -> None:
    def with_learned(learned: Policy) -> Recommender:
        return Recommender(
            profiles=recommender.profiles,
            classical=recommender.classical,
            classical_version="c:1",
            learned=learned,
            learned_version="learned:abc",
        )

    states = [state("poisson-p4-L1", 2), state("poisson-p4-L2", 2)]
    reference = recommender.recommend(states)
    for answer, expected in zip(with_learned(Broken()).recommend(states), reference, strict=True):
        assert answer.source == "classical_fallback"
        assert answer.flags == ["learned_policy_failed"]
        assert answer.recommended_qty == expected.recommended_qty
    first, second = with_learned(Partly()).recommend(states)
    assert first.source == "classical_fallback"  # no number for this row
    assert first.recommended_qty == reference[0].recommended_qty
    assert second.source == "learned"
    assert second.recommended_qty == 7


def test_a_damaged_policy_file_does_not_stop_the_server(folder: Path, tmp_path: Path) -> None:
    damaged = tmp_path / "policy.pt"
    damaged.write_bytes(b"not a policy at all")
    loaded = Recommender.from_folder(folder, policy=damaged, settings=QUICK)
    assert loaded.learned is None
    assert loaded.learned_problem is not None
    (answer,) = loaded.recommend([state("poisson-p4-L1", 2)])
    assert answer.source == "classical_fallback"
    assert answer.flags == ["learned_policy_unavailable"]
    assert answer.recommended_qty is not None
    missing = Recommender.from_folder(folder, policy=tmp_path / "gone.pt", settings=QUICK)
    assert missing.recommend([state("poisson-p4-L1", 2)])[0].flags == ["learned_policy_unavailable"]
    assert missing.describe()["learned_policy"] is False


def test_a_saved_policy_is_served_for_the_items_it_was_trained_on(
    folder: Path, tmp_path: Path
) -> None:
    pytest.importorskip("torch")
    from replenishlab.learn import HeadConfig, LearnedPolicy, PolicyNet, save_policy
    from replenishlab.learn.features import N_FEATURES

    head = HeadConfig()
    untrained = LearnedPolicy(PolicyNet(N_FEATURES, head.n_outputs, (8,)), head)
    file = tmp_path / "policy.pt"
    metadata = {"config": {}, "validation": {}, "trained_items": ["poisson-p4-L1", "packed"]}
    save_policy(file, untrained, metadata)
    loaded = Recommender.from_folder(folder, policy=file, settings=QUICK)
    assert loaded.learned_problem is None
    inside, outside = loaded.recommend(
        [state("poisson-p4-L1", 2, recent_sales=[5, 4, 6]), state("poisson-p4-L2", 2)]
    )
    assert inside.source == "learned"
    assert inside.recommended_qty is not None and inside.recommended_qty > 0
    assert outside.source == "classical_fallback"
    assert outside.flags == ["out_of_training_range"]
    assert loaded.policy_version.startswith("learned:")


def test_the_guard_band_keeps_recommendations_near_the_erp_suggestion(
    recommender: Recommender,
) -> None:
    banded = Recommender(
        profiles=recommender.profiles,
        classical=BaseStock([40.0, 40.0, 40.0, 40.0, 40.0]),
        classical_version="c:1",
        settings=ServingSettings(guard_band=GuardBand(0.5, 2.0)),
    )
    free, high, low, zero, packed, packed_up = banded.recommend(
        [
            state("poisson-p4-L1", 0),
            state("poisson-p4-L1", 0, erp_suggested_qty=10),
            state("poisson-p4-L1", 38, erp_suggested_qty=10),
            state("poisson-p4-L1", 0, erp_suggested_qty=0),
            state("packed", 0, erp_suggested_qty=10),
            state("packed", 38, erp_suggested_qty=30),
        ]
    )
    assert (free.recommended_qty, free.source) == (40, "classical")  # no suggestion, no band
    assert (high.recommended_qty, high.source) == (20, "guard_band_clipped")
    assert "Lowered to 20 by the guard band around the ERP's suggestion of 10" in high.explanation
    assert high.raw_qty == 40  # what was asked before the band is still told
    assert (low.recommended_qty, low.source) == (5, "guard_band_clipped")
    assert "Raised to 5 by the guard band" in low.explanation
    # A suggestion of zero still leaves room for the smallest order.
    assert (zero.recommended_qty, zero.source) == (1, "guard_band_clipped")
    # Band 5 to 22 (the suggestion plus one minimum order); packs of 6 from 12: 18.
    assert (packed.recommended_qty, packed.source) == (18, "guard_band_clipped")
    # Raised to the band's floor of 15, then up to whole packs: 18, not down to 12.
    assert (packed_up.recommended_qty, packed_up.source) == (18, "guard_band_clipped")
    with pytest.raises(ValueError, match="guard band"):
        GuardBand(1.5, 2.0)


def test_old_profiles_and_calibration_remarks_become_flags(folder: Path, tmp_path: Path) -> None:
    copy = tmp_path / "serving"
    copy.mkdir()
    for name in (PROFILES_FILE, CLASSICAL_FILE):
        (copy / name).write_bytes((folder / name).read_bytes())
    report = {
        "items": [
            {
                "item_id": "poisson-p4-L1",
                "location_id": "MAIN",
                "flags": ["no_stockout_information"],
            }
        ]
    }
    (copy / "calibration_report.json").write_text(json.dumps(report), encoding="utf-8")
    loaded = Recommender.from_folder(copy, settings=QUICK)
    late = ItemState(item_id="poisson-p4-L1", as_of=TODAY + dt.timedelta(days=400), on_hand=1)
    (now,) = loaded.recommend(
        [ItemState(item_id="poisson-p4-L1", as_of=dt.date.today(), on_hand=1)]
    )
    (later,) = loaded.recommend([late])
    assert now.flags == ["no_stockout_information"]
    assert later.flags == ["stale_profile", "no_stockout_information"]
    assert loaded.item("poisson-p4-L1")["flags"] == ["no_stockout_information"]  # type: ignore[index]


# --------------------------------------------------------------------------- decision log


def test_decisions_are_linked_to_their_recommendation(
    recommender: Recommender, tmp_path: Path
) -> None:
    path = tmp_path / "log" / "decisions.sqlite"
    log = DecisionLog(path)
    states = [
        state("poisson-p4-L1", 2, erp_suggested_qty=6, open_orders=[OpenOrder(quantity=3)]),
        state("poisson-p4-L2", 0),
    ]
    made = recommender.recommend(states)
    asked = dt.datetime(2026, 12, 10, 8, 0, tzinfo=dt.UTC)
    log.record(states, made, at=asked)
    by_id = log.decide(
        item_id="poisson-p4-L1",
        location_id="MAIN",
        quantity=5,
        recommendation_id=made[0].recommendation_id,
        decided_at=asked + dt.timedelta(hours=2),
        order_reference="P00042",
    )
    assert by_id == made[0].recommendation_id
    # Without an id, the item's latest recommendation before the decision is taken.
    by_item = log.decide(
        item_id="poisson-p4-L2", location_id="MAIN", quantity=9, decided_at=asked + dt.timedelta(1)
    )
    assert by_item == made[1].recommendation_id
    # An id the log does not know falls back to the item; a second line adds up.
    again = log.decide(
        item_id="poisson-p4-L1",
        location_id="MAIN",
        quantity=2,
        recommendation_id="made-up",
        decided_at=asked + dt.timedelta(hours=3),
    )
    assert again == made[0].recommendation_id
    assert log.decide(item_id="nowhere", location_id="MAIN", quantity=1) is None
    too_late = log.decide(
        item_id="poisson-p4-L2", location_id="MAIN", quantity=1, decided_at=asked + dt.timedelta(30)
    )
    assert too_late is None
    assert log.counts() == {"recommendations": 2, "decisions": 5, "linked_decisions": 3}
    assert log.outcome(made[0].recommendation_id, receipt_date=TODAY, sales=11.0, stockout_days=1)
    assert not log.outcome("made-up", sales=1.0)

    frame = log.export().set_index("item_id")
    first = frame.loc["poisson-p4-L1"]
    assert first["planner_qty"] == 7
    assert first["orders"] == 2
    assert first["on_order"] == 3
    assert first["erp_suggested_qty"] == 6
    assert first["recommended_qty"] == made[0].recommended_qty
    assert json.loads(str(first["outcome"])) == {
        "receipt_date": TODAY.isoformat(),
        "sales": 11.0,
        "stockout_days": 1,
    }
    assert json.loads(str(first["state"]))["open_orders"] == [{"quantity": 3.0, "expected": None}]
    assert frame.loc["poisson-p4-L2", "planner_qty"] == 9
    assert not {"user", "user_id", "planner"} & set(frame.columns)  # who decided is not stored
    log.close()

    reopened = DecisionLog(path)  # the log survives a restart
    assert reopened.counts()["recommendations"] == 2
    reopened.close()
    out = tmp_path / "export.parquet"
    assert export_log(path, out) == 2
    assert pd.read_parquet(out)["planner_qty"].tolist() == [7.0, 9.0]
    assert export_log(path, tmp_path / "export.csv") == 2
    with pytest.raises(FileNotFoundError):
        export_log(tmp_path / "missing.sqlite", out)


# --------------------------------------------------------------------------- HTTP


@contextlib.contextmanager
def running(application: Any) -> Iterator[str]:
    """Serve an application on a free local port for the length of a test."""
    import uvicorn

    config = uvicorn.Config(application, host="127.0.0.1", port=0, log_level="error")
    server = uvicorn.Server(config)
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    while not server.started:
        time.sleep(0.02)
    port = server.servers[0].sockets[0].getsockname()[1]
    try:
        yield f"http://127.0.0.1:{port}"
    finally:
        server.should_exit = True
        thread.join(10)


def call(
    base: str, method: str, path: str, body: object = None, token: str | None = None
) -> tuple[int, Any]:
    headers = {"Content-Type": "application/json"}
    if token is not None:
        headers["Authorization"] = f"Bearer {token}"
    data = None if body is None else json.dumps(body).encode()
    request = urllib.request.Request(base + path, data=data, method=method, headers=headers)
    try:
        with urllib.request.urlopen(request, timeout=30) as response:
            return response.status, json.loads(response.read())
    except urllib.error.HTTPError as error:
        with error:  # the error carries the open response
            return error.code, json.loads(error.read())


def test_the_server_answers_over_http_and_logs(recommender: Recommender) -> None:
    pytest.importorskip("fastapi")
    from replenishlab.serve.app import Server, create_app

    log = DecisionLog()
    with running(create_app(Server(recommender, log))) as base:
        status, health = call(base, "GET", "/v1/health")
        assert status == 200
        assert health["status"] == "ok"
        assert health["items"] == 5
        assert health["learned_policy"] is False
        assert health["can_refresh"] is False

        items = [
            {
                "item_id": "poisson-p4-L1",
                "as_of": "2026-12-10",
                "on_hand": 2,
                "erp_suggested_qty": 4,
            },
            {"item_id": "nowhere", "as_of": "2026-12-10", "on_hand": 0},
        ]
        status, answer = call(base, "POST", "/v1/recommendations", {"items": items})
        assert status == 200
        known, unknown = answer["recommendations"]
        assert known["source"] == "classical"
        assert known["recommended_qty"] > 0
        assert unknown["recommended_qty"] is None
        assert unknown["flags"] == ["unknown_item"]

        decisions = [
            {
                "item_id": "poisson-p4-L1",
                "quantity": 6,
                "recommendation_id": known["recommendation_id"],
                "order_reference": "P00007",
            },
            {"item_id": "elsewhere", "quantity": 1},
        ]
        status, recorded = call(base, "POST", "/v1/decisions", {"decisions": decisions})
        assert (status, recorded["recorded"], recorded["linked"]) == (200, 2, 1)
        assert recorded["recommendation_ids"] == [known["recommendation_id"], None]

        status, item = call(base, "GET", "/v1/items/poisson-p4-L1")
        assert status == 200
        assert item["profile"]["item_id"] == "poisson-p4-L1"
        assert call(base, "GET", "/v1/items/nowhere")[0] == 404
        assert call(base, "POST", "/v1/profiles/refresh")[0] == 409
        # A request that cannot be read is refused as a whole, with the reason.
        bad = [{"item_id": "x", "as_of": "yesterday", "on_hand": -1, "user": "someone"}]
        assert call(base, "POST", "/v1/recommendations", {"items": bad})[0] == 422
        assert call(base, "GET", "/v1/health")[1]["log"] == {
            "recommendations": 2,
            "decisions": 2,
            "linked_decisions": 1,
        }
    exported = log.export()
    log.close()
    assert exported.set_index("item_id").loc["poisson-p4-L1", "planner_qty"] == 6


def test_a_token_protects_everything_but_the_health_check(recommender: Recommender) -> None:
    pytest.importorskip("fastapi")
    from replenishlab.serve.app import Server, create_app

    body = {"items": [{"item_id": "poisson-p4-L1", "as_of": "2026-12-10", "on_hand": 2}]}
    log = DecisionLog()
    with running(create_app(Server(recommender, log, token="s3cret"))) as base:
        assert call(base, "GET", "/v1/health")[0] == 200
        assert call(base, "POST", "/v1/recommendations", body)[0] == 401
        assert call(base, "POST", "/v1/recommendations", body, token="wrong")[0] == 401
        assert call(base, "POST", "/v1/decisions", {"decisions": []})[0] == 401
        assert call(base, "GET", "/v1/items/poisson-p4-L1")[0] == 401
        assert call(base, "POST", "/v1/recommendations", body, token="s3cret")[0] == 200
    assert log.counts()["recommendations"] == 1  # only the authorized call was answered
    log.close()


def test_refreshing_replaces_the_profiles_or_changes_nothing(recommender: Recommender) -> None:
    pytest.importorskip("fastapi")
    from replenishlab.serve.app import Server, create_app

    smaller = Recommender(
        profiles=recommender.profiles[:2],
        classical=Newsvendor(),
        classical_version="newsvendor",
    )
    outcomes: list[Recommender | Exception] = [smaller, RuntimeError("the export is empty")]

    def refresh() -> Recommender:
        result = outcomes.pop(0)
        if isinstance(result, Exception):
            raise result
        return result

    log = DecisionLog()
    with running(create_app(Server(recommender, log, refresh=refresh))) as base:
        assert call(base, "GET", "/v1/health")[1]["can_refresh"] is True
        status, answer = call(base, "POST", "/v1/profiles/refresh")
        assert (status, answer["status"], answer["items"]) == (200, "refreshed", 2)
        status, answer = call(base, "POST", "/v1/profiles/refresh")
        assert status == 422
        assert "the export is empty" in answer["detail"]
        assert call(base, "GET", "/v1/health")[1]["items"] == 2  # still the last good ones
    log.close()


# --------------------------------------------------------------------------- commands


def test_serve_command_starts_a_server_for_a_run_folder(
    folder: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    uvicorn = pytest.importorskip("uvicorn")
    started: dict[str, Any] = {}

    def run(application: Any, **options: Any) -> None:
        started.update(options, application=application)

    monkeypatch.setattr(uvicorn, "run", run)
    monkeypatch.setenv("REPLENISHLAB_TOKEN", "s3cret")
    arguments = ["serve", str(folder), "--port", "8123", "--guard-band", "0.5:2"]
    result = CliRunner().invoke(cli, arguments)
    assert result.exit_code == 0, result.output
    assert "Serving 5 items" in result.output
    assert "token: required" in result.output
    assert (started["host"], started["port"]) == ("127.0.0.1", 8123)
    assert (folder / "decisions.sqlite").is_file()

    refused = CliRunner().invoke(cli, ["serve", str(folder / "nowhere")])
    assert refused.exit_code == 2
    assert "cannot be served" in refused.output
    wrong = CliRunner().invoke(cli, ["serve", str(folder), "--guard-band", "2"])
    assert wrong.exit_code == 2


def test_export_decisions_command(recommender: Recommender, tmp_path: Path) -> None:
    log = DecisionLog(tmp_path / "decisions.sqlite")
    states = [state("poisson-p4-L1", 2)]
    log.record(states, recommender.recommend(states))
    log.close()
    out = tmp_path / "decisions.csv"
    result = CliRunner().invoke(cli, ["export-decisions", str(tmp_path), "--out", str(out)])
    assert result.exit_code == 0, result.output
    assert "1 recommendations written" in result.output
    assert pd.read_csv(out)["item_id"].tolist() == ["poisson-p4-L1"]
    missing = CliRunner().invoke(cli, ["export-decisions", str(tmp_path / "x"), "--out", str(out)])
    assert missing.exit_code == 2
