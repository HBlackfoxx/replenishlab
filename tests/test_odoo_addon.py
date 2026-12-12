"""The Odoo add-on, as far as it can be checked without Odoo (FR-SRV-05).

Two things are checked. The part of the add-on that talks to the policy
server is plain Python and is run here against a real server. The rest (the
models and views that only Odoo can load) is read as source: what it writes,
what it never calls, and whether its files hang together.
"""

from __future__ import annotations

import ast
import datetime as dt
import importlib.util
import re
import xml.etree.ElementTree as ElementTree
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest

from replenishlab.calibrate import save_profiles
from replenishlab.evaluate.suites import lost_sales_testbed
from replenishlab.serve import DecisionLog, Recommender, ServingSettings
from replenishlab.serve.recommender import PROFILES_FILE
from tests.test_serve import running

ADDON = Path(__file__).parents[1] / "connectors" / "odoo" / "replenishlab_shadow"
TODAY = dt.date(2026, 12, 10)

FORBIDDEN_CALLS = {
    "create",
    "unlink",
    "copy",
    "button_confirm",
    "button_cancel",
    "button_draft",
    "action_replenish",
    "action_replenish_auto",
    "_procure_orderpoint_confirm",
    "action_rfq_send",
}


def load_client() -> ModuleType:
    spec = importlib.util.spec_from_file_location("replenishlab_shadow_client", ADDON / "client.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def client() -> ModuleType:
    return load_client()


@pytest.fixture(scope="module")
def recommender(tmp_path_factory: pytest.TempPathFactory) -> Recommender:
    folder = tmp_path_factory.mktemp("serving")
    save_profiles(folder / PROFILES_FILE, lost_sales_testbed()[:3], dataset="test")
    return Recommender.from_folder(
        folder, settings=ServingSettings(tune_scenarios=2, tune_days=120)
    )


# --------------------------------------------------------------------------- the client


def test_the_add_on_and_the_server_understand_each_other(
    client: Any, recommender: Recommender
) -> None:
    pytest.importorskip("fastapi")
    from replenishlab.serve.app import Server, create_app

    log = DecisionLog()
    states = [
        client.item_state(
            "poisson-p4-L1",
            TODAY,
            on_hand=3,
            open_orders=[(4, TODAY + dt.timedelta(days=1)), (2, None), (0, None)],
            recent_sales=client.daily_sales([(TODAY - dt.timedelta(days=1), 5.0)], TODAY),
            erp_suggested_qty=6,
            committed=2,
            recent_empty=client.empty_days(3, [(TODAY - dt.timedelta(days=1), -5.0)], TODAY),
        ),
        client.item_state("not-calibrated", TODAY, on_hand=-2),  # Odoo allows negative stock
    ]
    assert states[1]["on_hand"] == 0
    assert (states[0]["backlog"], states[1]["backlog"]) == (2, 0)
    assert len(states[0]["open_orders"]) == 2
    assert not any(states[0]["recent_empty"])
    with running(create_app(Server(recommender, log, token="s3cret"))) as url:
        answers = client.fetch_recommendations(url, "s3cret", states)
        assert set(answers) == {"poisson-p4-L1", "not-calibrated"}
        now = dt.datetime(2026, 12, 10, 9, 0)
        known = client.rule_values(answers["poisson-p4-L1"], now)
        assert known["rl_has_recommendation"] is True
        assert known["rl_recommended_qty"] >= 0
        assert known["rl_source"] == "classical"
        assert known["rl_explanation"].startswith("Order")
        assert known["rl_recommendation_id"]
        unknown = client.rule_values(answers["not-calibrated"], now)
        assert unknown["rl_has_recommendation"] is False
        assert unknown["rl_flags"] == "unknown_item"

        decisions = [
            client.decision("poisson-p4-L1", 8, known["rl_recommendation_id"], "P00042"),
            client.decision("never-asked-about", 1),
        ]
        assert not {"user", "user_id", "buyer"} & set(decisions[0])
        assert client.send_decisions(url, "s3cret", decisions) == 1
        assert client.send_decisions(url, "s3cret", []) == 0
        with pytest.raises(client.ServerError, match="HTTP 401"):
            client.fetch_recommendations(url, "wrong", states)
    exported = log.export().set_index("item_id")
    assert exported.loc["poisson-p4-L1", "planner_qty"] == 8
    assert exported.loc["poisson-p4-L1", "erp_suggested_qty"] == 6
    log.close()

    # The server is stopped now: the planner gets Odoo's own quantity and a flag, no error.
    with pytest.raises(client.ServerError, match="could not be reached"):
        client.fetch_recommendations(url, "s3cret", states, timeout=2)
    with pytest.raises(client.ServerError, match="no server address"):
        client.fetch_recommendations("", "", states)
    shown = client.fallback_values(6.0, now)
    assert shown["rl_recommended_qty"] == 6.0
    assert shown["rl_has_recommendation"] is False
    assert shown["rl_source"] == "odoo_fallback"
    assert shown["rl_flags"] == "server_unreachable"
    assert "Odoo's own" in shown["rl_explanation"]
    assert set(shown) == set(known)
    assert all(name.startswith("rl_") for name in shown)


def test_daily_sales_cover_the_days_before_today(client: Any) -> None:
    moves = [
        (TODAY - dt.timedelta(days=1), 4.0),
        (TODAY - dt.timedelta(days=1), 2.0),
        (TODAY - dt.timedelta(days=3), 5.0),
        (TODAY - dt.timedelta(days=3), -7.0),  # a return larger than the day's deliveries
        (TODAY, 9.0),  # today is not over
        (TODAY - dt.timedelta(days=40), 9.0),  # too old
    ]
    sales = client.daily_sales(moves, TODAY, days=5)
    assert sales == [0.0, 0.0, 0.0, 0.0, 6.0]
    assert len(client.daily_sales([], TODAY)) == client.SALES_DAYS


def test_empty_days_are_worked_out_backwards_from_the_stock_today(client: Any) -> None:
    """Odoo keeps no daily stock level: today's stock less all that moved since."""

    def ago(days: int) -> dt.date:
        return TODAY - dt.timedelta(days=days)

    moves = [
        (ago(5), -6.0),  # sold the last six: the shelf is empty that evening
        (ago(4), -0.0),
        (ago(3), 10.0),  # a receipt
        (ago(3), -2.0),
        (ago(1), -8.0),  # sold out again
        (TODAY, 5.0),  # received this morning: yesterday still ended empty
        (ago(40), 99.0),  # too old to matter
    ]
    # Closing stock, oldest first: 6 (before the window), 0, 0, 8, 8, 0; today 5.
    assert client.empty_days(5.0, moves, TODAY, days=5) == [True, True, False, False, True]
    assert client.empty_days(5.0, moves, TODAY, days=6)[0] is False
    # Negative stock, which Odoo allows, is an empty shelf too.
    assert client.empty_days(-1.0, [], TODAY, days=2) == [True, True]
    assert client.empty_days(3.0, [], TODAY) == [False] * client.SALES_DAYS

    sales = client.daily_sales([(day, -quantity) for day, quantity in moves if quantity < 0], TODAY)
    state = client.item_state(
        "A", TODAY, 5.0, recent_sales=sales, recent_empty=client.empty_days(5.0, moves, TODAY)
    )
    assert len(state["recent_empty"]) == len(state["recent_sales"]) == client.SALES_DAYS
    assert state["recent_empty"][-5:] == [True, True, False, False, True]
    # Without the days, or with days that do not match the sales, nothing is sent.
    assert "recent_empty" not in client.item_state("A", TODAY, 5.0, recent_sales=sales)
    assert "recent_empty" not in client.item_state(
        "A", TODAY, 5.0, recent_sales=sales, recent_empty=[True]
    )


# --------------------------------------------------------------------------- the source


def python_files() -> list[Path]:
    return sorted(ADDON.rglob("*.py"))


def calls(tree: ast.AST) -> list[ast.Call]:
    return [node for node in ast.walk(tree) if isinstance(node, ast.Call)]


def test_the_add_on_never_creates_or_changes_an_order() -> None:
    writes = 0
    for file in python_files():
        tree = ast.parse(file.read_text(encoding="utf-8"))
        for call in calls(tree):
            if not isinstance(call.func, ast.Attribute):
                continue
            assert call.func.attr not in FORBIDDEN_CALLS, f"{file.name} calls {call.func.attr}"
            if call.func.attr == "write":
                # Every write stores what the client module computed: its own rl_ columns.
                (argument,) = call.args
                assert isinstance(argument, ast.Call), ast.dump(argument)
                assert isinstance(argument.func, ast.Attribute)
                assert argument.func.attr in {"rule_values", "fallback_values"}
                assert ast.unparse(call.func.value) == "rule"
                writes += 1
    assert writes == 3
    orders = (ADDON / "models" / "purchase_order.py").read_text(encoding="utf-8")
    assert "write(" not in orders
    # Approving runs Odoo's own code first, and a failure to log cannot stop it.
    approve = orders[orders.index("def button_approve") : orders.index("def _rl_send_decisions")]
    assert approve.index("super().button_approve(force=force)") < approve.index("try:")
    assert "return result" in approve


def test_the_add_on_files_hang_together() -> None:
    manifest = ast.literal_eval((ADDON / "__manifest__.py").read_text(encoding="utf-8"))
    assert {"stock", "purchase"} <= set(manifest["depends"])
    assert manifest["version"].startswith("20.0.")
    # Odoo knows Apache-2.0 only as "another OSI licence"; the add-on ships the text itself.
    assert manifest["license"] == "Other OSI approved licence"
    project = ADDON.parents[2] / "LICENSE"
    assert (ADDON / "LICENSE").read_bytes() == project.read_bytes()
    assert b"Apache License" in project.read_bytes()[:200]
    for name in manifest["data"]:
        assert (ADDON / name).is_file(), name
    declared = set()
    for file in (ADDON / "models").glob("*.py"):
        declared |= set(
            re.findall(r"^    (\w+) = fields\.", file.read_text(encoding="utf-8"), re.M)
        )
    assert {"rl_recommended_qty", "rl_reference_qty", "rl_flags", "rl_explanation"} <= declared

    view = ElementTree.parse(ADDON / "views" / "stock_orderpoint_views.xml").getroot()
    inherit = view.find(".//field[@name='inherit_id']")
    assert inherit is not None
    assert inherit.get("ref") == "stock.view_warehouse_orderpoint_tree_editable"
    anchor = view.find(".//field[@name='arch']/field")
    assert anchor is not None
    assert (anchor.get("name"), anchor.get("position")) == ("qty_to_order", "after")
    columns = [column.get("name") for column in anchor.findall("field")]
    assert columns and all(str(name).startswith("rl_") for name in columns)
    assert set(columns) <= declared  # every column shown is a field of this add-on
    assert all(
        column.get("readonly") == "1" or column.get("column_invisible") == "True"
        for column in anchor.findall("field")
    )

    settings = ElementTree.parse(ADDON / "views" / "res_config_settings_views.xml").getroot()
    shown = {node.get("name") for node in settings.iter("field") if node.get("name")}
    assert {"replenishlab_server_url", "replenishlab_token"} <= shown & declared | (
        shown & declared
    )
    cron = ElementTree.parse(ADDON / "data" / "ir_cron.xml").getroot()
    code = cron.find(".//field[@name='code']")
    assert code is not None and code.text == "model._rl_cron_refresh()"
    source = (ADDON / "models" / "stock_orderpoint.py").read_text(encoding="utf-8")
    assert "def _rl_cron_refresh" in source
    assert "def action_rl_refresh" in source


def test_what_the_client_stores_is_only_its_own_columns(client: Any) -> None:
    now = dt.datetime(2026, 12, 10, 9, 0)
    answer = {
        "recommended_qty": 12.0,
        "reference_qty": 10.0,
        "source": "learned",
        "flags": ["out_of_training_range", "stale_profile"],
        "explanation": "Order 12.",
        "recommendation_id": "abc",
        "qty_to_order": 99,  # anything else in an answer is ignored
    }
    values = client.rule_values(answer, now)
    assert all(name.startswith("rl_") for name in values)
    assert values["rl_flags"] == "out_of_training_range, stale_profile"
    assert values["rl_recommended_qty"] == 12.0
    empty = client.rule_values({"recommended_qty": None}, now)
    assert empty["rl_recommended_qty"] == 0.0
    assert empty["rl_has_recommendation"] is False
