"""The Odoo adapter against a stand-in for Odoo's JSON-2 API (FR-ING-06, NFR-05).

No Odoo is needed: a small HTTP server answers ``/json/2/<model>/<method>``
from the tables of a synthetic company, so that what the adapter extracts can
be compared with what the company really did.
"""

from __future__ import annotations

import contextlib
import datetime as dt
import json
import threading
from collections.abc import Iterator
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import pandas as pd
import pytest
from typer.testing import CliRunner

from replenishlab.adapters import OdooClient, OdooError, extract_odoo, write_conversion
from replenishlab.adapters import odoo as odoo_module
from replenishlab.calibrate import calibrate, validate_twin
from replenishlab.cli import app as cli
from replenishlab.schema import load_dataset
from replenishlab.synth import SynthConfig, SyntheticCompany, generate_company

KEY = "an-api-key"
Record = dict[str, Any]


@dataclass
class FakeOdoo:
    """Records per model, and every request that was made."""

    records: dict[str, list[Record]]
    requests: list[tuple[str, dict[str, str], Record]] = field(default_factory=list)

    def answer(self, path: str, headers: dict[str, str], body: Record) -> tuple[int, Any]:
        self.requests.append((path, headers, body))
        if headers.get("authorization") != f"bearer {KEY}":
            return 401, {"name": "werkzeug.exceptions.Unauthorized", "message": "Invalid apikey"}
        _, _, _, model, method = path.split("/")
        if model not in self.records:
            return 404, {"name": "KeyError", "message": f"the model {model!r} does not exist"}
        if method != "search_read":
            return 422, {"name": "ValueError", "message": f"{method} is not served here"}
        found = [row for row in self.records[model] if self._matches(row, body.get("domain", []))]
        found.sort(key=lambda row: row["id"])
        start = int(body.get("offset") or 0)
        stop = start + int(body["limit"]) if body.get("limit") else None
        wanted = set(body.get("fields", [])) | {"id"}
        return 200, [{key: row.get(key, False) for key in wanted} for row in found[start:stop]]

    @staticmethod
    def _matches(row: Record, domain: list[Any]) -> bool:
        """Plain conditions on a record's own fields; the rest is left to the caller."""
        for leaf in domain:
            if not isinstance(leaf, list) or "." in leaf[0] or leaf[0] not in row:
                continue
            name, operator, value = leaf
            if operator == ">=" and not row[name] >= value:
                return False
            if operator == "=" and row[name] != value:
                return False
        return True


@contextlib.contextmanager
def serving(fake: FakeOdoo) -> Iterator[str]:
    class Handler(BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length") or 0)
            body = json.loads(self.rfile.read(length) or b"{}")
            headers = {name.lower(): value for name, value in self.headers.items()}
            status, content = fake.answer(self.path, headers, body)
            payload = json.dumps(content).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

        def log_message(self, *arguments: object) -> None:
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_address[1]}"
    finally:
        server.shutdown()
        server.server_close()
        thread.join(10)


def odoo_records(company: SyntheticCompany) -> dict[str, list[Record]]:
    """A synthetic company as Odoo would hold it, with a few movements that are not sales."""
    tables = company.tables
    items = tables["items"]
    product = {item: number for number, item in enumerate(items["item_id"], start=1)}
    products: list[Record] = [
        {
            "id": product[row.item_id],
            "default_code": row.item_id,
            "standard_price": row.unit_cost,
            "lst_price": row.unit_price,
            "product_tmpl_id": [100 + product[row.item_id], row.description],
            "categ_id": [7, "All / Saleable"],
            "is_storable": True,
        }
        for row in items.itertuples()
    ]
    first = str(items["item_id"].iloc[0])
    last_day = str(tables["demand"]["date"].max())
    lines: list[Record] = []
    moves: list[Record] = []

    def line(
        item: str, quantity: float, day: str, source: str, destination: str, move: int
    ) -> None:
        lines.append(
            {
                "id": len(lines) + 1,
                "product_id": [product[item], f"[{item}] name"],
                "quantity_product_uom": float(quantity),
                "date": f"{day} 10:30:00",
                "state": "done",
                "location_usage": source,
                "location_dest_usage": destination,
                "move_id": [move, "WH/OUT/00001"],
            }
        )

    for sale in tables["demand"].to_dict("records"):
        line(
            str(sale["item_id"]),
            float(sale["quantity"]),
            str(sale["date"])[:10],
            "internal",
            "customer",
            0,
        )
    order_lines: list[Record] = []
    for number, order in enumerate(tables["purchase_orders"].to_dict("records"), start=1):
        received = not pd.isna(order["receipt_date"])
        item = str(order["item_id"])
        arrived = float(order["quantity_received"]) if received else 0.0
        order_lines.append(
            {
                "id": number,
                "product_id": [product[item], "name"],
                "product_uom_qty": float(order["quantity_ordered"]),
                "qty_received": arrived,
                "date_order": f"{str(order['order_date'])[:10]} 08:00:00",
                "date_approve": f"{str(order['order_date'])[:10]} 09:00:00",
                "partner_id": [9, "Vendor Verylongname Ltd"],
                "state": "purchase",
            }
        )
        if received:
            day = str(order["receipt_date"])[:10]
            moves.append(
                {
                    "id": 1000 + number,
                    "purchase_line_id": [number, "P00001"],
                    "date": f"{day} 07:00:00",
                    "state": "done",
                }
            )
            line(item, arrived, day, "supplier", "internal", 1000 + number)
    # On the last day: a customer return, a scrap, a count correction, a transfer inside.
    line(first, 2, last_day, "customer", "internal", 0)
    line(first, 3, last_day, "internal", "inventory", 0)
    line(first, 5, last_day, "inventory", "internal", 0)
    line(first, 50, last_day, "internal", "internal", 0)
    final = tables["stock_snapshots"].sort_values("date").groupby("item_id")["on_hand"].last()
    quants = [
        {
            "id": product[item],
            "product_id": [product[item], "name"],
            "quantity": float(level) + (2 - 3 + 5 if item == first else 0),
        }
        for item, level in final.items()
    ]
    rules = [
        {
            "id": product[str(rule["item_id"])],
            "product_id": [product[str(rule["item_id"])], "name"],
            "product_min_qty": 0.0 if pd.isna(rule["min_qty"]) else float(rule["min_qty"]),
            "product_max_qty": 0.0 if pd.isna(rule["max_qty"]) else float(rule["max_qty"]),
        }
        for rule in tables["current_policy"].to_dict("records")
    ]
    vendors = [
        {
            "id": 1,
            "product_id": False,
            "product_tmpl_id": [100 + product[first], "name"],
            "partner_id": [9, "Vendor Verylongname Ltd"],
            "min_qty": 5.0,
            "delay": 9,
            "sequence": 1,
        }
    ]
    return {
        "product.product": products,
        "product.supplierinfo": vendors,
        "stock.move.line": lines,
        "stock.move": moves,
        "purchase.order.line": order_lines,
        "stock.quant": quants,
        "stock.warehouse.orderpoint": rules,
    }


@pytest.fixture(scope="module")
def company() -> SyntheticCompany:
    return generate_company(SynthConfig(n_items=6, history_days=400, seed=3))


@pytest.fixture(scope="module")
def fake(company: SyntheticCompany) -> FakeOdoo:
    return FakeOdoo(odoo_records(company))


def last_day(company: SyntheticCompany) -> dt.date:
    return dt.date.fromisoformat(str(company.tables["demand"]["date"].max())[:10])


def test_the_client_speaks_json2_and_only_reads(fake: FakeOdoo) -> None:
    with serving(fake) as url:
        client = OdooClient(url, KEY, database="demo")
        rows = list(
            client.search_read("product.product", [["is_storable", "=", True]], ["default_code"])
        )
        assert len(rows) == 6
        path, headers, body = fake.requests[-1]
        assert path == "/json/2/product.product/search_read"
        assert headers["authorization"] == f"bearer {KEY}"
        assert headers["x-odoo-database"] == "demo"
        assert headers["content-type"].startswith("application/json")
        assert body["domain"] == [["is_storable", "=", True]]
        assert body["order"] == "id"

        before = len(fake.requests)
        for model, method in (
            ("purchase.order", "button_confirm"),
            ("purchase.order", "create"),
            ("purchase.order.line", "write"),
            ("stock.warehouse.orderpoint", "unlink"),
            ("stock.warehouse.orderpoint", "action_replenish"),
        ):
            with pytest.raises(OdooError, match="only reads"):
                client.call(model, method, ids=[1])
        assert len(fake.requests) == before  # refused before anything was sent
        assert KEY not in repr(client)

        with pytest.raises(OdooError, match="Invalid apikey"):
            list(OdooClient(url, "wrong").search_read("product.product", [], ["id"]))
    with pytest.raises(OdooError, match="cannot be reached"):
        list(OdooClient("http://127.0.0.1:9", KEY, timeout=2).search_read("x", [], ["id"]))


def test_records_are_fetched_in_pages(fake: FakeOdoo, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(odoo_module, "PAGE", 100)
    with serving(fake) as url:
        client = OdooClient(url, KEY)
        rows = list(client.search_read("stock.move.line", [], ["date"]))
    assert len(rows) == len(fake.records["stock.move.line"])
    assert [row["id"] for row in rows] == sorted(row["id"] for row in rows)
    assert client.calls == len(rows) // 100 + 1


def test_extraction_recovers_what_the_company_did(
    fake: FakeOdoo, company: SyntheticCompany
) -> None:
    before = len(fake.requests)
    with serving(fake) as url:
        conversion = extract_odoo(OdooClient(url, KEY), name="demo", today=last_day(company))
    made = fake.requests[before:]
    assert {path.rsplit("/", 1)[1] for path, _, _ in made} == {"search_read"}  # nothing but reads
    tables, truth = conversion.tables, company.tables
    first = str(truth["items"]["item_id"].iloc[0])
    day = last_day(company).isoformat()

    # Demand: the deliveries, less the customer return of the last day.
    sales = truth["demand"].assign(date=lambda frame: frame["date"].astype(str).str[:10])
    expected = {
        (str(row["date"]), str(row["item_id"])): float(row["quantity"])
        for row in sales.to_dict("records")
    }
    if (day, first) in expected:
        expected[day, first] -= 2
    got = {
        (str(row["date"]), str(row["item_id"])): float(row["quantity"])
        for row in tables["demand"].to_dict("records")
    }
    assert got == {key: quantity for key, quantity in expected.items() if quantity > 0}

    # Purchase orders: every line, with the receipt date of the received ones.
    orders = tables["purchase_orders"]
    assert len(orders) == len(truth["purchase_orders"])
    received = truth["purchase_orders"].dropna(subset=["receipt_date"])
    assert sorted(orders.loc[orders["receipt_date"] != "", "receipt_date"]) == sorted(
        received["receipt_date"].astype(str).str[:10]
    )
    assert (orders["supplier_id"] == "partner-9").all()

    # Stock: rebuilt from today's stock and the movements, it matches the real levels.
    real = {
        (str(row["date"])[:10], str(row["item_id"])): float(row["on_hand"])
        for row in truth["stock_snapshots"].to_dict("records")
    }
    rebuilt = {
        (str(row["date"]), str(row["item_id"])): float(row["on_hand"])
        for row in tables["stock_snapshots"].to_dict("records")
    }
    earlier = {key: level for key, level in rebuilt.items() if key[0] < day}
    assert len(earlier) > 300
    assert earlier == {key: real[key] for key in earlier}
    assert rebuilt[day, first] == real[day, first] + 2 - 3 + 5

    # What is neither a sale nor a purchase receipt is kept as a stock adjustment.
    adjustments = tables["stock_adjustments"]
    assert adjustments[["quantity", "reason"]].to_dict("records") == [
        {"quantity": 2.0, "reason": "inventory"}
    ]
    assert (adjustments["item_id"] == first).all()

    items = tables["items"].set_index("item_id")
    assert items.loc[first, "moq"] == 5
    assert items.loc[first, "supplier_id"] == "partner-9"
    assert set(tables["current_policy"]["policy_type"]) == {"min_max"}
    assert "calibration" not in conversion.config  # receipts exist: no lead time is assumed
    for frame in tables.values():
        assert "Verylongname" not in frame.to_csv()  # no partner name leaves Odoo


def test_extracted_tables_calibrate_and_explain_the_stock(
    fake: FakeOdoo, company: SyntheticCompany, tmp_path: Path
) -> None:
    with serving(fake) as url:
        conversion = extract_odoo(OdooClient(url, KEY), name="demo", today=last_day(company))
    conversion.config["calibration"] = {"twin_scenarios": 40}
    write_conversion(conversion, tmp_path)
    assert "extract-odoo" in (tmp_path / "replenishlab.yaml").read_text(encoding="utf-8")
    assert (tmp_path / "CONVERSION.md").is_file()
    dataset = load_dataset(tmp_path)
    assert dataset.quality.exit_code < 2
    calibration = calibrate(dataset)
    assert len(calibration.items) >= 4
    twin = validate_twin(calibration, dataset)
    assert twin.dynamics is not None
    assert twin.dynamics.passed, twin.dynamics.message


def test_odd_products_and_missing_apps(company: SyntheticCompany) -> None:
    records = odoo_records(company)
    records["product.product"][1]["default_code"] = False  # no internal reference
    records["product.product"][2]["default_code"] = records["product.product"][0]["default_code"]
    del records["purchase.order.line"], records["stock.move"]  # Purchase is not installed
    records["stock.move.line"] = [
        row for row in records["stock.move.line"] if row["location_usage"] != "supplier"
    ]
    fake = FakeOdoo(records)
    with serving(fake) as url:
        conversion = extract_odoo(OdooClient(url, KEY), today=last_day(company))
    ids = list(conversion.tables["items"]["item_id"])
    code = str(records["product.product"][0]["default_code"])
    assert ids[1] == "odoo-2"
    assert ids[2] == f"{code}-3"
    assert conversion.tables["purchase_orders"].empty
    # Without a receipt, the vendors' stated delay becomes the assumed lead time.
    assert conversion.config["calibration"] == {"assumed_lead_time_days": 9}
    assert any(note.startswith("ASSUMED: no received purchase order") for note in conversion.notes)

    empty = FakeOdoo({"product.product": []})
    with serving(empty) as url, pytest.raises(OdooError, match="no storable product"):
        extract_odoo(OdooClient(url, KEY))


def test_since_limits_what_is_read(fake: FakeOdoo, company: SyntheticCompany) -> None:
    cut = last_day(company) - dt.timedelta(days=60)
    with serving(fake) as url:
        conversion = extract_odoo(OdooClient(url, KEY), since=cut, today=last_day(company))
    assert conversion.tables["demand"]["date"].min() >= cut.isoformat()
    assert conversion.tables["stock_snapshots"]["date"].min() >= cut.isoformat()


def test_extract_odoo_command(
    fake: FakeOdoo, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    runner = CliRunner()
    monkeypatch.delenv("ODOO_API_KEY", raising=False)
    refused = runner.invoke(cli, ["extract-odoo", "http://127.0.0.1:9", "--out", str(tmp_path)])
    assert refused.exit_code == 2
    assert "ODOO_API_KEY" in refused.output
    with serving(fake) as url:
        monkeypatch.setenv("ODOO_API_KEY", KEY)
        out = tmp_path / "tables"
        result = runner.invoke(cli, ["extract-odoo", url, "--out", str(out), "--name", "demo"])
        assert result.exit_code == 0, result.output
        assert "storable products read" in result.output
        assert KEY not in result.output
        assert (out / "demand.csv").is_file()
        assert (out / "stock_snapshots.csv").is_file()
        monkeypatch.setenv("ODOO_API_KEY", "wrong")
        denied = runner.invoke(cli, ["extract-odoo", url, "--out", str(out)])
        assert denied.exit_code == 2
        assert "Invalid apikey" in denied.output
