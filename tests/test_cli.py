"""The ``validate`` and ``synth`` commands (FR-CLI-01, FR-CLI-02)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from typer.testing import CliRunner

from replenishlab import __version__
from replenishlab.cli import app
from tests.builders import base_tables, write_tables

runner = CliRunner()


def test_version() -> None:
    result = runner.invoke(app, ["--version"])
    assert result.exit_code == 0
    assert result.output.strip() == f"replenishlab {__version__}"


def test_synth_then_validate(tmp_path: Path) -> None:
    config = tmp_path / "synth.yaml"
    config.write_text("name: tiny\nn_items: 8\nhistory_days: 380\n", encoding="utf-8")
    data = tmp_path / "data"

    made = runner.invoke(app, ["synth", "--config", str(config), "--out", str(data), "--seed", "5"])
    assert made.exit_code == 0, made.output
    assert "tiny (seed 5): 8 items, 380 days" in made.output
    manifest = json.loads((data / "ground_truth" / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["seed"] == 5

    report_dir = tmp_path / "report"
    checked = runner.invoke(app, ["validate", str(data), "--out", str(report_dir)])
    assert checked.exit_code == 0, checked.output
    assert "Dataset tiny: No errors" in checked.output
    assert (report_dir / "quality_report.md").is_file()
    assert (
        json.loads((report_dir / "quality_report.json").read_text(encoding="utf-8"))["exit_code"]
        == 0
    )


def test_synth_writes_parquet(tmp_path: Path) -> None:
    result = runner.invoke(app, ["synth", "--out", str(tmp_path), "--format", "parquet"])
    assert result.exit_code == 0, result.output
    assert (tmp_path / "demand.parquet").is_file()
    assert not (tmp_path / "demand.csv").exists()


def test_validate_default_report_folder(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    data = write_tables(tmp_path / "shop", base_tables())
    monkeypatch.chdir(tmp_path)
    result = runner.invoke(app, ["validate", str(data)])
    assert result.exit_code == 0, result.output
    assert (tmp_path / ".local" / "runs" / "shop" / "validate" / "quality_report.md").is_file()


def test_validate_exit_codes(tmp_path: Path) -> None:
    tables = base_tables()
    tables["items"][0]["moq"] = "10"
    with_errors = write_tables(tmp_path / "errors", tables)
    result = runner.invoke(app, ["validate", str(with_errors), "--out", str(tmp_path / "r1")])
    assert result.exit_code == 1
    assert "1 excluded" in result.output

    del tables["purchase_orders"]
    blocked = write_tables(tmp_path / "blocked", tables)
    result = runner.invoke(app, ["validate", str(blocked), "--out", str(tmp_path / "r2")])
    assert result.exit_code == 2
    assert "Cannot continue" in result.output
    assert (tmp_path / "r2" / "quality_report.md").is_file()

    result = runner.invoke(app, ["validate", str(tmp_path / "nowhere")])
    assert result.exit_code == 2
    assert "not a folder" in result.output


def test_broken_configs_exit_with_a_message(tmp_path: Path) -> None:
    config = tmp_path / "synth.yaml"
    config.write_text("n_items: none\n", encoding="utf-8")
    result = runner.invoke(app, ["synth", "--config", str(config), "--out", str(tmp_path / "x")])
    assert result.exit_code == 2
    assert "n_items" in result.output
    assert not (tmp_path / "x").exists()

    data = write_tables(tmp_path / "data", base_tables())
    (data / "replenishlab.yaml").write_text("cost: {}\n", encoding="utf-8")
    result = runner.invoke(app, ["validate", str(data)])
    assert result.exit_code == 2
    assert "cost" in result.output
