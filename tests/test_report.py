"""The data-quality report as Markdown and JSON (FR-ING-03)."""

from __future__ import annotations

import json
from pathlib import Path

from replenishlab.schema import CHECKS, load_dataset, render_markdown, write_reports
from tests.builders import base_tables, demand_index, write_tables


def _broken(tmp_path: Path) -> Path:
    tables = base_tables()
    tables["items"][0]["moq"] = "10"  # DQ-16, item A excluded
    tables["items"][1]["unit_cost"] = "0"  # DQ-04, item B with a warning
    tables["demand"][demand_index(3, "B")]["quantity"] = "a|b"  # DQ-01 with a pipe in the value
    return write_tables(tmp_path / "data", tables)


def test_reports_are_written_in_both_forms(tmp_path: Path) -> None:
    report = load_dataset(_broken(tmp_path)).quality
    markdown_path, json_path = write_reports(report, tmp_path / "out" / "nested")

    markdown = markdown_path.read_text(encoding="utf-8")
    for heading in ("## Summary", "## Tables", "## Checks", "## Findings", "## Items"):
        assert heading in markdown
    for check in CHECKS:
        assert check.id in markdown
    assert "### DQ-16" in markdown
    assert "items.csv | 2 | moq | A" in markdown
    assert "a\\|b" in markdown  # a pipe in a value must not break the table
    assert "| A | MAIN | excluded |" in markdown
    assert "| B | MAIN | usable with warnings |" in markdown

    data = json.loads(json_path.read_text(encoding="utf-8"))
    assert data["exit_code"] == 1
    assert data["counts"]["error"] == report.n_errors == 2
    assert data["item_verdicts"] == {"usable": 0, "usable with warnings": 1, "excluded": 1}
    assert [check["id"] for check in data["checks"]] == [check.id for check in CHECKS]
    (finding,) = next(check for check in data["checks"] if check["id"] == "DQ-16")["examples"]
    assert (finding["file"], finding["row"], finding["column"]) == ("items.csv", 2, "moq")
    assert data["provenance"]["package_version"]


def test_clean_report_says_so(tmp_path: Path) -> None:
    report = load_dataset(write_tables(tmp_path, base_tables())).quality
    markdown = render_markdown(report)
    assert "No errors and no warnings." in markdown
    assert "All 2 item-locations are usable without warnings." in markdown


def test_long_lists_of_findings_are_cut_in_markdown_only(tmp_path: Path) -> None:
    tables = base_tables()
    for index in range(0, 60, 2):
        tables["demand"][index]["quantity"] = "x"
    report = load_dataset(write_tables(tmp_path, tables)).quality
    assert "10 more not shown" in render_markdown(report)
    data = report.as_dict()
    checks = data["checks"]
    assert isinstance(checks, list)
    assert len(checks[0]["examples"]) == 30
