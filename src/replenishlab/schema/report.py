"""Render the data-quality report as Markdown and JSON (FR-ING-03)."""

from __future__ import annotations

import json
from pathlib import Path

from replenishlab.render import write_page
from replenishlab.schema.dataset import QualityReport
from replenishlab.schema.issues import CHECKS, Issue, Severity
from replenishlab.schema.quality import ItemVerdict, Verdict

MARKDOWN_FILE = "quality_report.md"
JSON_FILE = "quality_report.json"

_MAX_FINDINGS_SHOWN = 20
_MAX_ITEMS_SHOWN = 200


def _cell(value: object) -> str:
    """Text safe inside a Markdown table cell."""
    return str(value).replace("|", "\\|").replace("\n", " ")


def _table(header: list[str], rows: list[list[object]]) -> list[str]:
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    lines.extend("| " + " | ".join(_cell(value) for value in row) + " |" for row in rows)
    return lines


def _share(value: float | None) -> str:
    return "" if value is None else f"{value:.0%}"


def _finding_row(issue: Issue) -> list[object]:
    item = issue.item_id or ""
    if issue.item_id and issue.location_id:
        item = f"{issue.item_id} @ {issue.location_id}"
    return [
        issue.severity.value,
        issue.file or "",
        "" if issue.row is None else issue.row,
        issue.column or "",
        item,
        issue.message,
    ]


def _item_row(item: ItemVerdict) -> list[object]:
    return [
        item.item_id,
        item.location_id or "",
        item.verdict.value,
        "; ".join(item.reasons),
        item.history_days or "",
        _share(item.zero_share),
        _share(item.censored_share),
        item.receipts if item.location_id else "",
    ]


def render_markdown(report: QualityReport) -> str:
    """The report a person reads. The JSON twin holds every stored finding."""
    log = report.log
    lines = [
        f"# Data-quality report: {report.dataset_name}",
        "",
        f"- Data folder: `{report.data_dir}`",
        f"- Config file: {report.config_file or 'none found, documented defaults used'}",
        f"- Produced by: {report.provenance.describe()}",
        f"- Date: {report.generated_on.isoformat()}",
        "",
        f"**{report.status_line()}**",
        "",
        "An **error** removes the affected rows or items from later stages. A **warning** "
        "lets them through but should be read before trusting later results. An **info** "
        "line is a fact worth knowing. This report never changes the data files.",
        "",
        "## Summary",
        "",
    ]
    lines += _table(
        ["Severity", "Findings"],
        [
            ["error", report.n_errors],
            ["warning", report.n_warnings],
            ["info", report.n_infos],
        ],
    )
    counts = report.verdict_counts
    lines += ["", "Item verdicts:", ""]
    lines += _table(["Verdict", "Item-locations"], [[v.value, counts[v]] for v in Verdict])

    lines += ["", "## Tables", ""]
    lines += _table(
        ["Table", "File", "Rows read", "Rows kept", "Columns ignored"],
        [
            [
                table.name + ("" if table.required else " (optional)"),
                table.file or "missing",
                table.rows_read,
                table.rows_kept,
                ", ".join(table.ignored_columns),
            ]
            for table in report.tables
        ],
    )

    lines += ["", "## Checks", ""]
    lines += _table(
        ["ID", "Check", "Errors", "Warnings", "Infos"],
        [
            [
                check.id,
                check.title,
                log.count(check.id, Severity.ERROR) or "",
                log.count(check.id, Severity.WARNING) or "",
                log.count(check.id, Severity.INFO) or "",
            ]
            for check in CHECKS
        ],
    )

    lines += ["", "## Findings"]
    any_finding = False
    for check in CHECKS:
        total = log.count(check.id)
        if not total:
            continue
        any_finding = True
        issues = log.issues(check.id)
        lines += ["", f"### {check.id}: {check.title} ({total})", ""]
        lines += _table(
            ["Severity", "File", "Row", "Column", "Item", "Finding"],
            [_finding_row(issue) for issue in issues[:_MAX_FINDINGS_SHOWN]],
        )
        if total > _MAX_FINDINGS_SHOWN:
            lines += ["", f"{total - _MAX_FINDINGS_SHOWN} more not shown; see `{JSON_FILE}`."]
    if not any_finding:
        lines += ["", "None."]

    lines += ["", "## Items", ""]
    flagged = [item for item in report.items if item.verdict is not Verdict.USABLE]
    if not report.items:
        lines.append("No item verdicts: the checks could not run.")
    elif not flagged:
        lines.append(f"All {len(report.items)} item-locations are usable without warnings.")
    else:
        flagged.sort(key=lambda item: (item.verdict is not Verdict.EXCLUDED, item.item_id))
        lines += _table(
            [
                "Item",
                "Location",
                "Verdict",
                "Reasons",
                "History days",
                "Zero-demand days",
                "Stockout days",
                "Receipts",
            ],
            [_item_row(item) for item in flagged[:_MAX_ITEMS_SHOWN]],
        )
        if len(flagged) > _MAX_ITEMS_SHOWN:
            lines += ["", f"{len(flagged) - _MAX_ITEMS_SHOWN} more not shown; see `{JSON_FILE}`."]
        lines += [
            "",
            f"The other {counts[Verdict.USABLE]} item-locations are usable without warnings.",
        ]
    lines.append("")
    return "\n".join(lines)


def render_json(report: QualityReport) -> str:
    return json.dumps(report.as_dict(), indent=2, ensure_ascii=False) + "\n"


def write_reports(report: QualityReport, out_dir: Path) -> tuple[Path, Path]:
    """Write the report as Markdown and JSON and return their paths.

    The same report is written beside them as an HTML page, for a reader who
    is not a developer.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    markdown_path = out_dir / MARKDOWN_FILE
    json_path = out_dir / JSON_FILE
    markdown = render_markdown(report)
    markdown_path.write_text(markdown, encoding="utf-8", newline="\n")
    write_page(markdown, markdown_path)
    json_path.write_text(render_json(report), encoding="utf-8", newline="\n")
    return markdown_path, json_path
