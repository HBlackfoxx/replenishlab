"""Findings of the data-quality checks and the per-item flags they raise."""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass, field
from enum import StrEnum


class Severity(StrEnum):
    """Error stops the affected rows or items; warning continues; info is recorded."""

    ERROR = "error"
    WARNING = "warning"
    INFO = "info"


@dataclass(frozen=True)
class Check:
    id: str
    title: str
    severities: tuple[Severity, ...]


CHECKS: tuple[Check, ...] = (
    Check("DQ-01", "Table or column missing, wrong type, value out of range", (Severity.ERROR,)),
    Check("DQ-02", "Duplicate primary key", (Severity.ERROR,)),
    Check("DQ-03", "Item not present in the items table", (Severity.ERROR,)),
    Check("DQ-04", "Unit cost missing or zero", (Severity.WARNING,)),
    Check("DQ-05", "Negative demand quantities (returns)", (Severity.WARNING,)),
    Check(
        "DQ-06",
        "History shorter than 365 days (warning) or 90 days (error)",
        (Severity.WARNING, Severity.ERROR),
    ),
    Check("DQ-07", "Calendar days with no record for any item", (Severity.INFO,)),
    Check("DQ-08", "Share of zero-demand days per item", (Severity.INFO,)),
    Check("DQ-09", "No stockout information", (Severity.WARNING,)),
    Check("DQ-10", "Share of censored days above 20%", (Severity.WARNING,)),
    Check("DQ-11", "Receipt date earlier than order date", (Severity.ERROR,)),
    Check("DQ-12", "Open purchase order lines without a receipt", (Severity.INFO,)),
    Check("DQ-13", "Lead-time outliers", (Severity.WARNING,)),
    Check("DQ-14", "Fewer than eight receipts (lead time will be pooled)", (Severity.INFO,)),
    Check("DQ-15", "Negative stock in snapshots", (Severity.WARNING,)),
    Check("DQ-16", "Inconsistent order constraints", (Severity.ERROR,)),
    Check(
        "DQ-17",
        "File read in another form than the documented one (separator, encoding, dates, numbers)",
        (Severity.INFO,),
    ),
)

CHECKS_BY_ID: dict[str, Check] = {check.id: check for check in CHECKS}


@dataclass(frozen=True)
class Issue:
    """One finding. Location fields are as precise as the check allows.

    A check about one cell carries file, row and column. A check about an item
    as a whole (too short a history, too few receipts) carries the file and
    column it was computed from, the item, and no row.
    """

    check: str
    severity: Severity
    message: str
    table: str | None = None
    file: str | None = None
    row: int | None = None
    column: str | None = None
    item_id: str | None = None
    location_id: str | None = None

    def where(self) -> str:
        parts: list[str] = []
        if self.file:
            parts.append(self.file)
        if self.row is not None:
            parts.append(f"row {self.row}")
        if self.column:
            parts.append(f"column {self.column}")
        return ", ".join(parts)

    def as_dict(self) -> dict[str, object]:
        return {
            "check": self.check,
            "severity": self.severity.value,
            "message": self.message,
            "table": self.table,
            "file": self.file,
            "row": self.row,
            "column": self.column,
            "item_id": self.item_id,
            "location_id": self.location_id,
        }


@dataclass
class IssueLog:
    """Collects findings. Counts are exact; stored examples are capped per check."""

    max_examples: int = 1000
    examples: dict[str, list[Issue]] = field(default_factory=lambda: defaultdict(list))
    counts: Counter[tuple[str, Severity]] = field(default_factory=Counter)

    def add(self, issue: Issue, *, count: int = 1) -> None:
        """Record a finding. ``count`` > 1 records similar findings it stands for."""
        if issue.check not in CHECKS_BY_ID:
            raise KeyError(f"unknown check {issue.check!r}")
        self.counts[(issue.check, issue.severity)] += count
        stored = self.examples[issue.check]
        if len(stored) < self.max_examples:
            stored.append(issue)

    def bump(self, check: str, severity: Severity, count: int) -> None:
        """Count findings that are not stored as examples."""
        if count > 0:
            self.counts[(check, severity)] += count

    def count(self, check: str | None = None, severity: Severity | None = None) -> int:
        return sum(
            n
            for (check_id, level), n in self.counts.items()
            if (check is None or check_id == check) and (severity is None or level == severity)
        )

    def issues(self, check: str) -> list[Issue]:
        return list(self.examples.get(check, []))

    def has_errors(self) -> bool:
        return self.count(severity=Severity.ERROR) > 0


@dataclass(frozen=True)
class ItemFlag:
    check: str
    reason: str
    excludes: bool


@dataclass
class ItemFlags:
    """Per-item consequences of the checks, used for the final verdict.

    A flag set with ``location_id=None`` applies to the item at every location.
    """

    flags: dict[tuple[str, str | None], list[ItemFlag]] = field(
        default_factory=lambda: defaultdict(list)
    )

    def warn(self, item_id: str, location_id: str | None, check: str, reason: str) -> None:
        self.flags[(item_id, location_id)].append(ItemFlag(check, reason, excludes=False))

    def exclude(self, item_id: str, location_id: str | None, check: str, reason: str) -> None:
        self.flags[(item_id, location_id)].append(ItemFlag(check, reason, excludes=True))

    def for_item(self, item_id: str, location_id: str | None) -> list[ItemFlag]:
        found = list(self.flags.get((item_id, None), []))
        if location_id is not None:
            found.extend(self.flags.get((item_id, location_id), []))
        return found
