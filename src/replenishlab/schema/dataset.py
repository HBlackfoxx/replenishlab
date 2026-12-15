"""Load a data folder into validated canonical tables plus a quality report."""

from __future__ import annotations

import datetime as dt
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd

from replenishlab.provenance import Provenance, current_provenance
from replenishlab.schema.config import ConfigError, DatasetConfig, load_dataset_config
from replenishlab.schema.issues import CHECKS, IssueLog, Severity
from replenishlab.schema.parsing import ParsedTable, find_table_file, parse_table
from replenishlab.schema.quality import ItemVerdict, Verdict, run_quality_checks
from replenishlab.schema.tables import TABLES


class DatasetError(ValueError):
    """The data folder cannot be opened at all (missing folder, broken config)."""


@dataclass(frozen=True)
class TableSummary:
    name: str
    file: str | None
    required: bool
    rows_read: int = 0
    rows_kept: int = 0
    ignored_columns: tuple[str, ...] = ()

    def as_dict(self) -> dict[str, object]:
        return {
            "name": self.name,
            "file": self.file,
            "required": self.required,
            "rows_read": self.rows_read,
            "rows_kept": self.rows_kept,
            "ignored_columns": list(self.ignored_columns),
        }


@dataclass
class QualityReport:
    """Results of checks DQ-01 to DQ-17 for one data folder.

    ``blocked`` lists the reasons the pipeline cannot continue at all (a
    required table or column is missing). Errors that only remove rows or
    items do not block.
    """

    dataset_name: str
    data_dir: str
    config_file: str | None
    provenance: Provenance
    generated_on: dt.date
    log: IssueLog
    tables: list[TableSummary] = field(default_factory=list)
    items: list[ItemVerdict] = field(default_factory=list)
    blocked: list[str] = field(default_factory=list)

    @property
    def n_errors(self) -> int:
        return self.log.count(severity=Severity.ERROR)

    @property
    def n_warnings(self) -> int:
        return self.log.count(severity=Severity.WARNING)

    @property
    def n_infos(self) -> int:
        return self.log.count(severity=Severity.INFO)

    @property
    def verdict_counts(self) -> dict[Verdict, int]:
        counts = Counter(item.verdict for item in self.items)
        return {verdict: counts.get(verdict, 0) for verdict in Verdict}

    @property
    def exit_code(self) -> int:
        """0: no error. 1: errors removed rows or items. 2: the pipeline cannot continue."""
        if self.blocked:
            return 2
        return 1 if self.n_errors else 0

    def status_line(self) -> str:
        if self.blocked:
            return "Cannot continue: " + "; ".join(self.blocked) + "."
        if self.n_errors:
            usable = self.verdict_counts[Verdict.USABLE] + self.verdict_counts[Verdict.WARNINGS]
            if not usable:
                return f"{self.n_errors} error(s), and no item is left that can be used."
            return (
                f"{self.n_errors} error(s): the affected rows or items are left out, "
                "the rest can be used."
            )
        if self.n_warnings:
            return f"No errors. {self.n_warnings} warning(s) to read before trusting later results."
        return "No errors and no warnings."

    def as_dict(self) -> dict[str, object]:
        return {
            "dataset": self.dataset_name,
            "data_dir": self.data_dir,
            "config_file": self.config_file,
            "provenance": self.provenance.as_dict(),
            "generated_on": self.generated_on.isoformat(),
            "status": self.status_line(),
            "exit_code": self.exit_code,
            "blocked": list(self.blocked),
            "counts": {
                "error": self.n_errors,
                "warning": self.n_warnings,
                "info": self.n_infos,
            },
            "item_verdicts": {
                verdict.value: count for verdict, count in self.verdict_counts.items()
            },
            "tables": [table.as_dict() for table in self.tables],
            "checks": [
                {
                    "id": check.id,
                    "title": check.title,
                    "findings": {
                        severity.value: self.log.count(check.id, severity)
                        for severity in check.severities
                    },
                    "examples_truncated": self.log.count(check.id) > len(self.log.issues(check.id)),
                    "examples": [issue.as_dict() for issue in self.log.issues(check.id)],
                }
                for check in CHECKS
            ],
            "items": [item.as_dict() for item in self.items],
        }


@dataclass
class Dataset:
    """Validated canonical tables and their config.

    ``tables`` holds, per table name, the rows that passed validation, typed,
    with defaults applied and indexed by source row number. Items the quality
    report excludes are still present in the tables; use ``usable_items`` to
    get the item-locations later stages may work on.
    """

    name: str
    path: Path
    config: DatasetConfig
    tables: dict[str, pd.DataFrame]
    quality: QualityReport

    def table(self, name: str) -> pd.DataFrame:
        try:
            return self.tables[name]
        except KeyError:
            raise KeyError(f"dataset {self.name!r} has no usable table {name!r}") from None

    def usable_items(self) -> list[tuple[str, str]]:
        """Item-locations whose verdict is usable, with or without warnings."""
        return [
            (item.item_id, item.location_id)
            for item in self.quality.items
            if item.verdict is not Verdict.EXCLUDED and item.location_id is not None
        ]


def load_dataset(data_dir: Path | str, *, max_examples: int = 1000) -> Dataset:
    """Read, validate and check a data folder (FR-ING-01 to FR-ING-04).

    Problems in the data never raise: they are recorded in ``dataset.quality``.
    ``DatasetError`` is raised only when the folder does not exist or its
    config file is broken.
    """
    path = Path(data_dir)
    if not path.is_dir():
        raise DatasetError(f"{path}: not a folder")
    try:
        config, config_path = load_dataset_config(path)
    except ConfigError as error:
        raise DatasetError(str(error)) from error

    name = config.dataset.name or path.resolve().name
    log = IssueLog(max_examples=max_examples)
    report = QualityReport(
        dataset_name=name,
        data_dir=str(path),
        config_file=config_path.name if config_path else None,
        provenance=current_provenance(),
        generated_on=dt.datetime.now(tz=dt.UTC).date(),
        log=log,
    )

    parsed: dict[str, ParsedTable] = {}
    files: dict[str, str | None] = {}
    # Dates written year last (31/03/2025): the first table that shows whether the day
    # or the month comes first answers for the tables whose own dates do not tell.
    date_order: str | None = None
    for table in TABLES:
        file = find_table_file(path, table, log)
        files[table.name] = file.name if file else None
        renames = config.columns.get(table.name)
        result = parse_table(table, file, log, date_order, renames) if file else None
        if result is not None and date_order is None:
            date_order = result.date_order
        if result is not None and result.usable:
            parsed[table.name] = result
        elif table.required:
            present = any(path.glob(f"{table.name}.*"))
            reason = "cannot be used (see DQ-01)" if present else "is missing"
            report.blocked.append(f"required table {table.name} {reason}")
        if result is not None and not result.usable:
            files[table.name] = result.file

    tables: dict[str, pd.DataFrame] = {}
    if not report.blocked:
        outcome = run_quality_checks(parsed, log)
        tables = outcome.tables
        report.items = outcome.items

    for table in TABLES:
        result = parsed.get(table.name)
        if result is None and files[table.name] is None and not table.required:
            continue
        report.tables.append(
            TableSummary(
                name=table.name,
                file=files[table.name],
                required=table.required,
                rows_read=result.rows_read if result else 0,
                rows_kept=len(tables[table.name]) if table.name in tables else 0,
                ignored_columns=result.ignored_columns if result else (),
            )
        )
    return Dataset(name=name, path=path, config=config, tables=tables, quality=report)
