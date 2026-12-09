"""Read canonical table files and turn raw cells into typed columns.

Covers FR-ING-01 (CSV and Parquet), FR-ING-02 (every problem names the file,
row and column) and FR-ING-04 (documented defaults). All findings here belong
to check DQ-01.

Row numbers are the ones a person sees when opening the file: for CSV the
header is row 1 and the first data row is row 2; for Parquet, which has no
header row, the first record is row 1.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from replenishlab.schema.issues import Issue, IssueLog, Severity
from replenishlab.schema.tables import Column, ColumnType, Table

_TRUE_WORDS = frozenset({"true", "t", "yes", "y", "1"})
_FALSE_WORDS = frozenset({"false", "f", "no", "n", "0"})
_ISO_DATE = r"\d{4}-\d{2}-\d{2}"

_EXPECTED = {
    ColumnType.STRING: "text",
    ColumnType.NUMBER: "a number",
    ColumnType.INTEGER: "a whole number",
    ColumnType.BOOLEAN: "true or false",
    ColumnType.DATE: "a date written as YYYY-MM-DD",
}


@dataclass
class ParsedTable:
    """A table after type conversion, before any cross-table check.

    ``frame`` has one typed column per schema column (absent optional columns
    are filled with their default) and is indexed by source row number.
    ``valid`` is False for rows with at least one DQ-01 problem.
    ``usable`` is False when a required column is missing, in which case the
    table cannot be used at all.
    """

    table: Table
    path: Path
    frame: pd.DataFrame
    valid: pd.Series
    rows_read: int
    present_columns: tuple[str, ...]
    ignored_columns: tuple[str, ...]
    usable: bool

    @property
    def name(self) -> str:
        return self.table.name

    @property
    def file(self) -> str:
        return self.path.name

    def has_column(self, name: str) -> bool:
        return name in self.present_columns


def find_table_file(data_dir: Path, table: Table, log: IssueLog) -> Path | None:
    """Locate ``<table>.csv`` or ``<table>.parquet``; report a missing required table."""
    candidates = [data_dir / f"{table.name}.csv", data_dir / f"{table.name}.parquet"]
    found = [path for path in candidates if path.is_file()]
    if len(found) == 2:
        log.add(
            Issue(
                "DQ-01",
                Severity.ERROR,
                f"both {found[0].name} and {found[1].name} exist; keep only one",
                table=table.name,
                file=found[0].name,
            )
        )
        return None
    if not found:
        if table.required:
            log.add(
                Issue(
                    "DQ-01",
                    Severity.ERROR,
                    f"required table is missing: expected {candidates[0].name} "
                    f"or {candidates[1].name} in {data_dir}",
                    table=table.name,
                    file=candidates[0].name,
                )
            )
        return None
    return found[0]


def _read_file(table: Table, path: Path, log: IssueLog) -> pd.DataFrame | None:
    """Read a file as raw cells, indexed by source row number."""
    try:
        if path.suffix == ".csv":
            raw = pd.read_csv(
                path,
                dtype=str,
                keep_default_na=False,
                na_filter=False,
                skip_blank_lines=False,
                encoding="utf-8-sig",
            )
            first_row = 2
        else:
            raw = pd.read_parquet(path)
            first_row = 1
    except (OSError, ValueError, UnicodeError, pd.errors.ParserError) as error:
        log.add(
            Issue(
                "DQ-01",
                Severity.ERROR,
                f"file cannot be read: {error}",
                table=table.name,
                file=path.name,
            )
        )
        return None
    raw = raw.reset_index(drop=True)
    raw.index = pd.RangeIndex(first_row, first_row + len(raw), name="row")
    raw.columns = pd.Index([str(name).strip() for name in raw.columns])
    duplicated = sorted({str(name) for name in raw.columns[raw.columns.duplicated()]})
    if duplicated:
        log.add(
            Issue(
                "DQ-01",
                Severity.ERROR,
                f"column name appears more than once: {', '.join(duplicated)}",
                table=table.name,
                file=path.name,
                column=duplicated[0],
            )
        )
        return None
    return raw


def _text(raw: pd.Series) -> tuple[pd.Series, pd.Series, pd.Series]:
    """Cells as text: (as written, stripped, mask of empty cells)."""
    written = raw.astype("string").fillna("")
    stripped = written.str.strip()
    empty = (raw.isna() | (stripped == "")).astype(bool)
    return written, stripped, empty


def _empty_typed(column: Column, index: pd.Index) -> pd.Series:
    """A column of missing values with the dtype of ``column``."""
    match column.type:
        case ColumnType.STRING:
            return pd.Series(np.nan, index=index, dtype="str")
        case ColumnType.NUMBER:
            return pd.Series(np.nan, index=index, dtype="float64")
        case ColumnType.INTEGER:
            return pd.Series(pd.NA, index=index, dtype="Int64")
        case ColumnType.BOOLEAN:
            return pd.Series(pd.NA, index=index, dtype="boolean")
        case ColumnType.DATE:
            return pd.Series(pd.NaT, index=index, dtype="datetime64[s]")


def _parse_number(raw: pd.Series, stripped: pd.Series, empty: pd.Series) -> pd.Series:
    if pd.api.types.is_numeric_dtype(raw) and not pd.api.types.is_bool_dtype(raw):
        return pd.Series(raw.to_numpy(dtype="float64", na_value=np.nan), index=raw.index)
    candidates = stripped.where(~empty, "").to_numpy(dtype=object)
    numbers = pd.to_numeric(pd.Series(candidates, index=raw.index), errors="coerce")
    return pd.Series(numbers.to_numpy(dtype="float64", na_value=np.nan), index=raw.index)


def _parse_boolean(raw: pd.Series, stripped: pd.Series) -> tuple[pd.Series, pd.Series]:
    """Return (values, mask of recognized cells)."""
    if pd.api.types.is_bool_dtype(raw):
        return raw.astype("boolean"), raw.notna().astype(bool)
    lowered = stripped.str.lower()
    is_true = lowered.isin(_TRUE_WORDS).astype(bool)
    is_false = lowered.isin(_FALSE_WORDS).astype(bool)
    values = is_true.astype("boolean").mask(~(is_true | is_false))
    return values, is_true | is_false


def _parse_date(raw: pd.Series, stripped: pd.Series) -> pd.Series:
    if pd.api.types.is_datetime64_any_dtype(raw):
        dates = raw
        if getattr(dates.dt, "tz", None) is not None:
            dates = dates.dt.tz_localize(None)
        return pd.Series(dates.dt.normalize().astype("datetime64[s]"), index=raw.index)
    well_formed = stripped.str.fullmatch(_ISO_DATE).astype(bool)
    candidates = pd.Series(stripped.where(well_formed, "").to_numpy(dtype=object), index=raw.index)
    dates = pd.to_datetime(candidates.where(well_formed), format="%Y-%m-%d", errors="coerce")
    return dates.astype("datetime64[s]")


def _report_cells(
    log: IssueLog,
    parsed_from: tuple[Table, Path],
    column: Column,
    mask: pd.Series,
    written: pd.Series,
    item_ids: pd.Series | None,
    problem: str,
) -> None:
    """Record one DQ-01 finding per flagged cell (examples capped, count exact)."""
    table, path = parsed_from
    rows = mask.index[mask.to_numpy(dtype=bool)]
    for row in rows[: log.max_examples]:
        value = written.loc[row]
        shown = f"{value!r}: " if value != "" else ""
        item = item_ids.loc[row] if item_ids is not None else ""
        log.add(
            Issue(
                "DQ-01",
                Severity.ERROR,
                f"{shown}{problem}",
                table=table.name,
                file=path.name,
                row=int(row),
                column=column.name,
                item_id=str(item) if item else None,
            )
        )
    log.bump("DQ-01", Severity.ERROR, len(rows) - min(len(rows), log.max_examples))


def _range_text(column: Column) -> str:
    sign = ">" if column.exclusive_minimum else ">="
    return f"{sign} {column.minimum:g}"


def _parse_column(
    raw: pd.Series,
    column: Column,
    log: IssueLog,
    parsed_from: tuple[Table, Path],
    item_ids: pd.Series | None,
) -> tuple[pd.Series, pd.Series]:
    """Convert one column. Returns (typed values with defaults, mask of bad cells)."""
    written, stripped, empty = _text(raw)
    bad = pd.Series(False, index=raw.index)

    def report(mask: pd.Series, problem: str) -> None:
        nonlocal bad
        mask = mask.astype(bool) & ~bad
        if mask.any():
            _report_cells(log, parsed_from, column, mask, written, item_ids, problem)
            bad = bad | mask

    if not column.allows_empty:
        report(empty, "empty cell in a required column")

    values: pd.Series
    match column.type:
        case ColumnType.STRING:
            values = stripped.where(~empty).astype("str")
            if column.identifier:
                report(~empty & (written != stripped), "identifier has surrounding whitespace")
            if column.choices:
                allowed = ", ".join(column.choices)
                report(
                    ~empty & ~stripped.isin(column.choices).astype(bool),
                    f"expected one of: {allowed}",
                )
        case ColumnType.NUMBER | ColumnType.INTEGER:
            values = _parse_number(raw, stripped, empty)
            finite = pd.Series(np.isfinite(values.to_numpy()), index=raw.index)
            report(~empty & ~finite, f"expected {_EXPECTED[column.type]}")
            if column.type is ColumnType.INTEGER:
                report(finite & (values % 1 != 0), f"expected {_EXPECTED[column.type]}")
            if column.minimum is not None:
                below = (
                    values <= column.minimum
                    if column.exclusive_minimum
                    else (values < column.minimum)
                )
                report(finite & below, f"out of range, expected {_range_text(column)}")
            values = values.where(finite & ~bad)
        case ColumnType.BOOLEAN:
            values, recognized = _parse_boolean(raw, stripped)
            report(~empty & ~recognized, f"expected {_EXPECTED[column.type]}")
        case ColumnType.DATE:
            values = _parse_date(raw, stripped)
            report(~empty & values.isna(), f"expected {_EXPECTED[column.type]}")

    if column.default is not None:
        values = values.where(~empty, column.default)
    if column.type is ColumnType.INTEGER:
        values = values.astype("Int64")
    return values, bad


def _absent_column(column: Column, index: pd.Index) -> pd.Series:
    values = _empty_typed(column, index)
    if column.default is None:
        return values
    if column.type is ColumnType.INTEGER:
        return pd.Series(int(column.default), index=index, dtype="Int64")
    if column.type is ColumnType.BOOLEAN:
        return pd.Series(bool(column.default), index=index, dtype="boolean")
    if column.type is ColumnType.NUMBER:
        return pd.Series(float(column.default), index=index, dtype="float64")
    return pd.Series(str(column.default), index=index, dtype="str")


def parse_table(table: Table, path: Path, log: IssueLog) -> ParsedTable | None:
    """Read and type one table file. Returns None when the file cannot be read."""
    raw = _read_file(table, path, log)
    if raw is None:
        return None

    # Rows with nothing in them (blank lines at the end of an export) are not data.
    if len(raw.columns):
        blank = pd.Series(True, index=raw.index)
        for name in raw.columns:
            blank &= _text(raw[name])[2]
        raw = raw.loc[~blank]

    usable = True
    for column in table.columns:
        if column.required and column.name not in raw.columns:
            usable = False
            log.add(
                Issue(
                    "DQ-01",
                    Severity.ERROR,
                    "required column is missing",
                    table=table.name,
                    file=path.name,
                    column=column.name,
                )
            )

    item_ids = _text(raw["item_id"])[1] if "item_id" in raw.columns else None
    valid = pd.Series(True, index=raw.index)
    data: dict[str, pd.Series] = {}
    for column in table.columns:
        if column.name not in raw.columns:
            data[column.name] = _absent_column(column, raw.index)
            continue
        values, bad = _parse_column(raw[column.name], column, log, (table, path), item_ids)
        data[column.name] = values
        valid &= ~bad

    return ParsedTable(
        table=table,
        path=path,
        frame=pd.DataFrame(data, index=raw.index),
        valid=valid,
        rows_read=len(raw),
        present_columns=tuple(name for name in table.column_names if name in raw.columns),
        ignored_columns=tuple(str(name) for name in raw.columns if name not in table.column_names),
        usable=usable,
    )
