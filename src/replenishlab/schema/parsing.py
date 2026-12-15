"""Read canonical table files and turn raw cells into typed columns.

Covers FR-ING-01 (CSV and Parquet), FR-ING-02 (every problem names the file,
row and column) and FR-ING-04 (documented defaults). All findings here belong
to check DQ-01.

Row numbers are the ones a person sees when opening the file: for CSV the
header is row 1 and the first data row is row 2; for Parquet, which has no
header row, the first record is row 1.

A CSV file is read as spreadsheets and ERPs really write it (FR-ING-07), and
each departure from the documented form is reported once, as an info line of
check DQ-17: columns separated by semicolons or tabs, Windows-1252 text,
numbers with a decimal comma or with separators between thousands, dates
written day/month/year, and column names spelled "Item ID" for ``item_id``.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from replenishlab.schema.issues import Issue, IssueLog, Severity
from replenishlab.schema.tables import Column, ColumnType, Table

_TRUE_WORDS = frozenset({"true", "t", "yes", "y", "1"})
_FALSE_WORDS = frozenset({"false", "f", "no", "n", "0"})
_ISO_DATE = r"(\d{4})[-/](\d{1,2})[-/](\d{1,2})(?:[ T]\d{1,2}:\d{2}.*)?"
"""Year first: 2025-03-31, 2025/03/31, with or without a time of day."""
_LOCAL_DATE = r"(\d{1,2})[/.\-](\d{1,2})[/.\-](\d{4})(?:[ T]\d{1,2}:\d{2}.*)?"
"""Year last: 31/03/2025 or 03/31/2025. Which comes first is decided per column."""
_DELIMITERS = (",", ";", "\t", "|")
_DELIMITER_NAMES = {";": "semicolons", "\t": "tabs", "|": "vertical bars"}
_THOUSANDS_SPACES = r"-?\d{1,3}(?:[ \u00a0\u202f']\d{3})+(?:[.,]\d+)?"
_THOUSANDS_DOTS = r"-?\d{1,3}(?:\.\d{3})+(?:,\d+)?"
_THOUSANDS_COMMAS = r"-?\d{1,3}(?:,\d{3})+(?:\.\d+)?"
_COMMA_DECIMAL = r"-?\d+,\d+"
_ONE_GROUP = r"-?[1-9]\d{0,2},\d{3}"
"""1,234: one thousand two hundred, or one and a bit. Decided by the rest of the column."""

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
    table cannot be used at all. ``date_order`` is "day" or "month" when the
    table's dates are written year last and show which of the two comes
    first; the tables read after it take that as their answer when their own
    dates do not tell.
    """

    table: Table
    path: Path
    frame: pd.DataFrame
    valid: pd.Series
    rows_read: int
    present_columns: tuple[str, ...]
    ignored_columns: tuple[str, ...]
    usable: bool
    date_order: str | None = None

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
                    f"or {candidates[1].name} in {data_dir}"
                    + (
                        ". If you have no purchase orders to export, add a "
                        "purchase_orders.csv holding its header line only and state the "
                        "lead time in replenishlab.yaml (calibration: "
                        "{assumed_lead_time_days: 7})"
                        if table.name == "purchase_orders"
                        else ""
                    ),
                    table=table.name,
                    file=candidates[0].name,
                )
            )
        return None
    return found[0]


def _note(log: IssueLog, table: Table, path: Path, message: str, column: str | None = None) -> None:
    log.add(Issue("DQ-17", Severity.INFO, message, table=table.name, file=path.name, column=column))


def _delimiter(header: str) -> str:
    """The character that separates the columns, judged from the header line."""
    counts = {mark: header.count(mark) for mark in _DELIMITERS}
    best = max(_DELIMITERS, key=lambda mark: counts[mark])
    return best if counts[best] > 0 else ","


def _read_csv(path: Path) -> tuple[pd.DataFrame, str, str]:
    """Raw cells of a CSV file, with the encoding and the separator it was read with."""
    for encoding in ("utf-8-sig", "cp1252"):
        try:
            with path.open(encoding=encoding, newline="") as handle:
                delimiter = _delimiter(handle.readline())
            raw = pd.read_csv(
                path,
                sep=delimiter,
                dtype=str,
                keep_default_na=False,
                na_filter=False,
                skip_blank_lines=False,
                encoding=encoding,
            )
        except UnicodeDecodeError:
            if encoding == "cp1252":
                raise
            continue
        return raw, encoding, delimiter
    raise AssertionError("unreachable")


def _canonical_name(name: object, table: Table) -> str:
    """A header as the schema spells it: "Item ID" and "item-id" are ``item_id``."""
    written = str(name).strip()
    if written in table.column_names:
        return written
    folded = re.sub(r"[\s\-./]+", "_", written).strip("_").lower()
    return folded if folded in table.column_names else written


def _renamed(
    raw: pd.DataFrame, table: Table, path: Path, log: IssueLog, renames: Mapping[str, str]
) -> pd.DataFrame | None:
    """Give the export's own column names the names of the schema (FR-ING-08).

    ``renames`` maps a column of the table to the name the export gives it.
    A file that already bears the documented name is left as it is (a
    dataset written back by the tool does). Both names in one file are two
    candidates for one column: an error.
    """
    for column, source in renames.items():
        wanted = source.strip()
        names = [str(name) for name in raw.columns]
        found = [name for name in names if name == wanted] or [
            name for name in names if name.strip().casefold() == wanted.casefold()
        ]
        if not found or found[0] == column:
            continue
        if column in names:
            log.add(
                Issue(
                    "DQ-01",
                    Severity.ERROR,
                    f"two columns for one: the file has {column!r}, and replenishlab.yaml says "
                    f"{column} is in column {found[0]!r}",
                    table=table.name,
                    file=path.name,
                    column=column,
                )
            )
            return None
        raw = raw.rename(columns={found[0]: column})
        _note(log, table, path, f"column {found[0]!r} read as {column}", column)
    return raw


def _read_file(
    table: Table, path: Path, log: IssueLog, renames: Mapping[str, str] | None = None
) -> pd.DataFrame | None:
    """Read a file as raw cells, indexed by source row number."""
    try:
        if path.suffix == ".csv":
            raw, encoding, delimiter = _read_csv(path)
            if encoding != "utf-8-sig":
                _note(log, table, path, "text read as Windows-1252: the file is not UTF-8")
            if delimiter != ",":
                _note(log, table, path, f"columns are separated by {_DELIMITER_NAMES[delimiter]}")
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
    raw.columns = pd.Index([_canonical_name(name, table) for name in raw.columns])
    if renames:
        renamed = _renamed(raw, table, path, log, renames)
        if renamed is None:
            return None
        raw = renamed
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


def _parse_number(
    raw: pd.Series, stripped: pd.Series, empty: pd.Series, semicolons: bool = False
) -> tuple[pd.Series, list[str]]:
    """Numbers as they are written in exports. Returns the values and what was assumed.

    Spaces or apostrophes between thousands are dropped. A comma is the
    decimal mark when the column shows it cannot be anything else (12,5 or
    1.234,56), or when it could be either (1,234) in a file whose columns are
    separated by semicolons, which is how a spreadsheet set to a comma
    decimal writes CSV. Otherwise commas between groups of three digits are
    separators of thousands.
    """
    if pd.api.types.is_numeric_dtype(raw) and not pd.api.types.is_bool_dtype(raw):
        return pd.Series(raw.to_numpy(dtype="float64", na_value=np.nan), index=raw.index), []
    notes: list[str] = []
    text = pd.Series(stripped.where(~empty, "").to_numpy(dtype=object), index=raw.index).astype(str)
    spaced = text.str.fullmatch(_THOUSANDS_SPACES)
    if spaced.any():
        text = text.where(~spaced, text.str.replace(r"[ \u00a0\u202f']", "", regex=True))
        notes.append("thousands are separated by spaces")
    if text.str.contains(",", regex=False).any():
        plain = text.str.fullmatch(_COMMA_DECIMAL)
        either = text.str.fullmatch(_ONE_GROUP)
        dotted = text.str.fullmatch(_THOUSANDS_DOTS)
        decimal = bool((plain & ~either).any() or (dotted & text.str.contains(",")).any())
        if decimal or (semicolons and bool(plain.any())):
            text = text.where(~dotted, text.str.replace(".", "", regex=False))
            text = text.str.replace(",", ".", regex=False)
            notes.append("numbers are written with a decimal comma")
        else:
            grouped = text.str.fullmatch(_THOUSANDS_COMMAS)
            if grouped.any():
                text = text.where(~grouped, text.str.replace(",", "", regex=False))
                notes.append("thousands are separated by commas")
    numbers = pd.to_numeric(text.where(text != "", None), errors="coerce")
    return pd.Series(numbers.to_numpy(dtype="float64", na_value=np.nan), index=raw.index), notes


def _parse_boolean(raw: pd.Series, stripped: pd.Series) -> tuple[pd.Series, pd.Series]:
    """Return (values, mask of recognized cells)."""
    if pd.api.types.is_bool_dtype(raw):
        return raw.astype("boolean"), raw.notna().astype(bool)
    lowered = stripped.str.lower()
    is_true = lowered.isin(_TRUE_WORDS).astype(bool)
    is_false = lowered.isin(_FALSE_WORDS).astype(bool)
    values = is_true.astype("boolean").mask(~(is_true | is_false))
    return values, is_true | is_false


def _order_shown(texts: list[pd.Series]) -> str | None:
    """Whether dates written year last put the day or the month first: "day", "month",
    or None when they do not tell (no number above twelve) or contradict each other."""
    day_first = month_first = False
    for text in texts:
        local = text.astype(str).str.extract("^" + _LOCAL_DATE + "$")
        local = local.apply(pd.to_numeric, errors="coerce")
        day_first = day_first or bool((local[0] > 12).any())
        month_first = month_first or bool((local[1] > 12).any())
    if day_first == month_first:
        return None
    return "day" if day_first else "month"


def _parse_date(
    raw: pd.Series, stripped: pd.Series, elsewhere: str | None = None
) -> tuple[pd.Series, list[str], pd.Series]:
    """Dates as they are written in exports.

    Returns the dates, what was assumed, and a mask of the cells that can be
    read two ways. Year first (2025-03-31, with or without a time) is always
    understood. Year last (31/03/2025) is read day first or month first
    according to the column itself: one of the two leading numbers must go
    above twelve somewhere, and only one. A column that does not tell (every
    date before the 13th of a month) follows ``elsewhere``, what the other
    date columns of the dataset show; without that it is ambiguous and is not
    guessed.
    """
    nothing = pd.Series(False, index=raw.index)
    if pd.api.types.is_datetime64_any_dtype(raw):
        dates = raw
        if getattr(dates.dt, "tz", None) is not None:
            dates = dates.dt.tz_localize(None)
        typed = pd.Series(dates.dt.normalize().astype("datetime64[s]"), index=raw.index)
        return typed, [], nothing
    text = pd.Series(stripped.to_numpy(dtype=object), index=raw.index).astype(str)
    notes: list[str] = []
    parts = pd.DataFrame(np.nan, index=raw.index, columns=["year", "month", "day"])
    iso = text.str.extract("^" + _ISO_DATE + "$").apply(pd.to_numeric, errors="coerce")
    found = iso[0].notna()
    parts.loc[found, ["year", "month", "day"]] = iso.loc[found, [0, 1, 2]].to_numpy()
    local = text.str.extract("^" + _LOCAL_DATE + "$").apply(pd.to_numeric, errors="coerce")
    written = local[0].notna()
    ambiguous = nothing
    if written.any():
        day_first = bool((local.loc[written, 0] > 12).any())
        month_first = bool((local.loc[written, 1] > 12).any())
        shown = None if day_first == month_first else "day" if day_first else "month"
        order = shown or (None if day_first and month_first else elsewhere)
        if order is not None:
            columns = [2, 1, 0] if order == "day" else [2, 0, 1]
            parts.loc[written, ["year", "month", "day"]] = local.loc[written, columns].to_numpy()
            notes.append(f"dates are written {'day/month' if order == 'day' else 'month/day'}/year")
        elif not day_first:
            ambiguous = written
    known = parts.notna().all(axis=1)
    dates = pd.Series(pd.NaT, index=raw.index, dtype="datetime64[s]")
    if known.any():
        built = pd.to_datetime(parts.loc[known].astype("int64"), errors="coerce")
        dates.loc[known] = built.astype("datetime64[s]")
    return dates, notes, ambiguous.astype(bool)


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
    semicolons: bool = False,
    date_order: str | None = None,
) -> tuple[pd.Series, pd.Series]:
    """Convert one column. Returns (typed values with defaults, mask of bad cells)."""
    written, stripped, empty = _text(raw)
    bad = pd.Series(False, index=raw.index)
    notes: list[str] = []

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
            values, notes = _parse_number(raw, stripped, empty, semicolons)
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
            values, notes, two_ways = _parse_date(raw, stripped, date_order)
            report(
                ~empty & two_ways,
                "a date that reads two ways (day/month or month/day): write the dates of "
                "this column as YYYY-MM-DD",
            )
            report(~empty & values.isna(), f"expected {_EXPECTED[column.type]}")

    for note in notes:
        _note(log, parsed_from[0], parsed_from[1], note, column.name)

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


def parse_table(
    table: Table,
    path: Path,
    log: IssueLog,
    date_order: str | None = None,
    renames: Mapping[str, str] | None = None,
) -> ParsedTable | None:
    """Read and type one table file. Returns None when the file cannot be read.

    ``date_order`` is what tables read earlier showed about dates written year
    last ("day" or "month" first); it applies where this table's own dates do
    not tell. ``renames`` says which column of the export holds a column of
    the table (the ``columns`` key of the dataset config).
    """
    raw = _read_file(table, path, log, renames)
    if raw is None:
        return None
    semicolons = False
    if path.suffix == ".csv":
        with path.open("rb") as handle:
            semicolons = b";" in handle.readline()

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
                    "required column is missing"
                    + (
                        f": replenishlab.yaml says it is in column {renames[column.name]!r}, "
                        "which the file does not have"
                        if renames and column.name in renames
                        else ""
                    )
                    + (
                        f" (the file has: {', '.join(str(name) for name in raw.columns[:12])})"
                        if len(raw.columns)
                        else ""
                    ),
                    table=table.name,
                    file=path.name,
                    column=column.name,
                )
            )

    item_ids = _text(raw["item_id"])[1] if "item_id" in raw.columns else None
    dated = [
        _text(raw[column.name])[1]
        for column in table.columns
        if column.type is ColumnType.DATE and column.name in raw.columns
    ]
    own_order = _order_shown(dated) if dated else None
    order = own_order or date_order
    valid = pd.Series(True, index=raw.index)
    data: dict[str, pd.Series] = {}
    for column in table.columns:
        if column.name not in raw.columns:
            data[column.name] = _absent_column(column, raw.index)
            continue
        values, bad = _parse_column(
            raw[column.name], column, log, (table, path), item_ids, semicolons, order
        )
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
        date_order=own_order,
    )
