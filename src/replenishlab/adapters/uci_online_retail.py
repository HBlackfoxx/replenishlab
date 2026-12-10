"""UCI Online Retail and Online Retail II to the canonical tables (FR-ING-05).

The source is a list of invoice lines of a UK online gift-ware retailer:
invoice number, stock code, description, quantity, invoice time, unit price,
customer and country. The adapter reads a file the user has obtained; it
never downloads anything.

What the source does not hold, and what is assumed instead:

- **No purchase orders.** The ``purchase_orders`` table is written empty and
  a constant lead time is declared in the config (``assumed_lead_time_days``).
- **No purchase cost.** ``unit_cost`` is the selling price less an assumed
  gross margin.
- **No stock levels.** Days on which an item was out of stock cannot be told
  from days without demand, so no censoring correction applies.

Customer identifiers, countries and invoice numbers are dropped (NFR-05).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pandas as pd
import yaml

PRODUCT_CODE = r"^\d{5}[A-Z]*$"
"""Stock codes of goods. Others are postage, fees, samples and manual corrections."""

_COLUMNS = {
    "invoiceno": "invoice",
    "invoice": "invoice",
    "stockcode": "stock_code",
    "description": "description",
    "quantity": "quantity",
    "invoicedate": "invoice_date",
    "unitprice": "price",
    "price": "price",
}
_NEEDED = ("stock_code", "quantity", "invoice_date", "price")


class AdapterError(ValueError):
    """A source file that cannot be converted."""


@dataclass
class Conversion:
    """Canonical tables, the config that goes with them, and what was assumed."""

    tables: dict[str, pd.DataFrame]
    config: dict[str, Any]
    notes: list[str] = field(default_factory=list)
    source: str = "convert uci-online-retail"


def read_source(path: Path) -> pd.DataFrame:
    """Read the invoice lines from an Excel workbook (every sheet) or a CSV file."""
    if not path.is_file():
        raise AdapterError(f"{path}: no such file")
    if path.suffix.lower() in (".xlsx", ".xls"):
        try:
            sheets = pd.read_excel(path, sheet_name=None, dtype=str)
        except ImportError as error:
            raise AdapterError(
                f"{path}: reading a workbook needs the openpyxl package "
                "(pip install openpyxl), or save the sheet as CSV"
            ) from error
        frame = pd.concat(list(sheets.values()), ignore_index=True)
    else:
        try:
            frame = pd.read_csv(path, dtype=str, encoding="utf-8")
        except UnicodeDecodeError:
            frame = pd.read_csv(path, dtype=str, encoding="cp1252")
    renamed = {
        column: _COLUMNS[key]
        for column in frame.columns
        if (key := str(column).lower().replace(" ", "").replace("_", "")) in _COLUMNS
    }
    frame = frame.rename(columns=renamed)
    missing = [name for name in _NEEDED if name not in frame.columns]
    if missing:
        raise AdapterError(
            f"{path}: not an Online Retail file, column(s) missing: {', '.join(missing)}"
        )
    return frame


def convert(
    frame: pd.DataFrame,
    *,
    name: str = "uci-online-retail",
    gross_margin: float = 0.4,
    lead_time_days: int = 7,
    min_days_sold: int = 30,
    top: int | None = None,
    day_first: bool = False,
) -> Conversion:
    """Turn invoice lines into ``items``, ``demand`` and an empty ``purchase_orders``.

    ``min_days_sold`` drops items sold on fewer distinct days; ``top`` keeps
    the items with the largest revenue. ``day_first`` reads ``01/12/2010`` as
    the first of December (the workbook's own dates need no such hint).
    """
    if not 0.0 <= gross_margin < 1.0:
        raise AdapterError("the gross margin must be at least 0 and below 1")
    lines = pd.DataFrame(
        {
            "item_id": frame["stock_code"].astype("string").str.strip().str.upper(),
            "quantity": pd.to_numeric(frame["quantity"], errors="coerce"),
            "price": pd.to_numeric(frame["price"], errors="coerce"),
            "date": pd.to_datetime(
                frame["invoice_date"], errors="coerce", dayfirst=day_first
            ).dt.normalize(),
            "description": frame["description"].astype("string").str.strip()
            if "description" in frame.columns
            else pd.Series(pd.NA, index=frame.index, dtype="string"),
        }
    )
    total = len(lines)
    unreadable = lines[["item_id", "quantity", "price", "date"]].isna().any(axis=1)
    goods = lines["item_id"].str.match(PRODUCT_CODE).fillna(False).astype(bool)
    priced = (lines["price"] > 0).fillna(False)
    kept = lines[~unreadable & goods & priced]
    if kept.empty:
        raise AdapterError("no invoice line of goods with a price and a date was found")

    sold = kept[kept["quantity"] > 0]
    days_sold = sold.groupby("item_id")["date"].nunique()
    revenue = (sold["quantity"] * sold["price"]).groupby(sold["item_id"]).sum()
    chosen = days_sold[days_sold >= min_days_sold].index
    if top is not None:
        chosen = revenue.loc[chosen].sort_values(ascending=False, kind="stable").head(top).index
    if len(chosen) == 0:
        raise AdapterError(f"no item was sold on at least {min_days_sold} days")
    kept = kept[kept["item_id"].isin(chosen)]
    sold = sold[sold["item_id"].isin(chosen)]

    # Returns are netted within the day; a day that nets to nothing has no row.
    daily = kept.groupby(["date", "item_id"], sort=True)["quantity"].sum().reset_index()
    demand = daily[daily["quantity"] > 0].reset_index(drop=True)
    demand["date"] = demand["date"].dt.strftime("%Y-%m-%d")

    price = sold.groupby("item_id")["price"].median()
    described = sold.dropna(subset=["description"])
    description = described.groupby("item_id")["description"].agg(
        lambda values: values.value_counts().index[0]
    )
    item_ids = sorted(set(demand["item_id"]))
    items = pd.DataFrame(
        {
            "item_id": item_ids,
            "unit_cost": (price.loc[item_ids] * (1.0 - gross_margin)).round(4).to_numpy(),
            "unit_price": price.loc[item_ids].round(4).to_numpy(),
            "description": description.reindex(item_ids).fillna("").to_numpy(),
        }
    )
    orders = pd.DataFrame(
        columns=["po_line_id", "item_id", "order_date", "receipt_date", "quantity_ordered"]
    )
    config = {
        "dataset": {"name": name, "currency": "GBP"},
        "costs": {
            "holding_rate_per_year": 0.25,
            "fixed_order_cost": 0.0,
            "shortage": {"mode": "lost_sales", "method": "margin"},
        },
        "review_period_days": 1,
        "calibration": {"assumed_lead_time_days": lead_time_days},
    }
    returned = float(-kept.loc[kept["quantity"] < 0, "quantity"].sum())
    notes = [
        f"{total:,} invoice lines read; {int((~unreadable & goods & priced).sum()):,} are lines "
        f"of goods with a price and a date ({int(unreadable.sum()):,} unreadable, "
        f"{int((~unreadable & ~goods).sum()):,} postage, fees and corrections, "
        f"{int((~unreadable & goods & ~priced).sum()):,} without a price).",
        f"{len(item_ids):,} of {days_sold.size:,} items kept (sold on at least {min_days_sold} "
        "days" + (f", the {top} with the largest revenue" if top is not None else "") + ").",
        f"{len(demand):,} item-days of sales from {demand['date'].min()} to "
        f"{demand['date'].max()}; {returned:,.0f} returned units netted within their day.",
        f"ASSUMED: unit cost = median selling price less a gross margin of {gross_margin:.0%}. "
        "The source has no purchase cost.",
        f"ASSUMED: a lead time of {lead_time_days} day{'' if lead_time_days == 1 else 's'} for "
        "every item. The source has no purchase orders.",
        "ASSUMED: a holding rate of 25% a year, and a lost sale costs its margin.",
        "The source has no stock levels: stockout days cannot be told from days without "
        "demand, so recorded sales are taken as demand.",
        "Customer identifiers, countries and invoice numbers were dropped.",
    ]
    return Conversion(
        tables={"items": items, "demand": demand, "purchase_orders": orders},
        config=config,
        notes=notes,
    )


def write_conversion(conversion: Conversion, out_dir: Path) -> None:
    """Write the tables as CSV, the config, and the notes on what was assumed."""
    out_dir.mkdir(parents=True, exist_ok=True)
    for table, frame in conversion.tables.items():
        frame.to_csv(out_dir / f"{table}.csv", index=False, lineterminator="\n")
    header = f"# Written by `replenishlab {conversion.source}`. Costs are assumptions.\n"
    (out_dir / "replenishlab.yaml").write_text(
        header + yaml.safe_dump(conversion.config, sort_keys=False),
        encoding="utf-8",
        newline="\n",
    )
    (out_dir / "CONVERSION.md").write_text(
        "# Conversion notes\n\n" + "\n".join(f"- {note}" for note in conversion.notes) + "\n",
        encoding="utf-8",
        newline="\n",
    )
