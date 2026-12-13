"""State of Iowa liquor sales to the canonical tables (FR-ING-05).

The State of Iowa is the only wholesaler of spirits in the state. Its open
data lists every line it sold to a licensed shop: day, shop, product, bottles
in a case, bottles sold and the amount invoiced. Seen from the State's
warehouse those sales are demand, and the question of how much to hold of
each product is the State's. The adapter reads files the user has obtained
from the Iowa Data Hub (a yearly archive, a CSV file, or a folder of them);
it never downloads anything.

All shops are added up into one location, the warehouse.

What the source does not hold, and what is assumed instead:

- **No purchase orders** (what the State ordered from distillers). The
  ``purchase_orders`` table is written empty and a constant lead time is
  declared in the config (``assumed_lead_time_days``).
- **No purchase cost.** The columns for the State's cost and price per
  bottle exist and are empty in the yearly files. The price is the amount
  invoiced over the bottles sold; the cost is that price less the State's
  markup, which is set by law at 50% of cost.
- **No stock levels.** Days on which a product was out of stock cannot be
  told from days without demand, so no censoring correction applies.

Shops, their addresses and invoice numbers are dropped (NFR-05).
"""

from __future__ import annotations

import datetime as dt
import zipfile
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import IO, Any

import pandas as pd

from replenishlab.adapters.uci_online_retail import AdapterError, Conversion

STATE_MARKUP = 0.5
"""The State sells a bottle at its cost plus this share of it."""

_NEEDED = ("ordered_on", "item_no", "sales_bottles", "sales_dollars")
_OPTIONAL = ("im_desc", "category_name", "vendor_number", "pack")
_TEXT = ("ordered_on", "item_no", "im_desc", "category_name", "vendor_number")
_ATTRIBUTES = {
    "im_desc": "description",
    "category_name": "category",
    "vendor_number": "supplier_id",
    "pack": "pack_size",
    "price": "unit_price",
}


@dataclass
class IowaSales:
    """What the conversion needs of the sale lines, added up file by file.

    ``daily`` has one row per day and product: bottles sold net of returns,
    the amount invoiced for the lines sold, and whether any line was a sale.
    ``counts[name]`` says how many sale lines of each product carried each
    value of an attribute (its description, its price per bottle, ...).
    """

    daily: pd.DataFrame
    counts: dict[str, pd.Series]
    lines: int
    unreadable: int


@contextmanager
def _opened(path: Path) -> Iterator[list[tuple[str, IO[bytes]]]]:
    """The CSV tables inside a file: the file itself, or every CSV of an archive."""
    if path.suffix.lower() == ".zip":
        try:
            archive = zipfile.ZipFile(path)
        except zipfile.BadZipFile as error:
            raise AdapterError(f"{path}: not a readable archive ({error})") from error
        with archive:
            names = sorted(name for name in archive.namelist() if name.lower().endswith(".csv"))
            handles = [(f"{path}:{name}", archive.open(name)) for name in names]
            try:
                yield handles
            finally:
                for _, handle in handles:
                    handle.close()
    else:
        with path.open("rb") as handle:
            yield [(str(path), handle)]


def _files(path: Path) -> list[Path]:
    if path.is_dir():
        found = sorted(p for p in path.iterdir() if p.suffix.lower() in (".zip", ".csv"))
        if not found:
            raise AdapterError(f"{path}: no .zip or .csv file in this folder")
        return found
    if not path.is_file():
        raise AdapterError(f"{path}: no such file")
    return [path]


def _summed(parts: list[pd.Series]) -> pd.Series:
    total: pd.Series = pd.concat(parts).groupby(level=[0, 1]).sum()
    return total


def read_sales(path: Path) -> IowaSales:
    """Read sale lines from a yearly archive, a CSV file, or a folder of them.

    The files are read table by table and added up at once, so three years
    (eight million lines) need little memory.
    """
    days: list[pd.DataFrame] = []
    counted: dict[str, list[pd.Series]] = {name: [] for name in _ATTRIBUTES}
    lines = unreadable = 0
    for file in _files(path):
        with _opened(file) as tables:
            for label, handle in tables:
                header = pd.read_csv(handle, nrows=0).columns
                missing = [name for name in _NEEDED if name not in header]
                if missing:
                    raise AdapterError(
                        f"{label}: not an Iowa liquor sales file, column(s) missing: "
                        f"{', '.join(missing)}"
                    )
                handle.seek(0)
                wanted = [*_NEEDED, *(name for name in _OPTIONAL if name in header)]
                part = pd.read_csv(
                    handle,
                    usecols=wanted,
                    dtype={name: "string" for name in _TEXT if name in wanted},
                )
                lines += len(part)
                part["date"] = pd.to_datetime(part["ordered_on"], errors="coerce").dt.normalize()
                part["item_id"] = part["item_no"].str.strip()
                for name in ("sales_bottles", "sales_dollars"):
                    part[name] = pd.to_numeric(part[name], errors="coerce")
                bad = part[["date", "item_id", "sales_bottles"]].isna().any(axis=1)
                unreadable += int(bad.sum())
                part = part[~bad]
                sold = part[(part["sales_bottles"] > 0) & (part["sales_dollars"] > 0)].copy()
                sold["price"] = (sold["sales_dollars"] / sold["sales_bottles"]).round(2)
                keys = ["date", "item_id"]
                day = part.groupby(keys)["sales_bottles"].sum().rename("quantity").to_frame()
                day["revenue"] = sold.groupby(keys)["sales_dollars"].sum()
                day["sold"] = sold.groupby(keys).size()
                days.append(day.fillna({"revenue": 0.0, "sold": 0}))
                for name in _ATTRIBUTES:
                    if name in sold.columns:
                        counted[name].append(sold.groupby(["item_id", name]).size())
    if not days:
        raise AdapterError(f"{path}: no table was found")
    daily = pd.concat(days).groupby(level=[0, 1]).sum().reset_index()
    counts = {name: _summed(parts) for name, parts in counted.items() if parts}
    return IowaSales(daily=daily, counts=counts, lines=lines, unreadable=unreadable)


def _most_frequent(counts: pd.Series) -> pd.Series:
    """Per product, the value carried by the most sale lines."""
    ordered = counts.sort_values(ascending=False, kind="stable")
    first = ordered.groupby(level=0, sort=False).head(1)
    return pd.Series(first.index.get_level_values(1), index=first.index.get_level_values(0))


def _median(counts: pd.Series) -> pd.Series:
    """Per product, the median over its sale lines of a value given with its line counts."""
    table = counts.rename("lines").reset_index()
    table = table.sort_values(["item_id", table.columns[1]], kind="stable")
    reached = table.groupby("item_id")["lines"].cumsum()
    half = table.groupby("item_id")["lines"].transform("sum") / 2.0
    middle = table[reached >= half].groupby("item_id").head(1)
    return pd.Series(middle.iloc[:, 1].to_numpy(), index=middle["item_id"].to_numpy())


def convert(
    sales: IowaSales,
    *,
    name: str = "iowa-liquor-sales",
    markup: float = STATE_MARKUP,
    lead_time_days: int = 7,
    min_days_sold: int = 30,
    top: int | None = None,
    select_until: dt.date | None = None,
) -> Conversion:
    """Turn the sale lines into ``items``, ``demand`` and an empty ``purchase_orders``.

    ``min_days_sold`` drops products sold on fewer distinct days; ``top`` keeps
    those with the largest revenue. With ``select_until`` both are counted on
    the days up to that one only, so that a test on later days does not rest
    on products chosen with those days in view.
    """
    if markup < 0:
        raise AdapterError("the markup cannot be negative")
    daily = sales.daily
    if daily.empty:
        raise AdapterError("no sale line with a day, a product and a quantity was found")
    seen = daily if select_until is None else daily[daily["date"] <= pd.Timestamp(select_until)]
    seen = seen[seen["sold"] > 0]
    days_sold = seen.groupby("item_id")["date"].nunique()
    revenue = seen.groupby("item_id")["revenue"].sum()
    chosen = days_sold[days_sold >= min_days_sold].index
    if top is not None:
        chosen = revenue.loc[chosen].sort_values(ascending=False, kind="stable").head(top).index
    until = "" if select_until is None else f" up to {select_until.isoformat()}"
    if len(chosen) == 0:
        raise AdapterError(f"no product was sold on at least {min_days_sold} days{until}")

    kept = daily[daily["item_id"].isin(chosen)]
    # Returns are netted within the day; a day that nets to nothing has no row.
    demand = kept.loc[kept["quantity"] > 0, ["date", "item_id", "quantity"]]
    demand = demand.sort_values(["date", "item_id"], kind="stable").reset_index(drop=True)
    demand["date"] = demand["date"].dt.strftime("%Y-%m-%d")
    item_ids = sorted(set(demand["item_id"]))

    price = _median(sales.counts["price"]).reindex(item_ids)
    items: dict[str, Any] = {
        "item_id": item_ids,
        "unit_cost": (price / (1.0 + markup)).round(4).to_numpy(),
        "unit_price": price.round(4).to_numpy(),
    }
    if "pack" in sales.counts:
        pack = pd.to_numeric(_most_frequent(sales.counts["pack"]), errors="coerce")
        items["pack_size"] = pack.reindex(item_ids).where(lambda size: size > 0, 1.0).to_numpy()
    for source, column in (("vendor_number", "supplier_id"), ("category_name", "category")):
        if source in sales.counts:
            values = _most_frequent(sales.counts[source]).reindex(item_ids)
            items[column] = values.fillna("").astype(str).str.strip().to_numpy()
    if "im_desc" in sales.counts:
        described = _most_frequent(sales.counts["im_desc"]).reindex(item_ids)
        items["description"] = described.fillna("").astype(str).str.strip().to_numpy()

    orders = pd.DataFrame(
        columns=["po_line_id", "item_id", "order_date", "receipt_date", "quantity_ordered"]
    )
    config = {
        "dataset": {"name": name, "currency": "USD"},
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
        f"{sales.lines:,} sale lines read ({sales.unreadable:,} without a readable day, "
        "product or quantity), all shops added up into one location.",
        f"{len(item_ids):,} of {daily['item_id'].nunique():,} products kept (sold on at least "
        f"{min_days_sold} days"
        + (f", the {top} with the largest revenue" if top is not None else "")
        + (f"; both counted{until}" if select_until is not None else "")
        + ").",
        f"{len(demand):,} product-days of sales from {demand['date'].min()} to "
        f"{demand['date'].max()}; {returned:,.0f} bottles on days that net to a return were "
        "left out.",
        "Unit price = median over the sale lines of the amount invoiced per bottle (the "
        "file's own price column is empty).",
        f"ASSUMED: unit cost = unit price / {1.0 + markup:g}: the State's markup of "
        f"{markup:.0%} on its cost. The file's own cost column is empty.",
        f"ASSUMED: a lead time of {lead_time_days} day{'' if lead_time_days == 1 else 's'} for "
        "every product. The source has no purchase orders.",
        "ASSUMED: a holding rate of 25% a year, and a lost sale costs its margin.",
        "The source has no stock levels: stockout days cannot be told from days without "
        "demand, so recorded sales are taken as demand.",
        "Shops, their addresses and invoice numbers were dropped.",
    ]
    return Conversion(
        tables={"items": pd.DataFrame(items), "demand": demand, "purchase_orders": orders},
        config=config,
        notes=notes,
        source="convert iowa-liquor-sales",
    )
