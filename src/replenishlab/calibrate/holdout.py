"""A dataset as it stood on an earlier day, for out-of-sample tests.

Fitting on all of a history and replaying that same history flatters every
model: the replay holds no surprise. Cutting the tables at a day, fitting on
what was known then and replaying what came after is the honest test, and the
only one that can show a forecast drifting away from what happens next.
"""

from __future__ import annotations

import datetime as dt
from pathlib import Path

import pandas as pd

from replenishlab.schema import Dataset, load_dataset
from replenishlab.schema.config import CONFIG_FILE_NAME

_DATED = {
    "demand": "date",
    "purchase_orders": "order_date",
    "stock_snapshots": "date",
    "stock_adjustments": "date",
}
"""The column that says when a row became known, per table that has one."""


def dataset_until(dataset: Dataset, last_day: dt.date, folder: Path) -> Dataset:
    """The dataset as it was known on the evening of ``last_day``.

    Rows dated after that day are left out. A purchase order placed by then
    and received later is kept as an open order: its receipt was not known
    yet. The cut tables are written to ``folder`` and read back through the
    ordinary checks, so the result is a dataset like any other, with its own
    data-quality report.
    """
    folder.mkdir(parents=True, exist_ok=True)
    cut = pd.Timestamp(last_day)
    for name, table in dataset.tables.items():
        frame = table
        column = _DATED.get(name)
        if column is not None:
            frame = frame[frame[column] <= cut]
        if name == "purchase_orders":
            frame = frame.copy()
            later = frame["receipt_date"] > cut
            frame.loc[later, "receipt_date"] = pd.NaT
            if "quantity_received" in frame.columns:
                frame.loc[later, "quantity_received"] = float("nan")
        frame.to_csv(
            folder / f"{name}.csv", index=False, date_format="%Y-%m-%d", lineterminator="\n"
        )
    config = dataset.path / CONFIG_FILE_NAME
    if config.is_file():
        (folder / CONFIG_FILE_NAME).write_bytes(config.read_bytes())
    return load_dataset(folder)
