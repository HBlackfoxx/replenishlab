"""An observation built from a stock position someone reports, not from a simulation.

The policy server uses it: an ERP sends what is on hand, what is on order and
what was sold lately, and a policy reads it exactly as it reads a day of a
simulated run.
"""

from __future__ import annotations

import datetime as dt

import numpy as np
import numpy.typing as npt

from replenishlab.sim.demand import Calendar, day_of_year, ordinary_demand
from replenishlab.sim.engine import Observation
from replenishlab.sim.profile import ItemBatch, protection_interval_forecast

FloatArray = npt.NDArray[np.float64]


def snapshot_observation(
    batch: ItemBatch,
    as_of: dt.date,
    *,
    on_hand: npt.ArrayLike,
    backlog: npt.ArrayLike | None = None,
    due: npt.ArrayLike | None = None,
    sales: npt.ArrayLike | None = None,
    empty: npt.ArrayLike | None = None,
    reported: npt.ArrayLike | None = None,
    days_since_stockout: npt.ArrayLike | None = None,
) -> Observation:
    """The observation of day ``as_of`` for a batch with one row per item.

    ``due[row, k]`` is the quantity expected in ``k + 1`` days (column 0:
    tomorrow). ``sales[row, :]`` holds past daily sales, oldest first, ending
    the day before ``as_of``; give as many days as the policy's
    ``history_days``, or none for a policy that reads no history. The demand
    forecast comes from the item profiles and the calendar position of
    ``as_of``, and so does what the demand models expected of an ordinary day
    on each of the days of ``sales``. ``empty`` marks, in the same layout, the days that ended
    with nothing on hand; without it none is taken to have. ``reported``
    marks the days whose sales are real figures; the others hold a stand-in
    value, and for them the models are taken to have expected exactly that,
    so that a day nobody reported is evidence of nothing.
    """
    rows = batch.size
    stock = np.asarray(on_hand, dtype=np.float64).reshape(rows)
    waiting = np.zeros(rows) if backlog is None else np.asarray(backlog, dtype=np.float64)
    arriving = (
        np.zeros((rows, 1)) if due is None else np.asarray(due, dtype=np.float64).reshape(rows, -1)
    )
    history = None if sales is None else np.asarray(sales, dtype=np.float64).reshape(rows, -1)
    if history is not None and history.shape[1] == 0:
        history = None

    forecast = protection_interval_forecast(batch.profiles, as_of, 1)
    # The observation indexes its pipeline and its sales by the day number, as a
    # running simulation does. Day `day` is today; the newest sale sits at `day - 1`.
    day = 0 if history is None else history.shape[1]
    expected = None
    if history is not None:
        past = Calendar.from_start(as_of - dt.timedelta(days=day), day)
        expected = np.stack([ordinary_demand(p.demand).mean(past) for p in batch.profiles])[
            batch.item_index
        ]
        if reported is not None:
            real = np.asarray(reported, dtype=np.bool_).reshape(rows, -1)
            expected = np.where(real, expected, history)
    width = arriving.shape[1] + 1
    pipeline = np.zeros((rows, width))
    for ahead in range(1, width):
        pipeline[:, (day + ahead) % width] = arriving[:, ahead - 1]
    calendar = Calendar.from_start(as_of, 1)
    return Observation(
        day=day,
        batch=batch,
        reviewing=np.ones(rows, dtype=np.bool_),
        on_hand=stock,
        backlog=waiting.reshape(rows),
        on_order=arriving.sum(axis=1),
        mu_pi=forecast.mean[:, 0],
        sigma_pi=forecast.std[:, 0],
        days_since_stockout=np.full(rows, 365.0)
        if days_since_stockout is None
        else np.asarray(days_since_stockout, dtype=np.float64).reshape(rows),
        _pipeline=pipeline,
        _sales=history,
        _expected=expected,
        _empty=None
        if empty is None or history is None
        else np.asarray(empty, dtype=np.bool_).reshape(rows, -1),
        received=np.zeros(rows),
        weekday=int(calendar.weekday[0]),
        day_of_year=int(day_of_year(as_of, 1)[0]),
    )
