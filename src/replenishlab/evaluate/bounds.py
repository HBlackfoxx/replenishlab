"""R2, the perfect-foresight bound: what the days would cost knowing the future (FR-POL-07).

Policies specification, section 2.2. No real policy can reach it; it marks
the end of the scale a policy's cost is read on.

With every future demand and lead time known, and without pack sizes, minimum
and maximum order quantities and fixed order costs, the cheapest plan has a
closed form, because each unit of demand can be decided on its own:

- serve it with the order that arrives last before it is needed, and pay the
  holding cost of the days it waits in stock;
- or, under lost sales, do not serve it and pay the shortage cost;
- or, under backlog, serve it with the first arrival after it and pay the
  shortage cost of the days the customer waits.

Leaving the order constraints and the fixed cost out makes the plan cheaper,
never dearer, so the result is a lower bound for every item, and the exact
optimum with foresight for items without those constraints. The integer
program that would include them is not built.
"""

from __future__ import annotations

import numpy as np
import numpy.typing as npt

from replenishlab.sim import ItemBatch, Streams

FloatArray = npt.NDArray[np.float64]


def perfect_foresight_bound(batch: ItemBatch, streams: Streams) -> FloatArray:
    """A lower bound on the cost per measured day of each row, with the future known.

    Stock on hand when the measured days begin is counted as free, and so is
    whatever the initial pipeline could deliver: both only lower the bound.
    """
    demand, lead_time = streams.demand, streams.lead_time
    rows, days = demand.shape
    warmup = streams.warmup_days
    day = np.arange(days)

    # The days on which something can arrive: an order placed at a review arrives
    # after its lead time.
    review = (day[None, :] % batch.review_period[:, None]) == 0
    due = day[None, :] + lead_time
    arrival = np.zeros((rows, days), dtype=np.bool_)
    row, ordered = np.nonzero(review & (due < days))
    arrival[row, due[row, ordered]] = True
    arrival[:, warmup] = True  # stock already there when the measured days begin
    if streams.initial is not None:
        arrival[:, : min(int(lead_time.max()) + 1, days)] = True  # the initial pipeline

    last = np.maximum.accumulate(np.where(arrival, day[None, :], -1), axis=1)
    waits_in_stock = np.where(last >= 0, day[None, :] - last, np.inf)
    holding = batch.holding_cost[:, None] * waits_in_stock
    shortage = batch.shortage_cost[:, None]

    # Not serving at all: the sale is lost once, or the customer waits to the end.
    after = np.where(arrival, day[None, :], days)
    following = np.minimum.accumulate(after[:, ::-1], axis=1)[:, ::-1]
    following = np.concatenate([following[:, 1:], np.full((rows, 1), days)], axis=1)
    customer_waits = following - day[None, :]
    unserved = np.where(batch.lost_sales[:, None], shortage, shortage * customer_waits)

    per_unit = np.minimum(holding, unserved)
    cost = (per_unit[:, warmup:] * demand[:, warmup:]).sum(axis=1)
    return np.asarray(cost / (days - warmup), dtype=np.float64)
