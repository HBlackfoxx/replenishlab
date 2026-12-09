"""Cost parameters per item, from the item master and the dataset config (FR-CAL-05).

Calibration specification, section 3. Three costs drive every comparison:

- the **holding cost** h, per unit per day in stock: unit cost times the
  yearly holding rate, divided by 365;
- the **shortage cost** p, per unit not served: the lost margin, or the value
  implied by a target service level, or a number given in the config;
- the **fixed order cost** K, per order line placed.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import numpy.typing as npt
import pandas as pd

from replenishlab.schema.config import CostConfig

FloatArray = npt.NDArray[np.float64]


@dataclass(frozen=True)
class Costs:
    """One entry per item; ``flags`` lists what had to be assumed for each."""

    holding: FloatArray
    shortage: FloatArray
    fixed: FloatArray
    flags: tuple[tuple[str, ...], ...]


def derive_costs(items: pd.DataFrame, config: CostConfig, reference_cost: float) -> Costs:
    """Costs of the given item rows.

    ``reference_cost`` (the median unit cost of the dataset) stands in for a
    unit cost that is missing or zero, since the holding cost cannot be
    derived without one; the item is flagged. With the ``margin`` method, an
    item without a selling price, or sold at or below cost, falls back to the
    service-level method and is flagged.
    """
    cost = items["unit_cost"].to_numpy(dtype=np.float64, na_value=np.nan)
    price = items["unit_price"].to_numpy(dtype=np.float64, na_value=np.nan)
    no_cost = ~(cost > 0)
    cost = np.where(no_cost, reference_cost, cost)
    holding = cost * config.holding_rate_per_year / 365.0

    shortage = config.shortage
    level = shortage.target_service_level
    from_service_level = holding * level / (1.0 - level)
    no_margin = np.zeros(len(items), dtype=np.bool_)
    if shortage.method == "margin":
        margin = price - cost
        no_margin = ~(margin > 0)
        penalty = np.where(no_margin, from_service_level, margin * (1.0 + shortage.goodwill_factor))
    elif shortage.method == "service_level":
        penalty = from_service_level
    else:
        penalty = np.full(len(items), float(shortage.explicit_cost or 0.0))

    flags = tuple(
        tuple(
            name
            for name, applies in (
                ("unit_cost_assumed", bool(no_cost[row])),
                ("shortage_cost_from_service_level", bool(no_margin[row])),
            )
            if applies
        )
        for row in range(len(items))
    )
    return Costs(
        holding=holding,
        shortage=np.asarray(penalty, dtype=np.float64),
        fixed=np.full(len(items), config.fixed_order_cost),
        flags=flags,
    )
