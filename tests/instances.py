"""The classic lost-sales test bed and its published costs (evaluation suite T2).

Single item, holding cost 1 per unit per day, lost-sales penalty p per unit,
demand per day Poisson or geometric with mean 5, constant lead time L.
Introduced by Zipkin, "Old and New Methods for Lost-Sales Inventory Systems"
(Operations Research, 2008).

The numbers below were read on 9 December 2026 from Zipkin's working-paper
version (tables 3 and 4, p = 4, 9, 19) and from table 1 of van Jaarsveld and
Arts, "Projected inventory level policies for lost sales inventory systems"
(arXiv 2101.07519, all p). The two agree wherever they overlap. They are
average costs per period, printed to two decimals and accurate to about 0.01.

The geometric distribution is the one on 0, 1, 2, ... with mean 5: a negative
binomial with dispersion 1.
"""

from __future__ import annotations

import math

from replenishlab.sim import ItemProfile, NegativeBinomialDemand, constant_lead_time

PENALTIES = (4, 9, 19, 39)
LEAD_TIMES = (1, 2, 3, 4)


def _table(rows: dict[tuple[str, int], tuple[float, ...]]) -> dict[tuple[str, int, int], float]:
    return {
        (demand, penalty, lead): cost
        for (demand, penalty), costs in rows.items()
        for lead, cost in zip(LEAD_TIMES, costs, strict=True)
    }


OPTIMAL = _table(
    {
        ("poisson", 4): (4.04, 4.40, 4.60, 4.73),
        ("poisson", 9): (5.44, 6.09, 6.53, 6.84),
        ("poisson", 19): (6.68, 7.66, 8.36, 8.89),
        ("poisson", 39): (7.84, 9.11, 10.04, 10.79),
        ("geometric", 4): (9.82, 10.24, 10.47, 10.61),
        ("geometric", 9): (14.51, 15.50, 16.14, 16.58),
        ("geometric", 19): (19.22, 20.89, 22.06, 22.95),
        ("geometric", 39): (23.87, 26.21, 27.96, 29.36),
    }
)

MYOPIC = _table(
    {
        ("poisson", 4): (4.11, 4.56, 4.84, 5.06),
        ("poisson", 9): (5.45, 6.22, 6.80, 7.20),
        ("poisson", 19): (6.69, 7.77, 8.56, 9.18),
        ("geometric", 4): (9.95, 10.57, 10.99, 11.31),
        ("geometric", 9): (14.64, 15.93, 16.86, 17.61),
        ("geometric", 19): (19.37, 21.30, 22.79, 24.02),
    }
)

MYOPIC_2 = _table(
    {
        ("poisson", 4): (4.04, 4.41, 4.64, 4.82),
        ("poisson", 9): (5.44, 6.10, 6.57, 6.92),
        ("poisson", 19): (6.68, 7.67, 8.40, 8.96),
        ("geometric", 4): (9.83, 10.29, 10.59, 10.79),
        ("geometric", 9): (14.51, 15.57, 16.32, 16.89),
        ("geometric", 19): (19.22, 20.95, 22.24, 23.28),
    }
)

BEST_BASE_STOCK = _table(
    {
        ("poisson", 4): (4.16, 4.64, 4.98, 5.20),
        ("poisson", 9): (5.55, 6.32, 6.86, 7.27),
        ("poisson", 19): (6.73, 7.84, 8.60, 9.23),
        ("geometric", 4): (10.04, 10.70, 11.13, 11.44),
        ("geometric", 9): (14.73, 15.99, 16.87, 17.54),
        ("geometric", 19): (19.40, 21.31, 22.73, 23.85),
    }
)

CAPPED_BASE_STOCK = _table(
    {
        ("poisson", 4): (4.06, 4.41, 4.63, 4.80),
        ("poisson", 9): (5.48, 6.12, 6.62, 6.91),
        ("poisson", 19): (6.69, 7.72, 8.40, 8.95),
        ("poisson", 39): (7.84, 9.14, 10.08, 10.88),
    }
)


def instance(
    demand: str, penalty: float, lead: int, *, shortage_mode: str = "lost_sales", **changes: float
) -> ItemProfile:
    """One item of the test bed; ``changes`` overrides profile fields such as fixed_order_cost."""
    dispersion = math.inf if demand == "poisson" else 1.0
    return ItemProfile(
        item_id=f"{demand}-p{penalty:g}-L{lead}",
        demand=NegativeBinomialDemand(5.0, dispersion),
        lead_time_pmf=constant_lead_time(lead),
        holding_cost=1.0,
        shortage_cost=float(penalty),
        shortage_mode=shortage_mode,  # type: ignore[arg-type]
        **changes,  # type: ignore[arg-type]
    )
