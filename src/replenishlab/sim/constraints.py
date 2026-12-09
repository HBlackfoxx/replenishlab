"""The constraint layer: every policy's raw proposal passes through it (FR-SIM-04).

Simulator specification, section 4. Whatever a policy proposes, the order
that leaves this function is zero, or a multiple of the pack size that is at
least the minimum order quantity and at most the maximum (success criterion
S4). This holds for any input, including constraints that contradict each
other, in which case the order is zero.
"""

from __future__ import annotations

from typing import Literal

import numpy as np
import numpy.typing as npt

FloatArray = npt.NDArray[np.float64]
RoundingMode = Literal["nearest", "up", "down"]

_TOLERANCE = 1e-9
"""Slack, in packs, when deciding whether a quantity is a whole number of packs.

Limits are met up to this slack: a maximum of 0.3 with packs of 0.1 allows
three packs, although 0.3 / 0.1 is slightly less than 3 in floating point.
"""


def apply_constraints(
    raw: FloatArray,
    pack_size: FloatArray,
    moq: FloatArray,
    max_order_qty: FloatArray,
    *,
    rounding: RoundingMode = "nearest",
    moq_threshold: float = 0.5,
) -> FloatArray:
    """Turn raw order proposals into feasible order quantities.

    1. Clip to [0, maximum]. A proposal that is not a finite number becomes zero.
    2. Round to a whole number of packs (nearest by default, halves up).
    3. Below the minimum order quantity: raise to it when at least
       ``moq_threshold`` of it was asked for, otherwise order nothing.
    4. If rounding went over the maximum, round down to the last pack under it.
    5. If no quantity satisfies all constraints, order nothing.

    ``max_order_qty`` is infinite where an item has no maximum.
    """
    quantity = np.where(np.isfinite(raw), raw, 0.0)
    quantity = np.clip(quantity, 0.0, max_order_qty)

    packs = quantity / pack_size
    if rounding == "nearest":
        packs = np.floor(packs + 0.5)
    elif rounding == "up":
        packs = np.ceil(packs - _TOLERANCE)
    else:
        packs = np.floor(packs + _TOLERANCE)
    quantity = pack_size * packs

    # The smallest order that is both a pack multiple and at least the MOQ.
    minimum = pack_size * np.ceil(moq / pack_size - _TOLERANCE)
    below = (quantity > 0) & (quantity < minimum)
    quantity = np.where(
        below, np.where(quantity >= moq_threshold * minimum, minimum, 0.0), quantity
    )

    largest = pack_size * np.floor(np.minimum(max_order_qty, quantity) / pack_size + _TOLERANCE)
    quantity = np.where(quantity > max_order_qty, largest, quantity)
    return np.where(quantity < minimum, 0.0, quantity)


def violates_constraints(
    quantity: FloatArray, pack_size: FloatArray, moq: FloatArray, max_order_qty: FloatArray
) -> npt.NDArray[np.bool_]:
    """True where an order breaks a hard constraint. Used by tests and evaluation.

    Limits are compared with the slack the layer itself uses: a maximum of
    1.9999999999999 with packs of 2 is a maximum of one pack, not of none.
    """
    packs = quantity / pack_size
    not_multiple = np.abs(packs - np.round(packs)) > 1e-6
    ordered = quantity > 0
    slack = 2 * _TOLERANCE * pack_size
    return (quantity < 0) | (
        ordered & (not_multiple | (quantity < moq - slack) | (quantity > max_order_qty + slack))
    )
