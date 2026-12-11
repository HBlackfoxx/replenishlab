"""Explanations: one sentence per recommendation, from a fixed template (FR-POL-09).

Policies specification, section 5. Every figure in the sentence comes from
the policy's own computation or from the state it saw: what it asks for, what
the constraint layer made of it, the stock position, the demand it expects
over the protection interval (lead time plus review period), and what the
textbook rule would have ordered in the same state. No language model is
involved.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import asdict, dataclass

import numpy as np

from replenishlab.policies.base import FloatArray, Policy
from replenishlab.policies.classical import Newsvendor
from replenishlab.policies.sensing import Sensing
from replenishlab.sim import Observation, apply_constraints


@dataclass(frozen=True)
class Explanation:
    """One recommendation and the figures behind it.

    ``target`` is the stock level the order aims at (position plus the raw
    order); ``safety_stock`` is the part of it above expected demand.
    ``reference_quantity`` is what the analytic newsvendor rule would order.
    ``forecast_factor`` is what the policy multiplied the fitted forecast by to
    follow recent sales (one for a policy that does not); ``expected_demand``
    is the forecast after it.
    """

    item_id: str
    location_id: str
    quantity: float
    raw_quantity: float
    target: float
    expected_demand: float
    safety_stock: float
    protection_days: float
    on_hand: float
    on_order: float
    backlog: float
    reference_quantity: float
    text: str
    forecast_factor: float = 1.0

    def as_dict(self) -> dict[str, object]:
        return asdict(self)


def _amount(value: float) -> str:
    """A quantity as a planner writes it: whole when it is whole."""
    rounded = round(value, 2)
    return f"{rounded:,.0f}" if float(rounded).is_integer() else f"{rounded:,.2f}"


def _sentence(e: Explanation, pack: float, moq: float, cap: float, reference: str | None) -> str:
    stock = f"On hand {_amount(e.on_hand)}, on order {_amount(e.on_order)}"
    if e.backlog > 0:
        stock += f", owed to customers {_amount(e.backlog)}"
    aim = (
        f"Target stock {_amount(e.target)} = expected demand over the next "
        f"{e.protection_days:.0f} days ({_amount(e.expected_demand)}) "
        f"{'plus' if e.safety_stock >= 0 else 'minus'} safety stock "
        f"{_amount(abs(e.safety_stock))}."
    )
    followed = ""
    if abs(e.forecast_factor - 1.0) > 0.005:
        followed = (
            f" Expected demand follows recent sales: {e.forecast_factor:.2f} times the "
            "fitted forecast."
        )
    if e.raw_quantity <= 0:
        # The policy asked for nothing, so there is no target to show: say what
        # the stock position already covers instead.
        position = e.on_hand + e.on_order - e.backlog
        spare = position - e.expected_demand
        aim = (
            f"Stock on hand and on order ({_amount(position)}) already covers the expected "
            f"demand over the next {e.protection_days:.0f} days ({_amount(e.expected_demand)})"
            + (
                f" with {_amount(spare)} to spare."
                if spare >= 0
                else f" except for {_amount(-spare)}."
            )
        )
    if e.quantity <= 0:
        head = "Order nothing."
        if e.raw_quantity > 0:
            head += f" The rule asked for {_amount(e.raw_quantity)}, too little for an order" + (
                f" (minimum {_amount(moq)})." if moq > 0 else f" (pack of {_amount(pack)})."
            )
    else:
        head = f"Order {_amount(e.quantity)}"
        if pack > 1:
            packs = e.quantity / pack
            head += f" ({_amount(packs)} pack{'s' if packs != 1 else ''} of {_amount(pack)})"
        head += "."
        if abs(e.quantity - e.raw_quantity) > 1e-9:
            if e.raw_quantity > cap:
                why = f"capped at the maximum order of {_amount(cap)}"
            elif e.quantity > e.raw_quantity and moq > 0 and e.quantity <= moq + 1e-9:
                why = f"raised to the minimum order of {_amount(moq)}"
            else:
                why = "rounded to whole packs" if pack > 1 else "rounded to whole units"
            head += f" The rule asked for {_amount(e.raw_quantity)}, {why}."
    if reference is None:
        return f"{head} {aim}{followed} {stock}."
    if abs(e.reference_quantity - e.quantity) < 1e-9:
        tail = f"{reference} would order the same."
    else:
        tail = f"{reference} would order {_amount(e.reference_quantity)}."
    return f"{head} {aim}{followed} {stock}. {tail}"


def explain(
    policy: Policy,
    observation: Observation,
    *,
    rows: Sequence[int] | None = None,
    reference: Policy | None = None,
    reference_name: str | None = "The classical rule",
    forecast_factor: FloatArray | None = None,
) -> list[Explanation]:
    """Explain what ``policy`` recommends in the state ``observation`` shows.

    The policy must have been reset for the observation's batch. ``rows``
    selects rows of the batch (all by default); ``reference`` replaces the
    analytic newsvendor rule as the comparison, and ``reference_name`` is how
    the sentence calls it (None: the sentence makes no comparison). A policy
    that follows recent sales (``Sensing``) is explained with the forecast it
    really used; ``forecast_factor`` gives that factor per row when the
    quantities come from elsewhere.
    """
    batch = observation.batch
    classical = reference if reference is not None else Newsvendor()
    classical.reset(batch)

    def final(raw: np.ndarray) -> np.ndarray:
        proposal = np.where(observation.reviewing, raw, 0.0)
        return apply_constraints(proposal, batch.pack_size, batch.moq, batch.max_order_qty)

    raw = np.asarray(policy.act(observation), dtype=np.float64)
    raw = np.where(np.isfinite(raw), np.maximum(raw, 0.0), 0.0)
    quantity = final(raw)
    reference_quantity = final(np.asarray(classical.act(observation), dtype=np.float64))
    position = observation.position
    if forecast_factor is None:
        forecast_factor = (
            policy.factor(observation) if isinstance(policy, Sensing) else np.ones(batch.size)
        )
    expected = observation.mu_pi * forecast_factor
    explanations = []
    for row in range(batch.size) if rows is None else rows:
        profile = batch.profiles[int(batch.item_index[row])]
        target = float(position[row] + raw[row])
        draft = Explanation(
            item_id=profile.item_id,
            location_id=profile.location_id,
            quantity=float(quantity[row]),
            raw_quantity=float(raw[row]),
            target=target,
            expected_demand=float(expected[row]),
            safety_stock=target - float(expected[row]),
            protection_days=profile.protection_interval_days,
            on_hand=float(observation.on_hand[row]),
            on_order=float(observation.on_order[row]),
            backlog=float(observation.backlog[row]),
            reference_quantity=float(reference_quantity[row]),
            text="",
            forecast_factor=float(forecast_factor[row]),
        )
        text = _sentence(
            draft, profile.pack_size, profile.moq, profile.max_order_qty, reference_name
        )
        explanations.append(Explanation(**{**asdict(draft), "text": text}))
    return explanations
