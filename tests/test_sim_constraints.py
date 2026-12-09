"""The constraint layer (FR-SIM-04, success criterion S4)."""

from __future__ import annotations

import numpy as np
import pytest
from hypothesis import example, given, settings
from hypothesis import strategies as st

from replenishlab.sim import apply_constraints, violates_constraints


def constrain(
    raw: float, pack: float = 1, moq: float = 0, cap: float = np.inf, **options: object
) -> float:
    result = apply_constraints(
        np.array([raw]),
        np.array([pack], dtype=np.float64),
        np.array([moq], dtype=np.float64),
        np.array([cap], dtype=np.float64),
        **options,  # type: ignore[arg-type]
    )
    return float(result[0])


@pytest.mark.parametrize(
    ("raw", "pack", "moq", "cap", "expected"),
    [
        (-5, 1, 0, np.inf, 0),  # never negative
        (7.4, 1, 0, np.inf, 7),  # nearest unit
        (7.5, 1, 0, np.inf, 8),  # halves round up
        (14, 6, 0, np.inf, 12),  # nearest pack
        (15, 6, 0, np.inf, 18),
        (5, 1, 12, np.inf, 0),  # under half the minimum order quantity: nothing
        (6, 1, 12, np.inf, 12),  # at least half of it: raise to the minimum
        (5, 6, 12, np.inf, 12),  # rounding to a pack comes first: 5 becomes 6, then 12
        (200, 6, 12, 100, 96),  # capped, then rounded down to a pack
        (99, 6, 12, 100, 96),  # rounding up would pass the maximum
        (50, 6, 12, 10, 0),  # maximum below the minimum: no feasible order
        (50, 20, 0, 10, 0),  # maximum below one pack: no feasible order
        (9, 6, 10, np.inf, 12),  # minimum that is not a pack multiple: next pack above it
    ],
)
def test_worked_examples(raw: float, pack: float, moq: float, cap: float, expected: float) -> None:
    assert constrain(raw, pack, moq, cap) == expected


def test_rounding_modes_and_threshold() -> None:
    assert constrain(13, 6, rounding="up") == 18
    assert constrain(17, 6, rounding="down") == 12
    assert constrain(12, 6, rounding="up") == 12
    assert constrain(12, 6, rounding="down") == 12
    assert constrain(3, 1, 10, moq_threshold=0.25) == 10
    assert constrain(3, 1, 10, moq_threshold=0.5) == 0


@pytest.mark.parametrize("raw", [np.nan, np.inf, -np.inf])
def test_a_proposal_that_is_not_a_number_orders_nothing(raw: float) -> None:
    assert constrain(raw, 6, 12, 100) == 0


@settings(max_examples=1000, deadline=None)
@given(
    raw=st.one_of(
        st.floats(-1e6, 1e6), st.sampled_from([float("nan"), float("inf"), float("-inf")])
    ),
    pack=st.one_of(st.integers(1, 100).map(float), st.floats(0.05, 50)),
    moq=st.floats(0, 500),
    cap=st.one_of(st.just(float("inf")), st.floats(0.01, 1000)),
    rounding=st.sampled_from(["nearest", "up", "down"]),
    threshold=st.floats(0, 1),
)
# A maximum one rounding error below a whole pack counts as that pack.
@example(raw=1.0, pack=2.0, moq=0.0, cap=1.9999999999998863, rounding="nearest", threshold=0.0)
@example(raw=2.0, pack=2.0, moq=2.0000000000001, cap=10.0, rounding="nearest", threshold=0.5)
def test_guarantees_hold_for_arbitrary_inputs(
    raw: float, pack: float, moq: float, cap: float, rounding: str, threshold: float
) -> None:
    """Milestone M2 acceptance: zero, or a pack multiple between the minimum and the maximum.

    The constraints are drawn independently, so they may contradict each other.
    """
    quantity = constrain(raw, pack, moq, cap, rounding=rounding, moq_threshold=threshold)
    assert np.isfinite(quantity)
    assert quantity >= 0
    if quantity > 0:
        assert quantity >= moq - 1e-6
        assert quantity <= cap + 1e-6
        packs = quantity / pack
        assert abs(packs - round(packs)) < 1e-6
    arrays = [np.array([value], dtype=np.float64) for value in (quantity, pack, moq, cap)]
    assert not violates_constraints(*arrays)[0]


@settings(max_examples=300, deadline=None)
@given(raw=st.floats(0, 1e4), pack=st.integers(1, 50), packs_in_moq=st.integers(0, 10))
def test_feasible_proposals_are_left_alone(raw: float, pack: int, packs_in_moq: int) -> None:
    """A proposal that already satisfies the constraints passes through unchanged."""
    moq = pack * packs_in_moq
    first = constrain(raw, pack, moq)
    assert constrain(first, pack, moq) == first
    if moq == 0:
        assert abs(first - raw) <= pack / 2


def test_violations_are_detected() -> None:
    quantity = np.array([0.0, 12.0, 13.0, 6.0, 120.0, -1.0])
    six, twelve, hundred = np.full(6, 6.0), np.full(6, 12.0), np.full(6, 100.0)
    assert violates_constraints(quantity, six, twelve, hundred).tolist() == [
        False,
        False,
        True,
        True,
        True,
        True,
    ]
