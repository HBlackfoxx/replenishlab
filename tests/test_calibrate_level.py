"""The level of demand at the end of a history, and the fit that returns it.

Requirement FR-CAL-10; calibration specification, section 1.9.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import numpy.typing as npt
import pytest

from replenishlab.calibrate import Calibration, calibrate
from replenishlab.calibrate.level import (
    LEVEL_HALF_LIFE_DAYS,
    LEVEL_HIGHEST,
    LEVEL_LOWEST,
    relative_level,
)
from replenishlab.schema import DatasetError, load_dataset
from replenishlab.synth import SynthConfig, generate_company, write_company
from tests.builders import day, write_tables

FloatArray = npt.NDArray[np.float64]

DAYS = 360
LAST = 60
"""In the histories below, what changes does so over the last sixty days."""


def poisson(mean: float, items: int = 40, seed: int = 0) -> FloatArray:
    return np.random.default_rng(seed).poisson(mean, size=(items, DAYS)).astype(np.float64)


def levels(
    sales: FloatArray,
    mean: float | FloatArray,
    *,
    active: npt.NDArray[np.bool_] | None = None,
    censored: npt.NDArray[np.bool_] | None = None,
) -> tuple[FloatArray, FloatArray]:
    """Relative levels of Poisson items whose first fit expected ``mean`` a day."""
    shape = sales.shape
    expected = np.broadcast_to(np.asarray(mean, dtype=np.float64).reshape(-1, 1), shape)
    return relative_level(
        sales,
        np.array(expected),
        np.ones(shape, dtype=np.bool_) if active is None else active,
        np.zeros(shape, dtype=np.bool_) if censored is None else censored,
        np.ones(shape[0]),
    )


# --------------------------------------------------------------------------- the relative level


def test_a_history_that_did_not_move_keeps_its_level() -> None:
    relative, pooled = levels(poisson(3.0), 3.0)
    assert np.abs(pooled - 1.0).max() < 0.06
    # Within the quiet band an item is exactly where the dataset is.
    same = relative[:, -1] == pooled[-1]
    assert same.mean() > 0.8
    assert np.abs(relative[:, -1] - 1.0).max() < 0.25


def test_an_item_that_clearly_moved_is_followed_and_the_others_are_not() -> None:
    sales = poisson(3.0)
    sales[0, -LAST:] = np.random.default_rng(1).poisson(6.0, LAST)
    relative, pooled = levels(sales, 3.0)
    # Twice the sales for sixty days: three quarters of the weight at the last day.
    assert relative[0, -1] == pytest.approx(1.7, abs=0.12)
    assert relative[0, DAYS // 2] == pytest.approx(1.0, abs=0.15)  # and only where it moved
    assert abs(pooled[-1] - 1.0) < 0.08
    assert np.median(relative[1:, -1]) == pytest.approx(pooled[-1])
    # Far from the days looked at, a day weighs little: half as much every thirty days.
    assert LEVEL_HALF_LIFE_DAYS == 30.0


def test_a_slow_seller_follows_the_dataset() -> None:
    fast, slow = poisson(5.0, items=30), poisson(0.05, items=10, seed=2)
    fast[:, -LAST:] = np.random.default_rng(3).poisson(7.5, (30, LAST))
    sales = np.concatenate([fast, slow])
    mean = np.concatenate([np.full(30, 5.0), np.full(10, 0.05)])
    relative, pooled = levels(sales, mean)
    # Sixty days at half as much again hold three quarters of the weight: 1.375.
    assert pooled[-1] == pytest.approx(1.375, abs=0.08)
    # A sale every twenty days says nothing by itself; the item takes the catalogue's rise.
    assert relative[30:, -1] == pytest.approx(pooled[-1], abs=0.05)


def test_one_very_fast_seller_does_not_speak_for_the_catalogue() -> None:
    sales = poisson(3.0)
    giant = np.random.default_rng(4)
    huge = giant.poisson(10_000.0, DAYS).astype(np.float64)
    huge[-LAST:] = giant.poisson(20_000.0, LAST)
    sales = np.concatenate([sales, huge[None, :]])
    mean = np.concatenate([np.full(40, 3.0), [10_000.0]])
    relative, pooled = levels(sales, mean)
    assert relative[-1, -1] > 1.7
    assert pooled[-1] < 1.1
    assert np.median(relative[:-1, -1]) < 1.1


def test_an_empty_shelf_does_not_lower_the_level_and_one_large_day_does_not_raise_it() -> None:
    sales = poisson(3.0)
    sales[0, -LAST:] = 0.0  # nothing sold for sixty days
    empty = np.zeros(sales.shape, dtype=np.bool_)
    unmarked, _ = levels(sales, 3.0)
    assert unmarked[0, -1] < 0.4
    empty[0, -LAST:] = True  # ... because nothing was there to sell
    marked, pooled = levels(sales, 3.0, censored=empty)
    assert marked[0, -1] == pytest.approx(pooled[-1], abs=0.1)

    sales = poisson(3.0)
    sales[0, -5] = 2000.0
    relative, pooled = levels(sales, 3.0)
    assert relative[0, -1] == pytest.approx(pooled[-1], abs=0.1)


def test_days_before_an_item_existed_do_not_count_and_levels_stay_bounded() -> None:
    sales = poisson(3.0)
    active = np.ones(sales.shape, dtype=np.bool_)
    sales[0, :-100], active[0, :-100] = 0.0, False
    relative, pooled = levels(sales, 3.0, active=active)
    assert relative[0, -1] == pytest.approx(pooled[-1], abs=0.15)
    assert np.isfinite(relative).all()
    # An item the first fit expected almost nothing of cannot run away.
    sales[1] = 50.0
    relative, _ = levels(sales, np.concatenate([[3.0, 0.5], np.full(38, 3.0)]))
    assert relative.max() <= LEVEL_HIGHEST and relative.min() >= LEVEL_LOWEST
    assert relative[1, -1] == LEVEL_HIGHEST


# --------------------------------------------------------------------------- the fit

RISING = ("R1", "R2")


def moving_company(folder: Path, level: str | None) -> Calibration:
    """Twelve items sold every day for a year; two of them double over the last sixty days."""
    rng = np.random.default_rng(7)
    names = [*RISING, *(f"S{number}" for number in range(10))]
    items = [
        {
            "item_id": name,
            "unit_cost": "2.0",
            "unit_price": "3.0",
            "pack_size": "1",
            "moq": "0",
            "max_order_qty": "",
            "integer_units": "true",
            "supplier_id": "S1",
            "category": "C1",
            "description": name,
        }
        for name in names
    ]
    demand = []
    for name in names:
        mean = np.full(DAYS, 5.0)
        if name in RISING:
            mean[-LAST:] = 10.0
        for offset, quantity in enumerate(rng.poisson(mean).tolist()):
            demand.append({"date": day(offset), "item_id": name, "quantity": str(quantity)})
    orders = [
        {
            "po_line_id": f"PO-{name}-{number}",
            "item_id": name,
            "order_date": day(number * 90),
            "receipt_date": day(number * 90 + 7),
            "quantity_ordered": "500",
            "quantity_received": "500",
            "supplier_id": "S1",
        }
        for name in names
        for number in range(4)
    ]
    write_tables(folder, {"items": items, "demand": demand, "purchase_orders": orders})
    text = "costs:\n  shortage:\n    mode: lost_sales\n"
    if level is not None:
        text += f"calibration:\n  level: {level}\n"
    (folder / "replenishlab.yaml").write_text(text, encoding="utf-8")
    return calibrate(load_dataset(folder))


def test_the_fit_returns_the_level_of_the_last_days(tmp_path: Path) -> None:
    average = moving_company(tmp_path / "average", None)
    recent = moving_company(tmp_path / "recent", "recent")
    before = {item.item_id: item for item in average.items}
    after = {item.item_id: item for item in recent.items}
    for name in RISING:
        # A year at 5 with sixty days at 10 averages 5.8.
        assert before[name].profile.mean_daily_demand == pytest.approx(5.83, abs=0.4)
        # Sixty days hold three quarters of the weight: most of the move, not all of it.
        assert 7.5 < after[name].profile.mean_daily_demand < 10.5
        assert after[name].level_ratio > 1.3
        assert after[name].as_dict()["level_ratio"] == after[name].level_ratio
        # A flat level needs extra spread to explain the move; a level that follows does not.
        assert before[name].demand.counts.alpha > 0
        assert after[name].demand.counts.alpha == 0
    steady = [name for name in after if name not in RISING]
    ratios = np.asarray([after[name].level_ratio for name in steady])
    assert np.abs(ratios - 1.0).max() < 0.12
    assert all(item.level_ratio == 1.0 for item in average.items)
    # The days' factors carry the path: early days stood at about half the last day's level.
    row = [item.item_id for item in recent.items].index("R1")
    assert recent.factors[row, :100].mean() == pytest.approx(0.55, abs=0.1)
    assert recent.factors[row, -1] == pytest.approx(average.factors[row, -1])
    note = next(note for note in recent.notes if "calibration.level: recent" in note)
    assert "2 of 12 items stand more than 10% away" in note
    assert not any("calibration.level" in note for note in average.notes)


def test_a_company_that_did_not_move_keeps_its_levels(tmp_path: Path) -> None:
    company = generate_company(SynthConfig(n_items=60, seed=3))
    fits = {}
    for setting in ("average", "recent"):
        folder = tmp_path / setting
        write_company(company, folder)
        with (folder / "replenishlab.yaml").open("a", encoding="utf-8") as handle:
            handle.write(f"calibration:\n  level: {setting}\n")
        fits[setting] = calibrate(load_dataset(folder))
    ratio = np.asarray([item.level_ratio for item in fits["recent"].items])
    assert len(ratio) == len(fits["average"].items)
    assert np.median(np.abs(ratio - 1.0)) < 0.05
    assert (np.abs(ratio - 1.0) < 0.25).mean() > 0.9


def test_an_unknown_level_setting_is_refused(tmp_path: Path) -> None:
    with pytest.raises(DatasetError, match=r"calibration\.level"):
        moving_company(tmp_path, "sometimes")
