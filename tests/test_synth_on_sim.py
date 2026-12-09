"""The generator's history comes from the simulator and did not change when it moved there.

Until milestone M2 the generator carried its own loop for the daily dynamics.
That loop is kept here, in the tests only, as an independent second
implementation: the simulator must reproduce it exactly on everything the
generator feeds it (synthetic company specification, section 3).
"""

from __future__ import annotations

import numpy as np
import pytest

from replenishlab.synth import SynthConfig, generate_company
from replenishlab.synth import generator as generator_module

FIXED_QTY = 1


def legacy_history(
    demand: np.ndarray,
    lead: np.ndarray,
    kind: np.ndarray,
    review: np.ndarray,
    trigger: np.ndarray,
    up_to: np.ndarray,
    fixed_qty: np.ndarray,
    pack_size: np.ndarray,
    moq: np.ndarray,
    cap: np.ndarray,
    opening_stock: np.ndarray,
    backlog_mode: bool,
) -> dict[str, np.ndarray]:
    """The M1 generator's day loop and constraint layer, unchanged."""

    def constraints(raw: np.ndarray) -> np.ndarray:
        quantity = np.clip(raw, 0.0, cap)
        quantity = pack_size * np.floor(quantity / pack_size + 0.5)
        below_moq = (quantity > 0) & (quantity < moq)
        quantity = np.where(below_moq, np.where(quantity >= 0.5 * moq, moq, 0.0), quantity)
        capped = pack_size * np.floor(np.minimum(cap, quantity) / pack_size)
        return np.where(quantity > cap, capped, quantity)

    n, total_days = demand.shape
    on_hand = opening_stock.astype(np.float64).copy()
    backlog = np.zeros(n)
    pipeline = np.zeros((n, int(lead.max())))  # slot k arrives k + 1 days from now
    served, end_stock, shortfall = (np.zeros((n, total_days)) for _ in range(3))
    order_item, order_qty, order_day, order_arrival = [], [], [], []
    for day in range(total_days):
        on_hand += pipeline[:, 0]
        pipeline[:, :-1] = pipeline[:, 1:]
        pipeline[:, -1] = 0.0
        if backlog_mode:
            cleared = np.minimum(on_hand, backlog)
            on_hand -= cleared
            backlog -= cleared

        position = on_hand + pipeline.sum(axis=1) - backlog
        wanted = np.where(kind == FIXED_QTY, fixed_qty, up_to - position)
        raw = np.where((day % review == 0) & (position <= trigger), wanted, 0.0)
        quantity = constraints(np.nan_to_num(raw))
        ordering = np.nonzero(quantity > 0)[0]
        if ordering.size:
            wait = lead[ordering, day]
            pipeline[ordering, wait - 1] += quantity[ordering]
            order_item.append(ordering)
            order_qty.append(quantity[ordering])
            order_day.append(np.full(ordering.size, day))
            order_arrival.append(day + wait)

        sold = np.minimum(on_hand, demand[:, day])
        on_hand -= sold
        if backlog_mode:
            backlog += demand[:, day] - sold
        served[:, day] = sold
        shortfall[:, day] = demand[:, day] - sold
        end_stock[:, day] = on_hand
    return {
        "served": served,
        "end_stock": end_stock,
        "shortfall": shortfall,
        "order_item": np.concatenate(order_item),
        "order_qty": np.concatenate(order_qty),
        "order_day": np.concatenate(order_day),
        "order_arrival": np.concatenate(order_arrival),
    }


@pytest.mark.parametrize("shortage_mode", ["lost_sales", "backlog"])
def test_simulator_reproduces_the_generators_former_loop(
    shortage_mode: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    captured: dict[str, object] = {}
    run_history = generator_module._run_history

    def spy(profiles, demand, lead, first_day, warmup_days, rules, opening_stock, **extra):  # type: ignore[no-untyped-def]
        history = run_history(
            profiles, demand, lead, first_day, warmup_days, rules, opening_stock, **extra
        )
        captured.update(
            profiles=profiles,
            demand=demand,
            lead=lead,
            rules=rules,
            opening=opening_stock,
            history=history,
        )
        return history

    monkeypatch.setattr(generator_module, "_run_history", spy)
    config = SynthConfig(n_items=60, history_days=300, seed=21, shortage_mode=shortage_mode)
    generate_company(config)

    profiles = captured["profiles"]
    rules = captured["rules"]
    history = captured["history"]
    assert {profile.shortage_mode for profile in profiles} == {shortage_mode}  # type: ignore[attr-defined]
    expected = legacy_history(
        demand=captured["demand"],  # type: ignore[arg-type]
        lead=captured["lead"],  # type: ignore[arg-type]
        kind=rules.kind,  # type: ignore[attr-defined]
        review=np.array([profile.review_period_days for profile in profiles]),  # type: ignore[attr-defined]
        trigger=rules.trigger,  # type: ignore[attr-defined]
        up_to=rules.up_to,  # type: ignore[attr-defined]
        fixed_qty=rules.fixed_qty,  # type: ignore[attr-defined]
        pack_size=np.array([profile.pack_size for profile in profiles]),  # type: ignore[attr-defined]
        moq=np.array([profile.moq for profile in profiles]),  # type: ignore[attr-defined]
        cap=np.array([profile.max_order_qty for profile in profiles]),  # type: ignore[attr-defined]
        opening_stock=captured["opening"],  # type: ignore[arg-type]
        backlog_mode=shortage_mode == "backlog",
    )
    assert len(expected["order_item"]) > 500
    for name, values in expected.items():
        np.testing.assert_array_equal(getattr(history, name), values, err_msg=name)


def test_generated_items_are_valid_simulator_profiles(monkeypatch: pytest.MonkeyPatch) -> None:
    seen: list[object] = []
    run_history = generator_module._run_history

    def spy(profiles, *arguments, **extra):  # type: ignore[no-untyped-def]
        seen.extend(profiles)
        return run_history(profiles, *arguments, **extra)

    monkeypatch.setattr(generator_module, "_run_history", spy)
    company = generate_company(SynthConfig(n_items=30, history_days=200, seed=4))
    truth = company.truth["items_truth"].set_index("item_id")
    assert len(seen) == 30
    for profile in seen:
        row = truth.loc[profile.item_id]  # type: ignore[attr-defined]
        # Seasonal factors average one, so the truth over the window is near the base level.
        assert profile.mean_daily_demand == pytest.approx(row["mean_daily_demand"], rel=0.25)  # type: ignore[attr-defined]
        assert profile.lead_time_mean == pytest.approx(row["lead_time_mean"])  # type: ignore[attr-defined]
        assert profile.lead_time_std == pytest.approx(row["lead_time_std"], abs=1e-9)  # type: ignore[attr-defined]
        assert profile.holding_cost > 0 and profile.shortage_cost > 0  # type: ignore[attr-defined]
