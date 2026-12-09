"""The PyTorch simulator against the NumPy one (simulator specification, section 8).

Milestone M4 acceptance: both backends produce identical trajectories on
random inputs. The tests are skipped where PyTorch is not installed.
"""

from __future__ import annotations

import dataclasses
import datetime as dt
import math

import numpy as np
import pytest

from replenishlab.sim import (
    HurdleDemand,
    ItemBatch,
    ItemProfile,
    NegativeBinomialDemand,
    Observation,
    ScenarioSet,
    Seasonality,
    SimOptions,
    Streams,
    apply_constraints,
    simulate,
)
from replenishlab.sim.engine import initial_state

torch = pytest.importorskip("torch")

from replenishlab.sim import torch_backend as tb  # noqa: E402

CPU = torch.device("cpu")


class Replay:
    """A controller that proposes a fixed table of raw orders, whatever it sees."""

    history_days = 0

    def __init__(self, raw: np.ndarray) -> None:
        self.raw = raw

    def reset(self, batch: ItemBatch) -> None:
        """Nothing to prepare."""

    def act(self, observation: Observation) -> np.ndarray:
        return np.asarray(self.raw[:, observation.day])


def random_profiles(rng: np.random.Generator, count: int) -> list[ItemProfile]:
    profiles = []
    for index in range(count):
        season = Seasonality(
            tuple(float(f) for f in 1 + 0.3 * rng.uniform(-1, 1, 7)),
            tuple(float(f) for f in 1 + 0.3 * rng.uniform(-1, 1, 12)),
        )
        if rng.random() < 0.3:
            demand: object = HurdleDemand(
                float(rng.uniform(0.1, 0.8)), float(rng.uniform(1, 8)), 2.0, season
            )
        else:
            demand = NegativeBinomialDemand(
                float(rng.uniform(0.5, 40)), float(rng.choice([math.inf, 0.8, 4.0])), season
            )
        lead = rng.dirichlet(np.ones(int(rng.integers(1, 8))))
        pack = float(rng.choice([1, 1, 6, 12]))
        moq = pack * float(rng.choice([0, 0, 2, 5]))
        cap = float(rng.choice([math.inf, math.inf, max(moq, pack) + pack * 20]))
        profiles.append(
            ItemProfile(
                f"I{index}",
                demand,  # type: ignore[arg-type]
                tuple(float(p) for p in lead / lead.sum()),
                holding_cost=float(rng.uniform(0.01, 2)),
                shortage_cost=float(rng.uniform(1, 40)),
                fixed_order_cost=float(rng.choice([0.0, 0.0, 25.0])),
                shortage_mode=str(rng.choice(["lost_sales", "backlog"])),  # type: ignore[arg-type]
                pack_size=pack,
                moq=moq,
                max_order_qty=cap,
                integer_units=bool(rng.random() < 0.8),
                review_period_days=int(rng.choice([1, 1, 7])),
                yield_values=(0.6, 1.0),
                yield_pmf=(0.2, 0.8),
            )
        )
    return profiles


def run_both(
    profiles: list[ItemProfile],
    streams: Streams,
    raw: np.ndarray,
    options: SimOptions,
    n_scenarios: int,
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    batch = ItemBatch.from_profiles(profiles, n_scenarios)
    width = int(streams.lead_time.max()) + 1
    start = initial_state(batch, streams, width)
    reference = simulate(batch, streams, Replay(raw), options=options, start=start, record=True)

    items = tb.TorchItems.from_batch(batch, CPU)
    inputs = tb.TorchStreams.from_streams(streams, batch, CPU)
    state = tb.TorchState.from_sim_state(start, width, device=CPU)
    orders = torch.as_tensor(raw, dtype=torch.float64)
    names = ("order", "received", "sales", "unmet", "on_hand", "backlog", "cost")
    ours: dict[str, list[np.ndarray]] = {name: [] for name in names}
    for day in range(streams.n_days):
        state = tb.begin_day(state, day, inputs)
        state, result = tb.end_day(state, day, orders[:, day], items, inputs, options=options)
        ours["order"].append(result.quantity.numpy())
        ours["received"].append(result.received.numpy())
        ours["sales"].append(result.sold.numpy())
        ours["unmet"].append(result.unmet.numpy())
        ours["on_hand"].append(state.on_hand.numpy())
        ours["backlog"].append(state.backlog.numpy())
        ours["cost"].append(result.cost.numpy())
    return (
        {name: reference.records[name] for name in names},
        {name: np.stack(values, axis=1) for name, values in ours.items()},
    )


@pytest.mark.parametrize("seed", range(6))
@pytest.mark.parametrize("no_crossing", [False, True])
def test_both_backends_give_the_same_trajectory(seed: int, no_crossing: bool) -> None:
    """Random items, lead times, constraints, yields, adjustments and nonsense orders."""
    rng = np.random.default_rng(seed)
    profiles = random_profiles(rng, 12)
    streams = ScenarioSet("tune", seed=seed, n_scenarios=3, horizon_days=90).sample(profiles)
    rows, days = streams.demand.shape
    streams.stock_adjustment = np.where(
        rng.random((rows, days)) < 0.03, -np.floor(rng.uniform(0, 20, (rows, days))), 0.0
    )
    scale = np.repeat([profile.mean_daily_demand for profile in profiles], 3)[:, None]
    raw = rng.uniform(-1, 4, (rows, days)) * scale
    raw[rng.random((rows, days)) < 0.02] = np.nan
    raw[rng.random((rows, days)) < 0.02] = np.inf
    options = SimOptions(
        no_crossing=no_crossing,
        rounding=["nearest", "up", "down"][seed % 3],  # type: ignore[arg-type]
    )
    reference, ours = run_both(profiles, streams, raw, options, 3)
    for name, expected in reference.items():
        np.testing.assert_allclose(ours[name], expected, rtol=1e-12, atol=1e-9, err_msg=name)


def test_the_torch_constraint_layer_is_the_numpy_one() -> None:
    rng = np.random.default_rng(0)
    profiles = random_profiles(rng, 200)
    batch = ItemBatch.from_profiles(profiles)
    items = tb.TorchItems.from_batch(batch, CPU)
    raw = rng.uniform(-5, 80, len(profiles)) * rng.choice([0.1, 1.0, 10.0], len(profiles))
    for rounding in ("nearest", "up", "down"):
        expected = apply_constraints(
            raw,
            batch.pack_size,
            batch.moq,
            batch.max_order_qty,
            rounding=rounding,
        )
        got = tb.constrain(torch.as_tensor(raw), items, rounding=rounding)
        np.testing.assert_array_equal(got.numpy(), expected)


def simple_item(**changes: object) -> ItemProfile:
    base = ItemProfile(
        "A", NegativeBinomialDemand(5.0), (0.0, 0.0, 1.0), holding_cost=1.0, shortage_cost=9.0
    )
    return dataclasses.replace(base, **changes)  # type: ignore[arg-type]


def test_rounding_passes_the_gradient_of_the_unrounded_quantity() -> None:
    items = tb.TorchItems.from_batch(ItemBatch.from_profiles([simple_item(pack_size=6.0)]), CPU)
    raw = torch.tensor([13.0], dtype=torch.float64, requires_grad=True)
    quantity = tb.constrain(raw, items)
    assert quantity.item() == 12.0
    quantity.sum().backward()
    assert raw.grad is not None
    assert raw.grad.item() == 1.0
    raw.grad = None
    exact = tb.constrain(raw, items, straight_through=False)
    assert exact.item() == 12.0
    exact.sum().backward()
    assert raw.grad.item() == 0.0  # rounding alone has no slope


def test_cost_is_differentiable_in_the_orders() -> None:
    """One item, lead time 2, known demand: ordering one unit more on day 0 means one
    unit more in stock from day 2 on, so the holding cost of the last days rises by one each."""
    item = simple_item(integer_units=False)
    batch = ItemBatch.from_profiles([item])
    days = 5
    streams = Streams(
        demand=np.full((1, days), 4.0),
        lead_time=np.full((1, days), 2, dtype=np.int64),
        start_date=dt.date(2025, 1, 1),
        warmup_days=0,
        n_items=1,
        n_scenarios=1,
    )
    items = tb.TorchItems.from_batch(batch, CPU)
    inputs = tb.TorchStreams.from_streams(streams, batch, CPU)
    start = tb.random_start(batch, streams, device=CPU)
    assert start.on_hand.item() == 0  # no random state without initial draws
    state = dataclasses.replace(start, on_hand=torch.tensor([20.0], dtype=torch.float64))
    orders = torch.full((1, days), 4.5, dtype=torch.float64, requires_grad=True)
    total = torch.zeros(1, dtype=torch.float64)
    for day in range(days):
        state = tb.begin_day(state, day, inputs)
        state, result = tb.end_day(state, day, orders[:, day], items, inputs, project=False)
        total = total + result.cost
    total.sum().backward()
    assert orders.grad is not None
    # An order of day t is in stock on days t+2 ... 4: three, two and one day of holding.
    assert orders.grad[0].tolist() == [3.0, 2.0, 1.0, 0.0, 0.0]


def test_smooth_order_indicator_is_only_used_when_asked_for() -> None:
    item = simple_item(fixed_order_cost=10.0)
    batch = ItemBatch.from_profiles([item])
    streams = ScenarioSet("tune", seed=1, n_scenarios=1, horizon_days=3, warmup_days=0).sample(
        [item]
    )
    items = tb.TorchItems.from_batch(batch, CPU)
    inputs = tb.TorchStreams.from_streams(streams, batch, CPU)
    state = tb.begin_day(tb.random_start(batch, streams, device=CPU), 0, inputs)
    order = torch.tensor([5.0], dtype=torch.float64)
    _, hard = tb.end_day(state, 0, order, items, inputs)
    _, smooth = tb.end_day(state, 0, order, items, inputs, order_indicator="smooth")
    assert hard.ordering_cost.item() == 10.0
    assert 0 < smooth.ordering_cost.item() < 10.0


def test_device_choice() -> None:
    assert tb.pick_device("cpu").type == "cpu"
    assert tb.pick_device("auto").type == ("cuda" if torch.cuda.is_available() else "cpu")
