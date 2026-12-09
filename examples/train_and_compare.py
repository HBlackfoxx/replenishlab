"""Train one policy for the classic lost-sales test bed and compare it with classical rules.

Run with:  python examples/train_and_compare.py      (needs the "train" extra)

The test bed (Zipkin, 2008) is 32 small items: demand of 5 a day on average,
lead times of 1 to 4 days, unmet demand lost. Their exact optimal costs are
known, which makes it a good place to check that a learned policy finds the
right answer. Training takes a couple of minutes on a laptop processor.
"""

import numpy as np

from replenishlab.evaluate import evaluate
from replenishlab.evaluate.suites import OPTIMAL, lost_sales_testbed
from replenishlab.learn import ItemsConfig, TrainConfig, train
from replenishlab.policies import BaseStock, CappedBaseStock, tune_policy
from replenishlab.sim import ScenarioSet

items = lost_sales_testbed()

# One network for all 32 items: it is told each item's parameters as inputs.
config = TrainConfig(items=ItemsConfig(suite="lost_sales_testbed"), steps=400, device="cpu")
learned = train(config, progress=print).policy

# The classical rules get one or two numbers per item, tuned by simulation.
tune_set = ScenarioSet("tune", seed=1, n_scenarios=50, horizon_days=1000)
base_stock = tune_policy(BaseStock, items, tune_set).policy
capped = tune_policy(CappedBaseStock, items, tune_set).policy

# Everyone is compared on the same scenarios, which no one has seen.
result = evaluate(
    {"learned": learned, "capped base-stock": capped, "base-stock": base_stock},
    items,
    ScenarioSet("test", seed=2, n_scenarios=100, horizon_days=2000),
)
optimum = np.array(
    [
        OPTIMAL[(name, int(penalty[1:]), int(lead[1:]))]
        for name, penalty, lead in (item.item_id.split("-") for item in items)
    ]
)
print()
for name, outcome in result.results.items():
    gap = outcome.cost_per_day.mean(axis=1) / optimum - 1.0
    print(f"{name:18s} above the optimum: {gap.mean():+.2%} on average, {gap.max():+.2%} at worst")
comparison = result.compare("learned", "capped base-stock")
print(
    f"\n{comparison.verdict}: {comparison.total:+.3f} per day over the 32 items "
    f"(95% interval {comparison.total_low:+.3f} to {comparison.total_high:+.3f})"
)
