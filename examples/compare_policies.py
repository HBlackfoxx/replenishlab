"""Tune two classical rules on one item and compare them on scenarios neither has seen.

Run with:  python examples/compare_policies.py

The item sells about 5 units a day and its supplier needs 3 days. Unmet
demand is lost. Holding a unit for a day costs 1; losing a sale costs 9.
"""

from replenishlab.evaluate import evaluate
from replenishlab.policies import BaseStock, CappedBaseStock, solve_lost_sales, tune_policy
from replenishlab.sim import ItemProfile, NegativeBinomialDemand, ScenarioSet, constant_lead_time

item = ItemProfile(
    item_id="demo",
    demand=NegativeBinomialDemand(level=5.0),  # Poisson demand, 5 units a day on average
    lead_time_pmf=constant_lead_time(3),
    holding_cost=1.0,
    shortage_cost=9.0,
)

# Parameters are tuned on one set of scenarios ...
tune_set = ScenarioSet("tune", seed=1, n_scenarios=100, horizon_days=1000)
base_stock = tune_policy(BaseStock, [item], tune_set)
capped = tune_policy(CappedBaseStock, [item], tune_set)

# ... and the comparison is made on another, the same for every policy.
exact = solve_lost_sales(item)  # possible because this item is small
result = evaluate(
    {"base_stock": base_stock.policy, "capped": capped.policy, "optimal": exact.policy},
    [item],
    ScenarioSet("test", seed=2, n_scenarios=200, horizon_days=2000),
)

print(result.summary().round(3))
print()
print(f"tuned base-stock level: {base_stock.theta[0, 0]:.0f}")
print(f"tuned capped base-stock: level {capped.theta[0, 0]:.0f}, cap {capped.theta[0, 1]:.0f}")
print(f"exact optimal cost per day: {exact.cost:.3f}")
comparison = result.compare("capped", "base_stock")
print(
    f"{comparison.verdict}: {comparison.total:+.3f} per day "
    f"(95% interval {comparison.total_low:+.3f} to {comparison.total_high:+.3f})"
)
