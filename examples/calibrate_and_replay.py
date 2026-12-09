"""Calibrate a company's data, then run two policies against its recorded history.

Run with:  python examples/calibrate_and_replay.py

No company data is needed: the example generates a synthetic company of 50
items with two years of history, as a folder of CSV files, and treats it like
any export. Unmet demand is lost.

The comparison at the end is in-sample: the level is tuned on models fitted to
the same two years it is then replayed on. It shows the mechanics, not a
result to act on.
"""

import tempfile
from pathlib import Path

from replenishlab.calibrate import calibrate, history_replays, validate_twin
from replenishlab.evaluate import backtest
from replenishlab.policies import BaseStock, CompanyPolicy, tune_policy
from replenishlab.schema import load_dataset
from replenishlab.sim import ScenarioSet
from replenishlab.synth import SynthConfig, generate_company, write_company

with tempfile.TemporaryDirectory() as folder:
    write_company(generate_company(SynthConfig(n_items=50, seed=1)), Path(folder))
    dataset = load_dataset(folder)

# Fit demand, lead times and costs per item, and check the simulator against history.
calibration = calibrate(dataset)
print(validate_twin(calibration, dataset).status_line())

# Tune an order-up-to level per item on scenarios sampled from the fitted models ...
tune_set = ScenarioSet("tune", seed=1, n_scenarios=30, horizon_days=365)
tuned = tune_policy(BaseStock, calibration.profiles, tune_set)

# ... then run it, beside the company's own rule, on what actually happened: the
# recorded demand and lead times, starting from the recorded stock. On a day the
# company ran out, the recorded sales understate demand, so those days are filled
# with the demand the fitted model expects.
stated_rules = dataset.table("current_policy")
result = backtest(
    {
        "company's rule": lambda items: CompanyPolicy.from_table(stated_rules, items),
        "tuned base-stock": lambda items: tuned.policy,  # all items start on the same day here
    },
    history_replays(calibration, fill_censored=True),
)
totals = result.groupby("policy")[["cost_per_day", "average_stock", "unmet"]].sum()
print()
print(totals.round(1).to_string())
