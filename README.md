# ReplenishLab

> Working name. Status: **early development**. Data loading and validation, the
> synthetic company generator, calibration from company data, the simulator
> and the classical policies work. Learned policies, the full evaluation
> report and the ERP add-on do not exist yet.

ReplenishLab is an open-source framework that turns a company's ordinary ERP
exports into a calibrated inventory simulator, trains reinforcement learning
(RL) replenishment policies on it, benchmarks them honestly against tuned
classical policies, and shows the resulting order recommendations next to the
planner's own inside the ERP (Odoo first).

It is built for the situation most companies and most developers are in:
the company has tables but no data scientists, and the developer has RL
skills but no company data.

```
ERP exports ──► canonical tables ──► calibrated simulator ──► policies ──► evaluation report
 (CSV)           + quality report      (digital twin)          classical      + shadow-mode
                                                               and learned     recommendations
```

## What works today

| Command | What it does |
|---|---|
| `replenishlab synth` | Generates a synthetic company: the tables a real company would export, plus the true parameters behind them |
| `replenishlab validate` | Checks a folder of tables and writes a data-quality report (Markdown and JSON) |
| `replenishlab calibrate` | Fits demand, lead times and costs per item, writes the item profiles the simulator runs on, and checks the simulator against the recorded history |

From Python, the library also provides:

| Part | What it does |
|---|---|
| `replenishlab.sim` | A fast inventory simulator: lost sales or backlog, random lead times, and a constraint layer that makes every order feasible (pack size, minimum and maximum order) whatever a policy proposes |
| `replenishlab.policies` | Classical rules (base-stock, min/max, reorder point with fixed quantity, capped base-stock, constant order, newsvendor), Odoo 20's own reordering rule and purchase suggestion, the company's own stated rule, tuning of their parameters by simulation, and the exact optimal policy for small items |
| `replenishlab.calibrate` | Item profiles from a dataset, twin validation, and history replay: any policy run against the demand and lead times that were recorded, or against scenarios resampled from them |
| `replenishlab.evaluate` | Policies compared on identical random scenarios, with a confidence interval on the difference; and a backtest of policies on a company's recorded history |

`examples/compare_policies.py` tunes two rules on one item, compares them on
scenarios neither has seen, and prints the exact optimum beside them.
`examples/calibrate_and_replay.py` calibrates a generated company and runs
its own rule and a tuned one against its recorded history.

The simulator and the exact solver are checked against each other and against
the literature: on the 32 instances of the classic lost-sales test bed
(Zipkin, 2008) the solver reproduces the published optimal costs.

## Quick start

Python 3.12 or newer.

```
pip install -e .
replenishlab synth --out .local/data/demo
replenishlab validate .local/data/demo
replenishlab calibrate .local/data/demo
```

The first command writes a company of 200 items with two years of daily
history. The second prints a summary and writes the data-quality report to
`.local/runs/synthetic-company/validate/`. The third writes the item profiles
and the calibration report to `.local/runs/synthetic-company/calibrate/`.

To change the company, copy `configs/synth_small.yaml`, edit it and pass it
with `--config`. The same config and seed always give the same files.

## Calibration and the twin

`replenishlab calibrate FOLDER` turns the tables into one **item profile** per
item: a demand model, a lead-time distribution, costs and order constraints.
The simulator set up with these profiles is the company's *twin*.

- **Demand.** The tables record sales, not demand. On a day that ended with an
  empty shelf, demand was at least the sales and possibly more. The fit knows
  this (a stockout flag, a stock snapshot at zero, or stock reconstructed from
  movements marks such days) and corrects for it. Weekday and month patterns
  are estimated per item and borrowed from the item's category where its own
  sales are too few.
- **Lead times.** The observed distribution of days from order to receipt.
  An item with few receipts borrows from its supplier; order lines still open
  count as "longer than the wait so far", so slow suppliers are not made to
  look fast.
- **Costs.** Holding cost from unit cost and a yearly rate; shortage cost from
  the lost margin, from a target service level, or given explicitly.

Before any policy comparison, the twin has to earn trust. The report says
whether it did:

- **Level 1** (needs stock snapshots) replays the recorded receipts and sales
  and compares the result with the recorded stock. It fails when stock moved
  without a record, and says on how many days and by how many units.
- **Level 2** (needs the current ordering rules) simulates the stated rule many
  times on the fitted models and asks whether the recorded stockout days and
  average stock look like one of those runs. It fails when planners do not
  follow the stated rule.

| Exit code of `calibrate` | Meaning |
|---|---|
| 0 | Profiles written; no twin check failed (a twin that could not be checked is labelled *unvalidated*) |
| 1 | Profiles written, but a twin check failed |
| 2 | The data cannot be used |

Calibration assumes that demand and lead times would have been the same under
a different ordering policy. Where stockouts drive customers away, or large
orders slow a supplier down, that is false, and every report says so.

## Bringing your own data

Put one CSV (or Parquet) file per table in a folder:

| File | Required | One row per | Columns (required in bold) |
|---|---|---|---|
| `items.csv` | yes | item | **`item_id`**, **`unit_cost`**, `unit_price`, `pack_size`, `moq`, `max_order_qty`, `integer_units`, `supplier_id`, `category`, `description` |
| `demand.csv` | yes | item and day with sales | **`date`**, **`item_id`**, **`quantity`**, `location_id`, `stockout_flag` |
| `purchase_orders.csv` | yes | purchase order line | **`po_line_id`**, **`item_id`**, **`order_date`**, **`quantity_ordered`**, `receipt_date`, `quantity_received`, `promised_date`, `supplier_id`, `location_id` |
| `stock_snapshots.csv` | no | item and day | **`date`**, **`item_id`**, **`on_hand`**, `location_id` |
| `current_policy.csv` | no | item | **`item_id`**, **`policy_type`**, `min_qty`, `max_qty`, `order_qty`, `review_period_days`, `location_id` |

An optional `stock_adjustments.csv` (**`date`**, **`item_id`**, **`quantity`**,
`reason`, `location_id`) records stock changes that are neither sales nor
receipts: scrap, count corrections, transfers.

Dates are written `YYYY-MM-DD`. Extra columns are ignored. No customer or
employee data is needed or wanted. An optional `replenishlab.yaml` in the
same folder holds the currency and the cost assumptions; without it, defaults
are used.

`replenishlab validate FOLDER` then runs sixteen checks (DQ-01 to DQ-16) and
gives every item a verdict: usable, usable with warnings, or excluded with
the reason. Each finding names the file, the row and the column. The data
files are never modified.

| Exit code | Meaning |
|---|---|
| 0 | No error |
| 1 | Errors removed some rows or items; the rest can be used |
| 2 | The data cannot be used (a required table or column is missing) |

## Design rules

1. **RL wraps the classical rule, it does not replace it.** The learned policy
   outputs a target stock level; simple arithmetic and a hard-constraint layer
   turn that into an order.
2. **Every recommendation is feasible by construction.** Minimum order
   quantities, pack sizes and caps are enforced outside the learned policy.
3. **Baselines are first-class.** Tuned classical policies ship with the
   framework and every report shows where they win.
4. **Recommend, explain, defer.** The tool recommends; a human decides.
5. **Bring your own data.** Nothing in the core assumes a specific company,
   dataset or ERP.

## Development

```
pip install -e ".[dev]"
python scripts/check.py
```

The check script runs the formatter, the linter, the type checker and the
tests. `--fix` lets the formatter rewrite files first; `--all-pythons` also
runs the tests on Python 3.12, 3.13 and 3.14 (needs [uv](https://docs.astral.sh/uv/));
`--slow` adds the eight largest benchmark instances, which take about ten
minutes.

## Local workspace

Everything that must not be committed lives in `.local/`, which is ignored by
git:

```
.local/
  docs/       project definition and specifications
  venv/       virtual environment
  data/       downloaded public datasets and company exports
  runs/       training runs, checkpoints, generated reports
  scratch/    throwaway experiments
```

## Licence

Not chosen yet.
