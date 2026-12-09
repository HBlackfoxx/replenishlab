# ReplenishLab

> Working name. Status: **early development**. Data loading and validation, the
> synthetic company generator, the simulator and the classical policies work.
> Calibration from company data, learned policies and the ERP add-on do not
> exist yet.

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

From Python, the library also provides:

| Part | What it does |
|---|---|
| `replenishlab.sim` | A fast inventory simulator: lost sales or backlog, random lead times, and a constraint layer that makes every order feasible (pack size, minimum and maximum order) whatever a policy proposes |
| `replenishlab.policies` | Classical rules (base-stock, min/max, reorder point with fixed quantity, capped base-stock, constant order, newsvendor), Odoo 20's own reordering rule and purchase suggestion, tuning of their parameters by simulation, and the exact optimal policy for small items |
| `replenishlab.evaluate` | Policies compared on identical random scenarios, with a confidence interval on the difference |

`examples/compare_policies.py` tunes two rules on one item, compares them on
scenarios neither has seen, and prints the exact optimum beside them.

The simulator and the exact solver are checked against each other and against
the literature: on the 32 instances of the classic lost-sales test bed
(Zipkin, 2008) the solver reproduces the published optimal costs.

## Quick start

Python 3.12 or newer.

```
pip install -e .
replenishlab synth --out .local/data/demo
replenishlab validate .local/data/demo
```

The first command writes a company of 200 items with two years of daily
history. The second prints a summary and writes the report to
`.local/runs/synthetic-company/validate/`.

To change the company, copy `configs/synth_small.yaml`, edit it and pass it
with `--config`. The same config and seed always give the same files.

## Bringing your own data

Put one CSV (or Parquet) file per table in a folder:

| File | Required | One row per | Columns (required in bold) |
|---|---|---|---|
| `items.csv` | yes | item | **`item_id`**, **`unit_cost`**, `unit_price`, `pack_size`, `moq`, `max_order_qty`, `integer_units`, `supplier_id`, `category`, `description` |
| `demand.csv` | yes | item and day with sales | **`date`**, **`item_id`**, **`quantity`**, `location_id`, `stockout_flag` |
| `purchase_orders.csv` | yes | purchase order line | **`po_line_id`**, **`item_id`**, **`order_date`**, **`quantity_ordered`**, `receipt_date`, `quantity_received`, `promised_date`, `supplier_id`, `location_id` |
| `stock_snapshots.csv` | no | item and day | **`date`**, **`item_id`**, **`on_hand`**, `location_id` |
| `current_policy.csv` | no | item | **`item_id`**, **`policy_type`**, `min_qty`, `max_qty`, `order_qty`, `review_period_days`, `location_id` |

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
