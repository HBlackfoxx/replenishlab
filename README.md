# ReplenishLab

> Working name. Status: **early development**. The path from tables to the
> evaluation report works: data loading and validation, the synthetic company
> generator, calibration, the simulator, classical and learned policies, and
> a one-command backtest that writes the full report. Learned policies reach
> the known optimum on small reference problems; a single policy for a whole
> company's catalogue is not there yet. Calibration and the backtest have
> been checked on synthetic companies and run on two public sales files,
> never on a real company's full export. On held-out days of the first, a
> seasonal gift wholesaler, a forecast that follows recent sales is what
> pays, a learned policy trained on demand that shifts is the cheapest in
> total, and every rule costs two to five times what the fitted models
> predict. On the second, a steady drinks wholesaler, the plain tuned
> newsvendor rule is the cheapest, that learned policy costs 7% more, and
> the models' prediction is right within 10% in three periods of four. No
> rule wins on both (see "Public data").
> A policy server and an Odoo add-on exist; the add-on runs on Odoo 20 and
> has been tried on a demo database only.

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
| `replenishlab train` | Trains a replenishment policy through the differentiable simulator and writes it with its training record (needs the `train` extra) |
| `replenishlab evaluate` | Tunes classical policies, runs every policy, classical or trained, on the same unseen scenarios, and writes the evaluation report |
| `replenishlab backtest` | Does all of it on a data folder in one command: validate, calibrate, check the twin, evaluate, replay the recorded history |
| `replenishlab convert` | Converts a public dataset you have obtained (UCI Online Retail, the State of Iowa's liquor sales) into the tables |
| `replenishlab extract-odoo` | Reads an Odoo 19 or 20 database into the tables through its JSON-2 API, read-only |
| `replenishlab recommend` | Writes an order list for a data folder: what to order now, item by item, with the reason. No server, no connector |
| `replenishlab serve` | Starts the policy server: order recommendations over HTTP for the items of a calibrated folder, with a decision log (needs the `serve` extra) |
| `replenishlab export-decisions` | Writes the decision log as a table: each recommendation, the state it was made in, and what the planner ordered |

From Python, the library also provides:

| Part | What it does |
|---|---|
| `replenishlab.sim` | A fast inventory simulator: lost sales or backlog, random lead times, and a constraint layer that makes every order feasible (pack size, minimum and maximum order) whatever a policy proposes |
| `replenishlab.policies` | Classical rules (base-stock, min/max, reorder point with fixed quantity, capped base-stock, constant order, newsvendor), a forecast that follows recent sales for any rule that reads one, Odoo 20's own reordering rule and purchase suggestion, the company's own stated rule, tuning of their parameters by simulation, the exact optimal policy for small items, and a plain sentence explaining any recommendation |
| `replenishlab.calibrate` | Item profiles from a dataset, twin validation, and history replay: any policy run against the demand and lead times that were recorded, or against scenarios resampled from them |
| `replenishlab.evaluate` | Policies compared on identical random scenarios, with a confidence interval on every figure and every difference; results over several training runs; a stress suite; a lower bound on cost; a backtest on a company's recorded history; reference suites with known optimal costs; the report |
| `replenishlab.adapters` | Converters to the tables: from public dataset files you supply, and from an Odoo database |
| `replenishlab.serve` | Recommendations for item states through a safety chain (range check, order constraints, optional guard band, classical fallback), and the decision log |
| `replenishlab.learn` | Learned policies: a network that sets the safety factor and order cap of a classical rule from the item's parameters and state, trained by gradient descent through a PyTorch copy of the simulator, on request on demand whose level drifts away from the item profiles; saved policies; TD3 and PPO agents for comparison |
| `replenishlab.envs` | Gymnasium environments on the simulator |

`examples/compare_policies.py` tunes two rules on one item, compares them on
scenarios neither has seen, and prints the exact optimum beside them.
`examples/calibrate_and_replay.py` calibrates a generated company and runs
its own rule and a tuned one against its recorded history.
`examples/train_and_compare.py` trains a policy for the lost-sales test bed
and compares it with tuned classical rules and the exact optimum.
`examples/score_on_inventorybench.py` scores classical policies on an
external benchmark (see "An external benchmark").

The simulator and the exact solver are checked against each other and against
the literature: on the 32 instances of the classic lost-sales test bed
(Zipkin, 2008) the solver reproduces the published optimal costs.

## Quick start

Python 3.12 or newer.

```
pip install -e .
replenishlab synth --out .local/data/demo
replenishlab validate .local/data/demo
replenishlab backtest .local/data/demo
```

The first command writes a company of 200 items with two years of daily
history. The second checks the tables, fits the simulator, compares ordering
policies on it and writes everything to `.local/runs/synthetic-company/backtest/`:
the data-quality report, the item profiles, the calibration report and
`evaluation_report.md`. It takes about three minutes.

`replenishlab validate` and `replenishlab calibrate` run the first two steps
on their own. To change the company, copy `configs/synth_small.yaml`, edit it
and pass it with `--config`. The same config and seed always give the same
files.

## The evaluation report

The report answers one question: on these items, which ordering policy costs
least, and how sure is that? Classical policies are first tuned on one set of
simulated years. Every policy is then run on another set, the same for all,
that none of them was tuned or trained on. The report has ten sections,
always the same ones, whatever the result:

| Section | What it holds |
|---|---|
| 1. Header | Items, seed, code version: what is needed to produce the same numbers again |
| 2. Data quality and twin validation | Whether the data and the simulator earned trust |
| 3. Headline | Per policy: cost per day with a 95% confidence interval, **fill rate** (share of demanded units served from stock), **cycle service level** (share of review cycles without a shortage), days of stock, orders per month. Then the same policies replayed on the recorded history |
| 4. By demand class | The same for smooth, erratic, intermittent and lumpy items |
| 5. Win/tie/loss | Item by item, the reference policy against each other one |
| 6. Where classical wins | The items and conditions where the best classical rule beats the learned policy, and by how much |
| 7. Stress | Each policy when demand jumps or drops by half, its variance doubles, lead times double, a supplier stops for two weeks, or the fitted demand is 30% off |
| 8. Sensitivity to costs | Which policy is cheapest when holding and shortage costs are halved or doubled |
| 9. Budgets | Simulated days and wall time spent on tuning, on training and on the evaluation |
| 10. Limits | What the result rests on: assumptions, estimated demand on stockout days, an unvalidated simulator, assumed lead times |

Each report is written three times: as Markdown, as JSON for programs, and
as a self-contained HTML page (`evaluation_report.html`) that opens in a
browser and prints, for readers who are not developers. The page is one
file, runs no script and fetches nothing.

A policy is said to **beat** another only when the confidence interval of
their cost difference excludes zero; otherwise the two are called
**indistinguishable**. The reference policy of the comparisons is the learned
one when there is one, otherwise the company's stated rule, otherwise the
textbook newsvendor rule. No figure in the report is a saving in the real
world: that needs a live comparison.

`backtest` takes `--policy FILE` (repeat it for several training runs) to
include trained policies; items outside what a policy was trained on keep a
tuned classical rule, and the report says how many. `--seed`, `--scenarios`,
`--horizon-days` and `--no-stress` change the size of the study.
`--holdout-days N` sets the last N days of the history aside: everything is
fitted and tuned on the days before, and the N days are replayed as a test
nothing has seen. Without it, the replay of the recorded history is on the
same days the models were fitted to, and flatters them. Adding
`--refit-days R` replays those N days a second time as a company that keeps
its figures up to date would live them: every R days the models are fitted
again on everything known by then, the rules are tuned again, and the replay
goes on from the stock each rule has reached. The report shows both replays
side by side. Each refit costs a calibration and a tuning.

`--periods P` repeats that held-out test on P periods of N days: the tables
are cut N days earlier each time, the last N days of each cut are set aside,
and everything is fitted and tuned on the days before. One held-out period
is one season, and on both public files the cheapest rule of one season was
not the cheapest of the next ("Public data"). The report stays about the
last period and adds one table: each rule's cost in every period, its total,
and its worst distance above the cheapest rule of a period, which says
which rule can be relied on. A trained policy file is replayed on the last
period only, because it was trained on profiles that have seen the days the
earlier periods hold out. Each period costs about a backtest.

The report also states **how far demand strays from a fit**: the models are
fitted up to a few months before any held-out day, and each item's sales
over the following months are compared with what its profile expected. On
the two public files a rule that follows recent sales was the cheapest where
that figure was 0.5 to 0.6, and the plain tuned newsvendor rule where it
was 0.2 to 0.3. It is also the `spread` to train a policy on shifting demand
with.

| Exit code of `backtest` | Meaning |
|---|---|
| 0 | Reports written; no twin check failed |
| 1 | Reports written, but a twin check failed: read the figures as indicative only |
| 2 | The data or a policy file cannot be used |

`replenishlab evaluate --config configs/evaluate_lost_sales.yaml` writes the
same report for a reference suite or for a profiles file, without going
through a data folder.

Two things the report made visible on the generated demo company, as examples
of what to look for:

- **The recorded history flatters the rule that produced it.** Replayed on
  recorded sales, the company's own rule costs 587 a day and looks cheaper
  than every tuned rule (about 625). But a sale the company lost is not in
  its sales data. Once each stockout day is given the demand the fitted model
  expects, the same rule costs 1,585 and the tuned rules about 630. The
  report prints both figures; the truth lies between them.
- **Tuning does not always help.** On the 38 lumpy items (rare sales of
  varying size) the untuned textbook rule is cheaper than every tuned
  classical rule, with the interval of the difference excluding zero.

## Learned policies

```
pip install -e ".[train]"
replenishlab train --config configs/train_lost_sales.yaml
```

A learned policy here is not a network that outputs an order. The network
outputs two numbers of a classical rule, a **safety factor** (how much stock
above expected demand) and an **order cap** (the most to order at once), and
the rule and a constraint layer turn them into a feasible order. An untrained
network is the textbook newsvendor rule; training moves away from it only
where that lowers cost.

Training does not use trial and error. The simulator is written a second
time in PyTorch, the two versions are tested to give identical results, and
the cost of a simulated stretch of days is differentiated with respect to
the network's weights. Before every run the gradients are compared with brute
force on a small item, and training refuses to start if they disagree.

What it reaches, measured on scenarios the training never saw, against exact
optimal costs:

| Problem | Learned policy | Classical reference |
|---|---|---|
| Classic lost-sales test bed, 32 items | 0.3% above the optimum on average, 1.2% at worst, after 11 minutes on a laptop processor. Five training runs with different seeds all land between 0.30% and 0.35% | Capped base-stock tuned per item: 0.7% on average. Best order-up-to level: 4% |
| Same items with unmet demand waiting, 18 items | 0.2% above the optimum on average | The order-up-to rule is optimal there |
| Items with a fixed cost per order, 16 items | 1.2% above the optimum on average | Min/max rule tuned per item: 0.3%. **The classical rule wins** |

What it does not reach yet:

- **One policy for any item.** A policy trained for ten minutes on a wide
  random family of items beats a tuned classical rule on about half of new
  items and is several times worse on a few. It is not usable. Policies
  trained for a known list of items are.
- **Lead times that double.** Trained as above or on shifting demand
  (below), the learned policy then costs more than the textbook newsvendor
  formula, which no one tuned. The stress section of every report shows
  this comparison.
- **Trial-and-error methods.** PPO stays 3% to 4% above the optimum on the
  lost-sales test bed with the same budget, and TD3 does no better than the
  textbook rule. They are included as an independent check, not as an
  alternative.

### Demand that shifts

Trained as above, a policy reads a forecast that is always right, and learns
to trust it. On real held-out days the level of demand had moved away from
the fit (see "Public data"). Two switches in a training config, both off by
default, train for that:

```yaml
shift:
  spread: 0.4          # how far the level of demand strays from the item profile
  half_life_days: 90   # how fast: a departure has halved after this many days
follow: true           # the policy reads a forecast that follows recent sales
```

With `shift`, every simulated item gets a level of demand that drifts away
from its profile during training and is pulled back towards it, and the
policy is not told. With `follow`, the forecast the policy reads is corrected
by recent sales, by the same rule as the classical one; the policy file
records it, and the policy applies the correction itself wherever it is used
(`evaluate`, `backtest`, `serve`), together with an order cap that rises and
falls with it.

The lost-sales test bed again, cost per day on unseen scenarios. The shocks
are those of the stress suite, which the training never sees: its demand
drifts, it does not jump.

| | Trained as before | Trained on shifting demand | Best classical rule |
|---|---|---|---|
| Nothing changes | **408** | 437 | 411 (capped base-stock) |
| Demand rises 50% midway | 724 | **563** | 607 (Odoo rule) |
| Demand falls 50% midway | 477 | 364 | **359** (newsvendor following recent sales) |
| Demand was 43% above the fit all along | 915 | **638** | 654 (Odoo rule) |
| Demand was 23% below the fit all along | 405 | 350 | **344** (Odoo rule) |
| Variance of demand doubles | **584** | 600 | 595 (capped base-stock) |
| Lead times double | 795 | 910 | **703** (analytic newsvendor) |
| Supplier outage of 14 days | **487** | 517 | 490 (capped base-stock) |

Five training runs in each learned column; without a shock the five lie
between 436 and 439.

- **When demand rises it is the cheapest rule of all,** and within 2% of the
  cheapest when it falls. Before, it was among the dearest in all four rows.
- **It costs 7% more when nothing moves.** A policy trained to doubt its
  forecast keeps more stock. `spread` sets that price: with 0.2 it is 3%
  (420), and most of the gain stays (574 when demand rises, 656 when it was
  above the fit all along; one run).
- **It is worse when lead times double** (910 against 795). Shelves run
  empty for a reason demand did not cause, and a forecast that reads empty
  shelves as demand it could not serve leans upwards. The classical rule
  that follows recent sales has the same weakness.
- **On these items `follow` adds nothing to `shift`.** The network already
  sees the mean sales of the last 7 and 28 days, and on steady items without
  seasons it learns from those as well as from the corrected forecast (438
  without a shock, 564 when demand rises; one run). On real items it does
  add something (see "Public data").

To train on a company's own items, point the config at the profiles file the
backtest wrote (`items: {profiles: path/to/profiles.json}`); to continue from
an existing policy instead of starting from the textbook rule, add
`init: path/to/policy.pt`. Then pass the result to `backtest --policy`.

A trained policy is saved with the config, seed and code version that
produced it, and is refused without them. `replenishlab calibrate FOLDER
--policy FILE` reports which of a company's items lie inside what a policy
was trained on; the others should keep a classical rule.

## Calibration and the twin

`replenishlab calibrate FOLDER` turns the tables into one **item profile** per
item: a demand model, a lead-time distribution, costs and order constraints.
The simulator set up with these profiles is the company's *twin*.

- **Demand.** The tables record sales, not demand. On a day that ended with an
  empty shelf, demand was at least the sales and possibly more. The fit knows
  this (a stockout flag, a stock snapshot at zero, or stock reconstructed from
  movements marks such days) and corrects for it. Weekday and month patterns
  are estimated per item and borrowed from the item's category where its own
  sales are too few. Where an item has a few days far beyond anything its
  ordinary demand explains, they are kept apart as occasional large orders,
  so that the simulator produces them too.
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

Dates are best written `YYYY-MM-DD`. Extra columns are ignored. No customer
or employee data is needed or wanted. An optional `replenishlab.yaml` in the
same folder holds the currency and the cost assumptions; without it, defaults
are used.

A CSV file is read as spreadsheets and ERPs really write it, and the quality
report says, once per file or column, what was assumed (check DQ-17):

| In the export | How it is read |
|---|---|
| Columns separated by semicolons, tabs or vertical bars | Detected from the header line |
| Text in Windows-1252 (accents from Excel on Windows), or UTF-8 with or without a byte-order mark | Detected |
| `12,5` and `1.234,56` (decimal comma) | As 12.5 and 1234.56, when the column shows a comma cannot be anything else, or when the file is separated by semicolons |
| `1,234.56`, `1 234,56`, `1'234.56` (separators between thousands) | As 1234.56 |
| `31/03/2025`, `31.03.2025`, `03/31/2025`, with or without a time | Day first or month first as the dates themselves show (a number above twelve); a table that does not show it follows the tables that do |
| `2025-03-31 00:00:00`, `2025/03/31` | As 2025-03-31 |
| `Item ID`, `item-id`, `Unit Cost` as column names | As `item_id`, `unit_cost` |

One thing is not guessed: dates like `03/04/2025` when no date anywhere in
the folder has a day above twelve. They are reported as errors, with the
advice to write them `YYYY-MM-DD`.

A column named in another language (`Article`, `Menge`) cannot be recognized,
and the error lists the names the file has. Say where each one is in
`replenishlab.yaml`, and the export is read as it is, at every new export:

```yaml
columns:
  items:
    item_id: Article
    unit_cost: Prix d'achat
  demand:
    date: Datum
    quantity: Menge
```

On the left a column of the table above, on the right the name your export
gives it. A table or a column that does not exist is refused when the file
is read, with the names that do.

`replenishlab validate FOLDER` then runs seventeen checks (DQ-01 to DQ-17) and
gives every item a verdict: usable, usable with warnings, or excluded with
the reason. Each finding names the file, the row and the column. The data
files are never modified.

| Exit code | Meaning |
|---|---|
| 0 | No error |
| 1 | Errors removed some rows or items; the rest can be used |
| 2 | The data cannot be used (a required table or column is missing) |

Data with sales but no purchase orders can still be used: write a
`purchase_orders.csv` with its header only and state the lead time to assume
in `replenishlab.yaml` (`calibration: {assumed_lead_time_days: 7}`). Every
report then says that the lead time is an assumption.

By default an item's demand level is the average of its history. With
`calibration: {level: recent}` it is the level at the end of the history,
which suits a tool that is fitted again every week or month; "Public data"
below shows what that changes.

## Trying it on a company's data

Company data is hard to get out of a company, and it does not have to
leave. Someone inside can run the tool on their own machine: it reads files,
writes reports beside them, and sends nothing anywhere. No ERP connection is
needed, whatever the system (SAP, Dynamics, NetSuite, a spreadsheet): only
exports.

1. **Install it.** Python 3.12 or newer is needed
   ([python.org](https://www.python.org/downloads/); on Windows, tick "Add
   Python to PATH"). Download the latest numbered version from the
   [releases page](https://github.com/HBlackfoxx/replenishlab/releases/latest)
   ("Source code (zip)" under "Assets"), unzip it, open a terminal in the
   unzipped folder and run

   ```
   python -m pip install .
   ```

   It takes a minute or two and installs nothing for graphics cards.
   `replenishlab --help` then lists the commands and `replenishlab
   --version` prints the version: quote it when you report what you found,
   so that it is clear which code produced it. Every report is written
   under `.local/runs/<name of your data>/` in the folder the commands are
   run from, and each command prints the path of what it wrote.
2. **Export the tables** described in "Bringing your own data" as CSV files
   into one folder. `examples/templates/` holds a template of each, with the
   column names and two example rows. A year of history is a minimum; two
   let the tool learn the seasons. If your system names its columns
   differently, do not rename them at each export: say once where each one
   is, under `columns` in `replenishlab.yaml` (the template shows how).

   | Export | Without it |
   |---|---|
   | Items with their purchase cost | Nothing can run |
   | Sales per item and day | Nothing can run |
   | Purchase orders with order and receipt dates | Lead times are a figure you state, not measured |
   | Stock on hand per item and day (or at least today's) | The simulator cannot be checked against what happened, and no order list can be made |
   | The reorder settings in use today | The report cannot say how the tool's rules compare with yours |

3. **Check the files:** `replenishlab validate FOLDER`. The report names
   every problem by file, row and column, and says which items can be used.
4. **Run the test:** `replenishlab backtest FOLDER --holdout-days 90`. It
   fits the models on all but the last 90 days, tunes the rules, and replays
   those 90 days as they happened. With two years of history, add
   `--periods 4`: the same test on four periods in a row says far more than
   one season does. A few hundred items take a few minutes; no
   graphics card is needed. The last lines on the screen give what each rule
   cost on the days set aside. Open `evaluation_report.html` in a browser
   for the rest (every report is written as a page as well): what each rule
   would have cost on those days, your own rule among them when you exported
   it, and the limits of the result.
5. **Get an order list:** `replenishlab calibrate FOLDER`, which fits the
   models on all the history, then `replenishlab recommend FOLDER`. It
   writes `order_list.csv` (it opens in a spreadsheet): for each item what is on hand and on order
   according to your files, the quantity to order now, the stock level it
   aims at, and a sentence saying why. If you exported your reorder
   settings, a column `company_qty` gives what your own rule would order in
   that same state, so the lines that differ stand out. Nothing is ordered:
   it is a list to compare with what the planner would do.

What would help the project, if the company agrees to share it: the
evaluation report, or only its table of costs on the held-out days. No row
of the data is needed.

What to expect, from two public sales files: no rule is the best everywhere,
the rule that follows recent sales is the safe one, and the costs depend on
assumptions the report lists (what a lost sale costs, what holding stock
costs). The tool has not been run on a real company's full export yet; a
first run will find problems, and hearing about them is the point.

## Public data

Real sales histories help to see how the policies behave on real demand
patterns. The tool downloads nothing; you obtain the file and convert it:

```
pip install openpyxl
replenishlab convert uci-online-retail "Online Retail.xlsx" --out .local/data/online-retail --top 300
replenishlab backtest .local/data/online-retail
```

This reads the [UCI Online Retail](https://archive.ics.uci.edu/dataset/352/online+retail)
file: 541,909 invoice lines of a UK gift-ware retailer, December 2010 to
December 2011, under the CC BY 4.0 licence. The column names of the second
edition and of CSV copies are read too, but only the first edition's workbook
has been run. Postage, fees and manual corrections are left out, returns are
netted within their day, and customer identifiers, countries and invoice
numbers are dropped. The file has no purchase cost, no purchase orders and no
stock levels, so three things are **assumed** and written to `CONVERSION.md`
beside the tables: a gross margin (`--gross-margin`, 40%), a lead time
(`--lead-time-days`, 7) and a holding rate. A backtest on such data compares
policies on real demand under assumed costs; it says nothing about what the
retailer actually did.

`--top 300` keeps the 300 items with the largest revenue, and the two
commands then take about three minutes. Without it, 2,339 items have enough
history and the backtest takes about twenty minutes.

Adding `--holdout-days 90` to `backtest` gives the test that counts: the
models are fitted and the rules tuned on the first nine months, and the last
90 days, which none of them has seen, are replayed. On the 300 best sellers,
cost per day in pounds under the assumed costs, as recorded and, beside it,
what the fitted models predict for the same items and days:

| Policy | Fitted period: recorded / predicted | Held-out 90 days: recorded / predicted |
|---|---|---|
| Base-stock, tuned | 293 / 204 | 1,126 / 214 |
| Capped base-stock, tuned | 307 / 208 | 1,277 / 216 |
| Textbook newsvendor rule | 405 / 277 | 1,468 / 303 |
| Newsvendor rule, tuned | 292 / 203 | 1,139 / 213 |
| Newsvendor rule following recent sales, tuned | 307 / 209 | 720 / 217 |
| Odoo reordering rule, tuned | 433 / 314 | 805 / 321 |

Three things to read in it:

- **On the days the models were fitted to, they are about 1.4 times too
  optimistic.** It used to be 2.7 times. The cause was not the season: it
  was a handful of enormous days per item, wholesale orders that hold a
  seventh of a year's units and three quarters of its lost sales, which a
  model of ordinary days never produces. The demand model now keeps such
  days apart as occasional large orders, drawn from the ones on record.
- **On days they have not seen, the rules that follow a fitted forecast cost
  about five times what the models predict.** The held-out days are the
  autumn, which sold 1.4 to 1.8 times the average month, and a model fitted
  on the months before holds its level flat.
- **Rules that follow recent sales win out of sample.** Odoo's reordering
  rule, which averages recent sales, is the dearest in simulation and beats
  every rule with a fixed, well-tuned level on the held-out days.
- **A forecast corrected by recent sales does better still.** The newsvendor
  rule "following recent sales" multiplies its forecast by what was sold
  over the last four weeks divided by what the fitted model expected for
  those days, when the two differ by more than chance explains. On the
  held-out days it costs 720 against 1,139 for the same rule without the
  correction, and serves 95% of demand, not 89%. The price is 3% to 5% more
  where the level did not move. It is still three times what the models
  predict: it follows a rise only once it has seen it.

Adding `--refit-days 30` or `--refit-days 7` asks how much of that comes
from keeping one fit for 90 days. The same 300 items and days, recorded cost
per day:

| Policy | One fit | Refit every 30 days | Refit every 7 days |
|---|---|---|---|
| Newsvendor rule, tuned | 1,139 | 956 | 875 |
| Newsvendor rule following recent sales, tuned | 720 | 702 | 665 |
| Base-stock, tuned | 1,126 | 939 | 865 |
| Capped base-stock, tuned | 1,277 | 1,087 | 963 |
| Odoo reordering rule, tuned | 805 | 801 | 797 |

- **Refitting helps the rules with a fixed level, by 16% monthly and 23%
  weekly, and not enough:** the rule following recent sales with a single
  fit is still cheaper than any of them refitted every week.
- **About a third of the gap was the age of the fit.** Recorded cost over
  predicted cost falls from 5.0 to 3.9 with a monthly refit and 3.3 with a
  weekly one. A model fitted on all the history gives every
  day the same weight, so a month of autumn hardly moves its level.

The run takes three minutes without refits, six with the monthly ones and
twenty-four with the weekly ones.

With `calibration: {level: recent}` in `replenishlab.yaml`, the fit returns
the level of demand **at the end of the history**, not its average: days
weigh less the further back they lie (half as much every 30 days), and an
item with few sales follows the movement of the whole catalogue unless its
own sales clearly say otherwise. The same test again, recorded cost per day:

| Policy | One fit: average / recent | Refit every 30 days | Refit every 7 days |
|---|---|---|---|
| Newsvendor rule, tuned | 1,139 / 1,170 | 956 / 853 | 875 / 749 |
| Newsvendor rule following recent sales, tuned | 720 / 733 | 702 / 717 | 665 / 691 |
| Base-stock, tuned | 1,126 / 1,155 | 939 / 842 | 865 / 740 |
| Capped base-stock, tuned | 1,277 / 1,337 | 1,087 / 935 | 963 / 791 |
| Odoo reordering rule, tuned | 805 / 790 | 801 / 788 | 797 / 717 |

- **Refitted, the rules with a fixed level cost 11% to 18% less with the
  recent level.** Fitted once, it changes nothing: at the cut the recent
  level was the average one, because the autumn had not begun.
- **The rule that already follows recent sales gains nothing**, and stays
  the cheapest in every column.
- **A trend was tried first and is not built.** A slope fitted per item on
  the months before, and continued, predicted the next 30 days worse than a
  plain average of recent days.
- **Every remedy here follows demand; none sees it coming.** Refitted every
  week at the recent level, the rules still cost about 2.8 times what the
  models predict. The autumn of a gift retailer, seen for the first time,
  cannot be learned from the nine months before it.

The setting is off by default: it has been measured on this one file, and a
profile that describes the end of a history compares badly with the
history's earlier days, so the in-sample rows of the report say less.

**A second year of history teaches the season.** The second edition of the
file ([Online Retail II](https://archive.ics.uci.edu/dataset/502/online+retail+ii),
converted with the same command) adds the year before. Its 300 best sellers,
the same items and the same 90 held-out days, fitted once on the last year
only or on both years:

| Policy | Fitted on the last year: recorded / predicted | Fitted on two years: recorded / predicted |
|---|---|---|
| Newsvendor rule, tuned | 929 / 245 | 714 / 301 |
| Newsvendor rule following recent sales, tuned | 685 / 257 | 612 / 314 |
| Base-stock, tuned | 916 / 246 | 777 / 339 |
| Capped base-stock, tuned | 1,052 / 256 | 822 / 355 |
| Odoo reordering rule, tuned | 735 / 381 | 658 / 426 |

- **With two years the models forecast the held-out days at 101% of what
  was sold; with one, at 68%.** An item needs a year of history before a
  month can be compared with the same month; then November gets a factor
  of 1.67 (median over the items) and the model expects the autumn.
- **Costs fall by 10% to 23%**, and the gap to the prediction from 3.5 to
  2.2 times. Following recent sales still pays on top and is the cheapest.
- **A rule with a fixed level cannot use a season it knows:** base-stock
  gains least and now costs more than the newsvendor rule, which reads the
  forecast month by month.
- **What is left is per item.** The total is right; which items will sell
  this autumn is not, and one earlier autumn says little about it. The
  largest days are still beyond the model.

**A learned policy on the same held-out days.** One policy for the 294
items, trained on the profiles fitted before the cut (`items: {profiles:
...}`, 1,500 steps, twenty to thirty minutes on a graphics card), then
replayed with `backtest --policy`. Recorded cost per day, fitted once on
two years or refitted every 30 days:

| Policy | Fitted once | Refitted every 30 days |
|---|---|---|
| Newsvendor rule, tuned | 714 | 646 |
| Newsvendor rule following recent sales, tuned | 612 | 596 |
| Learned, trained as before | 702 | 627 |
| Learned, trained on shifting demand (`shift` alone) | 632 | 592 |
| Learned, trained on shifting demand, following recent sales (`shift` and `follow`) | **601** (595 to 607 over five training runs) | **594** (586 to 600) |

- **Trained on shifting demand and following recent sales, the learned
  policy is the cheapest rule on these days when fitted once:** all five
  training runs cost less than the classical following rule, by 2% on
  average. Refitted every month the two are level (three runs below, two
  above).
- **Trained as before, it was hardly better than the tuned newsvendor
  rule** (702 against 714): it trusted a level that had moved. The new
  training takes 14% off.
- **Here `follow` adds to `shift`** (601 against 632 with one fit): the
  corrected forecast knows the season and the empty shelves, the network's
  two sales features do not.
- **The price is paid where nothing moves.** On scenarios drawn from the
  fitted models it costs 300 a day against 268 for the tuned newsvendor
  rule and 272 for the policy trained as before; on the recorded history
  of the fitted period, 373 against 345 and 355.
- **How far to let demand stray in training was measured, not guessed, and
  not on the test.** Fitted up to six months before the end, item levels
  over the next three months stood away from their profiles with a spread
  of 0.5 to 0.6 (in logarithm; `shift: {spread: 0.6}` here). Those days all
  lie before the cut.

**The same test on three other periods.** The margin is small, and one
held-out season proves little: every choice above was made while looking at
that autumn. So the test was repeated on three earlier periods of the file
that nothing had been judged on, with every setting frozen. The file is cut
at an earlier date, its last 90 days are set aside, the profiles are fitted
on the days before (261 to 279 items), one policy is trained on them (three
runs) and the 90 days are replayed. Recorded cost per day, fitted once:

| Policy | Winter (Dec 2010 to Mar 2011) | Spring (Mar to Jun 2011) | Summer (Jun to Sep 2011) | Autumn (Sep to Dec 2011, above) | All four |
|---|---|---|---|---|---|
| Newsvendor rule (analytic) | **337** | 471 | 369 | 789 | 1,966 |
| Newsvendor rule, tuned | 345 | 434 | 335 | 714 | 1,828 |
| Newsvendor rule following recent sales, tuned | 347 | 361 | 340 | 612 | 1,660 |
| Base-stock, tuned | 349 | 424 | **309** | 777 | 1,859 |
| Capped base-stock, tuned | 348 | 436 | 312 | 822 | 1,919 |
| Odoo reordering rule, tuned | 341 | 423 | 326 | 658 | 1,748 |
| Learned, trained as before | 352 | 427 | 325 | 702 | 1,806 |
| Learned, trained on shifting demand, following recent sales | 351 (348 to 354) | **312** (311 to 313) | 321 (319 to 325) | **601** (595 to 607) | **1,585** |

- **It holds beyond the one autumn, but not as "always the cheapest".** The
  policy trained on shifting demand is the cheapest in spring, by 14%, and
  in autumn, by 2%. In summer tuned base-stock is 4% cheaper, and in the
  winter after Christmas the newsvendor formula nobody tuned is, also by
  4%.
- **The cheapest rule changes with the period, and this policy is the only
  one that stays close to it.** It is never more than 4% above the cheapest
  rule of a period; the classical following rule is up to 16% above, every
  other rule 35% or more. Over the four periods it costs 5% less than the
  classical following rule and 12% less than the same network trained as
  before.
- **In the quiet winter nothing separates the rules:** all eight lie within
  5% of each other, and the two learned policies are the two dearest.
- **Refitted every 30 days it is again the cheapest in total** (1,575
  against 1,635 for the classical following rule).

`backtest --holdout-days 90 --periods 4 --refit-days 30` on the two-year
file gives the classical rows of this table in one run of about fifty
minutes; the learned policies were trained period by period by a script.

What this still is: one retailer's file. The four periods share its items
and its history, the list of items was drawn from the whole two years, and
the spread of 0.6 was measured on what became the summer's held-out days. A
replay of a history has no interval around it: the spread over training
runs is the only one shown. A second file, from another business, is at the
end of this section, and it does not say the same.

The whole catalogue (2,186 items fitted, twenty-four minutes) says the same.
The fixed-level rules cost about 1.4 times the prediction on the fitted
period and about six times on the held-out days; the rule following recent
sales is the cheapest there, 1,802 a day against 2,457 without the correction
and 1,908 for Odoo's rule.

The report states the factor itself, at the top of its limits. The simulator
cannot be validated on this file (no stock levels, no stated rule), and the
report says "unvalidated" throughout. What this example shows is the tool on
real demand, and how much it depends on the length of the history.

### A second file: a steadier business

Everything above was built while looking at one retailer. The second file
was chosen to test that: the
[State of Iowa's liquor sales](https://data.iowa.gov/catalog/dataset/1051)
(CC BY 4.0). The State is the only wholesaler of spirits in Iowa, and the
file lists every line it sold to a shop, so its sales are the demand a
distributor sees.

```
replenishlab convert iowa-liquor-sales FOLDER_OF_YEARLY_FILES --out .local/data/iowa --top 300 --select-until 2023-12-31
```

All shops are added up into one warehouse. The file's cost and price columns
are empty: the price is the amount invoiced per bottle, and the cost is
**assumed** from the State's markup of 50% on its cost, which is set by law.
Lead time and holding rate are assumed as for the first file.
`--select-until` chooses the products on the days up to a date, so that a
test on later days does not pick its own products.

The rules of the test were written down before the files were opened: the
300 products with the largest revenue in 2022 and 2023, four held-out
periods of 90 days in 2024, every setting of the first file unchanged, and a
prediction, that the policy trained on shifting demand would cost 3% to 10%
more than the cheapest rule and would not win. One number comes from this
file: how far its demand strays from a fit, measured before the earliest
cut. It is 0.3, half the first file's 0.6. Recorded cost per day in dollars,
fitted once:

| Policy | Winter (Jan to Apr 2024) | Spring (Apr to Jul) | Summer (Jul to Oct) | Autumn (Oct to Dec) | All four |
|---|---|---|---|---|---|
| Newsvendor rule (analytic) | 6,861 | 7,144 | **6,318** | 13,459 | 33,782 |
| Newsvendor rule, tuned | 6,734 | 6,974 | 6,341 | **12,596** | **32,645** |
| Newsvendor rule following recent sales, tuned | 6,611 | **6,785** | 6,327 | 13,822 | 33,545 |
| Base-stock, tuned | 7,675 | 7,554 | 7,436 | 14,381 | 37,046 |
| Capped base-stock, tuned | 7,749 | 7,752 | 7,434 | 15,982 | 38,916 |
| Odoo reordering rule, tuned | 8,421 | 8,211 | 8,587 | 15,646 | 40,865 |
| Learned, trained as before | **6,575** | 7,104 | 6,434 | 12,846 | 32,958 |
| Learned, trained on shifting demand, following recent sales | 6,903 | 7,084 | 6,849 | 13,974 | 34,809 |

The last row is the mean of three training runs, which differ by less than
half a percent.

- **The prediction held: here the policy trained on shifting demand does
  not win.** It costs 4% to 11% more than the cheapest rule of each period,
  7% more than the tuned newsvendor rule in total, and 6% more than the same
  network trained as before. Where demand hardly strays, doubting the
  forecast is paid for and buys nothing.
- **The plain newsvendor rule, tuned, is the cheapest in total.** The
  learned policy trained as before is 1% behind, and ahead when everything
  is refitted every 30 days (32,190 against 32,393).
- **Rules with a fixed level cost 13% to 19% more:** shops order on
  weekdays, and a fixed level cannot follow the week. Odoo's rule is the
  dearest, 25% above.
- **Here the models' prediction is right.** In the first three periods the
  classical rules cost 1.00, 0.99 and 0.93 times what the fitted models
  predicted for those days; on the first file it was two to five times. In
  the autumn it is 1.5 times: the fitted history holds a last quarter of
  2022 with 60% more bottles than the two that followed, a surge or an
  error of the source, and the month factors carry it.

**No rule wins on both files.** Total cost over the four held-out periods of
each, above the cheapest rule of that file:

| Policy | Gift wholesaler | Drinks wholesaler |
|---|---|---|
| Newsvendor rule, tuned | +15% | cheapest |
| Newsvendor rule following recent sales, tuned | +5% | +3% |
| Base-stock, tuned | +17% | +13% |
| Odoo reordering rule, tuned | +10% | +25% |
| Learned, trained as before | +14% | +1% |
| Learned, trained on shifting demand, following recent sales | cheapest | +7% |

- **The classical rule that follows recent sales is the only one within 5%
  of the cheapest on both.** For a company one knows nothing about, it is
  the safe choice.
- **The learned policies are each the best or nearly the best on one file
  and 7% to 14% behind on the other.** Which training suits a company has
  to be decided from its own history.
- **How far demand strays may be that decision.** Measured before any test,
  it was 0.5 to 0.6 where following pays and 0.2 to 0.3 where it does not,
  depending on the months it is measured on. Two files do not make a rule.

Both files are sales lists of wholesalers with assumed lead times, and
neither has stock levels, purchase orders or a company's own rule.

## An external benchmark

[InventoryBench](https://github.com/TianyiPeng/InventoryBench) (Baek, Fu, Ma
and Peng, 2026; MIT licence) is a benchmark this project did not design:
1,320 lost-sales games of about fifty periods, from synthetic demand patterns
and from weekly sales of real products, with a lead time of zero, of four
periods, or random with some orders never arriving. A policy sees five past
demands and then orders once a period. Its score is the share of the
perfect-foresight reward it earns, from 0 to 1.

```
git clone https://github.com/TianyiPeng/InventoryBench
python examples/score_on_inventorybench.py InventoryBench
```

The benchmark is not shipped here and none of its code is run:
`replenishlab.evaluate.inventorybench` reads its instance files and plays its
game by the documented rules. Replaying the decisions the benchmark ships for
its own entries gives its own scores exactly, which is how the rules were
checked.

Its demand moves, so each policy is re-fitted at every period: an item
profile is fitted to the last eight demands and to the lead times seen so
far, the policy is built for it (and tuned by simulation, when it has
parameters), and it gives one order.

| Player | Score |
|---|---|
| The benchmark's own baseline (capped base-stock) | 0.445 |
| Best entry shipped with the benchmark (a language model correcting that baseline) | 0.538 |
| Textbook newsvendor rule, re-fitted each period | 0.539 |
| Base-stock, re-fitted and tuned each period | 0.564 |
| Capped base-stock, re-fitted and tuned each period | 0.586 |

The first two rows are the benchmark's files; the others were computed here
and have not been submitted to its leaderboard. A later paper reports about
0.62 to 0.63 for a specially built controller; that figure was not
reproduced here. The benchmark has no held-out part, and the fitting window
was looked at on it: for the newsvendor rule the score runs from 0.509 to
0.543 across windows of 3 demands to all of them. No learned policy has been
scored on it yet.

## Recommendations out: the server and Odoo

```
pip install -e ".[serve]"
replenishlab backtest .local/data/demo
replenishlab serve .local/runs/synthetic-company/backtest
```

The server holds no stock figures. A caller sends, per item, what is on hand,
what is on order and what was sold lately, and gets back a recommended
quantity, the stock level it aims at, what the classical rule would order,
a one-sentence explanation and flags. `POST /v1/recommendations` answers,
`POST /v1/decisions` records what the planner actually ordered, and
`http://127.0.0.1:8000/docs` describes every endpoint. Without `--policy` the
recommendations come from a tuned classical rule (below); with a trained
policy file, every answer goes through a safety chain:

1. An item the policy was not trained for keeps the classical rule, flagged
   `out_of_training_range`.
2. Pack size, minimum and maximum order are always enforced.
3. With `--guard-band 0.5:2`, the quantity stays between half and double what
   the ERP itself suggests.
4. If the policy file is damaged or the policy fails, the classical rule
   answers, flagged. An item with a profile always gets a recommendation.

One rule comes before all of these: what customers are already owed, beyond
the stock on hand and on order, is always ordered.

The classical rule is, by default, the newsvendor rule on a forecast that
follows the `recent_sales` the caller sends: on both public sales files it
stayed within 5% of the cheapest rule over four held-out periods, where the
capped base-stock rule, the default before, cost about 20% more on both
(`--classical capped_base_stock` brings it back). A caller that sends no
recent sales gets the tuned newsvendor rule. A caller that knows on which of
those days the shelf ended empty should send them as `recent_empty`: such a
day sold what was there, not what was asked for, and without the mark a
shortage reads as falling demand. The Odoo add-on sends it, worked out from
the stock on hand and the stock moves of the last 28 days.

Every recommendation and every decision goes to a log (`decisions.sqlite` in
the served folder) with the state it was made in and no user name.
`replenishlab export-decisions FOLDER --out decisions.parquet` writes it as
one table: the raw material for learning from what planners did.

The server listens on this machine only, unless told otherwise. Set the
environment variable `REPLENISHLAB_TOKEN` to require a token from callers.

### Odoo

Two pieces connect Odoo 19 or 20, both written from the field names in Odoo's
20.0 source. Both have been run against Odoo 20.0 on its demo database, not
yet against a real company's database, and not against Odoo 19.

- `replenishlab extract-odoo https://your-odoo --out FOLDER` reads products,
  stock movements, purchase orders, current stock and reordering rules through
  Odoo's JSON-2 API, with an API key taken from the environment variable
  `ODOO_API_KEY`. It can only read: the client refuses every method that is
  not on a short list of reading methods, and a read-only API key is enough.
  Vendors come out as `partner-<id>`, and no person's name is read. Against a
  stand-in for the API that serves a generated company, it recovers that
  company's demand, purchase orders and stock levels; against Odoo 20's demo
  database, what it extracted matched what Odoo reports, item by item.
- `connectors/odoo/replenishlab_shadow/` is an add-on that shows the
  server's recommendation beside Odoo's own "To Order" quantity on the
  Replenishment screen, with flags and the explanation, and sends approved
  purchase order quantities to the decision log. It writes only its own
  columns: it never creates, changes or confirms a purchase order and never
  changes a reordering rule. If the server cannot be reached, the column
  shows Odoo's own quantity with a flag. All of this was run in Odoo 20.0 on
  a demo database, not yet on a real company's. See its own README.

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
pip install -e ".[dev,train,serve]"
python scripts/check.py
```

The check script runs the formatter, the linter, the type checker and the
tests. `--fix` lets the formatter rewrite files first; `--all-pythons` also
runs the tests on Python 3.12, 3.13 and 3.14 (needs [uv](https://docs.astral.sh/uv/));
`--slow` adds the eight largest benchmark instances, which take about ten
minutes. Without the `train` extra the tests of the learned policies are
skipped. On Windows, `pip` installs a PyTorch build for the processor only;
to train on a graphics card, install a CUDA build from the PyTorch index.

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

Apache License 2.0; the text is in [LICENSE](LICENSE). The Odoo add-on is
under the same licence and carries its own copy, since an add-on is often
installed as its folder alone. Odoo's list of licences has no entry for
Apache-2.0, so the add-on's manifest declares "Other OSI approved licence".
