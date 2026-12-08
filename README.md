# ReplenishLab

> Working name. Status: **specification phase** — no implementation yet.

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
