"""The evaluation report: Markdown for a person, JSON for a machine (FR-EVA-05, FR-EVA-07).

Evaluation protocol, sections 5 and 6. Ten sections, always in this order,
whatever the result: header, data quality and twin validation, headline, by
demand class, win/tie/loss, where classical policies win, stress, sensitivity
to costs, budgets, limits. The wording of a comparison follows the protocol:
a policy **beats** another only when the confidence interval of their
difference excludes zero; otherwise the two are **indistinguishable**.
"""

from __future__ import annotations

import datetime as dt
import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt
import pandas as pd

from replenishlab.evaluate.harness import paired_bootstrap
from replenishlab.evaluate.statistics import (
    Estimate,
    bootstrap_mean,
    bootstrap_ratio,
    interquartile_mean,
    stratified_bootstrap_iqm,
)
from replenishlab.evaluate.stress import SHOCKS
from replenishlab.evaluate.study import Study
from replenishlab.provenance import current_provenance
from replenishlab.render import write_page
from replenishlab.sim import DEMAND_CLASSES

FloatArray = npt.NDArray[np.float64]

MARKDOWN_FILE = "evaluation_report.md"
JSON_FILE = "evaluation_report.json"

COST_FACTORS = (0.5, 1.0, 2.0)
MIN_TRAINING_RUNS = 5
_MAX_ROWS = 20

EXOGENEITY = (
    "Demand and lead times are assumed to be the same whatever the ordering policy. This is "
    "false when stockouts drive customers away or when larger orders slow a supplier down."
)


@dataclass
class ReportContext:
    """What a report says beyond the study's own figures.

    The one-command backtest fills it from the data-quality report, the
    calibration and twin validation, and the replay of recorded history.
    """

    source: str = "a list of item profiles"
    quality: list[str] = field(default_factory=list)
    twin: str | None = None
    twin_messages: list[str] = field(default_factory=list)
    history: pd.DataFrame | None = None
    periods: pd.DataFrame | None = None
    spread: dict[str, Any] | None = None
    refit_days: int = 0
    explanations: list[str] = field(default_factory=list)
    explanations_note: str = ""
    training: list[dict[str, Any]] = field(default_factory=list)
    limits: list[str] = field(default_factory=list)


# --------------------------------------------------------------------------------------
# Figures
# --------------------------------------------------------------------------------------


def _total(study: Study, values: FloatArray, seed: int = 0) -> Estimate:
    """Sum over items per scenario, mean over scenarios, with its interval."""
    return bootstrap_mean(values.sum(axis=0), n_resamples=study.config.resamples, seed=seed)


def verdict(name: str, other: str, difference: Estimate) -> str:
    """The protocol's wording for ``name`` minus ``other`` in cost."""
    if difference.high < 0:
        return f"{name} beats {other}"
    if difference.low > 0:
        return f"{other} beats {name}"
    return f"{name} and {other} are indistinguishable"


def _median_of_item_means(values: FloatArray) -> float | None:
    """Median over items of each item's mean over the scenarios where the figure exists."""
    known = np.isfinite(values)
    count = known.sum(axis=1)
    if not count.any():
        return None
    total = np.where(known, values, 0.0).sum(axis=1)
    return float(np.median(total[count > 0] / count[count > 0]))


def headline(study: Study, rows: npt.NDArray[np.bool_] | None = None) -> list[dict[str, Any]]:
    """One row per policy over all items, or over the items marked in ``rows``."""
    chosen = np.ones(study.n_items, dtype=np.bool_) if rows is None else rows
    focus_cost = study.outcomes[study.focus].cost[chosen]
    reference = study.outcomes["newsvendor"].cost[chosen].mean(axis=1).sum()
    bound = study.bound[chosen].mean(axis=1).sum()
    table = []
    for name, outcome in study.outcomes.items():
        metrics = {key: values[chosen] for key, values in outcome.metrics.items()}
        cost = _total(study, metrics["cost"])
        difference = _total(study, metrics["cost"] - focus_cost)
        room = reference - bound
        table.append(
            {
                "policy": name,
                "label": outcome.label,
                "kind": outcome.kind,
                "cost_per_day": cost.as_dict(),
                "difference_to_focus": difference.as_dict(),
                "normalized_cost": float(metrics["normalized_cost"].mean()),
                "holding_cost": float(metrics["holding_cost"].mean(axis=1).sum()),
                "shortage_cost": float(metrics["shortage_cost"].mean(axis=1).sum()),
                "ordering_cost": float(metrics["ordering_cost"].mean(axis=1).sum()),
                "fill_rate": bootstrap_ratio(
                    metrics["sales"].sum(axis=0),
                    metrics["demand"].sum(axis=0),
                    n_resamples=study.config.resamples,
                ).as_dict(),
                "cycle_service_level": float(metrics["cycle_service_level"].mean()),
                "stockout_days": float(metrics["stockout_days"].mean()),
                "days_of_cover": float(np.median(metrics["days_of_cover"].mean(axis=1))),
                "turnover": _median_of_item_means(metrics["turnover"]),
                "orders_per_month": float(metrics["orders_per_month"].mean(axis=1).sum()),
                "order_variability": _median_of_item_means(metrics["order_variability"]),
                "constraint_adjustment": float(metrics["adjustment"].mean()),
                "constraint_violations": int(metrics["violations"].sum()),
                "score": 100.0 * (reference - cost.value) / room if room > 1e-12 else None,
            }
        )
    return table


def by_class(study: Study) -> dict[str, list[dict[str, Any]]]:
    classes = np.asarray(study.classes, dtype=object)
    return {
        name: headline(study, classes == name)
        for name in DEMAND_CLASSES
        if bool((classes == name).any())
    }


def win_tie_loss(study: Study) -> list[dict[str, Any]]:
    """The focus policy against each other policy, item by item.

    An item is a win when the whole confidence interval of "focus minus other"
    is below zero, a loss when it is above, a tie when it contains zero.
    """
    focus = study.outcomes[study.focus]
    classes = np.asarray(study.classes, dtype=object)
    table = []
    for name, other in study.outcomes.items():
        if name == study.focus:
            continue
        difference = focus.cost - other.cost
        low, high = paired_bootstrap(difference, n_resamples=study.config.resamples)
        label = np.where(high < 0, "win", np.where(low > 0, "loss", "tie"))

        def counts(rows: npt.NDArray[np.bool_], label: npt.NDArray[Any] = label) -> dict[str, int]:
            return {kind: int((label[rows] == kind).sum()) for kind in ("win", "tie", "loss")}

        overall = _total(study, difference)
        table.append(
            {
                "policy": name,
                "label": other.label,
                "items": counts(np.ones(study.n_items, dtype=np.bool_)),
                "by_class": {
                    kind: counts(classes == kind)
                    for kind in DEMAND_CLASSES
                    if bool((classes == kind).any())
                },
                "difference": overall.as_dict(),
                "relative_difference": overall.value / float(other.cost.mean(axis=1).sum())
                if float(other.cost.mean(axis=1).sum()) > 0
                else None,
                "verdict": verdict(focus.label, other.label, overall),
            }
        )
    return table


def classical_wins(study: Study) -> dict[str, Any] | None:
    """Where the best classical policy of an item beats the learned one (E6).

    None when no learned policy was evaluated. The best classical policy is
    picked per item on the test scenarios themselves, which favours the
    classical side: an item is listed only when the interval of the paired
    difference excludes zero.
    """
    if "learned" not in study.outcomes:
        return None
    names = study.classical()
    learned = study.outcomes["learned"].cost
    costs = np.stack([study.outcomes[name].cost for name in names])
    best = costs.mean(axis=2).argmin(axis=0)
    best_cost = costs[best, np.arange(study.n_items)]
    difference = learned - best_cost
    low, _ = paired_bootstrap(difference, n_resamples=study.config.resamples)
    lost = low > 0
    gap = difference.mean(axis=1)
    relative = gap / np.maximum(best_cost.mean(axis=1), 1e-12)
    profiles = study.profiles
    constrained = np.asarray(
        [p.fixed_order_cost > 0 or p.moq > 0 for p in profiles], dtype=np.bool_
    )
    lost_sales = np.asarray([p.shortage_mode == "lost_sales" for p in profiles], dtype=np.bool_)
    outside = (
        study.outside_range
        if study.outside_range is not None
        else np.zeros(study.n_items, dtype=np.bool_)
    )
    classes = np.asarray(study.classes, dtype=object)

    def share(rows: npt.NDArray[np.bool_]) -> dict[str, Any]:
        return {"items": int(rows.sum()), "lost": int((lost & rows).sum())}

    order = np.argsort(-gap)
    listed = [int(item) for item in order if lost[item]]
    return {
        "items": study.n_items,
        "lost": int(lost.sum()),
        "cost_of_losses": float(gap[lost].sum()),
        "conditions": {
            **{f"class: {kind}": share(classes == kind) for kind in DEMAND_CLASSES},
            "unmet demand lost": share(lost_sales),
            "unmet demand waits": share(~lost_sales),
            "fixed order cost or minimum order quantity": share(constrained),
            "outside the training range (served by the classical fallback)": share(outside),
        },
        "worst": [
            {
                "item_id": profiles[item].item_id,
                "class": study.classes[item],
                "best_classical": study.outcomes[names[int(best[item])]].label,
                "learned_cost": float(learned[item].mean()),
                "classical_cost": float(best_cost[item].mean()),
                "gap": float(gap[item]),
                "relative_gap": float(relative[item]),
                "lead_time_days": profiles[item].lead_time_mean,
            }
            for item in listed
        ],
    }


def stress_table(study: Study) -> list[dict[str, Any]]:
    table = []
    for shock in SHOCKS:
        if not all(shock.id in outcome.stress for outcome in study.outcomes.values()):
            continue
        costs = {
            name: float(outcome.stress[shock.id].sum()) for name, outcome in study.outcomes.items()
        }
        base = {
            name: float(outcome.cost.mean(axis=1).sum()) for name, outcome in study.outcomes.items()
        }
        table.append(
            {
                "id": shock.id,
                "title": shock.title,
                "cost_per_day": costs,
                "change": {
                    name: costs[name] / base[name] - 1.0 if base[name] > 0 else None
                    for name in costs
                },
                "cheapest": min(costs.items(), key=lambda entry: entry[1])[0],
            }
        )
    return table


def sensitivity(study: Study) -> list[dict[str, Any]]:
    """Total cost of each policy when holding and shortage costs are scaled.

    The policies keep the parameters they were tuned or trained with for the
    stated costs; only the bill is recomputed. A ranking that changes here
    rests on the cost assumptions.
    """
    table = []
    for holding in COST_FACTORS:
        for shortage in COST_FACTORS:
            costs = {
                name: float(
                    (
                        holding * outcome.metrics["holding_cost"]
                        + shortage * outcome.metrics["shortage_cost"]
                        + outcome.metrics["ordering_cost"]
                    )
                    .mean(axis=1)
                    .sum()
                )
                for name, outcome in study.outcomes.items()
            }
            cheapest = min(costs.items(), key=lambda entry: entry[1])[0]
            table.append(
                {
                    "holding_factor": holding,
                    "shortage_factor": shortage,
                    "cost_per_day": costs,
                    "cheapest": cheapest,
                    "focus_above_cheapest": costs[study.focus] / costs[cheapest] - 1.0
                    if costs[cheapest] > 0
                    else None,
                }
            )
    return table


def training_runs(study: Study) -> dict[str, Any] | None:
    """The learned method across its training runs (E5): totals, and the interquartile mean
    of the cost relative to the newsvendor rule, per item and run."""
    if not study.runs:
        return None
    reference = np.maximum(study.outcomes["newsvendor"].cost.mean(axis=1), 1e-12)
    scores = np.stack([run.mean(axis=1) / reference for run in study.runs])
    estimate = (
        stratified_bootstrap_iqm(scores, n_resamples=min(study.config.resamples, 500))
        if len(study.runs) > 1
        else Estimate(interquartile_mean(scores), math.nan, math.nan)
    )
    return {
        "runs": len(study.runs),
        "enough": len(study.runs) >= MIN_TRAINING_RUNS,
        "cost_per_day": [float(run.mean(axis=1).sum()) for run in study.runs],
        "relative_cost_iqm": estimate.as_dict(),
    }


# --------------------------------------------------------------------------------------
# Rendering
# --------------------------------------------------------------------------------------


def periods_table(frame: pd.DataFrame, kind: str = "held out") -> dict[str, Any] | None:
    """Several held-out periods side by side (FR-EVA-10).

    Per period: its days, the cheapest rule, and recorded cost over the cost
    the fitted models predicted (median over the rules, the company's own
    left out as in ``history_gap``). Per rule: its cost per day in each
    period, the total, and its worst distance above the cheapest rule of a
    period. A rule that was not replayed on every period (a learned policy)
    has no total. None when no period has rows of this kind.
    """
    rows = frame[frame["demand"] == kind]
    if rows.empty:
        return None
    ends = sorted(str(end) for end in rows["period_end"].unique())
    cost: dict[str, dict[str, float]] = {}
    labels: dict[str, str] = {}
    described = []
    for end in ends:
        part = rows[rows["period_end"] == end]
        records = part.to_dict("records")
        for row in records:
            cost.setdefault(str(row["policy"]), {})[end] = float(row["cost_per_day"])
            labels[str(row["policy"])] = str(row["label"])
        judged = part[(part["policy"] != "company") & (part["simulated_cost_per_day"] > 0)]
        cheapest = min(records, key=lambda row: float(row["cost_per_day"]))
        described.append(
            {
                "end": end,
                "fitted_until": str(part["fitted_until"].iloc[0]),
                "items": int(part["calibrated_items"].iloc[0]),
                "cheapest": str(cheapest["label"]),
                "recorded_over_predicted": None
                if judged.empty
                else float((judged["cost_per_day"] / judged["simulated_cost_per_day"]).median()),
            }
        )
    lowest = {end: min(costs[end] for costs in cost.values() if end in costs) for end in ends}
    rules = []
    for policy, costs in cost.items():
        everywhere = all(end in costs for end in ends)
        rules.append(
            {
                "policy": policy,
                "label": labels[policy],
                "cost_per_day": [costs.get(end) for end in ends],
                "total": sum(costs.values()) if everywhere else None,
                "worst_distance": max(costs[end] / lowest[end] - 1.0 for end in ends)
                if everywhere
                else None,
            }
        )
    return {"kind": kind, "periods": described, "rules": rules}


def _periods_lines(table: dict[str, Any]) -> list[str]:
    spans = []
    for period in table["periods"]:
        first = dt.date.fromisoformat(period["fitted_until"]) + dt.timedelta(days=1)
        spans.append(f"{first.isoformat()} to {period['end']}")
    best = min(
        (rule["total"] for rule in table["rules"] if rule["total"] is not None), default=None
    )
    rows = []
    for rule in table["rules"]:
        total = rule["total"]
        rows.append(
            [
                rule["label"],
                *("-" if cost is None else _money(cost) for cost in rule["cost_per_day"]),
                "-"
                if total is None
                else ("**" + _money(total) + "**" if total == best else _money(total)),
                "-" if rule["worst_distance"] is None else _percent(rule["worst_distance"]),
            ]
        )
    lines = _table(["Policy", *spans, "All periods", "Worst distance to the cheapest"], rows)
    gaps = [period["recorded_over_predicted"] for period in table["periods"]]
    lines.extend(
        [
            "",
            "Cheapest rule of each period: "
            + "; ".join(period["cheapest"] for period in table["periods"])
            + ". Recorded cost over what the fitted models predicted for the same days (median "
            "over the rules): "
            + ", ".join("-" if gap is None else f"{gap:.2f}" for gap in gaps)
            + ". Items: "
            + ", ".join(str(period["items"]) for period in table["periods"])
            + ".",
            "",
        ]
    )
    return lines


def _cell(value: object) -> str:
    return str(value).replace("|", "\\|").replace("\n", " ")


def _table(header: list[str], rows: list[list[object]]) -> list[str]:
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    lines.extend("| " + " | ".join(_cell(value) for value in row) + " |" for row in rows)
    return lines


def _money(value: float | None) -> str:
    return "" if value is None or not math.isfinite(value) else f"{value:,.2f}"


def _percent(value: float | None, digits: int = 1, signed: bool = False) -> str:
    if value is None or not math.isfinite(value):
        return ""
    return f"{value:+.{digits}%}" if signed else f"{value:.{digits}%}"


def _interval(estimate: dict[str, float], percent: bool = False) -> str:
    if percent:
        return f"{estimate['value']:.1%} ({estimate['low']:.1%} to {estimate['high']:.1%})"
    return f"{_money(estimate['value'])} ({_money(estimate['low'])} to {_money(estimate['high'])})"


def _headline_rows(table: list[dict[str, Any]], focus: str) -> list[list[object]]:
    rows = []
    for row in sorted(table, key=lambda entry: entry["cost_per_day"]["value"]):
        difference = row["difference_to_focus"]
        against = (
            "(reference)"
            if row["policy"] == focus
            else f"{difference['value']:+,.2f} ({difference['low']:+,.2f} to "
            f"{difference['high']:+,.2f})"
        )
        rows.append(
            [
                row["label"],
                _interval(row["cost_per_day"]),
                against,
                _interval(row["fill_rate"], percent=True),
                _percent(row["cycle_service_level"]),
                f"{row['days_of_cover']:.1f}",
                f"{row['orders_per_month']:,.0f}",
                "" if row["score"] is None else str(round(row["score"])),
            ]
        )
    return rows


_HEADLINE_HEADER = [
    "Policy",
    "Cost per day (95% interval)",
    "Difference to the reference policy",
    "Fill rate",
    "Cycle service level",
    "Median days of cover",
    "Orders per month",
    "Score",
]


def _second(entry: tuple[str, float]) -> float:
    return entry[1]


def _stress_cells(
    names: list[str], costs: dict[str, float], change: dict[str, float | None], cheapest: str
) -> list[str]:
    cells = []
    for name in names:
        cell = f"{costs[name]:,.0f}"
        if name in change:
            cell += f" ({_percent(change[name], 0, signed=True)})"
        cells.append(f"**{cell}**" if name == cheapest else cell)
    return cells


def _cheapest_cell(study: Study, cell: dict[str, Any]) -> str:
    above = _percent(cell["focus_above_cheapest"], signed=True)
    return f"{study.outcomes[cell['cheapest']].label} ({above})"


def as_dict(study: Study, context: ReportContext) -> dict[str, Any]:
    """Every number of the report. Timings are kept apart, under ``timing``: they are the
    only part that changes when a run is repeated with the same seed."""
    return {
        "name": study.config.name,
        "source": context.source,
        "config": study.config.model_dump(mode="json"),
        "provenance": current_provenance().as_dict(),
        "items": study.n_items,
        "classes": {
            name: int(sum(kind == name for kind in study.classes)) for name in DEMAND_CLASSES
        },
        "focus": study.focus,
        "data_quality": list(context.quality),
        "twin": context.twin,
        "twin_messages": list(context.twin_messages),
        "headline": headline(study),
        "by_class": by_class(study),
        "win_tie_loss": win_tie_loss(study),
        "classical_wins": classical_wins(study),
        "training_runs": training_runs(study),
        "stress": stress_table(study),
        "sensitivity": sensitivity(study),
        "history": None
        if context.history is None
        else json.loads(context.history.to_json(orient="records")),
        "periods": None
        if context.periods is None
        else [
            table
            for kind in ("held out", "held out, refitted")
            if (table := periods_table(context.periods, kind)) is not None
        ],
        "level_spread": context.spread,
        "explanations": list(context.explanations),
        "budgets": {
            "tuning": {
                name: {
                    "item_days": outcome.tuning_item_days,
                    "evaluations": outcome.tuning_evaluations,
                }
                for name, outcome in study.outcomes.items()
                if outcome.tuning_item_days
            },
            "training": [
                {key: value for key, value in run.items() if key != "seconds"}
                for run in context.training
            ],
            "evaluation_item_days": study.evaluation_item_days,
        },
        "limits": limits(study, context),
        "timing": {
            "evaluation_seconds": study.seconds,
            "tuning_seconds": {
                name: outcome.tuning_seconds
                for name, outcome in study.outcomes.items()
                if outcome.tuning_item_days
            },
            "training_seconds": [run.get("seconds") for run in context.training],
        },
    }


def limits(study: Study, context: ReportContext) -> list[str]:
    """What the result rests on (E7). Always printed, whatever the result."""
    lines = [
        EXOGENEITY,
        "Costs come from scenarios drawn from the fitted demand and lead-time models, not "
        "from reality: they say how the policies compare if the models are right.",
        "The holding rate and the shortage cost are assumptions. Section 8 shows whether "
        "the ranking of the policies survives other values.",
        "No figure here is a saving in the real world. That needs a live comparison, and "
        "simulated gains have been seen to shrink several-fold on real data.",
    ]
    runs = training_runs(study)
    if runs is not None and not runs["enough"]:
        lines.append(
            f"The learned method was trained {runs['runs']} time(s). The protocol asks for "
            f"at least {MIN_TRAINING_RUNS} training runs before a claim about a learned "
            "method is made: with fewer, a result may be one lucky or unlucky run."
        )
    if study.outside_range is not None and study.outside_range.any():
        lines.append(
            f"{int(study.outside_range.sum())} of {study.n_items} items lie outside what the "
            "learned policy was trained on. They were served by the tuned capped base-stock "
            "rule, and count as such in the learned policy's figures."
        )
    lines.extend(context.limits)
    return lines


def render_markdown(study: Study, context: ReportContext) -> str:
    data = as_dict(study, context)
    focus = study.outcomes[study.focus]
    config = study.config
    lines = [
        f"# Evaluation report: {config.name}",
        "",
        "## 1. Header",
        "",
        f"- Items: {study.n_items}, from {context.source}",
        f"- Seed: {config.seed}; test scenarios: {config.scenarios} of {config.horizon_days} "
        f"days per item; tuning scenarios: {config.tune_scenarios} of "
        f"{config.tune_horizon_days} days",
        f"- Produced by: {current_provenance().describe()}",
        f"- Date: {dt.datetime.now(tz=dt.UTC).date().isoformat()}",
        f"- Reference policy for the comparisons: **{focus.label}**",
        "",
        "Every policy faced the same scenarios, which none of them was tuned or trained on. "
        '"A beats B" is written only when the 95% confidence interval of their cost '
        "difference excludes zero; otherwise they are called indistinguishable.",
        "",
        "## 2. Data quality and twin validation",
        "",
    ]
    if context.quality or context.twin:
        lines.extend(f"- {line}" for line in context.quality)
        if context.twin:
            lines.append(f"- **{context.twin}**")
        lines.extend(f"- {message}" for message in context.twin_messages)
    else:
        lines.append(
            "Not applicable: the items did not come from a company's data, so there is no "
            "data-quality report and no twin to validate."
        )
    lines.append("")

    # ---------------------------------------------------------------- headline
    lines.extend(
        [
            "## 3. Headline",
            "",
            "Cost per day is holding cost plus shortage cost plus fixed order cost, summed "
            "over the items. The **fill rate** is the share of demanded units served from "
            "stock; the **cycle service level** is the share of review cycles without any "
            "unserved demand. **Days of cover** is average stock over mean daily demand. The "
            "**score** places a policy between the analytic newsvendor rule (0) and the "
            "perfect-foresight bound (100), the cost of knowing all future demand and lead "
            "times.",
            "",
        ]
    )
    lines.extend(_table(_HEADLINE_HEADER, _headline_rows(data["headline"], study.focus)))
    lines.append("")
    reference_row = next(row for row in data["headline"] if row["policy"] == "newsvendor")
    if reference_row["score"] is None:
        lines.append(
            "No score: the perfect-foresight bound equals the newsvendor rule's cost here."
        )
        lines.append("")
    elif float(study.bound.sum()) == 0.0:
        lines.append(
            "The perfect-foresight bound is zero for these items: with the future known and "
            "a delivery possible every day, stock arrives the day it is sold. The score is "
            "then simply the cost saved against the newsvendor rule, in percent."
        )
        lines.append("")
    violations = sum(row["constraint_violations"] for row in data["headline"])
    lines.append(
        f"Orders that broke a pack size, a minimum or a maximum order quantity: {violations}."
    )
    lines.append("")
    lines.extend(
        _table(
            ["Policy", "Holding", "Shortage", "Fixed order cost", "Mean normalized cost"],
            [
                [
                    row["label"],
                    _money(row["holding_cost"]),
                    _money(row["shortage_cost"]),
                    _money(row["ordering_cost"]),
                    f"{row['normalized_cost']:.3f}",
                ]
                for row in sorted(data["headline"], key=lambda r: r["cost_per_day"]["value"])
            ],
        )
    )
    lines.append("")
    lines.append(
        "The normalized cost divides each item's cost by its holding cost times the standard "
        "deviation of demand over its protection interval, then averages over items, so "
        "that a few expensive items do not hide the rest."
    )
    lines.append("")
    runs = data["training_runs"]
    if runs is not None:
        iqm = runs["relative_cost_iqm"]
        spread = (
            f" (95% interval {iqm['low']:.3f} to {iqm['high']:.3f})"
            if math.isfinite(iqm["low"])
            else ""
        )
        lines.extend(
            [
                f"The learned method was trained {runs['runs']} time(s); its figures above are "
                "the average over those runs. Cost per day of each run: "
                + ", ".join(_money(cost) for cost in runs["cost_per_day"])
                + ". Interquartile mean over runs and items of the cost relative to the "
                f"newsvendor rule: {iqm['value']:.3f}{spread}.",
                "",
            ]
        )
    if context.history is not None and not context.history.empty:
        frame = context.history
        both = bool((frame["demand"] == "filled").any())
        held = bool((frame["demand"] == "held out").any())
        lines.extend(
            [
                "### On the recorded history",
                "",
                "The same policies replayed against the demand and lead times that were "
                "recorded, from the recorded stock, next to what the fitted models give for "
                "the same items, days and starting stock. "
                + (
                    '"Recorded" uses the sales as they are, which favours the company\'s own '
                    'rule: a sale it lost is not in the data. "Filled" gives each stockout '
                    "day the demand the fitted model expects. The two bracket the truth. "
                    if both
                    else "No stockout day is known in this data, so the sales are replayed as "
                    "they are. "
                )
                + "One history is one scenario: no confidence interval. "
                + (
                    '"Held out" is the test that counts: the last days of the history, which '
                    "neither the fitted models nor the tuning had seen. The other rows are "
                    "in-sample, on the days the models were fitted to."
                    if held
                    else "The replay is in-sample: the policies were tuned on models fitted "
                    "to this same history, so it shows whether the simulated costs and "
                    "ranking hold on what happened, not how the policies would do on days "
                    "not yet seen. `backtest --holdout-days N` sets the last N days aside "
                    "for that."
                )
                + (
                    ' "Held out, refitted" is those same days as a company that keeps its '
                    f"figures up to date would live them: every {context.refit_days} days the "
                    "profiles are fitted again on everything known by then and the policies "
                    "tuned again, and the replay goes on from the stock each policy has "
                    "reached. Its simulated column is drawn from the profiles in force on "
                    "each day."
                    if context.refit_days
                    else ""
                )
                + (
                    " The learned policy is represented by its first training run."
                    if len(study.runs) > 1
                    else ""
                ),
                "",
            ]
        )
        lines.extend(
            _table(
                [
                    "Policy",
                    "Demand",
                    "Cost per day",
                    "Simulated, same items and days",
                    "Fill rate",
                    "Average stock (units)",
                ],
                [
                    [
                        row["label"],
                        row["demand"],
                        _money(row["cost_per_day"]),
                        _money(row["simulated_cost_per_day"]),
                        _percent(row["fill_rate"]),
                        f"{row['average_stock']:,.0f}",
                    ]
                    for row in frame.to_dict("records")
                ],
            )
        )
        lines.append("")
    if context.periods is not None and not context.periods.empty:
        lines.extend(
            [
                "### On several held-out periods",
                "",
                "One held-out period is one season, and the cheapest rule of one season is "
                "not always the cheapest of the next. The same test, repeated: the tables cut "
                "at earlier dates, the last days of each cut set aside, the profiles fitted "
                "and the rules tuned on the days before, those days replayed. Cost per day, "
                "summed over the items of each period. A rule to rely on is one that stays "
                "close to the cheapest in every period, which the last column measures."
                + (
                    " The learned policy is replayed on the last period only: its file was "
                    "trained on profiles that have seen the days the earlier periods hold out."
                    if "learned" in study.outcomes
                    else ""
                ),
                "",
            ]
        )
        for kind in ("held out", "held out, refitted"):
            compared = periods_table(context.periods, kind)
            if compared is None:
                continue
            if kind != "held out":
                lines.extend([f"Refitted every {context.refit_days} days:", ""])
            lines.extend(_periods_lines(compared))
    if context.spread is not None:
        strays = context.spread
        lines.extend(
            [
                "### How far demand strays from a fit",
                "",
                f"Fitted on the days up to {strays['fitted_until']} and compared with the "
                f"{strays['days']} days that follow, which no test above holds out: over "
                f"{strays['items']} items, sales stood away from what the profiles expected "
                f"with a spread of **{strays['value']:.1f}** (standard deviation of the "
                f"logarithm of sales over forecast {strays['plain']:.2f}; judged from the "
                f"middle half of the items {strays['robust']:.2f}; median of sales over "
                f"forecast {strays['median_ratio']:.2f}). On the two public sales files "
                "measured so far, a rule or a learned policy that follows recent sales was "
                "the cheapest where this figure was 0.5 to 0.6, and the plain tuned "
                "newsvendor rule where it was 0.2 to 0.3. It is also the `shift.spread` to "
                "train a policy on shifting demand with.",
                "",
            ]
        )

    # ---------------------------------------------------------------- by class
    lines.extend(
        [
            "## 4. By demand class",
            "",
            "Smooth: sells most days, steady sizes. Erratic: most days, volatile sizes. "
            "Intermittent: some days, steady sizes. Lumpy: some days, volatile sizes.",
            "",
        ]
    )
    for name, table in data["by_class"].items():
        lines.extend([f"### {name.capitalize()} ({data['classes'][name]} items)", ""])
        lines.extend(_table(_HEADLINE_HEADER, _headline_rows(table, study.focus)))
        lines.append("")

    # ---------------------------------------------------------------- win / tie / loss
    lines.extend(
        [
            "## 5. Win/tie/loss table",
            "",
            f"**{focus.label}** against each other policy, item by item. Win: cheaper, with "
            "the interval of the difference excluding zero. Loss: dearer, likewise. Tie: the "
            "interval contains zero.",
            "",
        ]
    )
    rows = []
    for entry in data["win_tie_loss"]:
        counts = entry["items"]
        split = "; ".join(
            f"{kind} {c['win']}/{c['tie']}/{c['loss']}" for kind, c in entry["by_class"].items()
        )
        difference = entry["difference"]
        rows.append(
            [
                entry["label"],
                f"{counts['win']} / {counts['tie']} / {counts['loss']}",
                split,
                f"{difference['value']:+,.2f} ({difference['low']:+,.2f} to "
                f"{difference['high']:+,.2f})",
                _percent(entry["relative_difference"], signed=True),
                entry["verdict"],
            ]
        )
    lines.extend(
        _table(
            [
                "Against",
                "Wins / ties / losses (items)",
                "By class",
                "Cost difference per day",
                "Relative",
                "Verdict",
            ],
            rows,
        )
    )
    lines.append("")

    # ---------------------------------------------------------------- classical wins
    lines.extend(["## 6. Where classical wins", ""])
    wins = data["classical_wins"]
    if wins is None:
        lines.append(
            "No learned policy was evaluated, so there is nothing to set against the "
            "classical policies here. Section 5 compares them with each other."
        )
    elif wins["lost"] == 0:
        lines.append(
            f"On none of the {wins['items']} items does the best classical policy beat the "
            "learned one with the interval of the difference excluding zero."
        )
    else:
        lines.extend(
            [
                f"On **{wins['lost']} of {wins['items']} items** the best classical policy of "
                "the item beats the learned policy (interval of the difference excluding "
                f"zero). Together these items cost {_money(wins['cost_of_losses'])} more per "
                "day under the learned policy. The best classical policy was picked per item "
                "on these same scenarios, which favours the classical side.",
                "",
            ]
        )
        lines.extend(
            _table(
                ["Condition", "Items", "Of which classical wins"],
                [
                    [condition, share["items"], share["lost"]]
                    for condition, share in wins["conditions"].items()
                    if share["items"]
                ],
            )
        )
        lines.append("")
        lines.extend(
            _table(
                [
                    "Item",
                    "Class",
                    "Lead time (days)",
                    "Best classical policy",
                    "Its cost",
                    "Learned cost",
                    "Gap",
                ],
                [
                    [
                        row["item_id"],
                        row["class"],
                        f"{row['lead_time_days']:.1f}",
                        row["best_classical"],
                        _money(row["classical_cost"]),
                        _money(row["learned_cost"]),
                        _percent(row["relative_gap"], signed=True),
                    ]
                    for row in wins["worst"][:_MAX_ROWS]
                ],
            )
        )
        if len(wins["worst"]) > _MAX_ROWS:
            lines.append(f"\n{len(wins['worst']) - _MAX_ROWS} more in the JSON report.")
    lines.append("")

    # ---------------------------------------------------------------- stress
    lines.extend(["## 7. Stress results", ""])
    if data["stress"]:
        lines.append(
            "The same test scenarios with a shock applied. The policies keep their "
            "parameters and the forecast they are given does not know about the shock. Each "
            "cell is the policy's cost per day and its change against the row without a "
            "shock; the cheapest policy of each row is in bold."
        )
        lines.append("")
        names = list(study.outcomes)
        base = {row["policy"]: row["cost_per_day"]["value"] for row in data["headline"]}
        stress_rows: list[list[object]] = [
            ["No shock", *_stress_cells(names, base, {}, min(base.items(), key=_second)[0])]
        ]
        stress_rows.extend(
            [
                f"{shock['id']}: {shock['title']}",
                *_stress_cells(names, shock["cost_per_day"], shock["change"], shock["cheapest"]),
            ]
            for shock in data["stress"]
        )
        lines.extend(
            _table(["Shock", *(study.outcomes[name].label for name in names)], stress_rows)
        )
    else:
        lines.append("The stress suite was switched off for this run.")
    lines.append("")

    # ---------------------------------------------------------------- sensitivity
    lines.extend(
        [
            "## 8. Sensitivity to costs",
            "",
            "The bill recomputed with the holding cost and the shortage cost multiplied by "
            "0.5, 1 and 2. The policies are not re-tuned: each cell names the policy that is "
            "cheapest under those costs, and how far the reference policy is above it.",
            "",
        ]
    )
    grid = {(row["holding_factor"], row["shortage_factor"]): row for row in data["sensitivity"]}
    lines.extend(
        _table(
            ["Holding cost", *(f"Shortage cost x {factor:g}" for factor in COST_FACTORS)],
            [
                [
                    f"x {holding:g}",
                    *(_cheapest_cell(study, grid[holding, shortage]) for shortage in COST_FACTORS),
                ]
                for holding in COST_FACTORS
            ],
        )
    )
    lines.append("")

    # ---------------------------------------------------------------- budgets
    lines.extend(
        [
            "## 9. Budgets",
            "",
            "What each side was given: simulated item-days (one item for one day in one "
            "scenario) and wall time.",
            "",
        ]
    )
    rows = [
        [
            outcome.label,
            "tuning",
            f"{outcome.tuning_item_days / 1e6:,.1f} million",
            f"{outcome.tuning_seconds:,.0f} s",
        ]
        for outcome in study.outcomes.values()
        if outcome.tuning_item_days
    ]
    rows.extend(
        [
            f"Learned policy, run {index}",
            "training",
            f"{run.get('item_days', 0) / 1e6:,.1f} million",
            f"{run.get('seconds', 0):,.0f} s",
        ]
        for index, run in enumerate(context.training, start=1)
    )
    rows.append(
        [
            "All policies",
            "this evaluation, tuning apart",
            f"{study.evaluation_item_days / 1e6:,.1f} million",
            f"{study.seconds:,.0f} s",
        ]
    )
    lines.extend(_table(["Policy", "For", "Item-days simulated", "Wall time"], rows))
    lines.append("")

    # ---------------------------------------------------------------- limits
    lines.extend(["## 10. Limits", ""])
    lines.extend(f"- {line}" for line in data["limits"])
    lines.append("")
    if context.explanations:
        lines.extend(
            [
                "## Appendix: what a recommendation looks like",
                "",
                context.explanations_note,
                "",
            ]
        )
        lines.extend(f"- {text}" for text in context.explanations)
        lines.append("")
    return "\n".join(lines)


def _clean(value: object) -> object:
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, dict):
        return {key: _clean(entry) for key, entry in value.items()}
    if isinstance(value, (list, tuple)):
        return [_clean(entry) for entry in value]
    return value


def render_json(study: Study, context: ReportContext) -> str:
    return json.dumps(_clean(as_dict(study, context)), indent=1) + "\n"


def write_report(study: Study, context: ReportContext, out_dir: Path) -> tuple[Path, Path]:
    """Write the report as Markdown and JSON and return their paths; and, beside them,
    the same report as an HTML page."""
    out_dir.mkdir(parents=True, exist_ok=True)
    markdown_path, json_path = out_dir / MARKDOWN_FILE, out_dir / JSON_FILE
    markdown = render_markdown(study, context)
    markdown_path.write_text(markdown, encoding="utf-8", newline="\n")
    write_page(markdown, markdown_path)
    json_path.write_text(render_json(study, context), encoding="utf-8", newline="\n")
    return markdown_path, json_path
