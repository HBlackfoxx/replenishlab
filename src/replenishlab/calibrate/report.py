"""The calibration report: Markdown for a person, JSON for a machine (FR-CLI-03)."""

from __future__ import annotations

import datetime as dt
import json
import math
from pathlib import Path

import numpy as np

from replenishlab.calibrate.calibration import CalibratedItem, Calibration
from replenishlab.calibrate.store import save_profiles
from replenishlab.calibrate.twin import Comparison, TwinReport
from replenishlab.render import write_page
from replenishlab.schema.quality import MAX_CENSORED_SHARE
from replenishlab.sim import DEMAND_CLASSES

MARKDOWN_FILE = "calibration_report.md"
JSON_FILE = "calibration_report.json"
PROFILES_FILE = "profiles.json"

_MAX_ROWS = 20
_MAX_ITEMS = 200

_FLAG_MEANING = {
    "censoring_uninformative": "the stock this item ever had was too low to show the demand "
    "level that matters; its fit rests on the assumed shape of demand",
    "level_at_upper_bound": "the stockout correction hit its limit; treat the demand as unknown",
    "no_stockout_information": "no stockout flag and no snapshot: demand probably underestimated",
    "large_orders": "a few days sold far more than ordinary demand explains: kept apart as "
    "occasional large orders, drawn from the recorded ones",
    "no_uncensored_day": "every day of history was a stockout day",
    "fractional_units_on_grid": "sold by weight or volume: fitted on a fine grid of quantities",
    "unit_cost_assumed": "unit cost missing or zero: the dataset median was used",
    "shortage_cost_from_service_level": "no margin could be computed: shortage cost taken "
    "from the target service level",
    "lead_time_from_pool_only": "no receipt of its own: lead time taken from its supplier "
    "or the dataset",
}


def _cell(value: object) -> str:
    return str(value).replace("|", "\\|").replace("\n", " ")


def _table(header: list[str], rows: list[list[object]]) -> list[str]:
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    lines.extend("| " + " | ".join(_cell(value) for value in row) + " |" for row in rows)
    return lines


def _number(value: float | None, digits: int = 2) -> str:
    if value is None or math.isnan(value):
        return ""
    if math.isinf(value):
        return "no sale"
    return f"{value:,.{digits}f}"


def _percent(value: float | None, digits: int = 0) -> str:
    return "" if value is None or math.isnan(value) else f"{value:.{digits}%}"


def _range(check: Comparison | None, percent: bool = False) -> list[str]:
    """Recorded value and simulated range, as two cells."""
    if check is None:
        return ["", ""]
    show = _percent if percent else _number
    digits = 1 if percent else 2
    mark = "" if check.passed else " (outside)"
    return [
        show(check.recorded, digits) + mark,
        f"{show(check.low, digits)} to {show(check.high, digits)}",
    ]


def _item_name(item: CalibratedItem) -> str:
    if item.location_id == "MAIN":
        return item.item_id
    return f"{item.item_id} @ {item.location_id}"


def render_markdown(calibration: Calibration, twin: TwinReport) -> str:
    series = calibration.series
    items = calibration.items
    shortage = calibration.config.costs.shortage
    lines = [
        f"# Calibration report: {calibration.dataset_name}",
        "",
        f"- Produced by: {calibration.provenance.describe()}",
        f"- Date: {dt.datetime.now(tz=dt.UTC).date().isoformat()}",
        f"- History: {series.first_day.isoformat()} to {series.last_day.isoformat()} "
        f"({series.n_days} days), {len(items)} items calibrated",
        f"- Unmet demand: {'lost' if calibration.lost_sales else 'waits (backlog)'}",
        "",
        f"**{twin.status_line()}**",
        "",
    ]
    lines.extend(f"> {note}" for note in calibration.notes)
    lines.extend(f"> {note}" for note in twin.notes)
    lines.append("")

    # ---------------------------------------------------------------- demand
    lines.extend(
        [
            "## 1. Demand",
            "",
            "Items are grouped by how they sell. **ADI** (average demand interval) is the "
            "number of days per day with a sale; **CV²** is the squared coefficient of "
            "variation of the sizes of those sales. Smooth: sells most days, steady sizes. "
            "Erratic: most days, volatile sizes. Intermittent: some days, steady sizes. "
            "Lumpy: some days, volatile sizes.",
            "",
            "A **stockout day** ended with nothing on hand: its sales are only a lower bound "
            'on demand, and the fit treats it that way. "Sales per day" is what was '
            'recorded; "demand per day" is what the fitted model says.',
            "",
        ]
    )
    rows: list[list[object]] = []
    for name in DEMAND_CLASSES:
        group = [item for item in items if item.demand.demand_class == name]
        if not group:
            continue
        sales = sum(item.demand.naive_mean for item in group)
        fitted = sum(item.demand.fitted_mean for item in group)
        rows.append(
            [
                name,
                len(group),
                sum(item.demand.family == "hurdle" for item in group),
                _percent(float(np.median([item.demand.censored_share for item in group])), 1),
                _number(sales),
                _number(fitted),
                _percent(fitted / sales - 1.0, 1) if sales > 0 else "",
            ]
        )
    lines.extend(
        _table(
            [
                "Class",
                "Items",
                "Fitted as hurdle",
                "Median stockout days",
                "Sales per day",
                "Demand per day",
                "Correction",
            ],
            rows,
        )
    )
    lines.append("")
    lines.append(
        "A hurdle model describes whether a sale occurs and then how large it is; the other "
        "items are fitted with a count distribution (negative binomial, or Poisson when the "
        "sales vary no more than a Poisson count does)."
    )
    lines.append("")

    flagged: dict[str, list[CalibratedItem]] = {}
    for item in items:
        for flag in item.flags:
            flagged.setdefault(flag, []).append(item)
    if flagged:
        lines.extend(["### Items to read with care", ""])
        lines.extend(
            _table(
                ["Flag", "Items", "Meaning", "First items"],
                [
                    [
                        flag,
                        len(group),
                        _FLAG_MEANING.get(flag, ""),
                        ", ".join(_item_name(item) for item in group[:5]),
                    ]
                    for flag, group in sorted(flagged.items(), key=lambda entry: -len(entry[1]))
                ],
            )
        )
        lines.append("")
    sensitive = [item for item in items if item.stock_level_shift is not None]
    if sensitive:
        sensitive.sort(key=lambda item: -abs(item.stock_level_shift or 0.0))
        lines.extend(
            [
                "### Tail sensitivity",
                "",
                f"For the {len(sensitive)} item(s) with more than "
                f"{MAX_CENSORED_SHARE:.0%} stockout days or an uninformative history, the fit "
                "was repeated with twice the variance beyond Poisson. The last column shows how "
                "far the reference stock level (mean demand over lead time plus review period, "
                "plus safety stock) moves. A large move means the answer rests on an "
                "assumption, not on data.",
                "",
            ]
        )
        lines.extend(
            _table(
                [
                    "Item",
                    "Class",
                    "Stockout days",
                    "Largest demand the stock could show",
                    "Daily demand to cover",
                    "Stock level moves by",
                ],
                [
                    [
                        _item_name(item),
                        item.demand.demand_class,
                        _percent(item.demand.censored_share, 1),
                        _number(item.max_observable, 0),
                        _number(item.target_quantile, 0),
                        _percent(item.stock_level_shift, 0),
                    ]
                    for item in sensitive[:_MAX_ROWS]
                ],
            )
        )
        if len(sensitive) > _MAX_ROWS:
            lines.append(f"\n{len(sensitive) - _MAX_ROWS} more in the JSON report.")
        lines.append("")

    # ---------------------------------------------------------------- lead times
    lead = calibration.lead_times
    own = np.asarray([item.lead_time.own_weight for item in items])
    lines.extend(
        [
            "## 2. Lead times",
            "",
            "The lead time of an order line is the number of days from order to receipt. "
            "Each item keeps the distribution that was observed; an item with n receipts "
            "trusts its own with weight n / (n + 8) and takes the rest from its supplier, "
            'or from the whole dataset. Order lines still open count as "longer than the '
            'days waited so far".',
            "",
            f"- Receipts: {lead.receipts:,}; open order lines: {lead.open_orders:,}; "
            f"mean lead time: {_number(lead.mean_days, 1) or 'unknown'} days",
            f"- Items relying mostly on their own receipts (weight above one half): "
            f"{int((own > 0.5).sum())} of {len(items)}; "
            f"with no receipt of their own: {int((own == 0).sum())}",
        ]
    )
    if lead.capped:
        lines.append(f"- Outlying lead times capped (config): {lead.capped}")
    if lead.promised_lines:
        lines.append(
            f"- Against the promised date ({lead.promised_lines:,} lines): "
            f"{_percent(lead.late_share)} arrived late"
            + (
                f", by {_number(lead.mean_days_late, 1)} days on average"
                if lead.mean_days_late is not None
                else ""
            )
        )
    if lead.partial_share > 0:
        lines.append(
            f"- Lines received short of the quantity ordered: {_percent(lead.partial_share, 1)}"
            + (
                " (simulated as random yield)"
                if calibration.config.calibration.simulate_yield
                else " (not simulated; set calibration.simulate_yield to include it)"
            )
        )
    lines.append("")
    if lead.suppliers:
        lines.extend(
            _table(
                ["Supplier", "Receipts", "Open lines", "Mean lead time (days)", "Late"],
                [
                    [
                        supplier.supplier_id,
                        supplier.receipts,
                        supplier.open_orders,
                        _number(supplier.mean_days, 1),
                        _percent(supplier.late_share),
                    ]
                    for supplier in lead.suppliers[:_MAX_ROWS]
                ],
            )
        )
        lines.append("")

    # ---------------------------------------------------------------- costs
    method = {
        "margin": "the margin lost on a sale that did not happen",
        "service_level": f"the cost under which a {shortage.target_service_level:.0%} service "
        "level would be the cheapest choice",
        "explicit": "the number given in the config",
    }[shortage.method]
    lines.extend(
        [
            "## 3. Costs",
            "",
            f"- Holding cost: unit cost × {calibration.config.costs.holding_rate_per_year:.0%} "
            "per year, charged per unit per day in stock",
            f"- Shortage cost: {method}, charged "
            + ("once per unit lost" if calibration.lost_sales else "per unit per day of waiting"),
            f"- Fixed cost per order line: {calibration.config.costs.fixed_order_cost:g}",
            "",
            "These are the least certain inputs of all. Compare policies under several "
            "values before acting on a result.",
            "",
        ]
    )

    # ---------------------------------------------------------------- twin
    lines.extend(["## 4. Twin validation", ""])
    lines.append(
        "The *twin* is the simulator set up with these items. Level 1 replays the recorded "
        "receipts and sales and compares the resulting stock with the recorded stock. Level 2 "
        "simulates the stated ordering policy many times on the fitted models and asks whether "
        "the recorded history looks like one of those runs."
    )
    lines.append("")
    if twin.dynamics is not None:
        check = twin.dynamics
        lines.extend(
            [
                f"### Level 1, dynamics: {'passed' if check.passed else 'failed'}",
                "",
                check.message,
                "",
            ]
        )
        worst = check.worst(_MAX_ROWS)
        if worst:
            lines.extend(
                _table(
                    [
                        "Item",
                        "Days compared",
                        "Days that agree",
                        "Days with an unrecorded change",
                        "Net unrecorded units",
                    ],
                    [
                        [
                            item.item_id,
                            item.days_compared,
                            _percent(item.agreement),
                            item.unexplained_days,
                            _number(item.unexplained_net, 0),
                        ]
                        for item in worst
                    ],
                )
            )
            lines.append("")
    if twin.policy is not None:
        policy = twin.policy
        lines.extend(
            [
                f"### Level 2, policy: {'passed' if policy.passed else 'failed'}",
                "",
                policy.message,
                "",
                f"Each item was simulated {policy.n_scenarios} times. A figure passes when the "
                "recorded value lies inside the central 90% of the simulated ones, or within "
                "2 points (10% for stock) of their median. Stockout days are the share of days "
                "that ended with nothing on hand.",
                "",
            ]
        )
        if policy.items_without_rule or policy.items_too_short:
            lines.append(
                f"Not checked: {policy.items_without_rule} item(s) without a stated rule, "
                f"{policy.items_too_short} with too short a history."
            )
            lines.append("")
        failing = [item for item in policy.items if not item.passed]
        if failing:
            lines.extend(
                _table(
                    [
                        "Item",
                        "Stockout days",
                        "simulated",
                        "Average stock",
                        "simulated",
                        "Orders per month",
                        "simulated",
                    ],
                    [
                        [
                            item.item_id,
                            *_range(item.stockout_days, percent=True),
                            *_range(item.average_stock),
                            *_range(item.orders_per_month),
                        ]
                        for item in failing[:_MAX_ROWS]
                    ],
                )
            )
            if len(failing) > _MAX_ROWS:
                lines.append(f"\n{len(failing) - _MAX_ROWS} more in the JSON report.")
            lines.append("")
        if any(item.fill_rate_estimated for item in policy.items):
            lines.append(
                "Fill rates of the recorded history are estimates wherever an item had "
                "stockout days: the demand of those days is not on record."
            )
            lines.append("")

    # ---------------------------------------------------------------- items
    lines.extend(["## 5. Items", ""])
    lines.extend(
        _table(
            [
                "Item",
                "Class",
                "ADI",
                "CV²",
                "Stockout days",
                "Sales per day",
                "Demand per day",
                "Lead time (days)",
                "Own weight",
                "Flags",
            ],
            [
                [
                    _item_name(item),
                    item.demand.demand_class,
                    _number(item.demand.adi),
                    _number(item.demand.cv2),
                    _percent(item.demand.censored_share, 1),
                    _number(item.demand.naive_mean),
                    _number(item.demand.fitted_mean),
                    _number(item.profile.lead_time_mean, 1),
                    _percent(item.lead_time.own_weight),
                    ", ".join(item.flags),
                ]
                for item in items[:_MAX_ITEMS]
            ],
        )
    )
    if len(items) > _MAX_ITEMS:
        lines.append(f"\n{len(items) - _MAX_ITEMS} more items in the JSON report.")
    lines.append("")
    return "\n".join(lines)


def _clean(value: object) -> object:
    """Replace the numbers JSON cannot hold (infinity, not-a-number) by null."""
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, dict):
        return {key: _clean(entry) for key, entry in value.items()}
    if isinstance(value, (list, tuple)):
        return [_clean(entry) for entry in value]
    return value


def as_dict(calibration: Calibration, twin: TwinReport) -> dict[str, object]:
    series = calibration.series
    return {
        "dataset": calibration.dataset_name,
        "provenance": calibration.provenance.as_dict(),
        "config": calibration.config.model_dump(mode="json"),
        "history": {
            "first_day": series.first_day.isoformat(),
            "last_day": series.last_day.isoformat(),
            "days": series.n_days,
        },
        "notes": list(calibration.notes),
        "classes": calibration.class_counts(),
        "lead_times": calibration.lead_times.as_dict(),
        "twin": twin.as_dict(),
        "items": [item.as_dict() for item in calibration.items],
    }


def render_json(calibration: Calibration, twin: TwinReport) -> str:
    return json.dumps(_clean(as_dict(calibration, twin)), indent=1) + "\n"


def write_calibration(calibration: Calibration, twin: TwinReport, out_dir: Path) -> list[Path]:
    """Write the report (Markdown and JSON) and the item profiles; return the three paths.

    The report is also written beside them as an HTML page.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    markdown_path, json_path = out_dir / MARKDOWN_FILE, out_dir / JSON_FILE
    profiles_path = out_dir / PROFILES_FILE
    markdown = render_markdown(calibration, twin)
    markdown_path.write_text(markdown, encoding="utf-8", newline="\n")
    write_page(markdown, markdown_path)
    json_path.write_text(render_json(calibration, twin), encoding="utf-8", newline="\n")
    save_profiles(profiles_path, calibration.profiles, dataset=calibration.dataset_name)
    return [markdown_path, json_path, profiles_path]
