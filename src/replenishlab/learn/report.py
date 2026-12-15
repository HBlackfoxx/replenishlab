"""What a training run writes: the policy file, its history and a short report (FR-CLI-04)."""

from __future__ import annotations

import csv
import datetime as dt
import json
from pathlib import Path

from replenishlab.learn.artifact import save_policy
from replenishlab.learn.trainer import TrainingResult, as_metadata
from replenishlab.provenance import current_provenance
from replenishlab.render import write_page

POLICY_FILE = "policy.pt"
HISTORY_FILE = "training_history.csv"
REPORT_FILE = "training_report.md"
JSON_FILE = "training_report.json"


def render_markdown(result: TrainingResult) -> str:
    config = result.config
    source = (
        f"suite `{config.items.suite}`"
        if config.items.suite
        else f"profiles file `{config.items.profiles}`"
        if config.items.profiles
        else f"a randomized family ({config.items.per_step} new items every "
        f"{config.refresh_every} steps)"
    )
    validation = result.validation
    change = validation["relative_to_newsvendor"] - 1.0
    lines = [
        f"# Training report: {config.name}",
        "",
        f"- Produced by: {current_provenance().describe()}",
        f"- Date: {dt.datetime.now(tz=dt.UTC).date().isoformat()}",
        f"- Items: {source}",
        f"- Action head: `{result.policy.head.name}`"
        + (", with an ordering gate" if result.policy.head.gate else ""),
        f"- Seed: {config.seed}; device: {result.device}; precision: {config.precision}",
        f"- {config.steps} steps in {result.seconds:.0f} s; "
        f"{result.item_days / 1e6:.0f} million item-days simulated",
    ]
    if config.shift is not None:
        lines.append(
            f"- Demand shifts in training: each row's level of demand drifts away from the "
            f"item profile (spread {config.shift.spread:g} in logarithm, half-life "
            f"{config.shift.half_life_days:g} days), and the policy is not told"
        )
    if result.policy.follow:
        lines.append(
            "- The policy reads a forecast that follows recent sales, and applies that "
            "correction itself wherever it is used"
        )
    lines += [
        "",
        "## Result on the validation scenarios",
        "",
        "Cost is per day, divided by each item's holding cost times the standard deviation "
        "of demand over its protection interval (lead time plus review period), then "
        "averaged over items: a number of order one whatever the items' prices or volumes.",
        "",
        f"- Learned policy: **{validation['learned']:.4f}**",
        f"- Analytic newsvendor rule, the starting point: {validation['newsvendor']:.4f}",
        f"- Change: {change:+.1%}",
    ]
    if "following_newsvendor" in validation:
        lines += [
            "- Analytic newsvendor rule on a forecast that follows recent sales: "
            f"{validation['following_newsvendor']:.4f}",
            "",
            "These scenarios shift as the training ones do: the level of demand drifts and "
            "the item profiles stay as they were.",
        ]
    lines += [
        "",
        "The validation scenarios chose the best checkpoint. They are not the sealed test "
        "set: a result to report comes from an evaluation on scenarios the training never saw.",
        "",
    ]
    if result.gradient_checks:
        lines.extend(
            [
                "## Gradient check",
                "",
                "Before training, the gradients the simulator provides were compared with "
                "brute force on a small item.",
                "",
            ]
        )
        lines.extend(f"- {check.describe()}" for check in result.gradient_checks)
        lines.append("")
    if result.history:
        lines.extend(
            [
                "## History",
                "",
                "| Step | Training loss | Validation cost | Seconds |",
                "|---|---|---|---|",
            ]
        )
        lines.extend(
            f"| {row['step']:.0f} | {row['train_loss']:.4f} | {row['validation_cost']:.4f} "
            f"| {row['seconds']:.0f} |"
            for row in result.history
        )
        lines.append("")
    return "\n".join(lines)


def write_training(result: TrainingResult, out_dir: Path) -> list[Path]:
    """Write the policy, the history and the report; return the paths."""
    out_dir.mkdir(parents=True, exist_ok=True)
    metadata = as_metadata(result)
    policy_path = out_dir / POLICY_FILE
    save_policy(policy_path, result.policy, metadata)
    history_path = out_dir / HISTORY_FILE
    with history_path.open("w", encoding="utf-8", newline="") as handle:
        if result.history:
            writer = csv.DictWriter(handle, fieldnames=list(result.history[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(result.history)
    report_path = out_dir / REPORT_FILE
    markdown = render_markdown(result)
    report_path.write_text(markdown, encoding="utf-8", newline="\n")
    write_page(markdown, report_path)
    json_path = out_dir / JSON_FILE
    json_path.write_text(
        json.dumps({**metadata, "provenance": current_provenance().as_dict()}, indent=1) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    return [policy_path, report_path, json_path, history_path]
