"""Command line: ``validate``, ``synth``, ``calibrate`` and ``train`` (FR-CLI-01 to FR-CLI-04)."""

from __future__ import annotations

import json
from collections.abc import Sequence
from enum import StrEnum
from pathlib import Path
from typing import Annotated

import typer

from replenishlab import __version__
from replenishlab.calibrate import (
    CalibrationError,
    validate_twin,
    write_calibration,
)
from replenishlab.calibrate import calibrate as run_calibration
from replenishlab.schema import (
    ConfigError,
    DatasetError,
    Verdict,
    load_dataset,
    write_reports,
)
from replenishlab.sim import ItemProfile
from replenishlab.synth import generate_company, load_synth_config, write_company

DEFAULT_RUNS_DIR = Path(".local") / "runs"

app = typer.Typer(
    name="replenishlab",
    help="From ERP exports to a calibrated inventory simulator and evaluated policies.",
    no_args_is_help=True,
    add_completion=False,
    pretty_exceptions_enable=False,
)


class TableFormat(StrEnum):
    csv = "csv"
    parquet = "parquet"


def _version(show: bool) -> None:
    if show:
        typer.echo(f"replenishlab {__version__}")
        raise typer.Exit


@app.callback()
def main(
    version: Annotated[
        bool,
        typer.Option("--version", callback=_version, is_eager=True, help="Show the version."),
    ] = False,
) -> None:
    """ReplenishLab."""


@app.command()
def validate(
    data_dir: Annotated[
        Path, typer.Argument(help="Folder with the canonical tables (CSV or Parquet).")
    ],
    out: Annotated[
        Path | None,
        typer.Option(
            "--out", help="Folder for the report. Default: .local/runs/<dataset>/validate."
        ),
    ] = None,
) -> None:
    """Check a data folder and write the data-quality report.

    Exit code 0: no error. 1: errors removed rows or items, the rest is usable.
    2: the data cannot be used at all.
    """
    try:
        dataset = load_dataset(data_dir)
    except DatasetError as error:
        typer.echo(f"Error: {error}", err=True)
        raise typer.Exit(2) from error

    report = dataset.quality
    out_dir = out if out is not None else DEFAULT_RUNS_DIR / dataset.name / "validate"
    markdown_path, json_path = write_reports(report, out_dir)

    counts = report.verdict_counts
    typer.echo(f"Dataset {report.dataset_name}: {report.status_line()}")
    typer.echo(
        f"  findings: {report.n_errors} error, {report.n_warnings} warning, {report.n_infos} info"
    )
    typer.echo(
        f"  items: {counts[Verdict.USABLE]} usable, {counts[Verdict.WARNINGS]} usable with "
        f"warnings, {counts[Verdict.EXCLUDED]} excluded"
    )
    typer.echo(f"  report: {markdown_path}")
    typer.echo(f"          {json_path}")
    raise typer.Exit(report.exit_code)


@app.command()
def synth(
    out: Annotated[Path, typer.Option("--out", help="Folder to write the company to.")],
    config: Annotated[
        Path | None,
        typer.Option("--config", help="Generator config (YAML). Default: a small company."),
    ] = None,
    seed: Annotated[
        int | None, typer.Option("--seed", min=0, help="Override the seed of the config.")
    ] = None,
    table_format: Annotated[
        TableFormat, typer.Option("--format", help="File format of the tables.")
    ] = TableFormat.csv,
) -> None:
    """Generate a synthetic company: canonical tables plus the truth behind them."""
    try:
        settings = load_synth_config(config)
    except ConfigError as error:
        typer.echo(f"Error: {error}", err=True)
        raise typer.Exit(2) from error
    if seed is not None:
        settings = settings.model_copy(update={"seed": seed})

    company = generate_company(settings)
    write_company(company, out, table_format.value)
    typer.echo(
        f"Synthetic company {settings.name} (seed {settings.seed}): "
        f"{settings.n_items} items, {settings.history_days} days"
    )
    for name, frame in company.tables.items():
        typer.echo(f"  {name}: {len(frame)} rows")
    typer.echo(f"  written to: {out}")
    typer.echo(f"  truth in:   {out / 'ground_truth'}")


@app.command()
def calibrate(
    data_dir: Annotated[
        Path, typer.Argument(help="Folder with the canonical tables (CSV or Parquet).")
    ],
    out: Annotated[
        Path | None,
        typer.Option(
            "--out",
            help="Folder for profiles and report. Default: .local/runs/<dataset>/calibrate.",
        ),
    ] = None,
    policy: Annotated[
        Path | None,
        typer.Option(
            "--policy",
            help="A trained policy file: also report which items lie inside its training range.",
        ),
    ] = None,
) -> None:
    """Fit an item profile per item and check the simulator against the recorded history.

    Writes the item profiles and the calibration report, which includes twin
    validation. Exit code 0: profiles written and no twin check failed.
    1: profiles written, but a twin check failed. 2: the data cannot be used.
    """
    try:
        dataset = load_dataset(data_dir)
        calibration = run_calibration(dataset)
    except (DatasetError, CalibrationError) as error:
        typer.echo(f"Error: {error}", err=True)
        raise typer.Exit(2) from error

    twin = validate_twin(calibration, dataset)
    out_dir = out if out is not None else DEFAULT_RUNS_DIR / dataset.name / "calibrate"
    markdown_path, json_path, profiles_path = write_calibration(calibration, twin, out_dir)

    classes = ", ".join(f"{count} {name}" for name, count in calibration.class_counts().items())
    typer.echo(f"Dataset {calibration.dataset_name}: {len(calibration.items)} items calibrated")
    typer.echo(f"  demand classes: {classes}")
    typer.echo(f"  {twin.status_line()}")
    for check in (twin.dynamics, twin.policy):
        if check is not None and not check.passed:
            typer.echo(f"  {check.message}")
    typer.echo(f"  profiles: {profiles_path}")
    typer.echo(f"  report:   {markdown_path}")
    typer.echo(f"            {json_path}")
    if policy is not None:
        _report_training_range(policy, calibration.profiles, out_dir)
    raise typer.Exit(1 if twin.status == "failed" else 0)


def _report_training_range(policy_path: Path, profiles: Sequence[ItemProfile], out: Path) -> None:
    """Write which items a trained policy may serve (FR-CAL-07)."""
    try:
        from replenishlab.learn import ArtifactError, check_policy_range, load_policy
    except ImportError as error:
        typer.echo(f"Error: reading a policy needs PyTorch ({error}).", err=True)
        raise typer.Exit(2) from error
    try:
        checks = check_policy_range(load_policy(policy_path), profiles)
    except ArtifactError as error:
        typer.echo(f"Error: {error}", err=True)
        raise typer.Exit(2) from error
    inside = sum(check.in_range for check in checks)
    path = out / "training_range.json"
    content = {
        "policy": str(policy_path),
        "items": len(checks),
        "in_training_range": inside,
        "checks": [check.as_dict() for check in checks],
    }
    path.write_text(json.dumps(content, indent=1) + "\n", encoding="utf-8", newline="\n")
    typer.echo(
        f"  training range: {inside} of {len(checks)} items lie inside what the policy was "
        "trained on; the others should be served by a tuned classical policy"
    )
    typer.echo(f"            {path}")


@app.command()
def train(
    config: Annotated[Path, typer.Option("--config", help="Training config (YAML).")],
    out: Annotated[
        Path | None,
        typer.Option("--out", help="Folder for the policy. Default: .local/runs/<name>/train."),
    ] = None,
    steps: Annotated[
        int | None, typer.Option("--steps", min=1, help="Override the number of steps.")
    ] = None,
    seed: Annotated[
        int | None, typer.Option("--seed", min=0, help="Override the seed of the config.")
    ] = None,
) -> None:
    """Train a replenishment policy through the differentiable simulator.

    Writes the policy file, the training history and a report. Exit code 2:
    the config cannot be used, PyTorch is missing, or the gradient check
    failed (training then does not start).
    """
    try:
        from replenishlab.learn import GradientCheckError, load_train_config, write_training
        from replenishlab.learn import train as run_training
    except ImportError as error:
        typer.echo(
            f"Error: training needs PyTorch ({error}). Install the 'train' extra: "
            'pip install -e ".[train]"',
            err=True,
        )
        raise typer.Exit(2) from error
    try:
        settings = load_train_config(config)
    except ConfigError as error:
        typer.echo(f"Error: {error}", err=True)
        raise typer.Exit(2) from error
    changes = {key: value for key, value in (("steps", steps), ("seed", seed)) if value is not None}
    if changes:
        settings = settings.model_copy(update=changes)
    try:
        result = run_training(settings, progress=typer.echo)
    except GradientCheckError as error:
        typer.echo(f"Error: {error}", err=True)
        raise typer.Exit(2) from error

    out_dir = out if out is not None else DEFAULT_RUNS_DIR / settings.name / "train"
    policy_path, report_path, *_ = write_training(result, out_dir)
    change = result.validation["relative_to_newsvendor"] - 1.0
    typer.echo(
        f"Policy {settings.name}: validation cost {result.validation['learned']:.4f}, "
        f"{change:+.1%} against the analytic newsvendor rule"
    )
    typer.echo(f"  trained in {result.seconds:.0f} s on {result.device}")
    typer.echo(f"  policy: {policy_path}")
    typer.echo(f"  report: {report_path}")


if __name__ == "__main__":
    app()
