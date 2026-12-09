"""Command line: ``validate``, ``synth`` and ``calibrate`` (FR-CLI-01 to FR-CLI-03)."""

from __future__ import annotations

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
    raise typer.Exit(1 if twin.status == "failed" else 0)


if __name__ == "__main__":
    app()
