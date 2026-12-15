"""Command line: from ``validate`` and ``synth`` to ``backtest`` and ``serve``.

Requirements FR-CLI-01 to FR-CLI-10.
"""

from __future__ import annotations

import datetime as dt
import json
import os
from collections.abc import Sequence
from datetime import datetime
from enum import StrEnum
from pathlib import Path
from typing import Annotated

import typer

from replenishlab import __version__
from replenishlab.adapters import (
    AdapterError,
    OdooClient,
    convert_iowa_liquor,
    extract_odoo,
    read_iowa_sales,
    read_source,
    write_conversion,
)
from replenishlab.adapters import convert as convert_online_retail
from replenishlab.calibrate import (
    CalibrationError,
    validate_twin,
    write_calibration,
)
from replenishlab.calibrate import calibrate as run_calibration
from replenishlab.evaluate import (
    EvaluationError,
    Study,
    StudyConfig,
    load_evaluate_config,
    run_backtest,
    run_evaluation,
    write_report,
)
from replenishlab.evaluate.report import periods_table
from replenishlab.schema import (
    ConfigError,
    DatasetError,
    Verdict,
    load_dataset,
    write_reports,
)
from replenishlab.serve import (
    DecisionLog,
    GuardBand,
    Recommender,
    ServingSettings,
    export_log,
    order_list,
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


def _needs_torch(error: ImportError) -> typer.Exit:
    typer.echo(
        f"Error: reading a trained policy needs PyTorch ({error}). Install the 'train' "
        'extra: pip install -e ".[train]"',
        err=True,
    )
    return typer.Exit(2)


def _echo_headline(study: Study) -> None:
    rows = sorted(
        (float(outcome.cost.mean(axis=1).sum()), outcome.label)
        for outcome in study.outcomes.values()
    )
    for cost, label in rows:
        typer.echo(f"  {cost:14,.2f} per day  {label}")


@app.command()
def evaluate(
    config: Annotated[Path, typer.Option("--config", help="Evaluation config (YAML).")],
    out: Annotated[
        Path | None,
        typer.Option("--out", help="Folder for the report. Default: .local/runs/<name>/evaluate."),
    ] = None,
    seed: Annotated[
        int | None, typer.Option("--seed", min=0, help="Override the seed of the config.")
    ] = None,
) -> None:
    """Compare policies on the items a config names and write the evaluation report.

    Classical policies are tuned on one set of scenarios and every policy is
    then run on another, the same for all. Exit code 2: the config or a policy
    file cannot be used.
    """
    try:
        settings = load_evaluate_config(config)
    except ConfigError as error:
        typer.echo(f"Error: {error}", err=True)
        raise typer.Exit(2) from error
    if seed is not None:
        settings = settings.model_copy(update={"seed": seed})
    try:
        study, context = run_evaluation(settings, progress=typer.echo)
    except ImportError as error:
        raise _needs_torch(error) from error
    except (EvaluationError, OSError, ValueError) as error:
        typer.echo(f"Error: {error}", err=True)
        raise typer.Exit(2) from error

    out_dir = out if out is not None else DEFAULT_RUNS_DIR / settings.name / "evaluate"
    markdown_path, json_path = write_report(study, context, out_dir)
    typer.echo(f"Evaluation {settings.name}: {study.n_items} items, seed {settings.seed}")
    _echo_headline(study)
    typer.echo(f"  report: {markdown_path}")
    typer.echo(f"          {json_path}")


@app.command()
def backtest(
    data_dir: Annotated[
        Path, typer.Argument(help="Folder with the canonical tables (CSV or Parquet).")
    ],
    out: Annotated[
        Path | None,
        typer.Option(
            "--out", help="Folder for every report. Default: .local/runs/<dataset>/backtest."
        ),
    ] = None,
    policy: Annotated[
        list[Path] | None,
        typer.Option(
            "--policy",
            help="A trained policy file to include. Repeat for several training runs.",
        ),
    ] = None,
    seed: Annotated[int, typer.Option("--seed", min=0, help="Seed of the scenarios.")] = 0,
    scenarios: Annotated[
        int, typer.Option("--scenarios", min=2, help="Test scenarios per item.")
    ] = 32,
    horizon_days: Annotated[
        int, typer.Option("--horizon-days", min=30, help="Days per scenario.")
    ] = 365,
    stress: Annotated[
        bool, typer.Option("--stress/--no-stress", help="Run the stress suite.")
    ] = True,
    holdout_days: Annotated[
        int,
        typer.Option(
            "--holdout-days",
            min=0,
            help="Set the last N days of the history aside: fit and tune on the days "
            "before, then replay the N days as a test nothing has seen.",
        ),
    ] = 0,
    refit_days: Annotated[
        int,
        typer.Option(
            "--refit-days",
            min=0,
            help="With --holdout-days: replay the days set aside a second time, fitting "
            "the profiles and tuning the policies again every R days on what was known "
            "by then. Each refit costs a calibration and a tuning.",
        ),
    ] = 0,
    periods: Annotated[
        int,
        typer.Option(
            "--periods",
            min=1,
            help="With --holdout-days N: repeat the held-out test on this many periods of N "
            "days, the tables cut N days earlier each time, and compare the rules across "
            "them. One season is not a verdict. Each period costs about a backtest.",
        ),
    ] = 1,
) -> None:
    """From a data folder to the full report: validate, calibrate, evaluate, replay history.

    Writes the data-quality report, the item profiles and calibration report,
    and the evaluation report. Exit code 0: reports written and no twin check
    failed. 1: reports written, but a twin check failed. 2: the data or a
    policy file cannot be used.
    """
    try:
        dataset = load_dataset(data_dir)
    except DatasetError as error:
        typer.echo(f"Error: {error}", err=True)
        raise typer.Exit(2) from error
    out_dir = out if out is not None else DEFAULT_RUNS_DIR / dataset.name / "backtest"
    quality_path, _ = write_reports(dataset.quality, out_dir)
    typer.echo(f"Dataset {dataset.name}: {dataset.quality.status_line()}")
    if dataset.quality.exit_code == 2:
        typer.echo(f"  report: {quality_path}")
        raise typer.Exit(2)

    settings = StudyConfig(
        name=dataset.name,
        seed=seed,
        scenarios=scenarios,
        horizon_days=horizon_days,
        stress=stress,
    )
    try:
        result = run_backtest(
            dataset,
            settings,
            learned=policy or (),
            holdout_days=holdout_days,
            refit_days=refit_days,
            periods=periods,
            progress=typer.echo,
        )
    except ImportError as error:
        raise _needs_torch(error) from error
    except (CalibrationError, EvaluationError) as error:
        typer.echo(f"Error: {error}", err=True)
        raise typer.Exit(2) from error

    calibration_path, _, profiles_path = write_calibration(result.calibration, result.twin, out_dir)
    markdown_path, json_path = write_report(result.study, result.context, out_dir)
    typer.echo(f"  {len(result.calibration.items)} items calibrated; {result.twin.status_line()}")
    history = result.context.history
    held = None if history is None else history[history["demand"] == "held out"]
    if held is not None and not held.empty:
        typer.echo("  simulated on the fitted models:")
    _echo_headline(result.study)
    if held is not None and not held.empty:
        # The test that counts comes last, where the eye lands.
        typer.echo(f"  recorded on the {holdout_days} days set aside, which nothing had seen:")
        for row in held.sort_values("cost_per_day").to_dict("records"):
            typer.echo(f"  {row['cost_per_day']:14,.2f} per day  {row['label']}")
    compared = None if result.context.periods is None else periods_table(result.context.periods)
    if compared is not None:
        typer.echo(
            f"  recorded over {len(compared['periods'])} periods of {holdout_days} days: total, "
            "and worst distance above the cheapest rule of a period:"
        )
        complete = [rule for rule in compared["rules"] if rule["total"] is not None]
        for rule in sorted(complete, key=lambda rule: float(rule["total"])):
            typer.echo(f"  {rule['total']:14,.2f}  {rule['worst_distance']:6.1%}  {rule['label']}")
    typer.echo(f"  data quality: {quality_path}")
    typer.echo(f"  calibration:  {calibration_path}")
    typer.echo(f"  profiles:     {profiles_path}")
    typer.echo(f"  evaluation:   {markdown_path}")
    typer.echo(f"                {json_path}")
    typer.echo(f"  to read:      {markdown_path.with_suffix('.html')} (opens in a browser)")
    raise typer.Exit(1 if result.twin.status == "failed" else 0)


TOKEN_VARIABLE = "REPLENISHLAB_TOKEN"


def _guard_band(text: str | None) -> GuardBand | None:
    if text is None:
        return None
    try:
        low, high = (float(part) for part in text.split(":"))
        return GuardBand(low, high)
    except ValueError as error:
        raise typer.BadParameter(
            "give the guard band as LOW:HIGH with 0 <= LOW <= 1 <= HIGH, for example 0.5:2"
        ) from error


@app.command()
def serve(
    run_dir: Annotated[
        Path,
        typer.Argument(help="Folder written by `calibrate` or `backtest` (holds profiles.json)."),
    ],
    policy: Annotated[
        Path | None,
        typer.Option("--policy", help="A trained policy file. Without it: the classical policy."),
    ] = None,
    host: Annotated[
        str, typer.Option("--host", help="Address to listen on. Keep the default on a laptop.")
    ] = "127.0.0.1",
    port: Annotated[int, typer.Option("--port", min=1, max=65535)] = 8000,
    data: Annotated[
        Path | None,
        typer.Option(
            "--data", help="Folder of tables that POST /v1/profiles/refresh calibrates again."
        ),
    ] = None,
    guard_band: Annotated[
        str | None,
        typer.Option(
            "--guard-band",
            help="LOW:HIGH, for example 0.5:2: keep recommendations within these multiples "
            "of the ERP's own suggestion.",
        ),
    ] = None,
    classical: Annotated[
        str, typer.Option("--classical", help="The tuned classical policy used as fallback.")
    ] = ServingSettings.classical,
) -> None:
    """Start the policy server: recommendations over HTTP, with a decision log.

    The decision log is written to RUN_DIR/decisions.sqlite. When the
    environment variable REPLENISHLAB_TOKEN is set, callers must send it as a
    bearer token. A policy file that cannot be read does not stop the server:
    it answers with the classical policy and flags every answer. Exit code 2:
    the folder has no usable profiles, or the `serve` extra is missing.
    """
    try:
        import uvicorn

        from replenishlab.serve.app import Server, create_app
    except ImportError as error:
        typer.echo(
            f"Error: the server needs FastAPI and uvicorn ({error}). Install the 'serve' "
            'extra: pip install -e ".[serve]"',
            err=True,
        )
        raise typer.Exit(2) from error
    settings = ServingSettings(classical=classical, guard_band=_guard_band(guard_band))

    def load() -> Recommender:
        return Recommender.from_folder(
            run_dir, policy=policy, settings=settings, progress=typer.echo
        )

    def refresh() -> Recommender:
        assert data is not None
        dataset = load_dataset(data)
        calibration = run_calibration(dataset)
        write_calibration(calibration, validate_twin(calibration, dataset), run_dir)
        return load()

    try:
        recommender = load()
    except (OSError, ValueError, KeyError) as error:
        typer.echo(f"Error: {run_dir} cannot be served ({error})", err=True)
        raise typer.Exit(2) from error
    described = recommender.describe()
    typer.echo(f"Serving {described['items']} items from {run_dir}")
    typer.echo(f"  policy: {described['policy_version']}")
    if recommender.learned_problem is not None:
        typer.echo(
            f"  the policy file could not be used ({recommender.learned_problem}): "
            "answering with the classical policy"
        )
    token = os.environ.get(TOKEN_VARIABLE) or None
    typer.echo(f"  token: {'required' if token else 'none (set ' + TOKEN_VARIABLE + ')'}")
    log = DecisionLog(run_dir / "decisions.sqlite")
    server = Server(recommender, log, token=token, refresh=refresh if data is not None else None)
    try:
        uvicorn.run(create_app(server), host=host, port=port, log_level="warning")
    finally:
        log.close()


@app.command()
def recommend(
    data_dir: Annotated[
        Path, typer.Argument(help="Folder with the canonical tables (CSV or Parquet).")
    ],
    run: Annotated[
        Path | None,
        typer.Option(
            "--run",
            help="Folder written by `calibrate` or `backtest` for this data (holds "
            "profiles.json). Default: .local/runs/<dataset>/calibrate, else .../backtest.",
        ),
    ] = None,
    policy: Annotated[
        Path | None,
        typer.Option("--policy", help="A trained policy file. Without it: the classical policy."),
    ] = None,
    classical: Annotated[
        str, typer.Option("--classical", help="The tuned classical policy.")
    ] = ServingSettings.classical,
    out: Annotated[
        Path | None,
        typer.Option("--out", help="The file to write. Default: order_list.csv in the run folder."),
    ] = None,
) -> None:
    """Write an order list for a data folder: what to order now, item by item.

    For a company whose ERP has no connector. "Now" is the day after the last
    day of the demand table. Stock on hand is the last stock snapshot carried
    forward with the movements recorded since; what is on order is every
    purchase order line without a receipt. Each line carries the quantity,
    the stock level it aims at, what the classical rule would order and a
    sentence saying why. When the folder holds the company's stated rules
    (current_policy), a column company_qty gives what the item's own rule
    would order in the same state. No server is started and nothing is sent
    anywhere.

    The profiles should be fitted on all the history: run `calibrate` first.
    A backtest with --holdout-days leaves profiles that stop before the days
    it set aside. Exit code 2: the data cannot be used, or the run folder has
    no profiles.
    """
    try:
        dataset = load_dataset(data_dir)
    except DatasetError as error:
        typer.echo(f"Error: {error}", err=True)
        raise typer.Exit(2) from error
    if run is not None:
        run_dir = run
    else:
        fitted = DEFAULT_RUNS_DIR / dataset.name / "calibrate"
        tested = DEFAULT_RUNS_DIR / dataset.name / "backtest"
        run_dir = fitted if (fitted / "profiles.json").is_file() else tested
    if not (run_dir / "profiles.json").is_file():
        typer.echo(
            f"Error: {run_dir} holds no profiles.json. Run `replenishlab calibrate {data_dir}` "
            "first (or `backtest`), or point --run at the folder it wrote.",
            err=True,
        )
        raise typer.Exit(2)
    try:
        recommender = Recommender.from_folder(
            run_dir,
            policy=policy,
            settings=ServingSettings(classical=classical),
            progress=typer.echo,
        )
        orders = order_list(dataset, recommender)
    except (OSError, ValueError, KeyError) as error:
        typer.echo(f"Error: no order list could be made ({error})", err=True)
        raise typer.Exit(2) from error
    if recommender.learned_problem is not None:
        typer.echo(
            f"  the policy file could not be used ({recommender.learned_problem}): "
            "answering with the classical policy"
        )
    path = out if out is not None else run_dir / "order_list.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    orders.to_csv(path, index=False, lineterminator="\n")
    quantity = orders["recommended_qty"]
    to_order = quantity.fillna(0) > 0
    without = int(quantity.isna().sum())
    typer.echo(
        f"Order list for {dataset.name} on {orders['as_of'].iloc[0]}: {len(orders)} items, "
        f"{int(to_order.sum())} to order ({float(quantity[to_order].sum()):,.0f} units in all)"
        + (f", {without} without a recommendation" if without else "")
    )
    if "company_qty" in orders.columns:
        own = orders["company_qty"]
        typer.echo(
            f"  your stated rules, in the same state: {int((own.fillna(0) > 0).sum())} items "
            f"to order ({float(own.fillna(0).sum()):,.0f} units in all)"
        )
    typer.echo(f"  policy: {recommender.policy_version}")
    typer.echo(f"  file:   {path}")


@app.command("export-decisions")
def export_decisions(
    run_dir: Annotated[Path, typer.Argument(help="The folder a server writes its log to.")],
    out: Annotated[Path, typer.Option("--out", help="File to write: .parquet or .csv.")],
) -> None:
    """Export the decision log: one row per recommendation with the planner's decision.

    Each row holds the state the recommendation was made in, the learned, the
    classical and the ERP's quantities, what the planner ordered and, when
    known, what happened next. No user identity is in it.
    """
    try:
        rows = export_log(run_dir / "decisions.sqlite", out)
    except FileNotFoundError as error:
        typer.echo(f"Error: {error}", err=True)
        raise typer.Exit(2) from error
    typer.echo(f"{rows} recommendations written to {out}")


ODOO_KEY_VARIABLE = "ODOO_API_KEY"


@app.command("extract-odoo")
def extract_odoo_tables(
    url: Annotated[
        str, typer.Argument(help="Address of the Odoo server, e.g. https://odoo.example.com")
    ],
    out: Annotated[Path, typer.Option("--out", help="Folder to write the canonical tables to.")],
    database: Annotated[
        str | None,
        typer.Option("--database", help="Database name, when the server hosts several."),
    ] = None,
    since: Annotated[
        datetime | None,
        typer.Option("--since", formats=["%Y-%m-%d"], help="Read movements from this day on."),
    ] = None,
    name: Annotated[str, typer.Option("--name", help="Dataset name.")] = "odoo",
) -> None:
    """Read an Odoo 19 or 20 database into the canonical tables, through its JSON-2 API.

    The API key is taken from the environment variable ODOO_API_KEY, never
    from the command line; a read-only key is enough. The extraction only
    reads: it calls no method that creates or changes a record. What it
    assumed is written to CONVERSION.md.
    """
    key = os.environ.get(ODOO_KEY_VARIABLE)
    if not key:
        typer.echo(
            f"Error: set the environment variable {ODOO_KEY_VARIABLE} to an API key.", err=True
        )
        raise typer.Exit(2)
    client = OdooClient(url, key, database)
    try:
        conversion = extract_odoo(client, name=name, since=None if since is None else since.date())
    except AdapterError as error:
        typer.echo(f"Error: {error}", err=True)
        raise typer.Exit(2) from error
    write_conversion(conversion, out)
    typer.echo(f"Extracted {url} to {out} ({client.calls} calls)")
    for note in conversion.notes:
        typer.echo(f"  {note}")


class PublicDataset(StrEnum):
    uci_online_retail = "uci-online-retail"
    iowa_liquor_sales = "iowa-liquor-sales"


@app.command()
def convert(
    source: Annotated[PublicDataset, typer.Argument(help="Which public dataset the file is.")],
    file: Annotated[
        Path,
        typer.Argument(
            help="The file you obtained: .xlsx or .csv; for iowa-liquor-sales a yearly "
            ".zip, a .csv, or a folder of them."
        ),
    ],
    out: Annotated[Path, typer.Option("--out", help="Folder to write the canonical tables to.")],
    name: Annotated[
        str | None, typer.Option("--name", help="Dataset name. Default: the source's name.")
    ] = None,
    gross_margin: Annotated[
        float,
        typer.Option(
            "--gross-margin",
            min=0.0,
            max=0.99,
            help="Assumed share of the selling price that is margin (the file has no cost).",
        ),
    ] = 0.4,
    lead_time_days: Annotated[
        int,
        typer.Option(
            "--lead-time-days", min=0, help="Assumed lead time (the file has no purchase orders)."
        ),
    ] = 7,
    min_days_sold: Annotated[
        int, typer.Option("--min-days-sold", min=1, help="Drop items sold on fewer days.")
    ] = 30,
    top: Annotated[
        int | None, typer.Option("--top", min=1, help="Keep only the N items with most revenue.")
    ] = None,
    day_first: Annotated[
        bool, typer.Option("--day-first", help="Read 01/12/2010 as the first of December.")
    ] = False,
    select_until: Annotated[
        str | None,
        typer.Option(
            "--select-until",
            help="iowa-liquor-sales: count --min-days-sold and --top on the days up to this "
            "one (YYYY-MM-DD), so that a test on later days does not choose its own items.",
        ),
    ] = None,
) -> None:
    """Convert a public dataset you have obtained into the canonical tables.

    Nothing is downloaded. What the source lacks is assumed, and every
    assumption is written to CONVERSION.md next to the tables. For
    iowa-liquor-sales the cost is the price less the State's markup, and
    --gross-margin and --day-first do not apply.
    """
    dataset_name = name if name is not None else source.value
    try:
        if source is PublicDataset.iowa_liquor_sales:
            try:
                until = None if select_until is None else dt.date.fromisoformat(select_until)
            except ValueError as error:
                raise AdapterError(f"--select-until {select_until!r} is not a date") from error
            conversion = convert_iowa_liquor(
                read_iowa_sales(file),
                name=dataset_name,
                lead_time_days=lead_time_days,
                min_days_sold=min_days_sold,
                top=top,
                select_until=until,
            )
        else:
            if select_until is not None:
                raise AdapterError("--select-until applies to iowa-liquor-sales only")
            conversion = convert_online_retail(
                read_source(file),
                name=dataset_name,
                gross_margin=gross_margin,
                lead_time_days=lead_time_days,
                min_days_sold=min_days_sold,
                top=top,
                day_first=day_first,
            )
    except AdapterError as error:
        typer.echo(f"Error: {error}", err=True)
        raise typer.Exit(2) from error
    write_conversion(conversion, out)
    typer.echo(f"Converted {file} to {out}")
    for note in conversion.notes:
        typer.echo(f"  {note}")


if __name__ == "__main__":
    app()
