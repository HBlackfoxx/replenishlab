"""Comparing policies on identical scenarios, sampled or recorded, and reporting the result."""

from replenishlab.evaluate.bounds import perfect_foresight_bound
from replenishlab.evaluate.harness import (
    Comparison,
    Evaluation,
    PolicyFactory,
    PolicyResult,
    Refit,
    backtest,
    evaluate,
    paired_bootstrap,
)
from replenishlab.evaluate.pipeline import (
    Backtest,
    EvaluateConfig,
    EvaluationError,
    load_evaluate_config,
    run_backtest,
    run_evaluation,
)
from replenishlab.evaluate.report import ReportContext, render_json, render_markdown, write_report
from replenishlab.evaluate.statistics import (
    Estimate,
    bootstrap_mean,
    bootstrap_ratio,
    interquartile_mean,
    stratified_bootstrap_iqm,
)
from replenishlab.evaluate.stress import SHOCKS, Shock
from replenishlab.evaluate.study import Outcome, Study, StudyConfig, default_policies, run_study

__all__ = [
    "SHOCKS",
    "Backtest",
    "Comparison",
    "Estimate",
    "EvaluateConfig",
    "Evaluation",
    "EvaluationError",
    "Outcome",
    "PolicyFactory",
    "PolicyResult",
    "Refit",
    "ReportContext",
    "Shock",
    "Study",
    "StudyConfig",
    "backtest",
    "bootstrap_mean",
    "bootstrap_ratio",
    "default_policies",
    "evaluate",
    "interquartile_mean",
    "load_evaluate_config",
    "paired_bootstrap",
    "perfect_foresight_bound",
    "render_json",
    "render_markdown",
    "run_backtest",
    "run_evaluation",
    "run_study",
    "stratified_bootstrap_iqm",
    "write_report",
]
