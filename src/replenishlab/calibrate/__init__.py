"""Calibration: item profiles from canonical tables, and the checks that earn them trust."""

from replenishlab.calibrate.calibration import (
    CalibratedItem,
    Calibration,
    CalibrationError,
    calibrate,
)
from replenishlab.calibrate.demand import DemandFit, fit_counts, fit_item, seasonal_factors
from replenishlab.calibrate.holdout import dataset_until
from replenishlab.calibrate.lead_time import LeadTimeFit, fit_lead_times, kaplan_meier
from replenishlab.calibrate.replay import (
    HistoryReplay,
    HistoryWindow,
    bootstrap_streams,
    history_replays,
    history_windows,
)
from replenishlab.calibrate.report import render_json, render_markdown, write_calibration
from replenishlab.calibrate.series import DailySeries, build_series
from replenishlab.calibrate.spread import LevelSpread, level_spread
from replenishlab.calibrate.store import load_profiles, save_profiles
from replenishlab.calibrate.twin import (
    DynamicsCheck,
    PolicyCheck,
    TwinReport,
    check_dynamics,
    check_policy,
    validate_twin,
)

__all__ = [
    "CalibratedItem",
    "Calibration",
    "CalibrationError",
    "DailySeries",
    "DemandFit",
    "DynamicsCheck",
    "HistoryReplay",
    "HistoryWindow",
    "LeadTimeFit",
    "LevelSpread",
    "PolicyCheck",
    "TwinReport",
    "bootstrap_streams",
    "build_series",
    "calibrate",
    "check_dynamics",
    "check_policy",
    "dataset_until",
    "fit_counts",
    "fit_item",
    "fit_lead_times",
    "history_replays",
    "history_windows",
    "kaplan_meier",
    "level_spread",
    "load_profiles",
    "render_json",
    "render_markdown",
    "save_profiles",
    "seasonal_factors",
    "validate_twin",
    "write_calibration",
]
