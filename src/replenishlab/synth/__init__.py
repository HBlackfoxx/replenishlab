"""Synthetic company generator: canonical tables with known ground truth."""

from replenishlab.synth.config import SynthConfig, load_synth_config
from replenishlab.synth.generator import (
    TRUTH_DIR,
    SyntheticCompany,
    apply_constraints,
    generate_company,
    lead_time_pmf,
    write_company,
)

__all__ = [
    "TRUTH_DIR",
    "SynthConfig",
    "SyntheticCompany",
    "apply_constraints",
    "generate_company",
    "lead_time_pmf",
    "load_synth_config",
    "write_company",
]
