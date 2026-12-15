"""The dataset config file ``replenishlab.yaml`` (data schema, section 4).

It holds the parameters no ERP table contains: currency, cost assumptions and
the review period. Unknown keys are rejected so that a typo fails at once.
"""

from __future__ import annotations

from pathlib import Path
from typing import Literal, Self

import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

from replenishlab.schema.tables import TABLES_BY_NAME

CONFIG_FILE_NAME = "replenishlab.yaml"


class ConfigError(ValueError):
    """A config file that cannot be read or does not match its model."""


class _Model(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class DatasetInfo(_Model):
    name: str | None = None
    currency: str = "EUR"


class ShortageConfig(_Model):
    """How the cost of not serving a unit is set (calibration, section 3)."""

    mode: Literal["lost_sales", "backlog"] = "lost_sales"
    method: Literal["margin", "service_level", "explicit"] = "margin"
    goodwill_factor: float = Field(default=0.0, ge=0.0)
    target_service_level: float = Field(default=0.95, gt=0.0, lt=1.0)
    explicit_cost: float | None = Field(default=None, ge=0.0)

    @model_validator(mode="after")
    def _explicit_needs_a_cost(self) -> Self:
        if self.method == "explicit" and self.explicit_cost is None:
            raise ValueError("shortage.method is 'explicit' but shortage.explicit_cost is not set")
        return self


class CostConfig(_Model):
    holding_rate_per_year: float = Field(default=0.25, ge=0.0)
    fixed_order_cost: float = Field(default=0.0, ge=0.0)
    shortage: ShortageConfig = ShortageConfig()


class CalibrationConfig(_Model):
    """Choices of the calibration step (calibration specification).

    ``assumed_lead_time_days`` is used only when the dataset holds no receipt
    at all (sales-only data): every item then gets that constant lead time.
    ``level`` says which level of demand an item profile holds: the
    ``average`` of the history, or the ``recent`` one, as demand stood at the
    end of it (calibration specification, section 1.9).
    """

    lead_time_outliers: Literal["keep", "cap"] = "keep"
    simulate_yield: bool = False
    assumed_lead_time_days: int = Field(default=1, ge=0)
    twin_scenarios: int = Field(default=200, ge=20)
    seed: int = Field(default=0, ge=0)
    level: Literal["average", "recent"] = "average"


class DatasetConfig(_Model):
    """``columns`` says where an export keeps a column it names differently
    (data schema, section 10): per table, the documented column and the name
    the export gives it, as in ``columns: {items: {item_id: Article}}``."""

    dataset: DatasetInfo = DatasetInfo()
    costs: CostConfig = CostConfig()
    review_period_days: int = Field(default=1, ge=1)
    calibration: CalibrationConfig = CalibrationConfig()
    columns: dict[str, dict[str, str]] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _columns_are_of_the_schema(self) -> Self:
        for table, names in self.columns.items():
            if table not in TABLES_BY_NAME:
                raise ValueError(
                    f"columns: no table is called {table!r}; the tables are "
                    f"{', '.join(TABLES_BY_NAME)}"
                )
            known = TABLES_BY_NAME[table].column_names
            for column, source in names.items():
                if column not in known:
                    raise ValueError(
                        f"columns.{table}: no column is called {column!r}; the columns are "
                        f"{', '.join(known)}"
                    )
                if not source.strip():
                    raise ValueError(f"columns.{table}.{column}: the export's column name is empty")
            folded = [source.strip().casefold() for source in names.values()]
            if len(set(folded)) != len(folded):
                raise ValueError(f"columns.{table}: one export column is given for two columns")
        return self


def format_validation_error(error: ValidationError, source: str) -> str:
    """One readable line per problem, naming the key that is wrong."""
    lines = [f"{source}: {error.error_count()} problem(s)"]
    for problem in error.errors():
        where = ".".join(str(part) for part in problem["loc"]) or "(top level)"
        lines.append(f"  {where}: {problem['msg']}")
    return "\n".join(lines)


def read_yaml_mapping(path: Path) -> dict[str, object]:
    """Read a YAML file whose top level must be a mapping (or empty)."""
    try:
        with path.open(encoding="utf-8") as handle:
            content = yaml.safe_load(handle)
    except OSError as error:
        raise ConfigError(f"{path}: cannot read file ({error})") from error
    except yaml.YAMLError as error:
        raise ConfigError(f"{path}: not valid YAML ({error})") from error
    if content is None:
        return {}
    if not isinstance(content, dict):
        raise ConfigError(f"{path}: the top level must be a mapping of keys to values")
    return {str(key): value for key, value in content.items()}


def load_dataset_config(data_dir: Path) -> tuple[DatasetConfig, Path | None]:
    """Load ``replenishlab.yaml`` from a data folder.

    Returns the config and the file it came from; the file is None when the
    folder has no config and the documented defaults were used.
    """
    path = data_dir / CONFIG_FILE_NAME
    if not path.is_file():
        return DatasetConfig(), None
    try:
        return DatasetConfig.model_validate(read_yaml_mapping(path)), path
    except ValidationError as error:
        raise ConfigError(format_validation_error(error, str(path))) from error
