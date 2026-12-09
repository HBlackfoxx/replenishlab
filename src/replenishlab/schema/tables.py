"""The canonical schema: the small set of flat tables every other module reads.

This module is a declaration only. Loading and checking live in
``parsing`` and ``quality``.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum

DEFAULT_LOCATION = "MAIN"


class ColumnType(StrEnum):
    STRING = "string"
    NUMBER = "number"
    INTEGER = "integer"
    BOOLEAN = "boolean"
    DATE = "date"


@dataclass(frozen=True)
class Column:
    """One column of a canonical table.

    ``required`` means the column must exist in the file. ``nullable`` means a
    row may leave it empty; it defaults to "optional columns are nullable,
    required ones are not". ``default`` fills empty cells of a nullable column.
    ``minimum`` is inclusive unless ``exclusive_minimum`` is set.
    """

    name: str
    type: ColumnType
    required: bool = False
    nullable: bool | None = None
    default: str | float | bool | None = None
    minimum: float | None = None
    exclusive_minimum: bool = False
    choices: tuple[str, ...] = ()
    identifier: bool = False
    meaning: str = ""

    @property
    def allows_empty(self) -> bool:
        return (not self.required) if self.nullable is None else self.nullable


@dataclass(frozen=True)
class Table:
    """One canonical table. ``key`` lists the primary-key columns, if any."""

    name: str
    required: bool
    columns: tuple[Column, ...]
    key: tuple[str, ...] = ()
    reserved: bool = False

    def column(self, name: str) -> Column:
        for column in self.columns:
            if column.name == name:
                return column
        raise KeyError(f"table {self.name!r} has no column {name!r}")

    @property
    def column_names(self) -> tuple[str, ...]:
        return tuple(column.name for column in self.columns)


def _location() -> Column:
    return Column(
        "location_id",
        ColumnType.STRING,
        default=DEFAULT_LOCATION,
        identifier=True,
        meaning="Stocking location; MAIN when absent",
    )


def _item() -> Column:
    return Column(
        "item_id", ColumnType.STRING, required=True, identifier=True, meaning="Foreign key to items"
    )


POLICY_TYPES = ("min_max", "reorder_point_fixed_qty", "order_up_to")

ITEMS = Table(
    name="items",
    required=True,
    key=("item_id",),
    columns=(
        Column("item_id", ColumnType.STRING, required=True, identifier=True, meaning="Primary key"),
        Column(
            "unit_cost",
            ColumnType.NUMBER,
            required=True,
            nullable=True,
            minimum=0.0,
            meaning="Purchase cost of one unit",
        ),
        Column("unit_price", ColumnType.NUMBER, minimum=0.0, meaning="Selling price"),
        Column(
            "pack_size",
            ColumnType.NUMBER,
            default=1.0,
            minimum=0.0,
            exclusive_minimum=True,
            meaning="Orders must be a multiple of this",
        ),
        Column(
            "moq",
            ColumnType.NUMBER,
            default=0.0,
            minimum=0.0,
            meaning="Minimum order quantity",
        ),
        Column(
            "max_order_qty",
            ColumnType.NUMBER,
            minimum=0.0,
            exclusive_minimum=True,
            meaning="Largest single order allowed",
        ),
        Column(
            "integer_units",
            ColumnType.BOOLEAN,
            default=True,
            meaning="False for items sold by weight or volume",
        ),
        Column("supplier_id", ColumnType.STRING, identifier=True, meaning="Pools lead times"),
        Column("category", ColumnType.STRING, identifier=True, meaning="Pools seasonality"),
        Column("description", ColumnType.STRING, meaning="Display only"),
    ),
)

DEMAND = Table(
    name="demand",
    required=True,
    columns=(
        Column("date", ColumnType.DATE, required=True, meaning="Day of the sale or shipment"),
        _item(),
        _location(),
        Column(
            "quantity", ColumnType.NUMBER, required=True, meaning="Units sold; negative = return"
        ),
        Column("stockout_flag", ColumnType.BOOLEAN, meaning="Out of stock at some point that day"),
    ),
)

PURCHASE_ORDERS = Table(
    name="purchase_orders",
    required=True,
    key=("po_line_id",),
    columns=(
        Column(
            "po_line_id", ColumnType.STRING, required=True, identifier=True, meaning="Primary key"
        ),
        _item(),
        _location(),
        Column("order_date", ColumnType.DATE, required=True, meaning="Day the order was placed"),
        Column("receipt_date", ColumnType.DATE, meaning="Day the goods arrived; empty if open"),
        Column(
            "quantity_ordered",
            ColumnType.NUMBER,
            required=True,
            minimum=0.0,
            exclusive_minimum=True,
        ),
        Column("quantity_received", ColumnType.NUMBER, minimum=0.0),
        Column("promised_date", ColumnType.DATE, meaning="Supplier's promised arrival"),
        Column("supplier_id", ColumnType.STRING, identifier=True, meaning="Overrides the item's"),
    ),
)

STOCK_SNAPSHOTS = Table(
    name="stock_snapshots",
    required=False,
    key=("date", "item_id", "location_id"),
    columns=(
        Column("date", ColumnType.DATE, required=True),
        _item(),
        _location(),
        Column("on_hand", ColumnType.NUMBER, required=True, meaning="Units in stock at end of day"),
    ),
)

CURRENT_POLICY = Table(
    name="current_policy",
    required=False,
    key=("item_id", "location_id"),
    columns=(
        _item(),
        _location(),
        Column("policy_type", ColumnType.STRING, required=True, choices=POLICY_TYPES),
        Column("min_qty", ColumnType.NUMBER, meaning="Reorder point s"),
        Column("max_qty", ColumnType.NUMBER, meaning="Order-up-to level S"),
        Column(
            "order_qty",
            ColumnType.NUMBER,
            minimum=0.0,
            exclusive_minimum=True,
            meaning="Fixed quantity Q",
        ),
        Column("review_period_days", ColumnType.INTEGER, default=1.0, minimum=1.0),
    ),
)

STOCK_ADJUSTMENTS = Table(
    name="stock_adjustments",
    required=False,
    reserved=True,
    columns=(
        Column("date", ColumnType.DATE, required=True),
        _item(),
        _location(),
        Column("quantity", ColumnType.NUMBER, required=True, meaning="Signed correction"),
        Column("reason", ColumnType.STRING),
    ),
)

LOCATIONS = Table(
    name="locations",
    required=False,
    reserved=True,
    key=("location_id",),
    columns=(
        Column("location_id", ColumnType.STRING, required=True, identifier=True),
        Column("type", ColumnType.STRING),
        Column("parent_location_id", ColumnType.STRING, identifier=True),
    ),
)

TABLES: tuple[Table, ...] = (
    ITEMS,
    DEMAND,
    PURCHASE_ORDERS,
    STOCK_SNAPSHOTS,
    CURRENT_POLICY,
    STOCK_ADJUSTMENTS,
    LOCATIONS,
)

TABLES_BY_NAME: dict[str, Table] = {table.name: table for table in TABLES}
