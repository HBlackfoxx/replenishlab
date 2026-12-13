"""Adapters: files a user has obtained, converted into the canonical tables.

An adapter never downloads or redistributes data (FR-ING-05) and drops
customer and employee identifiers (NFR-05).
"""

from replenishlab.adapters.iowa_liquor import IowaSales
from replenishlab.adapters.iowa_liquor import convert as convert_iowa_liquor
from replenishlab.adapters.iowa_liquor import read_sales as read_iowa_sales
from replenishlab.adapters.odoo import OdooClient, OdooError
from replenishlab.adapters.odoo import extract as extract_odoo
from replenishlab.adapters.uci_online_retail import (
    AdapterError,
    Conversion,
    convert,
    read_source,
    write_conversion,
)

__all__ = [
    "AdapterError",
    "Conversion",
    "IowaSales",
    "OdooClient",
    "OdooError",
    "convert",
    "convert_iowa_liquor",
    "extract_odoo",
    "read_iowa_sales",
    "read_source",
    "write_conversion",
]
