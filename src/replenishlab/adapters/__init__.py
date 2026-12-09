"""Adapters: files a user has obtained, converted into the canonical tables.

An adapter never downloads or redistributes data (FR-ING-05) and drops
customer and employee identifiers (NFR-05).
"""

from replenishlab.adapters.uci_online_retail import (
    AdapterError,
    Conversion,
    convert,
    read_source,
    write_conversion,
)

__all__ = ["AdapterError", "Conversion", "convert", "read_source", "write_conversion"]
