"""Loads the data layer of the Streamlit app (SUPERMARKETS_SRC) without its UI.

The Streamlit app owns the pipeline: it refreshes the cache folder that
SUPERMARKETS_CACHE_DIR points at. This module only reads that data, so run the
Streamlit service (or a refresh job) alongside it; the API never starts warmers.

Modules load on first use, so a route that needs only some of them does not pay
for the rest.
"""

from __future__ import annotations

import importlib
import os
import sys
from types import ModuleType

SRC = os.environ.get("SUPERMARKETS_SRC", "").strip()
if not SRC or not os.path.isfile(os.path.join(SRC, "data.py")):
    raise RuntimeError(
        "Set SUPERMARKETS_SRC to a checkout of funwithdata/supermarkets "
        "(the folder that contains data.py)."
    )
if SRC not in sys.path:
    sys.path.insert(0, SRC)

LAZY = {
    "assortment",
    "catalog",
    "categories",
    "config",
    "data",
    "exotic",
    "meat_cheese",
    "over_prices",
    "osm_client",
    "produce",
    "store_locations",
    "wholesale",
}


def __getattr__(name: str) -> ModuleType:
    if name not in LAZY:
        raise AttributeError(name)
    module = importlib.import_module(name)
    globals()[name] = module
    return module
