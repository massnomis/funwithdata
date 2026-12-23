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

# This app is read-only. It must not call the Open Israeli Supermarkets API itself: the Streamlit app
# owns the token and keeps the shared cache current, and this app serves what that cache holds. The
# data layer gets its client from osm_client.OSMClient when it is first imported, so the class is
# replaced here, before any module imports data. Any attempt to reach the API fails at once, with no
# token read and no network call. The data layer then serves its last saved value, if it has one.
import osm_client as _osm  # noqa: E402  (the Streamlit app's client module)

READ_ONLY_MESSAGE = (
    "Read-only: Basket Map does not call the Open Israeli Supermarkets API. "
    "Prices come from the Streamlit app's cache, which its refresh jobs keep current."
)


class ReadOnlyClient:
    def __init__(self, *args, **kwargs):
        raise _osm.OSMError(READ_ONLY_MESSAGE)


_osm.OSMClient = ReadOnlyClient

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
