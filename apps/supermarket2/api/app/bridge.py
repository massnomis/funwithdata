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


def _data() -> ModuleType:
    """The Streamlit app's data layer, told that this process is read-only.

    Without this, the layer treats a cache file read back here as a fresh upstream fetch and
    writes it again, resetting the file's mtime. That mtime is the only record of when the
    prices were fetched: resetting it hides the age here and makes the Streamlit app see its
    own stale copy as fresh, so it skips the refresh and the prices freeze."""
    module = importlib.import_module("data")
    module.READ_ONLY_CACHE = True
    return module


class ReadOnlyClient:
    """Stands in for the API client. It answers search and cross-chain prices from the Streamlit
    app's cache folder, which that app saves each time it fetches them. A query or barcode it has
    not saved yet is reported as not found. Every other call is refused with a read-only error."""

    def __init__(self, *args, **kwargs):
        _data()  # mark the data layer read-only before any answer is read back through it
        # no token is read and no session is opened

    def search(self, query, *, limit=60, offset=0, store_id=None, chain_id=None):
        data = _data()
        name = data.search_cache_name(query, store_id)
        items, fetched_at = data._disk_read_at(name, None)
        if items is None:
            raise _osm.OSMNotFound(
                f"Not collected yet: nobody has collected prices for {query!r} yet, so "
                "Basket Map has nothing saved to show. Prices are gathered by the "
                "Supermarket Explorer app; once it has collected this search, it will "
                "appear here. Try again later, or search there now."
            )
        data.note_disk_echo(name, fetched_at)
        return {
            "items": items[offset : offset + limit],
            "has_more": offset + limit < len(items),
        }

    def cross_chain(self, barcode, *, current_only=True):
        data = _data()
        name = f"xchain_{int(barcode)}.json"
        raw, fetched_at = data._disk_read_at(name, None)
        if raw is None:
            raise _osm.OSMNotFound(
                f"Not collected yet: nobody has collected prices for barcode {barcode} yet, "
                "so Basket Map has nothing saved to show. Prices are gathered by the "
                "Supermarket Explorer app; once it has collected this product, it will "
                "appear here. Try again later, or search there now."
            )
        data.note_disk_echo(name, fetched_at)
        return raw

    def __getattr__(self, name):
        if name.startswith("_"):
            raise AttributeError(name)

        def refuse(*args, **kwargs):
            raise _osm.OSMError(READ_ONLY_MESSAGE)

        return refuse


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
    "shapes",
    "store_locations",
    "wholesale",
}


def __getattr__(name: str) -> ModuleType:
    if name not in LAZY:
        raise AttributeError(name)
    module = _data() if name == "data" else importlib.import_module(name)
    globals()[name] = module
    return module
