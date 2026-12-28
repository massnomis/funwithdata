"""Loads the data layer of the Streamlit app (SUPERMARKETS_SRC) without its UI.

The Streamlit app owns the pipeline: it refreshes the cache folder that
SUPERMARKETS_CACHE_DIR points at. This module only reads that data, so run the
Streamlit service (or a refresh job) alongside it; the API never starts warmers.

Modules load on first use, so a route that needs only some of them does not pay
for the rest.
"""

from __future__ import annotations

import importlib
import logging
import os
import sys
from pathlib import Path
from types import ModuleType

log = logging.getLogger(__name__)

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


# B4: chains/stores/prices may come from ziondata-core instead of the cache
# files, through shared/stores.py. One setting, ZIONDATA_STORES_SOURCE:
# file (default, core never called, behaviour below unchanged), shadow
# (serve the files, log how core differs), core (serve core validated,
# last-good then file on failure). The adapter returns documents in the
# exact cache-file shapes, so the data layer's transforms run unchanged.
# Without the shared package (a container with only this app) the seam is
# absent and the files serve, as before.
_stores_adapter = None
_stores_adapter_tried = False


def stores_adapter():
    """The shared/stores.py adapter, or None when it cannot be imported."""
    global _stores_adapter, _stores_adapter_tried
    if _stores_adapter_tried:
        return _stores_adapter
    _stores_adapter_tried = True
    repo = Path(__file__).resolve().parents[4]
    if str(repo) not in sys.path:
        sys.path.append(str(repo))  # appended, so this app's modules win
    try:
        from shared import stores

        _stores_adapter = stores.StoresAdapter()
    except Exception as err:  # no shared package: areas/stores stay on files
        log.warning("shared stores adapter unavailable (%s); serving cache files", err)
        _stores_adapter = None
    return _stores_adapter


def _core_adapter():
    """The adapter when shadow/core is configured, else None (file mode)."""
    adapter = stores_adapter()
    if adapter is None or adapter.mode() == "file":
        return None
    return adapter


class ReadOnlyClient:
    """Stands in for the API client. It answers search and cross-chain prices from the Streamlit
    app's cache folder, which that app saves each time it fetches them. A query or barcode it has
    not saved yet is reported as not found. Every other call is refused with a read-only error.

    The one exception is the B4 seam above: in shadow/core mode the chain
    directory, cross-chain prices and (core only) pipeline status may be
    answered by ziondata-core through shared/stores.py, still read-only and
    still never the upstream API or its token."""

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

    def chains(self, *, stores=False, stats=False):
        # The data layer asks for the directory only when chains.json is
        # stale or missing; in file mode that ask is refused and the stale
        # copy serves, exactly as before. Shadow/core answer through the
        # adapter (shadow returns the file document after comparing).
        adapter = _core_adapter()
        if adapter is None:
            raise _osm.OSMError(READ_ONLY_MESSAGE)
        data = _data()
        doc, _source = adapter.chains(lambda: data._disk_read("chains.json", None))
        if doc is None:
            raise _osm.OSMError(READ_ONLY_MESSAGE)
        return doc

    def cross_chain(self, barcode, *, current_only=True):
        data = _data()
        name = f"xchain_{int(barcode)}.json"
        raw, fetched_at = data._disk_read_at(name, None)
        adapter = _core_adapter()
        if adapter is not None:
            doc, source = adapter.prices(int(barcode), lambda: raw)
            if doc is not None:
                if source in ("core", "last-good"):
                    # Date the prices by when core fetched them, not by the
                    # file this answer did not come from.
                    fetched_at = adapter.fetched_at(("prices", int(barcode))) or fetched_at
                data.note_disk_echo(name, fetched_at)
                return doc
            raw = None
        if raw is None:
            raise _osm.OSMNotFound(
                f"Not collected yet: nobody has collected prices for barcode {barcode} yet, "
                "so Basket Map has nothing saved to show. Prices are gathered by the "
                "Supermarket Explorer app; once it has collected this product, it will "
                "appear here. Try again later, or search there now."
            )
        data.note_disk_echo(name, fetched_at)
        return raw

    def pipeline(self):
        # Core mode only, once a directory has been fetched: feed times and
        # promo counts ride on the chains answer. Otherwise refused, and
        # the data layer serves its saved pipeline.json copy as before.
        adapter = _core_adapter()
        doc = adapter.pipeline() if adapter is not None else None
        if doc is None:
            raise _osm.OSMError(READ_ONLY_MESSAGE)
        return doc

    def __getattr__(self, name):
        if name.startswith("_"):
            raise AttributeError(name)

        def refuse(*args, **kwargs):
            raise _osm.OSMError(READ_ONLY_MESSAGE)

        return refuse


_osm.OSMClient = ReadOnlyClient

def enqueue_collection(kind: str, value: str) -> dict:
    """Join the on-demand collection queue (collection_queue.py in the
    data layer). This process only enqueues — the jobs-owner process is
    the single upstream token holder and does the collecting. A queue
    failure must never break the answer path: report busy instead."""
    try:
        module = importlib.import_module("collection_queue")
        return module.enqueue(kind, value)
    except Exception as err:
        log.warning("collection enqueue failed (%s)", err)
        return {"state": "busy", "retry_after": 60}


def collection_stats() -> dict:
    try:
        module = importlib.import_module("collection_queue")
        return module.stats()
    except Exception as err:
        return {"error": str(err)}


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
