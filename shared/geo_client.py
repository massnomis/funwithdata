"""Read the shared geo layers with fallbacks: server, then geo.sqlite, then the site's own file.

``layer(name, fallback)`` never raises for a missing server or store; it returns the first source
that answers, and calls ``fallback()`` (the site's current loader) when neither does. A site's maps
keep working with the server down.

Pass ``source`` (the site's own file) and the server and the store are used only while they were built
from exactly that file. After a data update they are skipped until the store is rebuilt, so a map
never shows old shapes.

Env: FW_GEO_URL (default http://127.0.0.1:8745; empty turns the server off),
FW_GEO_DB (default ~/funwithdata-data/geo.sqlite), FW_GEO_TIMEOUT seconds (default 1.5).
"""

from __future__ import annotations

import json
import logging
import os
import time
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Callable
from pathlib import Path
from typing import Any

from shared.geostore import GeoStore, source_digest

log = logging.getLogger(__name__)

SERVER_URL = os.environ.get("FW_GEO_URL", "http://127.0.0.1:8745").rstrip("/")
STORE_PATH = Path(os.environ.get("FW_GEO_DB", "~/funwithdata-data/geo.sqlite")).expanduser()
TIMEOUT_S = float(os.environ.get("FW_GEO_TIMEOUT", "1.5"))
DOWN_S = 60.0  # after one failure, skip the server this long rather than wait on every map load

_server_down_until = 0.0
_served_by: dict[str, str] = {}


def served_by(name: str) -> str | None:
    """Which source answered the last ``layer(name)``: server, sqlite or file."""
    return _served_by.get(name)


def _get_json(path: str) -> Any | None:
    global _server_down_until
    if not SERVER_URL or time.monotonic() < _server_down_until:
        return None
    try:
        with urllib.request.urlopen(SERVER_URL + path, timeout=TIMEOUT_S) as resp:
            return json.load(resp)
    except urllib.error.HTTPError as err:
        if err.code in (404, 409):  # the server is up: no such layer, or built from an older file
            return None
        _server_down_until = time.monotonic() + DOWN_S
        return None
    except (OSError, ValueError):
        _server_down_until = time.monotonic() + DOWN_S
        return None


def _store() -> GeoStore | None:
    store = GeoStore(STORE_PATH)
    return store if store.exists() else None


def layer(
    name: str,
    fallback: Callable[[], dict[str, Any]] | None = None,
    source: str | Path | None = None,
) -> dict[str, Any]:
    """A GeoJSON FeatureCollection for ``name``, from the first source that has it. With ``source``,
    only from a server or store built from that very file."""
    want = None
    params = {"name": name}
    if source is not None and Path(source).is_file():
        want = source_digest([source])
        params["sha256"] = want
    query = "/geo/layer?" + urllib.parse.urlencode(params)
    doc = _get_json(query)
    if doc is not None:
        _served_by[name] = "server"
        return doc
    try:
        store = _store()
        if store and want is not None and store.digest(name) != want:
            log.info("geo store is older than the file for %s; using the file", name)
            store = None
        doc = store.layer(name) if store else None
    except Exception as err:  # a corrupt or half-written store must not break a map
        log.warning("geo store unreadable for %s: %s", name, err)
        doc = None
    if doc is not None:
        _served_by[name] = "sqlite"
        return doc
    if fallback is None:
        raise LookupError(f"no source for geo layer {name!r}")
    _served_by[name] = "file"
    return fallback()


def names(q: str, layer_name: str | None = None, limit: int = 20) -> list[dict[str, str]]:
    """Place-name matches for ``q`` (folded like the server's). Empty when no source answers."""
    params: dict[str, Any] = {"q": q, "limit": limit}
    if layer_name:
        params["layer"] = layer_name
    doc = _get_json("/geo/names?" + urllib.parse.urlencode(params))
    if doc is not None:
        return doc.get("matches", [])
    try:
        store = _store()
        return store.names(q, layer=layer_name, limit=limit) if store else []
    except Exception as err:
        log.warning("geo names lookup failed: %s", err)
        return []
