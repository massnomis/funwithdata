"""Municipal areas and city outlines for the supermarket maps.

Areas come from ziondata-core when ZIONDATA_TOWNS_SOURCE says so (shadow
compares, core serves; see shared/towns.py), otherwise from the shared geo
layers when a source answers (the server, then geo.sqlite), otherwise from
the same files as before. Maps never break: the file is the last resort.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

from config import AREAS_FILE, CITY_SHAPES_FILE, TOWN_AREAS_FILE

_REPO = Path(__file__).resolve().parents[2]
if str(_REPO) not in sys.path:
    sys.path.append(str(_REPO))  # appended, so this folder's own modules win
try:
    from shared import geo_client
    from shared.layers import city_shapes_to_collection, collection_to_city_shapes
except ImportError:  # container image: only this folder is there, so use the files
    geo_client = None
try:
    from shared import towns
except ImportError:  # no shared package: areas stay on the file, maps still work
    towns = None


def _read(path: str) -> Any:
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def _file_areas_doc() -> dict[str, Any]:
    """The areas document without core: shared geo layer, else the file."""
    if geo_client is None:
        return _read(AREAS_FILE)
    return geo_client.layer(
        "supermarkets_areas", fallback=lambda: _read(AREAS_FILE), source=AREAS_FILE
    )


def areas_doc_with_source() -> tuple[dict[str, Any], str]:
    """The municipal areas GeoJSON and where it came from.

    The source is ``file`` unless ZIONDATA_TOWNS_SOURCE=shadow|core, in
    which case shared/towns.py validates core against the town_areas
    references and falls back to the file document on any failure.
    Raises OSError/ValueError when no source has it.
    """
    if towns is None:
        return _read(AREAS_FILE), "file"
    return towns.areas_doc_with_source(
        _file_areas_doc,
        lambda: towns.required_ids_from_town_areas(TOWN_AREAS_FILE),
    )


def areas_doc() -> dict[str, Any]:
    """The municipal areas GeoJSON. Raises OSError/ValueError when no source has it."""
    return areas_doc_with_source()[0]


def city_shapes() -> dict[str, Any]:
    """id -> {outline, polygons} for each city or council. Raises OSError/ValueError on no source."""
    if geo_client is None:
        return _read(CITY_SHAPES_FILE)
    doc = geo_client.layer(
        "supermarkets_city_shapes",
        fallback=lambda: city_shapes_to_collection(_read(CITY_SHAPES_FILE)),
        source=CITY_SHAPES_FILE,
    )
    return collection_to_city_shapes(doc)
