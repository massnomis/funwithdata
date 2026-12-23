"""Municipal areas and city outlines for the supermarket maps.

Read from the shared geo layers when a source answers (the server, then geo.sqlite); otherwise
from the same files as before. Maps never break: the file is the last resort.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

from config import AREAS_FILE, CITY_SHAPES_FILE

_REPO = Path(__file__).resolve().parents[2]
if str(_REPO) not in sys.path:
    sys.path.append(str(_REPO))  # appended, so this folder's own modules win
try:
    from shared import geo_client
    from shared.layers import city_shapes_to_collection, collection_to_city_shapes
except ImportError:  # container image: only this folder is there, so use the files
    geo_client = None


def _read(path: str) -> Any:
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def areas_doc() -> dict[str, Any]:
    """The municipal areas GeoJSON. Raises OSError/ValueError when no source has it."""
    if geo_client is None:
        return _read(AREAS_FILE)
    return geo_client.layer(
        "supermarkets_areas", fallback=lambda: _read(AREAS_FILE), source=AREAS_FILE
    )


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
