"""Neighbourhoods: where each store sits, from the geocoded points in the cache folder.

tools/geocode_stores.py (in the Streamlit app) writes two files into the cache folder:
store_points.json (store_id -> [lat, lon, neighbourhood id or null]) and neighbourhoods.geojson
(the neighbourhood polygons that hold a store). Both are read once and kept in memory.
"""

from __future__ import annotations

import functools
import json
import os

from ..bridge import config

POINTS_FILE = "store_points.json"
HOODS_FILE = "neighbourhoods.geojson"


def _read(name: str):
    try:
        with open(os.path.join(getattr(config, "CACHE_DIR", ""), name), encoding="utf-8") as f:
            return json.load(f)
    except (OSError, ValueError, AttributeError):
        return None


@functools.lru_cache(maxsize=1)
def store_hoods() -> dict[str, int]:
    """store_id -> neighbourhood id, for the stores that have one."""
    doc = _read(POINTS_FILE) or {}
    return {sid: int(v[2]) for sid, v in doc.items() if len(v) > 2 and v[2] is not None}


@functools.lru_cache(maxsize=1)
def hood_names() -> dict[int, dict]:
    """neighbourhood id -> its name and settlement, from the polygon file."""
    doc = _read(HOODS_FILE) or {"features": []}
    return {
        int(f["properties"]["id"]): {
            "name": f["properties"].get("name", ""),
            "settlement": f["properties"].get("settlement", ""),
        }
        for f in doc["features"]
    }


def hood_outlines() -> dict | None:
    """The neighbourhood polygons as a map source. Each feature's area_id is "h:<id>" so the
    map can pick it the same way it picks a town."""
    doc = _read(HOODS_FILE)
    if doc is None:
        return None
    features = [
        {
            "type": "Feature",
            "properties": {
                "area_id": f"h:{f['properties']['id']}",
                "name_he": f["properties"].get("name", ""),
            },
            "geometry": f["geometry"],
        }
        for f in doc["features"]
    ]
    return {"type": "FeatureCollection", "features": features}


def hood_features() -> list[dict]:
    """The raw neighbourhood features (id, name, settlement), or none when the file is missing."""
    return (_read(HOODS_FILE) or {"features": []})["features"]


@functools.lru_cache(maxsize=1)
def store_positions() -> dict[str, list[float]]:
    """store_id -> [lat, lon] from the geocoded street address."""
    doc = _read(POINTS_FILE) or {}
    return {sid: [float(v[0]), float(v[1])] for sid, v in doc.items() if len(v) > 1}
