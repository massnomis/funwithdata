"""Neighbourhoods of the stores, from the files tools/geocode_stores.py writes to the cache folder:

  store_points.json       store_id -> [lat, lon, neighbourhood id or null]
  neighbourhoods.geojson  the neighbourhood polygons (Israel Mapping Center) that hold a store

Both are read once per process. Without them (the geocoding has not run) every store has no
neighbourhood and the pages simply show no neighbourhood picker.
"""

from __future__ import annotations

import functools
import json
import os

import pandas as pd
from config import CACHE_DIR

POINTS_FILE = os.path.join(CACHE_DIR, "store_points.json")
HOODS_FILE = os.path.join(CACHE_DIR, "neighbourhoods.geojson")


def _read(path: str):
    try:
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    except (OSError, ValueError):
        return None


@functools.lru_cache(maxsize=1)
def store_hoods() -> dict[str, int]:
    """store_id -> neighbourhood id, for the stores placed in one."""
    doc = _read(POINTS_FILE) or {}
    return {sid: int(v[2]) for sid, v in doc.items() if len(v) > 2 and v[2] is not None}


@functools.lru_cache(maxsize=1)
def polygons() -> pd.DataFrame:
    """One row per neighbourhood polygon: id, name, settlement, the outer ring as [lon, lat]
    pairs (pydeck's polygon), and the bounds of that ring for fitting the map."""
    doc = _read(HOODS_FILE) or {"features": []}
    rows = []
    for f in doc["features"]:
        geom = f.get("geometry") or {}
        if geom.get("type") == "Polygon":
            ring = geom["coordinates"][0]
        elif geom.get("type") == "MultiPolygon":
            ring = max((part[0] for part in geom["coordinates"]), key=len)
        else:
            continue
        lons = [p[0] for p in ring]
        lats = [p[1] for p in ring]
        p = f["properties"]
        rows.append(
            {
                "hood": int(p["id"]),
                "name": p.get("name", ""),
                "settlement": p.get("settlement", ""),
                "polygon": ring,
                "lat0": min(lats),
                "lat1": max(lats),
                "lon0": min(lons),
                "lon1": max(lons),
            }
        )
    return pd.DataFrame(
        rows, columns=["hood", "name", "settlement", "polygon", "lat0", "lat1", "lon0", "lon1"]
    )
