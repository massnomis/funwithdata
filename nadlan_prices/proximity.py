"""Neighbourhood amenity proximity from OpenStreetMap facilities.

`sources/amenities.csv` is built by extract_osm_amenities.py from the Geofabrik Israel extract.
Distances are straight-line distances from the neighbourhood polygon's centre, so they show
closeness, not a walkable route or an official catchment.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
from shapely.geometry import shape

AMENITIES_PATH = Path(__file__).resolve().parent / "sources" / "amenities.csv"
NEIGHBOURHOODS_PATH = Path(__file__).resolve().parent / "sources" / "neighbourhoods.geojson"
RADIUS_M = {
    "school": 1000,
    "kindergarten": 800,
    "park": 800,
    "viewpoint": 1500,
}
COLUMNS = ["category", "name", "lat", "lon", "osm_id", "area_m2"]


def distances_m(lat: float, lon: float, lats, lons) -> np.ndarray:
    """Great-circle distances in metres from one point to arrays of latitudes/longitudes."""
    lat1 = math.radians(lat)
    lon1 = math.radians(lon)
    lat2 = np.radians(np.asarray(lats, dtype=float))
    lon2 = np.radians(np.asarray(lons, dtype=float))
    dlat = lat2 - lat1
    dlon = lon2 - lon1
    a = np.sin(dlat / 2) ** 2 + math.cos(lat1) * np.cos(lat2) * np.sin(dlon / 2) ** 2
    return 6371000 * 2 * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0)))


def load(path: Path | str = AMENITIES_PATH) -> pd.DataFrame:
    p = Path(path)
    if not p.exists():
        return pd.DataFrame(columns=COLUMNS)
    frame = pd.read_csv(p)
    for col in ("category", "name", "osm_id"):
        if col not in frame:
            frame[col] = ""
    frame["lat"] = pd.to_numeric(frame.get("lat"), errors="coerce")
    frame["lon"] = pd.to_numeric(frame.get("lon"), errors="coerce")
    return frame.dropna(subset=["lat", "lon"])


def summary(frame: pd.DataFrame, lat: float, lon: float) -> dict[str, dict]:
    """Counts within each category's radius and the straight-line distance to its nearest one."""
    out: dict[str, dict] = {}
    for cat, radius in RADIUS_M.items():
        sub = frame[frame["category"].eq(cat)] if not frame.empty else frame
        if sub.empty:
            out[cat] = {"count": 0, "nearest_m": None, "nearest_name": "", "radius_m": radius}
            continue
        d = distances_m(lat, lon, sub["lat"].to_numpy(), sub["lon"].to_numpy())
        i = int(np.argmin(d))
        out[cat] = {
            "count": int((d <= radius).sum()),
            "nearest_m": float(d[i]),
            "nearest_name": str(sub.iloc[i]["name"] or ""),
            "radius_m": radius,
        }
    return out


def neighbourhoods(town: str, path: Path | str = NEIGHBOURHOODS_PATH) -> list[dict]:
    """Named neighbourhood polygons of a town, each with a representative centre point."""
    p = Path(path)
    if not p.exists():
        return []
    import geo

    key = geo.town_key(town)
    doc = json.loads(p.read_text(encoding="utf-8"))
    best: dict[str, dict] = {}
    for feat in doc.get("features") or []:
        props = feat.get("properties") or {}
        if geo.town_key(props.get("settlement")) != key:
            continue
        geom = shape(feat["geometry"])
        if geom.is_empty:
            continue
        name = str(props.get("name") or "").strip()
        if not name:
            continue
        area = geom.area
        if name in best and best[name]["area"] >= area:
            continue
        centre = geom.centroid
        if not geom.contains(centre):
            centre = geom.representative_point()
        best[name] = {"name": name, "lat": float(centre.y), "lon": float(centre.x), "area": area}
    return sorted(best.values(), key=lambda x: x["name"])
