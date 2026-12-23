"""Neighbourhood for each sale: the sale's parcel, placed by its centroid in a neighbourhood outline.

Deals carry gush and helka (block and parcel) but no coordinates. history_data/parcels has, for
each settlement with a parcel map, one centroid per parcel. A parcel's centroid that falls inside
a neighbourhood outline puts every sale on that parcel in that neighbourhood. Sales whose parcel
is unknown, or whose centroid lies outside every outline, get no neighbourhood (None).
"""

from __future__ import annotations

import gzip
import json
from functools import lru_cache
from pathlib import Path

import geo
import numpy as np
import pandas as pd
import shapely
from shapely.geometry import shape

PARCELS = Path(__file__).resolve().parent / "history_data" / "parcels"


def _number(value) -> int | None:
    digits = "".join(ch for ch in str(value or "") if ch.isdigit())
    return int(digits) if digits else None


@lru_cache(maxsize=16)
def parcel_centroids(code: str) -> dict[tuple[int, int], tuple[float, float]]:
    """(gush, chelka) -> (lon, lat) for one settlement code, from its parcel map."""
    path = PARCELS / f"{code}_parcels.geojson.gz"
    if not code or not path.exists():
        return {}
    with gzip.open(path, "rt", encoding="utf-8") as f:
        doc = json.load(f)
    out: dict[tuple[int, int], tuple[float, float]] = {}
    for feat in doc.get("features") or []:
        p = feat.get("properties") or {}
        gush, chelka = _number(p.get("gush")), _number(p.get("chelka"))
        if gush is None or chelka is None or p.get("lat") is None or p.get("lon") is None:
            continue
        out[(gush, chelka)] = (float(p["lon"]), float(p["lat"]))
    return out


@lru_cache(maxsize=1)
def _all_outlines() -> dict:
    """The whole neighbourhood file, parsed once (it is large, and every town reads it)."""
    return geo.load_neighbourhoods()


@lru_cache(maxsize=64)
def town_outlines(town: str) -> tuple[tuple[str, object, dict], ...]:
    """(name, shapely geometry, GeoJSON feature) for each named neighbourhood of one town."""
    key = geo.town_key(town)
    doc = _all_outlines()
    out = []
    for feat in doc.get("features") or []:
        props = feat.get("properties") or {}
        if geo.town_key(props.get("settlement")) != key:
            continue
        name = str(props.get("name") or "").strip()
        if not name:
            continue
        geom = shape(feat["geometry"])
        if not geom.is_empty:
            out.append((name, geom, feat))
    return tuple(out)


@lru_cache(maxsize=64)
def parcel_neighbourhoods(code: str, town: str) -> dict[tuple[int, int], str]:
    """(gush, chelka) -> neighbourhood name, for parcels whose centroid is inside an outline."""
    centroids = parcel_centroids(code)
    if not centroids:
        return {}
    outlines = town_outlines(town)
    if not outlines:
        return {}
    keys = list(centroids)
    lon = np.array([centroids[k][0] for k in keys])
    lat = np.array([centroids[k][1] for k in keys])
    owner = np.full(len(keys), -1)
    for i, (_, geom, _) in enumerate(outlines):
        inside = shapely.contains_xy(geom, lon, lat) & (owner < 0)
        owner[inside] = i
    return {k: outlines[owner[j]][0] for j, k in enumerate(keys) if owner[j] >= 0}


def assign(deals: pd.DataFrame, code: str, town: str) -> pd.Series:
    """Neighbourhood name for each row of ``deals`` (one town). None when it cannot be placed."""
    out = pd.Series([None] * len(deals), index=deals.index, dtype=object)
    if deals.empty or "gush" not in deals or "helka" not in deals:
        return out
    where = parcel_neighbourhoods(str(code), str(town))
    if not where:
        return out
    keys = list(zip(deals["gush"].map(_number), deals["helka"].map(_number), strict=False))
    out[:] = [where.get(k) if None not in k else None for k in keys]
    return out


def picked_name(state, layer_id: str) -> str | None:
    """The name on the feature clicked in one pydeck layer, from Streamlit's selection state."""
    selection = getattr(state, "selection", None) or {}
    objects = (selection.get("objects") or {}).get(layer_id) or []
    if not objects or not isinstance(objects[0], dict):
        return None
    obj = objects[0]
    props = obj.get("properties") or {}
    name = props.get("name") or obj.get("name")
    return str(name) if name else None


def town_centre(town: str) -> tuple[float, float] | None:
    """(lon, lat) of the middle of a town's neighbourhood outlines, for framing a map."""
    outlines = town_outlines(town)
    if not outlines:
        return None
    centre = shapely.unary_union([geom for _, geom, _ in outlines]).centroid
    return float(centre.x), float(centre.y)


def outline_feature_collection(town: str, names: set[str] | None = None) -> dict:
    """GeoJSON of one town's neighbourhood outlines, each feature carrying its name."""
    feats = []
    for name, _, feat in town_outlines(town):
        if names is not None and name not in names:
            continue
        feats.append(
            {"type": "Feature", "geometry": feat["geometry"], "properties": {"name": name}}
        )
    return {"type": "FeatureCollection", "features": feats}
