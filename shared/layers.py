"""Converters between a site's file shape and the GeoJSON layer shape the store holds."""

from __future__ import annotations

from typing import Any


def city_shapes_to_collection(shapes: dict[str, Any]) -> dict[str, Any]:
    """supermarkets' city_shapes.json (id -> {outline, ..., polygons}) as one feature per id."""
    features = []
    for area_id, value in shapes.items():
        props = {k: v for k, v in value.items() if k != "polygons"}
        props["area_id"] = area_id
        features.append(
            {
                "type": "Feature",
                "properties": props,
                "geometry": {"type": "MultiPolygon", "coordinates": value["polygons"]},
            }
        )
    return {"type": "FeatureCollection", "features": features}


def collection_to_city_shapes(doc: dict[str, Any]) -> dict[str, Any]:
    """The inverse of city_shapes_to_collection: the dict the site reads from its file."""
    out: dict[str, Any] = {}
    for feat in doc.get("features", []):
        props = dict(feat["properties"])
        area_id = props.pop("area_id")
        props["polygons"] = feat["geometry"]["coordinates"]
        out[area_id] = props
    return out
