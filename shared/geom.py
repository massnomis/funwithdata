"""Shapely helpers the geo store, server and client share. Coordinates are (lon, lat)."""

from __future__ import annotations

import json
from typing import Any

import shapely
from shapely.geometry import Point, mapping, shape
from shapely.geometry.base import BaseGeometry


def from_geojson(geometry: dict[str, Any]) -> BaseGeometry:
    """A shapely geometry from a GeoJSON geometry object."""
    return shape(geometry)


def to_geojson(geom: BaseGeometry) -> dict[str, Any]:
    """A GeoJSON geometry with lists, not tuples, so it equals what json.load gives."""
    return json.loads(json.dumps(mapping(geom)))


def to_wkb(geom: BaseGeometry) -> bytes:
    return shapely.to_wkb(geom)


def from_wkb(data: bytes) -> BaseGeometry:
    return shapely.from_wkb(data)


def bbox(geom: BaseGeometry) -> tuple[float, float, float, float]:
    """(minx, miny, maxx, maxy)."""
    return geom.bounds


def covers_point(geom: BaseGeometry, lat: float, lon: float) -> bool:
    """True when the point is inside or on the boundary."""
    return geom.covers(Point(lon, lat))
