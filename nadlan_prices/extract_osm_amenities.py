"""Extract schools, kindergartens, parks and viewpoints from an OSM PBF into a compact CSV.

    python extract_osm_amenities.py israel-and-palestine-latest.osm.pbf sources/amenities.csv

The output keeps a category, name, a single representative point and (for parks) the mapped
area. It is used for straight-line proximity from a neighbourhood's centre, not walking routes.
Output data: (c) OpenStreetMap contributors, ODbL.
"""

from __future__ import annotations

import csv
import math
import sys

import osmium
from shapely import wkb

PARK_LEISURE = {"park", "garden", "playground", "recreation_ground", "nature_reserve"}
CATEGORIES = ("school", "kindergarten", "park", "viewpoint")


def category(tags) -> str | None:
    """The one category a feature belongs to, or None when it is not one of ours."""
    amenity = str(tags.get("amenity") or "")
    if amenity == "school":
        return "school"
    if amenity == "kindergarten":
        return "kindergarten"
    if str(tags.get("leisure") or "") in PARK_LEISURE:
        return "park"
    if str(tags.get("tourism") or "") == "viewpoint":
        return "viewpoint"
    return None


def name_of(tags) -> str:
    return str(tags.get("name:he") or tags.get("name") or "").strip()


def area_m2(geom) -> float:
    """Rough area in square metres at the feature's latitude."""
    return abs(geom.area) * (111_320**2) * math.cos(math.radians(geom.centroid.y))


class Handler(osmium.SimpleHandler):
    def __init__(self) -> None:
        super().__init__()
        self.fab = osmium.geom.WKBFactory()
        self.rows: list[tuple] = []

    def node(self, n) -> None:
        if not n.tags or not n.location.valid():
            return
        cat = category(n.tags)
        if cat:
            self.rows.append(
                (cat, name_of(n.tags), float(n.location.lat), float(n.location.lon), f"n{n.id}", "")
            )

    def area(self, a) -> None:
        if not a.tags:
            return
        cat = category(a.tags)
        if not cat:
            return
        try:
            geom = wkb.loads(self.fab.create_multipolygon(a), hex=True)
        except Exception:  # pragma: no cover - malformed OSM geometry
            return
        if geom.is_empty:
            return
        centre = geom.centroid
        if not geom.contains(centre):
            centre = geom.representative_point()
        area = f"{area_m2(geom):.0f}" if cat == "park" else ""
        self.rows.append((cat, name_of(a.tags), float(centre.y), float(centre.x), f"a{a.id}", area))


def main(src: str, out: str) -> None:
    h = Handler()
    h.apply_file(src, locations=True)
    rows = sorted(h.rows, key=lambda r: (CATEGORIES.index(r[0]), r[1], r[2], r[3]))
    with open(out, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["category", "name", "lat", "lon", "osm_id", "area_m2"])
        w.writerows(rows)
    print("amenities", len(rows), {c: sum(1 for r in rows if r[0] == c) for c in CATEGORIES})


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
