"""Build sources/neighbourhood_names_en.json: OpenStreetMap English names for neighbourhoods.

    python build_neighbourhood_names.py israel-and-palestine-latest.osm.pbf

Reads the neighbourhood polygons in sources/neighbourhoods.geojson (settlement + name, Hebrew) and the
OpenStreetMap features tagged place=neighbourhood, suburb, quarter or city_block that carry a name:en.
A feature is matched to a polygon when its Hebrew name is the same (spelling and a leading 'שכונה' set
aside, as in geo.loose_hood_key) and its point lies inside the polygon or within 300 m of it. No
machine transliteration: a neighbourhood without an OSM name:en gets no entry and shows Hebrew only.

Keys are geo.load_neighbourhoods' keys, "normalised settlement|normalised neighbourhood". The output
is committed, so the app does not need the .pbf (ODbL, © OpenStreetMap contributors) at run time.
Needs pyosmium and shapely (requirements-build.txt).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import geo
import osmium
from shapely import wkb
from shapely.geometry import Point, shape
from urban import normalize

HERE = Path(__file__).resolve().parent
NEIGHBOURHOODS = HERE / "sources" / "neighbourhoods.geojson"
OUT = HERE / "sources" / "neighbourhood_names_en.json"
PLACES = {"neighbourhood", "suburb", "quarter", "city_block"}
MAX_M = 300  # a matched OSM point this close to a polygon (or inside it) counts as the same place


class _Collect(osmium.SimpleHandler):
    """Every named OSM place-feature with a name:en: (hebrew name, english name, lat, lon)."""

    def __init__(self) -> None:
        super().__init__()
        self.rows: list[tuple[str, str, float, float]] = []
        self._fab = osmium.geom.WKBFactory()

    def _add(self, tags, lat: float, lon: float) -> None:
        he, en = tags.get("name"), tags.get("name:en")
        if he and en:
            self.rows.append((he, en.strip(), lat, lon))

    def node(self, n) -> None:
        if n.tags.get("place") in PLACES and n.location.valid():
            self._add(n.tags, n.location.lat, n.location.lon)

    def area(self, a) -> None:
        if a.tags.get("place") in PLACES:
            try:
                g = wkb.loads(self._fab.create_multipolygon(a), hex=True)
            except RuntimeError:
                return
            p = g.representative_point()
            self._add(a.tags, p.y, p.x)


def _metres(pt: Point, geom) -> float:
    return geo._metres(pt, geom)


def build(pbf: Path, out: Path = OUT) -> dict[str, int]:
    doc = json.loads(NEIGHBOURHOODS.read_text(encoding="utf-8"))
    shapes = []
    for feat in doc["features"]:
        p = feat["properties"]
        shapes.append(
            (
                f"{normalize(p['settlement'])}|{normalize(p['name'])}",
                geo.loose_hood_key(p["name"]),
                shape(feat["geometry"]),
            )
        )
    by_name: dict[str, list[tuple[str, str, Point]]] = {}
    collect = _Collect()
    collect.apply_file(str(pbf), locations=False)
    for he, en, lat, lon in collect.rows:
        by_name.setdefault(geo.loose_hood_key(he), []).append((he, en, Point(lon, lat)))

    names: dict[str, str] = {}
    for key, loose, geom in shapes:
        best: tuple[float, str] | None = None
        for _, en, pt in by_name.get(loose, []):
            d = 0.0 if geom.contains(pt) else _metres(pt, geom)
            if d <= MAX_M and (best is None or d < best[0]):
                best = (d, en)
        if best:
            names[key] = best[1]

    out.write_text(
        json.dumps(dict(sorted(names.items())), ensure_ascii=False, indent=0), encoding="utf-8"
    )
    return {"polygons": len(shapes), "osm_named": len(collect.rows), "matched": len(names)}


if __name__ == "__main__":
    print(build(Path(sys.argv[1])))
