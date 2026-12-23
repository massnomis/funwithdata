"""Extract town and village outlines from an OSM PBF file (needs pyosmium: pip install osmium).

Three kinds of area are written: admin_level=8 boundaries, place=city/town/village/hamlet areas
(these carry a "place" property), and landuse=residential areas (closed ways and multipolygon
relations; they carry "landuse": "residential"). The residential areas are the only outline some
small communities have; build_boundaries.py uses them last, for towns with no other outline.

    python extract_osm.py israel-and-palestine-latest.osm.pbf osm_admin8.geojson

Licence of the output: ODbL, (c) OpenStreetMap contributors.
"""

import json
import sys

import osmium
from shapely import wkb
from shapely.geometry import mapping

SRC = sys.argv[1]
OUT = sys.argv[2]
PLACES = {"city", "town", "village", "hamlet", "isolated_dwelling"}
fab = osmium.geom.WKBFactory()
feats = []


class H(osmium.SimpleHandler):
    def area(self, a):
        t = a.tags
        admin = t.get("boundary") == "administrative" and t.get("admin_level") == "8"
        place = "" if admin else t.get("place", "")
        if place not in PLACES:
            place = ""
        residential = not admin and not place and t.get("landuse") == "residential"
        if not admin and place not in PLACES and not residential:
            return
        try:
            g = wkb.loads(fab.create_multipolygon(a), hex=True)
        except Exception as e:
            print("skip", a.id, e, file=sys.stderr)
            return
        feats.append(
            {
                "type": "Feature",
                "properties": {
                    "osm_id": a.id,
                    "name:he": t.get("name:he", ""),
                    "name": t.get("name", ""),
                    **({"place": place} if place else {}),
                    **({"landuse": "residential"} if residential else {}),
                },
                "geometry": mapping(g),
            }
        )


h = H()
h.apply_file(SRC, locations=True)
with open(OUT, "w", encoding="utf-8") as out:
    json.dump({"type": "FeatureCollection", "features": feats}, out, ensure_ascii=False)
print("features", len(feats))
