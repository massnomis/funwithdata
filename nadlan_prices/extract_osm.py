"""Extract town and village outlines from an OSM PBF file: admin_level=8 boundaries and place areas (needs pyosmium: pip install osmium).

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
        if not admin and place not in PLACES:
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
                },
                "geometry": mapping(g),
            }
        )


h = H()
h.apply_file(SRC, locations=True)
json.dump(
    {"type": "FeatureCollection", "features": feats},
    open(OUT, "w", encoding="utf-8"),
    ensure_ascii=False,
)
print("features", len(feats))
