"""Extract admin_level=8 boundaries from an OSM PBF file (needs pyosmium: pip install osmium).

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
fab = osmium.geom.WKBFactory()
feats = []


class H(osmium.SimpleHandler):
    def area(self, a):
        t = a.tags
        if t.get("boundary") != "administrative" or t.get("admin_level") != "8":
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
                },
                "geometry": mapping(g),
            }
        )


h = H()
h.apply_file(SRC, locations=True)
with open(OUT, "w", encoding="utf-8") as handle:
    json.dump(
        {"type": "FeatureCollection", "features": feats},
        handle,
        ensure_ascii=False,
    )
print("features", len(feats))
