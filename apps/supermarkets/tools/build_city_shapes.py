"""
Build assets/city_shapes.json: the Mapping Aliyah outline of each town.

Mapping Aliyah (mapping_aliyah/data/localities.geojson.gz) draws every place as its own
OSM outline (place area, municipal boundary or residential area), simplified to 10 m, in
WGS84. The supermarket maps shade municipal areas (assets/areas.geojson); this tool gives
each *non-regional* area (a city or local council) the same outline Mapping Aliyah uses,
matched by Hebrew name. Regional councils stay as their council polygon (Mapping Aliyah
treats those as regions, not places) and so do towns with no real outline there (its
approximate circles are not used).

    python3.11 supermarkets/tools/build_city_shapes.py

Writes {area_id: {"outline": ..., "polygons": [ring-lists]}}. Outlines © OpenStreetMap
contributors (ODbL).
"""

from __future__ import annotations

import gzip
import json
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
APP = os.path.dirname(HERE)
sys.path.insert(0, APP)

from config import norm_city  # noqa: E402

ALIYAH = os.path.join(os.path.dirname(APP), "mapping_aliyah", "data", "localities.geojson.gz")
AREAS = os.path.join(APP, "assets", "areas.geojson")
OUT = os.path.join(APP, "assets", "city_shapes.json")
REAL = {"OSM place outline", "OSM municipal boundary", "OSM residential area"}
_LOOSE = re.compile(r"[\"'`״׳\-–־ ]|י(?=י)")


def loose(name: str) -> str:
    """A spelling-tolerant key: no quotes, hyphens, spaces or doubled yod."""
    return _LOOSE.sub("", norm_city(name))


def main() -> None:
    with gzip.open(ALIYAH, "rt", encoding="utf-8") as f:
        places = json.load(f)["features"]
    by: dict[str, dict] = {}
    for feat in places:
        p = feat["properties"]
        if p["outline"] not in REAL:
            continue
        key = loose(p["name_he"])
        cur = by.get(key)
        if cur is None or (p["population"] or 0) > (cur["properties"]["population"] or 0):
            by[key] = feat
    with open(AREAS, encoding="utf-8") as f:
        areas = json.load(f)["features"]
    out, missing = {}, []
    for a in areas:
        p = a["properties"]
        if p["regional"]:
            continue
        feat = by.get(loose(p["name_he"]))
        if feat is None:
            missing.append(p["name_he"])
            continue
        g = feat["geometry"]
        polys = g["coordinates"] if g["type"] == "MultiPolygon" else [g["coordinates"]]
        out[p["area_id"]] = {"outline": feat["properties"]["outline"], "polygons": polys}
    with open(OUT, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, separators=(",", ":"))
    print(f"{len(out)} city shapes; {len(missing)} towns keep their area polygon: {missing}")


if __name__ == "__main__":
    main()
