"""
Build the town polygons for the choropleth maps.

* Downloads Israel's municipal boundaries (OpenStreetMap admin_level=8:
  cities, local councils and regional councils) from an Overpass mirror.
* Assembles each relation's ways into (multi)polygons, simplifies them to
  ~60 m, and keeps only areas that contain at least one locality from
  assets/city_coords.json (so neighbouring countries' areas drop out).
* Maps every locality (city_key) to the area that contains it, preferring an
  exact name match (a city's own municipality) over point-in-polygon (a
  kibbutz inside its regional council).

Writes assets/areas.geojson and assets/town_areas.json. Run:

    python3.11 supermarkets/tools/build_areas.py [--raw saved_overpass.json]

Map data © OpenStreetMap contributors (ODbL).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import urllib.parse
import urllib.request

from shapely.geometry import LineString, Point, mapping, shape
from shapely.ops import polygonize, unary_union
from shapely.strtree import STRtree

HERE = os.path.dirname(os.path.abspath(__file__))
APP = os.path.dirname(HERE)
sys.path.insert(0, APP)

from config import CITY_COORDS_FILE, norm_city  # noqa: E402

ASSETS = os.path.join(APP, "assets")
MIRRORS = (
    "https://maps.mail.ru/osm/tools/overpass/api/interpreter",
    "https://overpass-api.de/api/interpreter",
    "https://overpass.kumi.systems/api/interpreter",
)
QUERY = (
    "[out:json][timeout:300];"
    'relation["boundary"="administrative"]["admin_level"="8"](29.4,34.2,33.4,35.95);out geom;'
)
SIMPLIFY_DEG = 0.0006  # ~60 m
PREFIXES = ("מועצה אזורית ", "מועצה מקומית ", "עיריית ", "עירית ")


def fetch() -> dict:
    data = urllib.parse.urlencode({"data": QUERY}).encode()
    last = None
    for url in MIRRORS:
        try:
            req = urllib.request.Request(
                url, data=data, headers={"User-Agent": "supermarket-explorer/1.0"}
            )
            with urllib.request.urlopen(req, timeout=400) as resp:
                return json.loads(resp.read())
        except Exception as exc:  # try the next mirror
            last = exc
            print(f"{url}: {exc}", file=sys.stderr)
    raise SystemExit(f"All Overpass mirrors failed: {last}")


def relation_geometry(rel: dict):
    outer, inner = [], []
    for m in rel.get("members", []):
        if m.get("type") != "way" or not m.get("geometry"):
            continue
        coords = [(p["lon"], p["lat"]) for p in m["geometry"]]
        if len(coords) < 2:
            continue
        (inner if m.get("role") == "inner" else outer).append(LineString(coords))
    if not outer:
        return None
    shell = unary_union(list(polygonize(unary_union(outer))))
    if shell.is_empty:
        return None
    if inner:
        holes = unary_union(list(polygonize(unary_union(inner))))
        if not holes.is_empty:
            shell = shell.difference(holes)
    return shell.buffer(0)


def short_name(name: str) -> str:
    for p in PREFIXES:
        if name.startswith(p):
            return name[len(p) :]
    return name


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", help="A saved Overpass JSON response (skips the download)")
    args = ap.parse_args()
    if args.raw:
        with open(args.raw, encoding="utf-8") as f:
            raw = json.load(f)
    else:
        raw = fetch()

    with open(CITY_COORDS_FILE, encoding="utf-8") as f:
        towns = {k: Point(v[1], v[0]) for k, v in json.load(f).items()}

    areas = []
    for rel in raw.get("elements", []):
        tags = rel.get("tags", {})
        geom = relation_geometry(rel)
        if geom is None or geom.is_empty:
            continue
        name_he = tags.get("name:he") or tags.get("name") or ""
        areas.append(
            {
                "id": f"r{rel['id']}",
                "name_he": name_he,
                "short_he": short_name(name_he),
                "name_en": tags.get("name:en") or "",
                "regional": name_he.startswith("מועצה אזורית"),
                "geom": geom,
            }
        )

    tree = STRtree([a["geom"] for a in areas])
    by_name = {}
    for i, a in enumerate(areas):
        by_name.setdefault(norm_city(a["short_he"]), i)

    town_area, used = {}, set()
    for key, pt in towns.items():
        idx = by_name.get(key)
        if idx is None or not areas[idx]["geom"].buffer(0.02).contains(pt):
            hits = [int(i) for i in tree.query(pt, predicate="within")]
            # Several matches (overlapping data): prefer a city over a regional council.
            hits.sort(key=lambda i: (areas[i]["regional"], areas[i]["geom"].area))
            idx = hits[0] if hits else None
        if idx is not None:
            town_area[key] = areas[idx]["id"]
            used.add(idx)

    features = []
    for i in sorted(used):
        a = areas[i]
        g = a["geom"].simplify(SIMPLIFY_DEG, preserve_topology=True)
        gj = json.loads(json.dumps(mapping(g)), parse_float=lambda s: round(float(s), 5))
        c = a["geom"].representative_point()
        features.append(
            {
                "type": "Feature",
                "properties": {
                    "area_id": a["id"],
                    "name_he": a["short_he"],
                    "full_he": a["name_he"],
                    "name_en": a["name_en"],
                    "regional": a["regional"],
                    "lat": round(c.y, 5),
                    "lon": round(c.x, 5),
                },
                "geometry": gj,
            }
        )
    os.makedirs(ASSETS, exist_ok=True)
    with open(os.path.join(ASSETS, "areas.geojson"), "w", encoding="utf-8") as f:
        json.dump(
            {"type": "FeatureCollection", "features": features},
            f,
            ensure_ascii=False,
            separators=(",", ":"),
        )
    with open(os.path.join(ASSETS, "town_areas.json"), "w", encoding="utf-8") as f:
        json.dump(town_area, f, ensure_ascii=False, separators=(",", ":"))
    # Sidecar content-hash version beside the shape file, so the footer
    # provenance line can name the exact file served
    # (shared/shape_version.py). Best-effort: the serve-time seam
    # recomputes the hash from the bytes regardless.
    try:
        sys.path.append(os.path.dirname(os.path.dirname(APP)))
        from shared import shape_version

        shape_version.write_sidecar(os.path.join(ASSETS, "areas.geojson"))
    except Exception as exc:  # noqa: BLE001 - build must not fail on this
        print(f"version sidecar not written: {exc}", file=sys.stderr)
    size = os.path.getsize(os.path.join(ASSETS, "areas.geojson")) / 1e6
    print(
        f"{len(features)} areas ({size:.1f} MB), {len(town_area)} of {len(towns)} localities placed"
    )


if __name__ == "__main__":
    # Keep shape importable for callers that reuse relation_geometry.
    _ = shape
    main()
