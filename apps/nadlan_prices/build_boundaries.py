"""Build sources/municipalities.geojson from OpenStreetMap town and village outlines.

    python build_boundaries.py osm_admin8.geojson

The input is made by extract_osm.py from the Geofabrik Israel and Palestine file: boundary=
administrative admin_level=8 areas, plus place=city/town/village/... areas (with "place" in their
properties). The latter cover villages inside regional councils, and are used only for names that
have no admin_level=8 boundary. A last pass gives landuse=residential areas ("landuse" in their
properties) to towns that still have no outline: see residential_shapes. Features without a Hebrew name (name:he) are dropped. One feature
per name (several polygons with the same name are merged), simplified to about 30 m.

Licence: OpenStreetMap data, ODbL. Attribution: "© OpenStreetMap contributors".
The extract also contains West Bank localities; their boundaries are contested.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

from geo import _metres, town_key
from shapely.geometry import Point, mapping, shape
from shapely.ops import unary_union

OUT = Path(__file__).resolve().parent / "sources" / "municipalities.geojson"
TOLERANCE_DEG = 0.0003  # about 30 m
NAMED_RADIUS_M = 3000  # a residential area named like the town must be this close to its point
NEAR_M = 250  # an unnamed residential area counts if it holds the point or lies this close
MAX_UNNAMED_KM2 = 2.0  # a bigger unnamed blob is a neighbourhood or a city, not this town
_HEBREW = __import__("re").compile("[\u0590-\u05ff]")


def _km2(geom) -> float:
    return geom.area * 111 * 111 * 0.85  # degrees squared to km squared at Israel's latitude


def _area_name(props: dict) -> str:
    """The Hebrew name of a residential area, from name:he or else from name; '' when unnamed."""
    for k in ("name:he", "name"):
        v = (props.get(k) or "").strip()
        if v and _HEBREW.search(v):
            return v
    return ""


def _name_matches(area_name: str, town: str) -> bool:
    """The area is named like the town: the same key, or the town's words are all in the area's name."""
    if town_key(area_name) == town_key(town):
        return True
    words = {town_key(w) for w in area_name.split()}
    return all(town_key(w) in words for w in town.split())


def residential_shapes(
    areas: list[tuple[str, object]], towns: dict[str, tuple[float, float]]
) -> dict[str, list]:
    """Pick landuse=residential areas as outlines for towns with none. Returns town -> polygons.

    ``areas`` is (Hebrew name or '', polygon); ``towns`` is town name -> (lat, lon). Each area goes
    to at most one town. A named area is taken by the town it is named after when it lies within
    3 km of the town's point (all such areas for that name, merged). Failing that, the nearest
    unnamed area that holds the point or is within 250 m, only if smaller than 2 km², so a big
    residential blob never becomes a town's shape. Areas named after another place are never used
    by proximity.
    """
    taken: set[int] = set()
    out: dict[str, list] = {}
    pts = {t: Point(lon, lat) for t, (lat, lon) in towns.items()}
    # pass 1: by name, nearest town first so a shared name goes to the closer one
    for t, pt in sorted(pts.items()):
        hits = [
            (i, g)
            for i, (n, g) in enumerate(areas)
            if n and i not in taken and _name_matches(n, t) and _metres(pt, g) <= NAMED_RADIUS_M
        ]
        if hits:
            taken.update(i for i, _ in hits)
            out[t] = [g for _, g in hits]
    # pass 2: unnamed areas by proximity; an area wanted by two towns goes to the closer one
    wants: dict[int, tuple[float, str]] = {}
    for t, pt in pts.items():
        if t in out:
            continue
        for i, (n, g) in enumerate(areas):
            if n or i in taken or _km2(g) > MAX_UNNAMED_KM2:
                continue
            d = _metres(pt, g)
            if d <= NEAR_M and (i not in wants or d < wants[i][0]):
                wants[i] = (d, t)
    best: dict[str, tuple[float, int]] = {}
    for i, (d, t) in wants.items():
        if (
            t not in best
            or d < best[t][0]
            or (d == best[t][0] and _km2(areas[i][1]) < _km2(areas[best[t][1]][1]))
        ):
            best[t] = (d, i)
    for t, (_, i) in best.items():
        out[t] = [areas[i][1]]
    return out


def build(src: Path, out: Path = OUT, towns: dict[str, tuple[float, float]] | None = None) -> int:
    doc = json.loads(src.read_text(encoding="utf-8"))
    groups: dict[str, list] = {}
    villages: dict[str, list] = {}
    for feat in doc["features"]:
        props = feat.get("properties") or {}
        name = props.get("name:he")
        if name and props.get("landuse") != "residential":
            into = villages if props.get("place") else groups
            into.setdefault(name.strip(), []).append(shape(feat["geometry"]))
    # a municipal boundary wins over a place outline: the same name, or a spelling variant of it
    # on the same spot (loose spelling alone would also pair different places)
    bounded: dict[str, list] = {}
    for name, geoms in groups.items():
        bounded.setdefault(town_key(name), []).extend(geoms)
    residential = [
        (_area_name(f["properties"]), shape(f["geometry"]))
        for f in doc["features"]
        if (f.get("properties") or {}).get("landuse") == "residential"
    ]
    for name, geoms in villages.items():
        same_key = bounded.get(town_key(name), [])
        if name not in groups and not any(g.intersects(b) for g in geoms for b in same_key):
            groups[name] = geoms
    # last resort: residential areas for towns that still have no outline
    approx: set[str] = set()
    if towns:
        # a loose spelling match counts only if that outline is near the town: אחווה is not אחיה
        left = {
            t: (lat, lon)
            for t, (lat, lon) in towns.items()
            if not any(
                _metres(Point(lon, lat), g) <= NAMED_RADIUS_M
                for n, geoms in groups.items()
                if town_key(n) == town_key(t)
                for g in geoms
            )
        }
        for name, geoms in residential_shapes(residential, left).items():
            groups[name] = geoms
            approx.add(name)
    features = []
    for name, geoms in sorted(groups.items()):
        geom = unary_union(geoms).simplify(TOLERANCE_DEG, preserve_topology=True)
        if geom.is_empty:
            continue
        features.append(
            {
                "type": "Feature",
                "properties": {
                    "name": name,
                    **({"source": "residential"} if name in approx else {}),
                },
                "geometry": _round(mapping(geom)),
            }
        )
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(
        json.dumps(
            {"type": "FeatureCollection", "features": features},
            ensure_ascii=False,
            separators=(",", ":"),
        ),
        encoding="utf-8",
    )
    return len(features)


def _round(obj):
    if isinstance(obj, float):
        return round(obj, 5)
    if isinstance(obj, list):
        return [_round(x) for x in obj]
    if isinstance(obj, dict):
        return {k: _round(v) for k, v in obj.items()}
    return obj


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    from db import Store

    _t = Store().places_table("settlement", "buy", "all").dropna(subset=["lat", "lon"])
    _towns = {r.settlement_name: (r.lat, r.lon) for r in _t.itertuples()}
    print(f"wrote {build(Path(sys.argv[1]), towns=_towns)} boundaries to {OUT}")
