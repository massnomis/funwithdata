"""Build sources/municipalities.geojson from OpenStreetMap town and village outlines.

    python build_boundaries.py osm_admin8.geojson

The input is made by extract_osm.py from the Geofabrik Israel and Palestine file: boundary=
administrative admin_level=8 areas, plus place=city/town/village/... areas (with "place" in their
properties). The latter cover villages inside regional councils, and are used only for names that
have no admin_level=8 boundary. Features without a Hebrew name (name:he) are dropped. One feature
per name (several polygons with the same name are merged), simplified to about 30 m.

Licence: OpenStreetMap data, ODbL. Attribution: "© OpenStreetMap contributors".
The extract also contains West Bank localities; their boundaries are contested.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

from geo import town_key
from shapely.geometry import mapping, shape
from shapely.ops import unary_union

OUT = Path(__file__).resolve().parent / "sources" / "municipalities.geojson"
TOLERANCE_DEG = 0.0003  # about 30 m


def build(src: Path, out: Path = OUT) -> int:
    doc = json.loads(src.read_text(encoding="utf-8"))
    groups: dict[str, list] = {}
    villages: dict[str, list] = {}
    for feat in doc["features"]:
        props = feat.get("properties") or {}
        name = props.get("name:he")
        if name:
            into = villages if props.get("place") else groups
            into.setdefault(name.strip(), []).append(shape(feat["geometry"]))
    # a municipal boundary wins over a place outline: the same name, or a spelling variant of it
    # on the same spot (loose spelling alone would also pair different places)
    bounded: dict[str, list] = {}
    for name, geoms in groups.items():
        bounded.setdefault(town_key(name), []).extend(geoms)
    for name, geoms in villages.items():
        same_key = bounded.get(town_key(name), [])
        if name not in groups and not any(g.intersects(b) for g in geoms for b in same_key):
            groups[name] = geoms
    features = []
    for name, geoms in sorted(groups.items()):
        geom = unary_union(geoms).simplify(TOLERANCE_DEG, preserve_topology=True)
        if geom.is_empty:
            continue
        features.append(
            {
                "type": "Feature",
                "properties": {"name": name},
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
    print(f"wrote {build(Path(sys.argv[1]))} boundaries to {OUT}")
