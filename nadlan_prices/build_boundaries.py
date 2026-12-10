"""Build sources/municipalities.geojson from OpenStreetMap admin_level=8 boundaries.

    python build_boundaries.py osm_admin8.geojson

The input is an extract of OSM relations with boundary=administrative and admin_level=8, with their
Hebrew name (name:he) in the properties. Extract it from the Geofabrik Israel and Palestine file with
extract_osm.py. Features without a Hebrew name are dropped. One feature per name (several polygons
with the same name are merged), simplified to about 30 m.

Licence: OpenStreetMap data, ODbL. Attribution: "© OpenStreetMap contributors".
The extract also contains West Bank localities; their boundaries are contested.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

from shapely.geometry import mapping, shape
from shapely.ops import unary_union

OUT = Path(__file__).resolve().parent / "sources" / "municipalities.geojson"
TOLERANCE_DEG = 0.0003  # about 30 m


def build(src: Path, out: Path = OUT) -> int:
    doc = json.loads(src.read_text(encoding="utf-8"))
    groups: dict[str, list] = {}
    for feat in doc["features"]:
        name = (feat.get("properties") or {}).get("name:he")
        if name:
            groups.setdefault(name.strip(), []).append(shape(feat["geometry"]))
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
