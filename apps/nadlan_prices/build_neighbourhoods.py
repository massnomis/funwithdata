"""Build sources/neighbourhoods.geojson from the Israel Mapping Center neighbourhood layer.

    python3.11 build_neighbourhoods.py neighbourhoods.geojson

The input is the GeoJSON file of "שכונות — המרכז למיפוי ישראל" from over.org.il (dataset
f6a7046f-921d-4fe2-b82d-b4eadc9c8a9b, govmap layer 22). Each feature has the settlement name
(setl_name) and the neighbourhood name (fname). Features are simplified to about 10 m and their
coordinates rounded. Every feature also gets a stable ``id`` (neighbourhood_ids.py): the
upstream id when the source carries one, else settlement|name|geometry-hash, because
settlement+name alone is not unique — distinct areas share both, and a few polygons have no
settlement at all (flagged ``settlement_unknown``, never guessed). The source's own warning ("for information only, not a valid reference") is
kept in the About tab, not in each feature.

Licence and attribution: see the About tab.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

from shapely.geometry import mapping, shape

import neighbourhood_ids

OUT = Path(__file__).resolve().parent / "sources" / "neighbourhoods.geojson"
TOLERANCE_DEG = 0.0001  # about 10 m


def build(src: Path, out: Path = OUT) -> int:
    doc = json.loads(src.read_text(encoding="utf-8"))
    features = []
    for feat in doc["features"]:
        props = feat.get("properties") or {}
        geom = shape(feat["geometry"]).simplify(TOLERANCE_DEG, preserve_topology=True)
        if geom.is_empty:
            continue
        kept = {
            "settlement": (props.get("setl_name") or "").strip(),
            "name": (props.get("fname") or "").strip(),
        }
        upstream = neighbourhood_ids.upstream_id(props)
        if upstream:
            kept["id"] = upstream
        features.append(
            {"type": "Feature", "properties": kept, "geometry": _round(mapping(geom))}
        )
    neighbourhood_ids.assign_ids(features)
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
    print(f"wrote {build(Path(sys.argv[1]))} neighbourhood polygons to {OUT}")
