"""Stable ids for neighbourhood polygons. Stdlib only, no I/O.

Settlement+name is not a key: the Mapping Center layer has distinct
areas sharing both (16 pairs in the 2026-12 build), and two polygons
have no settlement at all. Every feature therefore gets an ``id`` at
build time (build_neighbourhoods.py); geo.py and
check_neighbourhoods.py use the same rules here so the three cannot
drift apart.

Id scheme, in order:

1. Upstream id, when the source feature carries one (any of
   UPSTREAM_ID_FIELDS, non-blank): ``imc:<value>``. Preserved verbatim
   so a future source refresh keeps identity even if a polygon is
   redrawn or renamed.
2. Otherwise derived: ``<settlement>|<name>|<geometry hash>`` where the
   hash is the first 12 hex chars of sha256 over the canonical JSON of
   the (simplified, rounded) geometry as written to the file. Same
   input rebuilds to the same id, in any feature order. A redrawn
   polygon gets a new id — that is honest: without an upstream id we
   cannot prove it is the same area.
3. Blank settlement is never guessed: the settlement part becomes
   ``unknown-settlement`` and the feature is flagged
   ``settlement_unknown: true``. It can be drawn and counted, but it
   joins to no town.

Collisions: two features deriving the same id are byte-identical in
settlement, name and geometry — true duplicates. assign_ids() keeps
the first id and suffixes later ones ``-2``, ``-3`` in input order so
ids stay unique, and check_neighbourhoods.py still fails the file on
the identical geometry, so the duplication is fixed upstream rather
than silently absorbed. The same suffixing applies if an upstream id
repeats.
"""

from __future__ import annotations

import hashlib
import json

UPSTREAM_ID_FIELDS = ("objectid", "OBJECTID", "fid", "FID", "gid", "uid", "id")
UNKNOWN_SETTLEMENT = "unknown-settlement"


def geometry_digest(geometry: dict) -> str:
    canonical = json.dumps(geometry, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:12]


def upstream_id(properties: dict) -> str | None:
    for field in UPSTREAM_ID_FIELDS:
        value = properties.get(field)
        if value is not None and str(value).strip():
            return f"imc:{str(value).strip()}"
    return None


def derive_id(settlement: str, name: str, geometry: dict) -> str:
    place = settlement.strip() or UNKNOWN_SETTLEMENT
    return f"{place}|{name.strip()}|{geometry_digest(geometry)}"


def feature_id(properties: dict, geometry: dict) -> str:
    """The id a feature should carry: upstream if present, else derived."""
    return upstream_id(properties) or derive_id(
        properties.get("settlement") or "", properties.get("name") or "", geometry
    )


def assign_ids(features: list[dict]) -> list[dict]:
    """Set properties.id (and settlement_unknown) on each feature, in place.

    Ids are unique on return; exact collisions get -2/-3 suffixes in
    input order (see module docstring).
    """
    seen: dict[str, int] = {}
    for feat in features:
        props = feat.setdefault("properties", {})
        # an id already on the feature is identity, kept verbatim
        base = str(props.get("id") or "").strip() or feature_id(props, feat["geometry"])
        count = seen.get(base, 0) + 1
        seen[base] = count
        props["id"] = base if count == 1 else f"{base}-{count}"
        if not (props.get("settlement") or "").strip():
            props["settlement_unknown"] = True
        else:
            props.pop("settlement_unknown", None)
    return features
