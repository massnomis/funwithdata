"""Build geo.sqlite from the repo's shape files.

Run from the repo root:  python3 -m shared.build_geo_store [--out PATH] [--no-verify]

Each source is its own layer (table layer_<name>), so no site's visible output changes: a layer
is read back as the same GeoJSON the source file held. Verification re-reads every layer and
compares it with its source; a mismatch fails the build and nothing is written.
"""

from __future__ import annotations

import argparse
import glob
import gzip
import hashlib
import json
import os
import sqlite3
import sys
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from shared import geom
from shared.geostore import GeoStore, layer_table
from shared.layers import city_shapes_to_collection
from shared.names import match_key

REPO = Path(__file__).resolve().parents[1]
DEFAULT_OUT = Path("~/funwithdata-data/geo.sqlite").expanduser()


def _read_geojson(path: Path) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8") as f:
        doc = json.load(f)
    meta = {k: v for k, v in doc.items() if k not in ("type", "features")}
    return meta, list(doc["features"])


def _read_city_shapes(path: Path) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """supermarkets' city_shapes.json (id -> {outline, polygons}) as one feature per id."""
    with open(path, encoding="utf-8") as f:
        doc = city_shapes_to_collection(json.load(f))
    return {}, doc["features"]


def _parcel_files(kind: str) -> list[Path]:
    pattern = str(REPO / "nadlan_prices" / "history_data" / "parcels" / f"*_{kind}.geojson.gz")
    return [Path(p) for p in sorted(glob.glob(pattern))]


@dataclass
class Layer:
    name: str
    files: Callable[[], list[Path]]
    reader: Callable[[Path], tuple[dict[str, Any], list[dict[str, Any]]]] = _read_geojson
    name_fields: tuple[str, ...] = ()
    per_file_ids: bool = False  # parcels and blocks: one file per town, ids prefixed by file
    notes: list[str] = field(default_factory=list)


LAYERS: tuple[Layer, ...] = (
    Layer(
        "mapping_aliyah_localities",
        lambda: [REPO / "mapping_aliyah/data/localities.geojson.gz"],
        name_fields=("name_he", "name", "name_en"),
    ),
    Layer(
        "supermarkets_areas",
        lambda: [REPO / "supermarkets/assets/areas.geojson"],
        name_fields=("name_he", "full_he", "name_en"),
    ),
    Layer(
        "supermarkets_city_shapes",
        lambda: [REPO / "supermarkets/assets/city_shapes.json"],
        reader=_read_city_shapes,
    ),
    Layer(
        "nadlan_municipalities",
        lambda: [REPO / "nadlan_prices/sources/municipalities.geojson"],
        name_fields=("name",),
    ),
    Layer(
        "nadlan_neighbourhoods",
        lambda: [REPO / "nadlan_prices/sources/neighbourhoods.geojson"],
        name_fields=("settlement", "name"),
    ),
    Layer(
        "nadlan_hood_prices",
        lambda: [REPO / "nadlan_prices/history_data/hood_prices_1y.geojson.gz"],
        name_fields=("town", "hood"),
    ),
    Layer("nadlan_parcels", lambda: _parcel_files("parcels"), per_file_ids=True),
    Layer("nadlan_blocks", lambda: _parcel_files("blocks"), per_file_ids=True),
)


def _display(path: Path) -> str:
    try:
        return str(path.relative_to(REPO))
    except ValueError:
        return path.name


def _sha256(paths: list[Path]) -> str:
    digest = hashlib.sha256()
    for path in paths:
        digest.update(path.name.encode())
        digest.update(path.read_bytes())
    return digest.hexdigest()


def _rows(layer: Layer) -> tuple[dict[str, Any], list[tuple[str, dict[str, Any], dict[str, Any]]]]:
    """(top-level meta, [(feature_id, properties, geometry)]) for a layer, read from its files."""
    meta: dict[str, Any] = {}
    rows: list[tuple[str, dict[str, Any], dict[str, Any]]] = []
    for path in layer.files():
        file_meta, features = layer.reader(path)
        meta = meta or file_meta
        prefix = path.name.split("_")[0] + "-" if layer.per_file_ids else ""
        for i, feat in enumerate(features):
            rows.append((f"{prefix}{i}", feat["properties"], feat["geometry"]))
    return meta, rows


def _insert_layer(db: sqlite3.Connection, layer: Layer, files: list[Path]) -> int:
    table = layer_table(layer.name)
    db.execute(
        f"CREATE TABLE {table} (id INTEGER PRIMARY KEY, feature_id TEXT NOT NULL UNIQUE, "
        "props TEXT NOT NULL, geom BLOB NOT NULL, minx REAL, miny REAL, maxx REAL, maxy REAL)"
    )
    meta, rows = _rows(layer)
    geom_types: set[str] = set()
    for fid, props, geometry in rows:
        shp = geom.from_geojson(geometry)
        geom_types.add(shp.geom_type)
        minx, miny, maxx, maxy = geom.bbox(shp)
        db.execute(
            f"INSERT INTO {table} (feature_id, props, geom, minx, miny, maxx, maxy) "
            "VALUES (?, ?, ?, ?, ?, ?, ?)",
            (
                fid,
                json.dumps(props, ensure_ascii=False),
                geom.to_wkb(shp),
                minx,
                miny,
                maxx,
                maxy,
            ),
        )
        for field_name in layer.name_fields:
            name = props.get(field_name)
            if isinstance(name, str) and match_key(name):
                db.execute(
                    "INSERT INTO names (layer, feature_id, key, name) VALUES (?, ?, ?, ?)",
                    (layer.name, fid, match_key(name), name),
                )
    db.execute(f"CREATE INDEX idx_{layer.name}_bbox ON {table} (maxx, minx, maxy, miny)")
    db.execute(
        "INSERT INTO layers (name, source, sha256, features, geom_types, meta, built_at) "
        "VALUES (?, ?, ?, ?, ?, ?, ?)",
        (
            layer.name,
            ";".join(_display(p) for p in files),
            _sha256(files),
            len(rows),
            json.dumps(sorted(geom_types)),
            json.dumps(meta, ensure_ascii=False),
            datetime.now(UTC).isoformat(timespec="seconds"),
        ),
    )
    return len(rows)


def _verify(db_path: Path, layer: Layer, files: list[Path]) -> int:
    """Count features that differ from their source. Zero means the layer round-trips exactly."""
    store = GeoStore(db_path)
    got = store.layer(layer.name)
    if got is None:
        return -1
    want_meta, want_rows = _rows(layer)
    want = []
    for _fid, props, geometry in want_rows:
        want.append({"type": "Feature", "properties": props, "geometry": _normal(geometry)})
    have = got["features"]
    bad = sum(1 for a, b in zip(want, have, strict=False) if a != b)
    bad += abs(len(want) - len(have))
    meta = {k: v for k, v in got.items() if k not in ("type", "features")}
    if meta != want_meta:
        bad += 1
    return bad


def _normal(geometry: dict[str, Any]) -> dict[str, Any]:
    return geom.to_geojson(geom.from_geojson(geometry))


def build(out: Path, verify: bool = True) -> int:
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(out.name + ".tmp")
    if tmp.exists():
        tmp.unlink()
    db = sqlite3.connect(tmp)
    try:
        db.executescript(
            """
            CREATE TABLE layers (name TEXT PRIMARY KEY, source TEXT NOT NULL, sha256 TEXT NOT NULL,
                features INTEGER NOT NULL, geom_types TEXT NOT NULL, meta TEXT NOT NULL,
                built_at TEXT NOT NULL);
            CREATE TABLE names (layer TEXT NOT NULL, feature_id TEXT NOT NULL,
                key TEXT NOT NULL, name TEXT NOT NULL);
            CREATE INDEX idx_names_key ON names (key, layer);
            """
        )
        plan = []
        for layer in LAYERS:
            files = layer.files()
            missing = [p for p in files if not p.exists()]
            if not files or missing:
                raise SystemExit(f"{layer.name}: missing source {missing or 'none found'}")
            count = _insert_layer(db, layer, files)
            plan.append((layer, files, count))
            print(f"{layer.name:28s} {count:7d} features", flush=True)
        db.commit()
    finally:
        db.close()
    if verify:
        bad_total = 0
        for layer, files, _count in plan:
            bad = _verify(tmp, layer, files)
            bad_total += max(bad, 0) + (1 if bad < 0 else 0)
            print(f"verify {layer.name:22s} mismatches={bad}", flush=True)
        if bad_total:
            tmp.unlink(missing_ok=True)
            raise SystemExit(f"verification failed: {bad_total} mismatched layers/features")
    os.replace(tmp, out)
    print(f"wrote {out} ({out.stat().st_size / 1e6:.1f} MB)")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--no-verify", action="store_true")
    args = parser.parse_args(argv)
    return build(args.out, verify=not args.no_verify)


if __name__ == "__main__":
    sys.exit(main())
