"""The geo store: one read-only SQLite file, one table per layer.

Each layer table holds one row per feature: feature_id, props (JSON), geom (WKB) and the bbox
columns minx, miny, maxx, maxy (indexed). A ``layers`` table records each source file's hash;
a ``names`` table holds the folded place names for ``/names``.
"""

from __future__ import annotations

import hashlib
import json
import sqlite3
from collections.abc import Iterable
from pathlib import Path
from typing import Any

from shared import geom
from shared.names import match_key

# Keys of a layer's top-level document that are not features (kept, so a layer round-trips).
FEATURE_KEYS = ("type", "features")


def layer_table(name: str) -> str:
    if not name.replace("_", "").isalnum() or not name.islower():
        raise ValueError(f"bad layer name: {name!r}")
    return f"layer_{name}"


def source_digest(paths: Iterable[str | Path]) -> str:
    """The fingerprint of a layer's source files: their names and bytes. Stored with each layer, so
    a reader can tell whether the store was built from the files it has now."""
    digest = hashlib.sha256()
    for path in map(Path, paths):
        digest.update(path.name.encode())
        digest.update(path.read_bytes())
    return digest.hexdigest()


class GeoStore:
    def __init__(self, path: str | Path) -> None:
        self.path = Path(path).expanduser()

    def exists(self) -> bool:
        return self.path.is_file()

    def _connect(self) -> sqlite3.Connection:
        return sqlite3.connect(f"file:{self.path}?mode=ro", uri=True, check_same_thread=False)

    def layers(self) -> list[dict[str, Any]]:
        with self._connect() as db:
            rows = db.execute(
                "SELECT name, features, geom_types, built_at FROM layers ORDER BY name"
            ).fetchall()
        return [
            {"name": n, "features": f, "geom_types": json.loads(t), "built_at": b}
            for n, f, t, b in rows
        ]

    def digest(self, name: str) -> str | None:
        """The fingerprint of the files a layer was built from; None for an unknown layer."""
        with self._connect() as db:
            row = db.execute("SELECT sha256 FROM layers WHERE name = ?", (name,)).fetchone()
        return None if row is None else row[0]

    def _layer_meta(self, db: sqlite3.Connection, name: str) -> dict[str, Any] | None:
        row = db.execute("SELECT meta FROM layers WHERE name = ?", (name,)).fetchone()
        return None if row is None else json.loads(row[0])

    def layer(self, name: str, bbox: tuple[float, ...] | None = None) -> dict[str, Any] | None:
        """A GeoJSON FeatureCollection for one layer, optionally only features touching a bbox."""
        table = layer_table(name)
        with self._connect() as db:
            meta = self._layer_meta(db, name)
            if meta is None:
                return None
            if bbox is None:
                rows = db.execute(f"SELECT feature_id, props, geom FROM {table} ORDER BY id")
            else:
                minx, miny, maxx, maxy = bbox
                rows = db.execute(
                    f"SELECT feature_id, props, geom FROM {table} "
                    "WHERE maxx >= ? AND minx <= ? AND maxy >= ? AND miny <= ? ORDER BY id",
                    (minx, maxx, miny, maxy),
                )
            features = [_feature(props, wkb) for _fid, props, wkb in rows.fetchall()]
        doc = {"type": "FeatureCollection", "features": features}
        doc.update(meta)
        return doc

    def feature(self, name: str, feature_id: str) -> dict[str, Any] | None:
        table = layer_table(name)
        with self._connect() as db:
            row = db.execute(
                f"SELECT feature_id, props, geom FROM {table} WHERE feature_id = ?", (feature_id,)
            ).fetchone()
        if row is None:
            return None
        return {**_feature(row[1], row[2]), "id": row[0]}

    def lookup(
        self, lat: float, lon: float, layers: list[str] | None = None
    ) -> list[dict[str, Any]]:
        """Every feature whose polygon covers the point, layer by layer."""
        hits: list[dict[str, Any]] = []
        names = layers or [row["name"] for row in self.layers()]
        with self._connect() as db:
            for name in names:
                table = layer_table(name)
                rows = db.execute(
                    f"SELECT feature_id, props, geom FROM {table} "
                    "WHERE minx <= ? AND maxx >= ? AND miny <= ? AND maxy >= ?",
                    (lon, lon, lat, lat),
                ).fetchall()
                for fid, props, wkb in rows:
                    if geom.covers_point(geom.from_wkb(wkb), lat, lon):
                        hits.append({"layer": name, "id": fid, "properties": json.loads(props)})
        return hits

    def names(self, q: str, layer: str | None = None, limit: int = 20) -> list[dict[str, str]]:
        """Features whose folded name equals the folded query; else whose name starts with it."""
        key = match_key(q)
        if not key:
            return []
        sql = "SELECT layer, feature_id, name FROM names WHERE {where} ORDER BY layer, feature_id LIMIT ?"
        clause, args = ("key = ?", [key])
        with self._connect() as db:
            if layer:
                clause += " AND layer = ?"
                args.append(layer)
            rows = db.execute(sql.format(where=clause), (*args, limit)).fetchall()
            if not rows:
                clause, args = ("substr(key, 1, ?) = ?", [len(key), key])
                if layer:
                    clause += " AND layer = ?"
                    args.append(layer)
                rows = db.execute(sql.format(where=clause), (*args, limit)).fetchall()
        return [{"layer": lyr, "id": fid, "name": nm} for lyr, fid, nm in rows]


def _feature(props: str, wkb: bytes) -> dict[str, Any]:
    """A feature as the source file had it: type, properties, geometry; no extra keys."""
    return {
        "type": "Feature",
        "properties": json.loads(props),
        "geometry": geom.to_geojson(geom.from_wkb(wkb)),
    }
