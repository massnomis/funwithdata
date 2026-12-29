"""File-served shape version: content hash, labelled, never stale."""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from shared import shape_version  # noqa: E402


def _shape(tmp_path: Path, body: bytes = b'{"type":"FeatureCollection"}') -> Path:
    p = tmp_path / "areas.geojson"
    p.write_bytes(body)
    return p


def test_version_is_labelled_content_hash(tmp_path):
    found = shape_version.file_version(_shape(tmp_path))
    assert found["version_kind"] == "content-hash"
    assert found["version"].startswith("sha256:")
    assert "גיבוב תוכן" in found["version"]
    assert found["sha256"] == shape_version.content_hash(tmp_path / "areas.geojson")


def test_same_bytes_same_version_different_bytes_different(tmp_path):
    a = shape_version.file_version(_shape(tmp_path, b"one"))
    other = tmp_path / "other.geojson"
    other.write_bytes(b"one")
    assert shape_version.file_version(other)["version"] == a["version"]
    other.write_bytes(b"two")
    assert shape_version.file_version(other)["version"] != a["version"]


def test_sidecar_round_trip(tmp_path):
    p = _shape(tmp_path)
    doc = shape_version.write_sidecar(p, built_at="2026-12-29T00:00:00+00:00")
    assert shape_version.sidecar_path(p).exists()
    found = shape_version.file_version(p)
    assert found["version"] == doc["version"]
    assert found["sha256"] == doc["sha256"]


def test_stale_sidecar_never_shown(tmp_path):
    p = _shape(tmp_path, b"old")
    shape_version.write_sidecar(p)
    p.write_bytes(b"new-bytes")  # file replaced, sidecar not rebuilt
    found = shape_version.file_version(p)
    assert found["sha256"] == shape_version.content_hash(p)
    assert "old" not in found["version"]


def test_corrupt_sidecar_falls_back_to_bytes(tmp_path):
    p = _shape(tmp_path)
    shape_version.sidecar_path(p).write_text("{not json", encoding="utf-8")
    found = shape_version.file_version(p)
    assert found["sha256"] == shape_version.content_hash(p)


def test_foreign_sidecar_kind_ignored(tmp_path):
    p = _shape(tmp_path)
    shape_version.sidecar_path(p).write_text(
        json.dumps({"version": "v9", "version_kind": "upstream", "sha256": "x"}),
        encoding="utf-8",
    )
    assert shape_version.file_version(p)["version"] != "v9"


def test_missing_file_is_none(tmp_path):
    assert shape_version.file_version(tmp_path / "nope.geojson") is None
