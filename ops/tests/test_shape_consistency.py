"""ops/shape_consistency.py on fixture files; no network, no live APIs."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location(
    "shape_consistency", ROOT / "ops" / "shape_consistency.py"
)
sc = importlib.util.module_from_spec(spec)
sys.modules["shape_consistency"] = sc  # dataclasses resolve via sys.modules
spec.loader.exec_module(sc)


def square(x=34.0):
    return {
        "type": "Polygon",
        "coordinates": [[[x, 31.0], [x + 0.1, 31.0], [x + 0.1, 31.1], [x, 31.1], [x, 31.0]]],
    }


def write_doc(tmp_path, name, features):
    path = tmp_path / name
    path.write_text(
        json.dumps({"type": "FeatureCollection", "features": features}),
        encoding="utf-8",
    )
    return path


def feature(fid, x=34.0, key="area_id"):
    return {"type": "Feature", "properties": {key: fid}, "geometry": square(x)}


def test_identical_sources_agree(tmp_path):
    a = write_doc(tmp_path, "a.geojson", [feature("r1"), feature("r2", 35.0)])
    b = write_doc(tmp_path, "b.geojson", [feature("r2", 35.0), feature("r1")])
    text, code = sc.report(
        [sc.load_source("file", a, "area_id"), sc.load_source("core", b, "area_id")]
    )
    assert code == 0
    assert "agree outline for outline" in text


def test_changed_outline_is_named(tmp_path):
    a = write_doc(tmp_path, "a.geojson", [feature("r1"), feature("r2", 35.0)])
    b = write_doc(tmp_path, "b.geojson", [feature("r1", 34.5), feature("r2", 35.0)])
    text, code = sc.report(
        [sc.load_source("file", a, "area_id"), sc.load_source("core", b, "area_id")]
    )
    assert code == 2
    assert "MISMATCH" in text and "1 outlines differ" in text and "r1" in text


def test_missing_and_extra_ids_are_named(tmp_path):
    a = write_doc(tmp_path, "a.geojson", [feature("r1"), feature("r2", 35.0)])
    b = write_doc(tmp_path, "b.geojson", [feature("r1"), feature("r3", 36.0)])
    text, code = sc.report(
        [sc.load_source("file", a, "area_id"), sc.load_source("core", b, "area_id")]
    )
    assert code == 2
    assert "only in file: r2" in text and "only in core: r3" in text


def test_different_id_schemes_are_not_called_matching(tmp_path):
    a = write_doc(tmp_path, "a.geojson", [feature("r1")])
    b = write_doc(tmp_path, "b.geojson", [feature(5000, key="code")])
    text, code = sc.report(
        [sc.load_source("areas", a, "area_id"), sc.load_source("nadlan2", b, "code")]
    )
    assert code == 0
    assert "not compared outline by outline" in text
    assert "agree outline for outline" not in text


def test_duplicate_and_geometryless_features_are_problems(tmp_path):
    bad = [
        feature("r1"),
        feature("r1", 35.0),
        {"type": "Feature", "properties": {"area_id": "r2"}, "geometry": None},
        {"type": "Feature", "properties": {}, "geometry": square()},
    ]
    a = write_doc(tmp_path, "a.geojson", bad)
    text, code = sc.report([sc.load_source("file", a, "area_id")])
    assert code == 2
    assert "duplicate area_id r1" in text
    assert "r2 has no geometry" in text
    assert "has no area_id" in text


def test_unreadable_source_exits_1(tmp_path):
    text, code = sc.report([sc.load_source("gone", tmp_path / "nope.geojson", "area_id")])
    assert code == 1
    assert "UNREADABLE" in text


def test_fingerprint_is_order_independent_but_geometry_sensitive(tmp_path):
    a = write_doc(tmp_path, "a.geojson", [feature("r1"), feature("r2", 35.0)])
    b = write_doc(tmp_path, "b.geojson", [feature("r2", 35.0), feature("r1")])
    c = write_doc(tmp_path, "c.geojson", [feature("r1", 34.5), feature("r2", 35.0)])
    fa = sc.load_source("a", a, "area_id").fingerprint
    assert fa == sc.load_source("b", b, "area_id").fingerprint
    assert fa != sc.load_source("c", c, "area_id").fingerprint


def test_main_with_only_extra(tmp_path, capsys):
    a = write_doc(tmp_path, "a.geojson", [feature("r1")])
    code = sc.main(["--only-extra", "--source", f"file={a}:area_id"])
    assert code == 0
    assert "file: 1 towns outlines" in capsys.readouterr().out


def test_composite_ids_and_layer_guard(tmp_path):
    def hood(settlement, name, x=34.0):
        return {"type": "Feature",
                "properties": {"settlement": settlement, "name": name},
                "geometry": square(x)}
    a = write_doc(tmp_path, "a.geojson", [hood("A", "Centre"), hood("B", "Centre", 35.0)])
    src = sc.load_source("hoods", a, "settlement+name", "hoods")
    assert len(src.features) == 2 and not src.problems
    towns = sc.load_source("towns", a, "settlement+name", "towns")
    text, code = sc.report([src, towns])
    assert code == 0 and "agree outline for outline" not in text
