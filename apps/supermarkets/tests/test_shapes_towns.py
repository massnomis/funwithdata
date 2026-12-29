"""shapes.areas_doc wiring: file by default, core only when the env says so."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import shapes  # noqa: E402


def test_areas_doc_defaults_to_the_file(monkeypatch):
    monkeypatch.delenv("ZIONDATA_TOWNS_SOURCE", raising=False)
    doc, source = shapes.areas_doc_with_source()
    assert source == "file"
    assert len(doc["features"]) > 200
    assert doc["features"][0]["properties"]["area_id"].startswith("r")


def test_areas_doc_core_mode_falls_back_when_core_is_down(monkeypatch):
    # A dead core URL and no token: the visitor still gets the file areas.
    monkeypatch.setenv("ZIONDATA_TOWNS_SOURCE", "core")
    monkeypatch.setenv("ZIONDATA_CORE_URL", "http://127.0.0.1:9")
    monkeypatch.delenv("ZION_API_TOKEN", raising=False)
    monkeypatch.delenv("ZIONDATA_CLIENT_CACHE_DIR", raising=False)
    # Fresh adapter, so no last-good document from another test answers.
    monkeypatch.setattr(shapes.towns, "_default", shapes.towns.TownsAdapter())
    doc, source = shapes.areas_doc_with_source()
    assert source == "file"
    assert len(doc["features"]) > 200


def test_city_shapes_reads_the_file():
    shapes_doc = shapes.city_shapes()
    assert len(shapes_doc) > 100
    sample = next(iter(shapes_doc.values()))
    assert "polygons" in sample


def test_areas_provenance_names_the_file_and_unknown_version(monkeypatch):
    monkeypatch.delenv("ZIONDATA_TOWNS_SOURCE", raising=False)
    monkeypatch.setattr(shapes.towns, "_default", shapes.towns.TownsAdapter())
    prov = shapes.areas_provenance()
    assert prov["source"] == "file"
    assert prov["version"] is None
    assert "הקובץ המקומי" in prov["line_he"]
    assert "גרסת הגבולות אינה ידועה" in prov["line_he"]


def test_footer_boundaries_line_is_rtl_hebrew(monkeypatch):
    monkeypatch.delenv("ZIONDATA_TOWNS_SOURCE", raising=False)
    monkeypatch.setattr(shapes.towns, "_default", shapes.towns.TownsAdapter())
    import ui

    out = ui.boundaries_line_html()
    assert 'lang="he" dir="rtl"' in out
    assert "מקור גבולות היישובים" in out
