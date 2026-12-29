"""A failed outline file must not blank the whole site.

Town shapes load through the optional path (retry, then null) and fall
back to an empty FeatureCollection; neighbourhood shapes are an optional
lazy file. The page states outlines are unavailable with a retry button.
Core figures (meta/towns/national) stay required.
"""

import shutil
import subprocess
from pathlib import Path

import pytest

APP_JS = Path(__file__).resolve().parents[1] / "assets" / "app.js"


@pytest.fixture(scope="module")
def js():
    return APP_JS.read_text(encoding="utf-8")


def test_town_shapes_load_through_optional_path(js):
    assert 'optionalJSON("data/town_shapes.geojson")' in js
    assert 'getJSON("data/town_shapes.geojson")' not in js


def test_hoods_lazy_file_is_optional(js):
    assert 'hoods: { path: "data/hoods.geojson", optional: true' in js


def test_core_figures_stay_required(js):
    for name in ("meta.json", "towns.json", "national.json"):
        assert f'getJSON("data/{name}")' in js


def test_failed_shapes_fall_back_to_empty_collection(js):
    assert "S.shapesUnavailable" in js
    assert 'emptyShapes = { type: "FeatureCollection", features: [] }' in js


def test_unavailable_outlines_are_stated_with_retry(js):
    assert "outlines are unavailable right now" in js
    assert "figures below are unaffected" in js


def test_app_js_parses():
    node = shutil.which("node")
    if not node:
        pytest.skip("node not available")
    result = subprocess.run([node, "--check", str(APP_JS)], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
