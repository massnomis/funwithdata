"""Cool map mode: shared preset, shipped copy, and page wiring stay in sync."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
SHARED = ROOT / "shared" / "map" / "cool-mode.js"
SHIPPED = ROOT / "apps" / "bus_map_prototype" / "public" / "cool-mode.js"
PAGE = ROOT / "apps" / "bus_map_prototype" / "public" / "index.html"


def test_shipped_copy_matches_shared_preset():
    assert SHIPPED.read_bytes() == SHARED.read_bytes()


def test_preset_has_2d_fallback_and_attribution_safe_defaults():
    js = SHARED.read_text()
    assert "prefers-reduced-motion" in js
    assert "fill-extrusion" in js
    assert "buildingsMinZoom" in js  # buildings off at country zoom (perf)
    assert "jerurail" not in js.lower()


def test_page_wires_toggle_and_glow():
    html = PAGE.read_text()
    assert 'id="cool-toggle"' in html
    assert "/cool-mode.js" in html
    assert "ZionCoolMap.attach" in html
    assert "buses-glow" in html
    assert "attributionControl" in html  # OSM attribution stays visible
