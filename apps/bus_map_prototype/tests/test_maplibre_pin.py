"""MapLibre CDN pin: patched version + SRI on both map pages.

4.7.1 carries CVE-2026-85061 (attribution XSS, fixed in 5.24.1).
The hashes are sha384 of the unpkg 5.24.2 dist files; if the version
moves, recompute them from the served files, never copy from a page.
"""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
PAGES = [
    ROOT / "apps" / "nadlan2" / "index.html",
    ROOT / "apps" / "bus_map_prototype" / "public" / "index.html",
]
CSS_URL = "https://unpkg.com/maplibre-gl@5.24.2/dist/maplibre-gl.css"
CSS_SRI = "sha384-uTttxo/aOKbdE5RlD/SPzSDoDmNvGlUYPjONi2MN/b7c9HPSvW07OIuyP7uL6jxK"
JS_URL = "https://unpkg.com/maplibre-gl@5.24.2/dist/maplibre-gl.js"
JS_SRI = "sha384-X6kbdejl82fAIaiA17OIV7LfhWyT6rQvwuUjE6h1+vcrMM+DMjVkzy6lgHDrNksF"


def test_map_pages_pin_patched_maplibre_with_sri():
    for page in PAGES:
        html = page.read_text()
        for needle in (CSS_URL, CSS_SRI, JS_URL, JS_SRI):
            assert needle in html, (page, needle)
        assert html.count('crossorigin="anonymous"') >= 2, page
        assert "maplibre-gl@4." not in html, page
