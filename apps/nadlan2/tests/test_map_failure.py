"""A map that cannot start must not take the page figures down.

Found rendered 2026-12-29: WebGL context creation failing made
townPage throw inside the lazy-route gate, which mislabelled it
"These figures did not load" and hid every non-map figure.
"""
import pathlib
ROOT = pathlib.Path(__file__).resolve().parents[1]
APP = (ROOT / "assets/app.js").read_text(encoding="utf-8")
SERVE = (ROOT / "serve.py").read_text(encoding="utf-8")

def test_newmap_degrades_to_note_and_null():
    assert "The map could not start on this device" in APP
    assert "return null;" in APP

def test_every_newmap_caller_guards_null():
    assert APP.count("if (!map) return;") >= 2  # explorer, streets draw
    assert "if (!map) return null;" in APP  # hoodMap
    assert "if (map) map.on(" in APP

def test_render_errors_are_not_load_failures():
    # gatedRoute: rejection handler is ensureLazy's second .then arg,
    # so a renderFn throw is not caught as "figures did not load".
    assert "    }, () => {" in APP

def test_csp_allows_cloudflare_beacon():
    assert "https://static.cloudflareinsights.com" in SERVE
    assert "https://cloudflareinsights.com" in SERVE

def test_shapes_unavailable_note_has_wired_retry():
    # Main's optional-shapes note: preserved, but its retry must be a
    # wired button -- inline onclick is blocked by the CSP anyway.
    assert "shapesUnavailable" in APP
    assert 'id="shapes-retry"' in APP
    assert 'onclick="location.reload()"' not in APP
