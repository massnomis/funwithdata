"""Map presets frame what their label says; deck identity is stable.

app.py is a Streamlit script, not importable here, so VIEWS is read by
AST and the wiring is checked at source level (same pattern as
test_route_backdrop.py). Longitude span for a Web-Mercator zoom:
span_deg = width_px / (256 * 2**zoom) * 360.
"""

import ast
from pathlib import Path

APP_PATH = Path(__file__).resolve().parents[1] / "app.py"
APP = APP_PATH.read_text(encoding="utf-8")


def _views() -> dict:
    tree = ast.parse(APP)
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(
            isinstance(t, ast.Name) and t.id == "VIEWS" for t in node.targets
        ):
            return {
                k.value: tuple(
                    e.value if isinstance(e, ast.Constant) else None
                    for e in v.elts
                )
                for k, v in zip(node.value.keys, node.value.values, strict=True)
            }
    raise AssertionError("VIEWS not found")


def _span_deg(zoom: float, width_px: int) -> float:
    return width_px / (256 * 2**zoom) * 360


def test_europe_me_preset_is_not_effectively_worldwide():
    lat, lon, zoom = _views()["🌍 Europe & ME"]
    # Desktop map (~1400px inside the 1500px container): Europe + Middle
    # East, not the ~187 degrees zoom 3.4 used to show.
    assert 60 < _span_deg(zoom, 1400) < 120
    # Phone (~390px): still a region, and Israel (lon ~35) stays in frame
    # from the preset centre.
    phone_span = _span_deg(zoom, 390)
    assert phone_span > 20
    assert lon - phone_span / 2 < 35 < lon + phone_span / 2
    assert 35 < lat < 50


def test_presets_are_ordered_tight_to_wide():
    views = _views()
    zooms = [views[k][2] for k in ("🇮🇱 Israel", "🌍 Europe & ME", "🌐 World")]
    assert zooms == sorted(zooms, reverse=True)


def test_deck_layers_have_stable_ids():
    # Without explicit ids pydeck mints a random UUID per construction and
    # every refresh recreates all layers instead of updating in place.
    for layer_id in (
        "live-range",
        "trails",
        "routes",
        "world-dots",
        "airports",
        "planes",
        "military",
    ):
        assert f'id="{layer_id}"' in APP


def test_chart_keys_and_as_of_description_force_repaint():
    assert 'key="fr_map"' in APP
    assert 'key="fr_military_map"' in APP
    # Spec changes every refresh even if the feed is frozen.
    assert 'description=f"Sky Radar map, data as of {as_of}"' in APP
    assert "as_of=now" in APP
