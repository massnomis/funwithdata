"""Shared MapLibre polygon component: copies match, behaviour is pinned.

Static apps ship a byte-identical copy of shared/map/polygons.js because
their serving root is their own folder. The node smoke test runs the real
component against a fake MapLibre map: layer stack, selected-ring filter,
tap/hover callbacks, idempotent re-add (style reload), remove.
"""

import json
import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
CANONICAL = ROOT / "shared" / "map" / "polygons.js"
COPIES = (ROOT / "apps" / "nadlan2" / "assets" / "polygons.js",)


def test_app_copies_match_shared():
    for copy in COPIES:
        assert copy.read_bytes() == CANONICAL.read_bytes(), f"{copy} drifted"


def test_polygons_default_is_solid():
    # Samuel 2026-12-28: green->red shading, no half-shading. The shared
    # component default fill must be solid; nadlan2 hand-rolls its layers
    # today (SOLID_OPACITY = 1 in app.js) and ships this copy for parity.
    src = CANONICAL.read_text(encoding="utf-8")
    assert "opts.fillOpacity != null ? opts.fillOpacity : 1" in src
    app = (ROOT / "apps" / "nadlan2" / "assets" / "app.js").read_text(encoding="utf-8")
    assert "SOLID_OPACITY = 1" in app


SMOKE = """
const ZionPolygons = require(process.argv[1]);
const layers = {}, sources = {}, handlers = {};
const map = {
  getLayer: (id) => layers[id], getSource: (id) => sources[id],
  addSource: (id, s) => { sources[id] = { ...s, setData(d) { this.data = d; } }; },
  addLayer: (l) => { layers[l.id] = l; },
  removeLayer: (id) => { delete layers[id]; },
  removeSource: (id) => { delete sources[id]; },
  setFilter: (id, f) => { layers[id].filter = f; },
  on: (ev, layer, fn) => { handlers[ev + ":" + layer] = fn; },
  getCanvas: () => ({ style: {} }),
};
let clicked = null, hovered = "unset";
const fc = { type: "FeatureCollection", features: [{ properties: { id: 7 } }] };
const h = ZionPolygons.add(map, {
  id: "hoods", data: fc, color: ["get", "color"],
  selected: { property: "id" },
  onClick: (f) => { clicked = f.properties.id; },
  onHover: (f) => { hovered = f ? f.properties.id : null; },
});
const again = ZionPolygons.add(map, { id: "hoods", data: fc });
console.log(JSON.stringify({
  layers: Object.keys(layers), source: h.sourceId, sameHandle: again === h,
  selFilter0: layers["hoods-sel"].filter,
  fillOpacity: layers["hoods-fill"].paint["fill-opacity"],
  lineOpacity: layers["hoods-line"].paint["line-opacity"],
}));
h.setSelected(7);
handlers["click:hoods-fill"]({ features: fc.features });
handlers["mousemove:hoods-fill"]({ features: fc.features });
handlers["mouseleave:hoods-fill"]({});
console.log(JSON.stringify({
  selFilter: layers["hoods-sel"].filter, clicked, hovered,
}));
h.setData({ type: "FeatureCollection", features: [] });
h.remove();
console.log(JSON.stringify({ afterRemove: Object.keys(layers), sources: Object.keys(sources) }));
"""


@pytest.mark.skipif(not shutil.which("node"), reason="node not available")
def test_polygons_component_behaviour():
    out = subprocess.run(
        ["node", "-e", SMOKE, str(CANONICAL)],
        capture_output=True, text=True, timeout=30, check=True,
    )
    first, second, third = (json.loads(line) for line in out.stdout.splitlines())
    assert first["layers"] == ["hoods-fill", "hoods-line", "hoods-sel"]
    assert first["source"] == "hoods-src" and first["sameHandle"] is True
    assert first["selFilter0"] == ["==", ["get", "id"], "__zion_none__"]
    assert first["fillOpacity"] == 1.0  # solid fills by default, no half-shading
    assert first["lineOpacity"] == 1.0
    assert second == {
        "selFilter": ["==", ["get", "id"], "7"],
        "clicked": 7,
        "hovered": None,  # mouseleave clears hover after mousemove set it
    }
    assert third == {"afterRemove": [], "sources": []}
