"""GovMap feed error/empty/slow state contract (static, no network).

The page is one inline script; these tests pin the visitor-visible
behaviour: a failed, empty or slow GeoServer answer says so on screen
with a retry instead of sitting on "Loading…" forever, WMS tile
failures raise a banner, and the status panel states plainly that no
layer freshness date is published.
"""

import re
import unittest
from pathlib import Path

INDEX = (Path(__file__).resolve().parents[1] / "index.html").read_text(
    encoding="utf-8"
)


class FeedStateTest(unittest.TestCase):
    def test_layers_failure_is_visible_with_retry_not_stuck_loading(self):
        self.assertIn('layersState = "error"', INDEX)
        self.assertIn('stateBox(box, "layersError", loadLayers)', INDEX)
        # The old failure path (empty list renders as loading) is gone.
        self.assertNotIn("if (!layers.length)", INDEX)

    def test_layers_empty_and_slow_states(self):
        self.assertIn('layersState = layers.length ? "ready" : "empty"', INDEX)
        self.assertIn('stateBox(box, "layersEmpty", loadLayers)', INDEX)
        self.assertIn("const SLOW_AFTER_MS = 4000", INDEX)
        self.assertIn('layersSlow ? "layersSlow" : "loading"', INDEX)

    def test_layer_list_loads_without_waiting_for_basemap(self):
        # loadLayers() runs at startup; map load only gates drawing.
        self.assertIn("  applyLang();\n  loadLayers();", INDEX)
        self.assertIn("if (!map || !mapReady) return;", INDEX)
        self.assertIn("mapReady = true;", INDEX)

    def test_status_failure_and_slow_states_with_retry(self):
        self.assertIn('stateBox(box, "statusError", loadStatus)', INDEX)
        self.assertIn('statusSlow ? "statusSlow" : "loading"', INDEX)
        self.assertNotIn("panel keeps its loading text", INDEX)

    def test_fetches_time_out_instead_of_hanging(self):
        self.assertIn('fetchJson("/api/layers", 10000)', INDEX)
        self.assertIn('fetchJson("/api/status", 15000)', INDEX)
        self.assertIn('fetchJson("/api/wfs?" + qs, 20000)', INDEX)
        self.assertIn("ctrl.abort()", INDEX)

    def test_wms_tile_failure_raises_banner_with_retry(self):
        self.assertIn('id="feed-banner"', INDEX)
        self.assertIn('e.sourceId.startsWith("wms-")', INDEX)
        self.assertIn("reloadActiveLayers()", INDEX)
        self.assertIn("map.removeSource(id)", INDEX)

    def test_status_panel_states_layer_freshness_plainly(self):
        self.assertIn("statusChecked", INDEX)
        self.assertIn(
            "Layer update dates are not published by the open feed", INDEX
        )
        self.assertIn("doc.checked_at", INDEX)

    def test_new_strings_exist_in_both_languages(self):
        for key in (
            "layersSlow", "layersError", "layersEmpty", "statusSlow",
            "statusError", "feedError", "statusChecked", "retry", "dismiss",
        ):
            self.assertEqual(
                len(re.findall(rf"\b{key}:", INDEX)), 2, key
            )


if __name__ == "__main__":
    unittest.main()
