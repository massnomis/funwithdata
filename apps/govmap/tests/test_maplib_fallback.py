"""GovMap map-library failure contract (static, no network).

MapLibre comes from unpkg with SRI (vendoring is an owner decision,
not done here). If that script fails to load, is blocked, or fails
its integrity check, the page must say so plainly (EN+HE, with a
reload retry) and keep the layer list and parcel search working,
instead of the inline script dying on `new maplibregl.Map` and
leaving a silent blank map with a stuck "Loading layers…".
"""

import re
import unittest
from pathlib import Path

INDEX = (Path(__file__).resolve().parents[1] / "index.html").read_text(
    encoding="utf-8"
)


class MapLibFallbackTest(unittest.TestCase):
    def test_maplibre_still_cdn_with_sri_not_vendored(self):
        self.assertIn(
            'src="https://unpkg.com/maplibre-gl@5.24.2/dist/maplibre-gl.js"',
            INDEX,
        )
        self.assertIn("integrity=\"sha384-", INDEX)
        self.assertIn("crossorigin=\"anonymous\" defer", INDEX)

    def test_missing_library_is_caught_not_fatal(self):
        self.assertIn('typeof maplibregl === "undefined"', INDEX)
        self.assertIn("let map = null;", INDEX)
        self.assertIn("map = null; mapBannerShown = true;", INDEX)
        # The old unguarded construction is gone.
        self.assertNotIn("const map = new maplibregl.Map", INDEX)

    def test_failure_banner_visible_with_reload_retry(self):
        self.assertIn('id="map-banner"', INDEX)
        self.assertIn('role="alert"', INDEX)
        self.assertIn("function renderMapBanner()", INDEX)
        self.assertIn('span.textContent = t("mapLibError")', INDEX)
        self.assertIn("location.reload()", INDEX)
        # Re-rendered on language switch, like the feed banner.
        self.assertIn("renderFeedBanner();\n    renderMapBanner();", INDEX)

    def test_banner_string_in_both_languages(self):
        self.assertEqual(len(re.findall(r"\bmapLibError:", INDEX)), 2)
        self.assertIn("The map could not start", INDEX)
        self.assertIn("המפה לא הצליחה להתחיל", INDEX)

    def test_panels_and_search_survive_without_map(self):
        # Startup still runs after a failed map construction.
        self.assertIn("  applyLang();\n  loadLayers();", INDEX)
        # Every later map use is guarded or inside a map-only handler.
        self.assertIn("if (!map || !mapReady) return;", INDEX)
        self.assertIn("(map ? map.getZoom() : startZoom)", INDEX)
        self.assertIn("map ? map.getCenter()", INDEX)
        self.assertIn('if (map) map.on("moveend"', INDEX)
        self.assertIn('if (map) map.on("load"', INDEX)
        self.assertIn('if (map) map.on("click"', INDEX)
        self.assertIn("if (map) map.flyTo(", INDEX)
        self.assertEqual(INDEX.count('map ? map.getSource("highlight") : null'), 2)
        # Parcel bounds no longer need the library at all.
        self.assertIn("function featureBounds(features)", INDEX)
        self.assertNotIn("maplibregl.LngLatBounds", INDEX)

    def test_place_search_fetch_times_out_like_the_rest(self):
        # union: live slice's 15s search timeout kept (one timeout, not two)
        self.assertIn(
            'fetchJson("/api/search?q=" + encodeURIComponent(q), 15000)',
            INDEX,
        )
        # No bare fetch left outside fetchJson itself.
        self.assertEqual(INDEX.count("await fetch("), 1)
        self.assertIn("await fetch(url, { signal: ctrl.signal })", INDEX)

    def test_basemap_origin_preconnected(self):
        self.assertIn(
            '<link rel="preconnect" href="https://tiles.openfreemap.org" '
            "crossorigin>",
            INDEX,
        )
        self.assertIn(
            '<link rel="preconnect" href="https://unpkg.com" crossorigin>',
            INDEX,
        )


if __name__ == "__main__":
    unittest.main()
