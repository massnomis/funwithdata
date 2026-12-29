"""Static contract: Hebrew/a11y slice. Localized aria-labels, title,
open-card language re-render, focus visibility, touch targets."""
import pathlib
import unittest

INDEX = (pathlib.Path(__file__).resolve().parents[1] / "index.html").read_text()


class A11yHebrew(unittest.TestCase):
    def test_localized_aria_labels(self):
        self.assertIn('id="sections-nav"', INDEX)
        self.assertIn('setAttribute("aria-label", t("navLabel"))', INDEX)
        self.assertIn('getElementById("map").setAttribute("aria-label", t("mapLabel"))',
                      INDEX)
        self.assertIn('t("togglePanel")', INDEX)
        self.assertIn('t("layerDetailsFor")', INDEX)
        for key in ("docTitle", "navLabel", "mapLabel", "togglePanel",
                    "layerDetailsFor"):
            self.assertEqual(INDEX.count(key + ":"), 2, key)

    def test_panel_toggles_control_named_panels(self):
        for panel in ("panel-layers", "panel-find", "panel-about"):
            self.assertIn(f'aria-controls="{panel}"', INDEX)
        self.assertIn('"layer-card-" + layer.name', INDEX)

    def test_title_and_open_card_follow_language(self):
        self.assertIn('document.title = t("docTitle")', INDEX)
        self.assertIn("lastParcelView = { feature, lngLat }", INDEX)
        self.assertIn('!document.getElementById("panel-find").hidden', INDEX)
        # empty/error clears it: no resurrection on language switch
        self.assertGreaterEqual(INDEX.count("lastParcelView = null"), 2)

    def test_focus_visible_and_touch_targets(self):
        self.assertIn(":focus-visible { outline: 3px solid", INDEX)
        self.assertIn("header :focus-visible", INDEX)
        self.assertIn("min-height: 40px", INDEX)

    def test_place_results_announced(self):
        self.assertIn('id="place-results" aria-live="polite"', INDEX)


if __name__ == "__main__":
    unittest.main()
