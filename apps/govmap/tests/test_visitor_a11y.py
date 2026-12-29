"""GovMap visitor operability contract (static, no network).

Pins the phone/keyboard/language-switch behaviour a visitor hits:
44px tap targets, a visible keyboard focus ring, a first-screen
hint on phones (where the layer panel starts collapsed and its
intro is hidden), a skip route to parcel search, and a language
toggle that re-renders whatever result is already open instead of
leaving the parcel card / block list / place results in the old
language.
"""

import re
import unittest
from pathlib import Path

INDEX = (Path(__file__).resolve().parents[1] / "index.html").read_text(
    encoding="utf-8"
)
CSS = INDEX[INDEX.index("<style>"):INDEX.index("</style>")]
APPLY_LANG = INDEX[INDEX.index("function applyLang()"):]
APPLY_LANG = APPLY_LANG[:APPLY_LANG.index(
    "document.getElementById(\"lang-toggle\").addEventListener")]


class TapTargetTest(unittest.TestCase):
    def test_controls_are_at_least_44px_tall(self):
        for selector in (
            "nav button, #lang-toggle",
            ".panel-toggle",
            ".layer-more",
            ".primary",
            ".results button",
            ".feed-banner button, .state-retry",
            'input[type="number"], input[type="search"]',
        ):
            rule = CSS[CSS.index(selector):]
            rule = rule[:rule.index("}")]
            self.assertIn("min-height: 44px", rule, selector)

    def test_layer_rows_and_map_controls_are_tappable(self):
        self.assertIn(".layer-row { display: flex;", CSS)
        row = CSS[CSS.index(".layer-row { display: flex;"):]
        self.assertIn("min-height: 44px", row[:row.index("}")])
        # MapLibre's own zoom/geolocate buttons default to ~29px.
        self.assertIn(".maplibregl-ctrl-group button", CSS)
        ctrl = CSS[CSS.index(".maplibregl-ctrl-group button"):]
        ctrl = ctrl[:ctrl.index("}")]
        self.assertIn("width: 44px", ctrl)
        self.assertIn("height: 44px", ctrl)

    def test_keyboard_focus_is_visible(self):
        self.assertIn(":focus-visible", CSS)
        rule = CSS[CSS.index(":focus-visible"):]
        self.assertIn("outline: 3px solid", rule[:rule.index("}")])


class FirstScreenTest(unittest.TestCase):
    def test_phone_hint_button_opens_parcel_search(self):
        self.assertIn('id="map-hint"', INDEX)
        self.assertIn('data-i18n="mapHint"', INDEX)
        self.assertIn(
            'getElementById("map-hint").addEventListener("click", openFindAndFocus)',
            INDEX,
        )
        helper = INDEX[INDEX.index("function openFindAndFocus()"):]
        helper = helper[:helper.index("}")]
        self.assertIn('showPanel("find")', helper)
        self.assertIn('getElementById("hero-q").focus()', helper)
        # Phone-only: on desktop the open layer panel already
        # carries the tap hint in its intro.
        phone = CSS[CSS.index("@media (max-width: 640px)"):]
        self.assertIn("#map-hint { display: block;", phone)
        base = CSS[CSS.index("#map-hint {"):]
        self.assertIn("display: none", base[:base.index("}")])

    def test_skip_route_to_parcel_search(self):
        self.assertIn('id="skip-find"', INDEX)
        self.assertIn('data-i18n="skipFind"', INDEX)
        self.assertIn(
            'getElementById("skip-find").addEventListener("click", openFindAndFocus)',
            INDEX,
        )


class LanguageSwitchTest(unittest.TestCase):
    def test_open_result_re_renders_in_new_language(self):
        self.assertIn("let lastFind = null;", INDEX)
        self.assertIn("renderLastFind();", APPLY_LANG)
        self.assertIn("renderPlaceResults();", APPLY_LANG)
        # Re-rendering must not yank the visitor to the Find panel
        # if they toggled language while reading About.
        self.assertIn("showParcel(lastFind.feature, lastFind.lngLat, false)", INDEX)
        self.assertIn("showMessage(lastFind.key, false)", INDEX)

    def test_messages_are_stored_as_keys_not_rendered_text(self):
        # A message stored as already-translated text can never
        # switch language; every caller passes the i18n key.
        self.assertNotIn("showMessage(t(", INDEX)
        for key in ("tapHint", "noParcel", "notFound", "noPlaceParcel"):  # generic "error" superseded by parcelError/placeError+retry
            self.assertIn(f'showMessage("{key}")', INDEX, key)
        self.assertIn("esc(t(key))", INDEX)

    def test_block_list_and_place_results_re_render(self):
        self.assertIn('lastFind = { kind: "block"', INDEX)
        self.assertIn("function renderBlockList(", INDEX)
        self.assertIn("let lastPlace = null;", INDEX)
        self.assertIn("function renderPlaceResults()", INDEX)

    def test_title_and_landmark_labels_switch_too(self):
        self.assertIn('document.title = t("docTitle");', APPLY_LANG)
        self.assertIn('setAttribute("aria-label", t("navLabel"))', APPLY_LANG)  # live navLabel kept
        self.assertIn('setAttribute("aria-label", t("mapLabel"))', APPLY_LANG)

    def test_new_strings_exist_in_both_languages(self):
        for key in ("mapHint", "skipFind", "docTitle", "navLabel", "mapLabel"):
            self.assertEqual(len(re.findall(rf"\b{key}:", INDEX)), 2, key)


if __name__ == "__main__":
    unittest.main()
