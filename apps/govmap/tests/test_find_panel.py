"""Static contract for the Find panel: two labelled forms, no stuck
busy line, a distinct 503 "busy" answer, reserved result height,
LTR-isolated IDs, a disclaimer on block lists and a four-field parcel
card. No network, no browser."""
import pathlib
import re
import unittest

INDEX = (pathlib.Path(__file__).resolve().parents[1] / "index.html").read_text(
    encoding="utf-8"
)


def between(start, end):
    i = INDEX.index(start)
    return INDEX[i:INDEX.index(end, i)]


PANEL = between('id="panel-find"', 'id="panel-about"')
CARD = between("function showParcel", "let findGen")
BLOCK = between("function renderBlockList", "function renderLastFind")


class TwoForms(unittest.TestCase):
    def test_two_labelled_forms(self):
        self.assertEqual(PANEL.count("<form"), 2)
        self.assertIn('<form id="parcel-form" aria-labelledby="parcel-form-h">', PANEL)
        self.assertIn('<form id="place-form" aria-labelledby="place-lbl">', PANEL)
        for field in ("gush-q", "helka-q", "place-q"):
            self.assertRegex(PANEL, rf'<label[^>]* for="{field}"')
            self.assertIn(f'id="{field}"', PANEL)

    def test_single_guessing_box_is_gone(self):
        for gone in ("hero-q", "hero-form", "parseGushParcel", "heroLbl:"):
            self.assertNotIn(gone, INDEX)

    def test_each_form_has_its_own_submit_action(self):
        self.assertIn('getElementById("parcel-form").addEventListener("submit"', INDEX)
        self.assertIn('getElementById("place-form").addEventListener("submit"', INDEX)
        parcel = between('getElementById("parcel-form")', 'getElementById("place-form")')
        self.assertIn("lookupParcel(", parcel)
        self.assertNotIn("searchPlace(", parcel)

    def test_place_search_is_submit_only_and_credited(self):
        self.assertRegex(PANEL, r'id="place-q"[^>]*autocomplete="off"')
        self.assertIn('data-i18n="placeCredit"', PANEL)
        self.assertIn("OpenStreetMap (Nominatim)", PANEL)
        self.assertNotIn('addEventListener("input"', INDEX)
        self.assertNotIn("navigator.geolocation", INDEX)

    def test_gush_alone_is_enough(self):
        self.assertRegex(PANEL, r'id="gush-q"[^>]*required')
        self.assertNotRegex(PANEL, r'id="helka-q"[^>]*required')

    def test_new_strings_in_both_languages(self):
        for key in ("parcelFormH", "parcelCredit", "place", "placePh",
                    "searchPlace", "searchParcel", "placeCredit",
                    "searchBusy", "searchBusyWait"):
            self.assertEqual(len(re.findall(rf"\b{key}:", INDEX)), 2, key)


class BusyAndStale(unittest.TestCase):
    def test_supersede_clears_both_busy_lines(self):
        fn = between("function supersede()", "function findBusy")
        self.assertIn("++findGen", fn)
        self.assertIn("findPending", fn)
        self.assertIn('lastPlace.kind === "busy"', fn)
        self.assertIn("renderPlaceResults()", fn)

    def test_every_action_supersedes(self):
        for start, end in (
            ("async function parcelFromTap", "if (map) map.on(\"click\""),
            ('if (map) map.on("click"', "function featureBounds"),
            ("async function lookupParcel", "function renderPlaceResults"),
            ("async function placeParcel", "async function searchPlace"),
            ("async function searchPlace", 'getElementById("parcel-form")'),
        ):
            self.assertIn("supersede()", between(start, end), start)
        # Nothing bumps the generation behind supersede's back.
        self.assertEqual(INDEX.count("++findGen"), 1)
        self.assertNotIn("findGen++", INDEX)

    def test_lookup_supersedes_before_rejecting_bad_input(self):
        fn = between("async function lookupParcel", "function renderPlaceResults")
        self.assertLess(fn.index("supersede()"), fn.index('showMessage("notFound")'))


class SearchBusy(unittest.TestCase):
    def test_503_is_recognised_with_retry_after(self):
        fn = between("async function fetchJson", "function stateBox")
        self.assertIn("resp.status === 503", fn)
        self.assertIn('resp.headers.get("Retry-After")', fn)
        self.assertLess(fn.index("resp.status === 503"), fn.index("resp.json()"))

    def test_busy_copy_is_distinct_and_manual_retry_only(self):
        self.assertIn("Search is busy", INDEX)
        self.assertIn("החיפוש עמוס", INDEX)
        self.assertEqual(INDEX.count("err.status === 503"), 2)
        hold = between("function holdRetry", "function stateBox")
        self.assertIn("btn.disabled = true", hold)
        self.assertNotIn(".click()", hold)
        self.assertNotIn("retryFn", hold)


class Results(unittest.TestCase):
    def test_result_area_reserves_height(self):
        self.assertRegex(INDEX, r"#find-result \{[^}]*min-height:")
        self.assertIn("max-height: 52%", INDEX)
        self.assertIn('<div id="find-result" aria-live="polite">', PANEL)

    def test_ids_are_ltr_isolated(self):
        self.assertIn('<bdi dir=\'ltr\'>', INDEX)
        self.assertIn("ltr(p.parcel", CARD)
        self.assertIn("ltr(p.gush_num", CARD)
        self.assertIn("ltr(g)", BLOCK)
        self.assertIn("ltr((f.properties || {}).parcel", BLOCK)

    def test_block_list_carries_disclaimer(self):
        self.assertIn('esc(t("disclaimer"))', BLOCK)

    def test_card_has_no_drawn_area(self):
        self.assertNotIn("shape_area", INDEX)
        self.assertNotIn("shapeArea", INDEX)
        self.assertEqual(CARD.count("<dt>"), 2)
        for field in ("p.gush_num", "p.parcel", "p.legal_area", "p.status_text"):
            self.assertIn(field, CARD)


if __name__ == "__main__":
    unittest.main()
