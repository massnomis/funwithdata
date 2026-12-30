"""Static contract: parcel/place lookups show busy/slow/error states
with a retry of the exact action, and superseded lookups cannot
overwrite newer ones. No network, no browser."""
import pathlib
import unittest

INDEX = (pathlib.Path(__file__).resolve().parents[1] / "index.html").read_text()


class ParcelFlowStates(unittest.TestCase):
    def test_busy_and_slow_named_for_lookups(self):
        self.assertIn("function findBusy(gen, retryFn)", INDEX)
        self.assertIn('stateBox(box, "findingParcel", null)', INDEX)
        self.assertIn('stateBox(box, "findingSlow", retryFn)', INDEX)
        self.assertIn("SLOW_AFTER_MS", INDEX)

    def test_generation_guard_on_every_lookup_path(self):
        # tap, block/parcel lookup, place search, place->parcel
        self.assertGreaterEqual(INDEX.count("= supersede();"), 4)
        self.assertGreaterEqual(INDEX.count("gen !== findGen"), 3)
        self.assertIn("pgen !== findGen", INDEX)

    def test_errors_are_distinct_and_retry_exact_action(self):
        self.assertIn('findError(gen, "parcelError", () => parcelFromTap(lngLat), err)', INDEX)
        self.assertIn('findError(gen, "parcelError", () => lookupParcel(g, parcel), err)', INDEX)
        self.assertIn('"placeError"', INDEX)  # key form, re-renders on lang switch
        self.assertIn("() => searchPlace(q)", INDEX)
        # the old generic dead-end is gone from lookup paths
        self.assertNotIn('showMessage(t("error"))', INDEX)

    def test_place_search_has_timeout_and_busy_line(self):
        self.assertIn('fetchJson("/api/search?q=" + encodeURIComponent(q), 15000)', INDEX)
        self.assertIn('t("searchingPlace")', INDEX)
        self.assertNotIn('await fetch("/api/search', INDEX)

    def test_empty_states_stay_distinct(self):
        for key in ("noParcel", "notFound", "noPlace", "noPlaceParcel", "tapHint"):
            # key form: showMessage(key)/lastPlace key, translated at render
            self.assertIn(f'"{key}"', INDEX)

    def test_new_strings_both_languages(self):
        for key in ("findingParcel", "findingSlow", "parcelError",
                    "searchingPlace", "placeError"):
            self.assertEqual(INDEX.count(key + ":"), 2, key)


if __name__ == "__main__":
    unittest.main()
