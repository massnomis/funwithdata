"""GovMap parcel card contract (static, no network).

The card must carry its caveats beside the figures: the graphic-only /
not-legal-proof disclaimer (already on main, pinned here so it cannot
quietly leave the card) and an honest retrieval line saying when this
page fetched the parcel from GovMap's open feed — labelled retrieval
time only, never the layer's update date, which GovMap does not
publish. Answers may come from a short cache, and the wording says so.
"""

import re
import unittest
from pathlib import Path

INDEX = (Path(__file__).resolve().parents[1] / "index.html").read_text(
    encoding="utf-8"
)
CARD = INDEX[INDEX.index("function showParcel"):INDEX.index("function showMessage")]


class ParcelCardTest(unittest.TestCase):
    def test_disclaimer_renders_inside_card_beside_figures(self):
        self.assertIn('esc(t("legalArea"))', CARD)
        self.assertIn(
            '"<p class=\'disclaimer\'>" + esc(t("disclaimer")) + "</p>"', CARD
        )
        self.assertLess(CARD.index('t("legalArea")'), CARD.index('t("disclaimer")'))
        self.assertIn("graphic reference only", INDEX)
        self.assertIn("not legal proof", INDEX)

    def test_retrieval_line_renders_in_card_above_disclaimer(self):
        self.assertIn("retrievedLine +", CARD)
        self.assertLess(CARD.index("retrievedLine"), CARD.index('t("disclaimer")'))
        self.assertIn('t("parcelFetched").replace("{time}", retrievedText)', CARD)

    def test_retrieval_stamp_is_fetch_time_not_click_time(self):
        # Stamped on the features when the WFS answer arrives, so a
        # parcel picked later from a block list keeps its fetch time.
        wfs = INDEX[INDEX.index("async function wfsFetch"):]
        wfs = wfs[: wfs.index("async function parcelAt")]
        self.assertIn('fetchJson("/api/wfs?" + qs, 20000)', wfs)
        # Server upstream fetch time preferred (cache-honest); receipt
        # time only as fallback. Supersedes the receipt-only stamp.
        self.assertIn("const retrievedAt = doc._upstreamFetchedAt || Date.now();", wfs)
        self.assertIn("f._retrievedAt = retrievedAt", wfs)
        self.assertLess(wfs.index("fetchJson"), wfs.index("Date.now()"))
        self.assertIn("feature._retrievedAt", CARD)

    def test_retrieval_time_shows_date_and_time_and_is_optional(self):
        self.assertIn('day: "numeric"', CARD)
        self.assertIn('hour: "2-digit"', CARD)
        # No stamp, no line — never a fabricated time.
        self.assertIn('const retrievedText = feature._retrievedAt', CARD)
        self.assertIn(': "";', CARD)

    def test_wording_is_honest_about_what_the_time_means(self):
        self.assertIn("Fetched from GovMap's open feed on {time}", INDEX)
        self.assertIn("retrieval time only, not the layer's update date", INDEX)
        self.assertIn("GovMap publishes none", INDEX)
        self.assertIn("short cache", INDEX)
        self.assertNotIn("layer updated at", INDEX.lower())

    def test_new_string_exists_in_both_languages(self):
        self.assertEqual(len(re.findall(r"\bparcelFetched:", INDEX)), 2)


if __name__ == "__main__":
    unittest.main()
