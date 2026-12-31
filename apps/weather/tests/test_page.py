"""Static checks on the page: Hebrew/RTL, touch targets, states, attribution."""

from __future__ import annotations

import re
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PAGE = (ROOT / "index.html").read_text(encoding="utf-8")


def strings(lang: str) -> set[str]:
    start = PAGE.index(f"    {lang}: {{")
    block = PAGE[start : PAGE.index("'},", start) + 1]
    return set(re.findall(r"(?:[{,]|^)\s*([A-Za-z]+):'", block, re.M))


class PageTests(unittest.TestCase):
    def test_both_languages_have_the_same_strings(self):
        self.assertGreater(len(strings("en")), 30)
        self.assertEqual(strings("en"), strings("he"))

    def test_every_marked_element_has_a_string(self):
        for key in re.findall(r'data-(?:i|ph)="([A-Za-z]+)"', PAGE):
            self.assertIn(key, strings("en"), key)

    def test_rtl_toggle(self):
        self.assertIn("dir = lang === 'he' ? 'rtl' : 'ltr'", PAGE)
        self.assertIn('id="lang"', PAGE)
        self.assertIn('[dir="rtl"] .ramp', PAGE)

    def test_touch_targets(self):
        self.assertIn("button, input { font: inherit; min-height: 44px; }", PAGE)

    def test_states_and_honest_labels(self):
        for needle in ("t('loading')", "t('unavailable')", "t('retry')", "t('stale')",
                       "t('fetched')", "approx"):
            self.assertIn(needle, PAGE)

    def test_attribution(self):
        for needle in ("Weather data by Open-Meteo.com", "CC BY 4.0", "RainViewer",
                       "Hebcal", "OpenStreetMap contributors", "OpenFreeMap"):
            self.assertIn(needle, PAGE)

    def test_cdn_scripts_are_pinned_with_integrity(self):
        tags = re.findall(r"<(?:script|link)[^>]+https://unpkg\.com[^>]*>", PAGE)
        self.assertEqual(len(tags), 2)
        for tag in tags:
            self.assertIn('integrity="sha384-', tag)
            self.assertIn("@5.24.2/", tag)

    def test_location_stays_in_the_browser(self):
        self.assertNotRegex(PAGE, r"api/[a-z]+\?[^'\"`]*(lat|lon)=")


if __name__ == "__main__":
    unittest.main()
