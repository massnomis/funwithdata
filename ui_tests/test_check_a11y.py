#!/usr/bin/env python3
"""Fixture tests for ui_tests/check_a11y.py (no browser needed).

Run: python3 ui_tests/test_check_a11y.py (or pytest ui_tests/)."""
import unittest
from pathlib import Path

import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))

from check_a11y import check_html  # noqa: E402

FIXTURES = Path(__file__).parent / "fixtures"


def codes(name, **kw):
    html = (FIXTURES / name).read_text(encoding="utf-8")
    return [(i.severity, i.code) for i in check_html(html, **kw)]


class TestCheckA11y(unittest.TestCase):
    def test_good_fixture_is_clean(self):
        self.assertEqual(codes("good.html", require_live_summary=True), [])

    def test_bad_fixture_flags_everything(self):
        found = {code for _sev, code in codes("bad.html")}
        expected = {
            "html-lang", "html-dir", "viewport", "viewport-zoom", "h1-count",
            "heading-order", "hebrew-lang", "hebrew-bidi", "img-alt",
            "iframe-title", "link-text", "target-blank", "accessible-name",
            "aria-label-empty", "aria-labelledby", "duplicate-id", "skip-link",
        }
        self.assertEqual(expected - found, set(), f"missing flags: {expected - found}")

    def test_hub_fixture_is_clean(self):
        # The real hub (apps/hub/index.html snapshot): lang/dir stated,
        # footer new-tab link announced, text-only #chip-live announcer.
        self.assertEqual(codes("hub-index.html", require_live_summary=True), [])

    def test_chip_itself_live_is_flagged(self):
        # #chip-up contains links and is rewritten every refresh; making
        # it the live region re-announces links, so it does not satisfy
        # the announcer requirement.
        html = ('<html lang="en" dir="ltr"><head>'
                '<meta name="viewport" content="width=device-width"></head>'
                '<body><a class="skip" href="#m">Skip</a><h1>x</h1>'
                '<span id="chip-up" role="status">11 sites</span></body></html>')
        found = [(i.severity, i.code) for i in
                 check_html(html, require_live_summary=True)]
        self.assertIn(("warn", "live-summary"), found)

    def test_hebrew_in_script_is_not_rendered_text(self):
        # Hebrew string literals in JS are announced via the DOM nodes
        # built from them, not as page text; only rendered text is checked.
        html = ('<html lang="en" dir="ltr"><head>'
                '<meta name="viewport" content="width=device-width"></head>'
                '<body><a class="skip" href="#m">Skip</a><h1>x</h1>'
                '<script>const s = "שלום";</script></body></html>')
        self.assertEqual(check_html(html), [])

    def test_hebrew_inside_lang_he_dir_rtl_passes(self):
        html = ('<html lang="en" dir="ltr"><head>'
                '<meta name="viewport" content="width=device-width"></head>'
                '<body><a class="skip" href="#m">Skip</a><h1>x</h1>'
                '<p lang="he" dir="rtl">שלום 123</p></body></html>')
        self.assertEqual(check_html(html), [])

    def test_zoom_disabled_is_error(self):
        html = ('<html lang="en" dir="ltr"><head>'
                '<meta name="viewport" content="width=device-width, maximum-scale=1">'
                '</head><body><a class="skip" href="#m">Skip</a><h1>x</h1></body></html>')
        self.assertIn(("error", "viewport-zoom"),
                      [(i.severity, i.code) for i in check_html(html)])


if __name__ == "__main__":
    unittest.main(verbosity=2)
