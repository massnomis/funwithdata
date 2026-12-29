"""Fixture tests for ops/status_text.py. Invented sites only, no live data."""

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from ops.status_text import (  # noqa: E402
    age_words,
    alert_text,
    freshness_label,
    status_line,
    text_direction,
)


class AgeWords(unittest.TestCase):
    def test_buckets(self):
        self.assertEqual(age_words(10), "just now")
        self.assertEqual(age_words(60), "1 minute ago")
        self.assertEqual(age_words(300), "5 minutes ago")
        self.assertEqual(age_words(3600), "1 hour ago")
        self.assertEqual(age_words(3 * 3600), "3 hours ago")
        self.assertEqual(age_words(2 * 86400), "2 days ago")

    def test_unknown_and_future_are_honest(self):
        self.assertEqual(age_words(None), "time unknown")
        self.assertEqual(age_words(-500), "clock looks wrong")

    def test_hebrew(self):
        self.assertEqual(age_words(300, "he"), "לפני 5 דקות")
        self.assertEqual(age_words(3600, "he"), "לפני שעה")


class StatusLine(unittest.TestCase):
    def test_ok_down_stale_unknown(self):
        self.assertEqual(
            status_line("Bus Map", "ok", 120),
            "OK — Bus Map, checked 2 minutes ago.",
        )
        self.assertTrue(status_line("Bus Map", "down", 300).startswith("Down —"))
        stale = status_line("Basket Map", "stale", 3 * 3600)
        self.assertIn("Old data", stale)
        self.assertIn("out of date", stale)
        self.assertIn("no check yet", status_line("Hub", "unknown"))

    def test_placeholder_junk_never_reaches_reader(self):
        for junk in (None, "", "undefined", "NaN", "null"):
            line = status_line(junk, "ok", 60, detail=junk)
            for bad in ("undefined", "NaN", "None", "null"):
                self.assertNotIn(bad, line)

    def test_bad_state_becomes_unknown_not_a_crash(self):
        self.assertIn("Not checked", status_line("Hub", "banana", 60))

    def test_hebrew_line_isolates_latin_name(self):
        line = status_line("Bus Map", "down", 300, lang="he")
        self.assertIn("לא עובד", line)
        self.assertIn("\u2068Bus Map\u2069", line)


class FreshnessAndAlerts(unittest.TestCase):
    def test_freshness_thresholds(self):
        self.assertEqual(freshness_label(60, 600, 3600), "Fresh")
        self.assertEqual(freshness_label(900, 600, 3600), "Getting old")
        self.assertEqual(freshness_label(7200, 600, 3600), "Old data")
        self.assertEqual(freshness_label(None, 600, 3600), "Not checked")

    def test_alert_title_body_and_default_action(self):
        title, body = alert_text("Bus Map", "down", 300)
        self.assertEqual(title, "Down: Bus Map")
        self.assertIn("Check the service status on the PC.", body)

    def test_alert_custom_action_and_hebrew(self):
        title, body = alert_text(
            "Hub", "degraded", 120, action="Restart the hub unit.", lang="he"
        )
        self.assertIn("דורש תשומת לב", title)
        self.assertIn("Restart the hub unit.", body)

    def test_direction(self):
        self.assertEqual(text_direction("he"), "rtl")
        self.assertEqual(text_direction("en"), "ltr")


if __name__ == "__main__":
    unittest.main()
