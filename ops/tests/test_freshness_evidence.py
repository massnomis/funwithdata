"""Fixture tests for ops/freshness_evidence.py. No network: fetchers are
injected fakes, and URL validation is tested by rejection only."""

import importlib.util
import json
import pathlib
import unittest
from datetime import datetime, timedelta, timezone

_MODULE = pathlib.Path(__file__).resolve().parents[1] / "freshness_evidence.py"
_spec = importlib.util.spec_from_file_location("freshness_evidence", _MODULE)
fe = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(fe)

NOW = datetime(2026, 12, 29, 8, 0, tzinfo=timezone.utc)


def iso(**kw):
    return (NOW - timedelta(**kw)).isoformat().replace("+00:00", "Z")


class ClassificationTests(unittest.TestCase):
    def test_fresh_within_limit(self):
        r = fe.capture_site(
            {"name": "a", "timestamp": iso(minutes=3), "limit_hours": 1}, NOW)
        self.assertEqual(r["status"], "fresh")
        self.assertIn("updated 3 minutes ago - fresh", fe.site_wording(r))

    def test_stale_beyond_limit_is_named_stale(self):
        r = fe.capture_site(
            {"name": "a", "timestamp": iso(days=2), "limit_hours": 6}, NOW)
        self.assertEqual(r["status"], "stale")
        self.assertIn("STALE", fe.site_wording(r))

    def test_exactly_at_limit_is_fresh_one_second_over_is_stale(self):
        self.assertEqual(fe.classify(3600, 3600), "fresh")
        self.assertEqual(fe.classify(3601, 3600), "stale")

    def test_missing_timestamp_is_unknown_never_fresh(self):
        r = fe.capture_site({"name": "a", "limit_hours": 1}, NOW)
        self.assertEqual(r["status"], "unknown")
        self.assertIn("do not treat as fresh", fe.site_wording(r))

    def test_unparseable_timestamp_is_unknown(self):
        r = fe.capture_site(
            {"name": "a", "timestamp": "yesterday-ish", "limit_hours": 1}, NOW)
        self.assertEqual(r["status"], "unknown")

    def test_future_timestamp_is_unknown_not_fresh(self):
        future = (NOW + timedelta(hours=2)).isoformat()
        r = fe.capture_site(
            {"name": "a", "timestamp": future, "limit_hours": 24}, NOW)
        self.assertEqual(r["status"], "unknown")
        self.assertIn("in the future", r["reason"])

    def test_no_limit_means_age_shown_but_not_called_fresh(self):
        r = fe.capture_site({"name": "a", "timestamp": iso(minutes=1)}, NOW)
        self.assertEqual(r["status"], "unknown")
        self.assertEqual(r["age_seconds"], 60)
        self.assertIn("not called fresh", fe.site_wording(r))

    def test_zero_or_negative_limit_never_fresh(self):
        self.assertEqual(fe.classify(0, 0), "unknown")
        self.assertEqual(fe.classify(0, -5), "unknown")
        self.assertEqual(fe.classify(None, 3600), "unknown")


class TimestampParsingTests(unittest.TestCase):
    def test_zulu_and_offset_and_epoch_agree(self):
        z, _ = fe.parse_timestamp("2026-12-29T08:00:00Z")
        off, _ = fe.parse_timestamp("2026-12-29T10:00:00+02:00")
        epoch, _ = fe.parse_timestamp(z.timestamp())
        self.assertEqual(z, off)
        self.assertEqual(z, epoch)

    def test_date_only_is_midnight_utc_and_says_so(self):
        when, note = fe.parse_timestamp("2026-12-08")
        self.assertEqual(when.hour, 0)
        self.assertIn("date only", note)

    def test_extract_finds_nested_meta_and_names_field(self):
        when, note = fe.extract_timestamp(
            {"meta": {"built_at": "2026-12-29T07:00:00Z"}})
        self.assertEqual(when.hour, 7)
        self.assertIn("built_at", note)

    def test_extract_without_timestamp_field_is_unknown(self):
        when, note = fe.extract_timestamp({"deals_through": "2026-09-17"})
        self.assertIsNone(when)
        self.assertIn("no timestamp field", note)


class FetchGuardTests(unittest.TestCase):
    def test_external_url_refused(self):
        for url in ("https://nadlan2.ziondata.link/data/meta.json",
                    "http://example.com/meta.json",
                    "ftp://127.0.0.1/meta.json"):
            with self.assertRaises(ValueError):
                fe.validate_local_url(url)

    def test_loopback_urls_allowed(self):
        for url in ("http://127.0.0.1:8785/data/meta.json",
                    "http://localhost:8790/health",
                    "http://[::1]:8790/health"):
            self.assertEqual(fe.validate_local_url(url), url)

    def test_fetch_failure_is_unknown_with_error_named(self):
        def boom(url, timeout=10.0):
            raise OSError("connection refused")
        r = fe.capture_site(
            {"name": "a", "url": "http://127.0.0.1:9/x", "limit_hours": 1},
            NOW, fetcher=boom)
        self.assertEqual(r["status"], "unknown")
        self.assertIn("connection refused", fe.site_wording(r))

    def test_fake_fetch_records_timing_and_age(self):
        def fake(url, timeout=10.0):
            return {"built_at": iso(minutes=30)}, 0.042
        r = fe.capture_site(
            {"name": "a", "url": "http://127.0.0.1:8785/data/meta.json",
             "limit_hours": 24}, NOW, fetcher=fake)
        self.assertEqual(r["status"], "fresh")
        self.assertEqual(r["fetch_seconds"], 0.042)
        self.assertEqual(r["age_seconds"], 1800)


class ReportTests(unittest.TestCase):
    def test_cycle_within_and_over_budget_wording(self):
        within = fe.cycle_wording(
            {"seconds": 12.5, "budget_seconds": 180})
        over = fe.cycle_wording({"seconds": 200, "budget_seconds": 180})
        self.assertIn("headroom", within)
        self.assertIn("OVER", over)
        self.assertIn("falling behind", over)

    def test_report_ok_only_when_all_fresh_and_cycle_within(self):
        entries = [{"name": "a", "timestamp": iso(minutes=1),
                    "limit_hours": 1},
                   {"name": "b", "timestamp": iso(days=9),
                    "limit_hours": 1}]
        report = fe.build_report(entries, NOW, 10.0, 180.0)
        self.assertFalse(report["ok"])
        text = fe.render_text(report)
        self.assertIn("1 fresh, 1 stale, 0 unknown", text)
        json.dumps(report)  # report must stay JSON-serialisable

    def test_human_age_plain_words(self):
        self.assertEqual(fe.human_age(1), "1 second")
        self.assertEqual(fe.human_age(180), "3 minutes")
        self.assertEqual(fe.human_age(7200), "2 hours")
        self.assertEqual(fe.human_age(3 * 86400), "3 days")


if __name__ == "__main__":
    unittest.main()
