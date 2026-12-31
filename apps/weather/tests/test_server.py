"""Core and HTTP tests for weather.ziondata.link. No network: a fake opener
answers in place of Open-Meteo, RainViewer and Hebcal, and a fake clock drives
caching, staleness and backoff."""

from __future__ import annotations

import io
import json
import sys
import threading
import unittest
import urllib.error
import urllib.parse
import urllib.request
from datetime import UTC, datetime
from http.server import ThreadingHTTPServer
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import server  # noqa: E402
import weather_core as core  # noqa: E402

NOW = datetime(2026, 12, 31, 10, 30, tzinfo=UTC).timestamp()  # 12:30 in Israel
JERUSALEM = core.default_town()["id"]


def forecast_doc():
    hours = [f"2026-12-31T{h:02d}:00" for h in range(24)] + [
        f"2027-01-01T{h:02d}:00" for h in range(24)
    ]
    days = ["2026-12-30", "2026-12-31", "2027-01-01"]
    return {
        "utc_offset_seconds": 7200,
        "current": {"time": "2026-12-31T12:30", "temperature_2m": 14.2, "weather_code": 3},
        "hourly": {"time": hours, "temperature_2m": [10] * len(hours)},
        "daily": {"time": days, "temperature_2m_max": [15, 16, None]},
    }


def answer(url: str):
    """The fake upstream: a plausible body for whichever service was asked."""
    query = urllib.parse.parse_qs(urllib.parse.urlsplit(url).query)
    count = len(query.get("latitude", [""])[0].split(","))
    if url.startswith(core.MARINE_URL):
        one = {"current": {"wave_height": 0.8, "sea_surface_temperature": None}}
        return [one] * count
    if url.startswith(core.HEBCAL_URL):
        return {
            "items": [
                {"category": "candles", "date": "2027-01-01T16:14:00+02:00",
                 "title": "Candle lighting: 16:14", "hebrew": "הדלקת נרות"},
                {"category": "havdalah", "date": "2027-01-02T17:32:00+02:00",
                 "title": "Havdalah", "hebrew": "הבדלה"},
                {"category": "zmanim", "date": "2027-01-01", "title": "dropped"},
            ]
        }
    if url == core.RADAR_URL:
        return {"host": core.RADAR_TILE_HOST,
                "radar": {"past": [{"time": 1, "path": "/v2/radar/abc123"},
                                   {"time": 2, "path": "/v2/radar/../evil"}]}}
    if "hourly" in query:
        return forecast_doc()
    rows = [
        {"current": {"temperature_2m": 10 + i % 15, "weather_code": 0},
         "daily": {"time": ["2026-12-31"], "temperature_2m_max": [15 + i % 15],
                   "temperature_2m_min": [i % 15]}}
        for i in range(count)
    ]
    return rows if count > 1 else rows[0]


class Fake:
    def __init__(self):
        self.now = NOW
        self.urls: list[str] = []
        self.fail = None  # an exception to raise instead of answering
        self.body = None  # raw bytes to answer with

    def open(self, req, timeout=None):
        self.urls.append(req.full_url)
        if self.fail:
            raise self.fail
        return io.BytesIO(self.body or json.dumps(answer(req.full_url)).encode())

    def upstream(self, **kwargs):
        return core.Upstream(opener=self.open, clock=lambda: self.now, **kwargs)


def http_429(body=b"", headers=None):
    return urllib.error.HTTPError("https://x", 429, "slow", headers or {}, io.BytesIO(body))


class UpstreamTests(unittest.TestCase):
    def setUp(self):
        self.fake = Fake()
        self.up = self.fake.upstream()

    def test_cache_keeps_the_original_fetch_time(self):
        first = core.forecast(JERUSALEM, self.up)
        self.fake.now += 600
        second = core.forecast(JERUSALEM, self.up)
        self.assertEqual(len(self.fake.urls), 1)
        self.assertEqual(first["fetched_at"], second["fetched_at"])
        self.assertFalse(second["stale"])

    def test_failure_serves_old_data_marked_stale_then_gives_up(self):
        core.forecast(JERUSALEM, self.up)
        self.fake.fail = TimeoutError()
        self.fake.now += core.FORECAST_TTL_S + 1
        self.assertTrue(core.forecast(JERUSALEM, self.up)["stale"])
        self.fake.now += core.FORECAST_MAX_STALE_S
        with self.assertRaises(core.UpstreamError):
            core.forecast(JERUSALEM, self.up)

    def test_429_stops_every_open_meteo_call(self):
        self.fake.fail = http_429(headers={"Retry-After": "1200"})
        with self.assertRaises(core.UpstreamError) as caught:
            core.forecast(JERUSALEM, self.up)
        self.assertEqual(caught.exception.code, "backoff")
        self.fake.fail = None
        self.fake.now += 1100
        for call in (lambda: core.forecast(JERUSALEM, self.up), lambda: core.sea(self.up)):
            with self.assertRaises(core.UpstreamError):
                call()
        self.assertEqual(len(self.fake.urls), 1)
        core.radar(self.up)  # a different provider is not punished
        self.fake.now += 200
        core.sea(self.up)

    def test_daily_limit_429_waits_for_the_next_utc_day(self):
        self.fake.fail = http_429(b'{"reason":"Daily API request limit exceeded."}')
        with self.assertRaises(core.UpstreamError) as caught:
            core.sea(self.up)
        self.assertEqual(caught.exception.retry_after_s, int(13.5 * 3600))

    def test_daily_budget_refuses_before_calling(self):
        up = self.fake.upstream(budget=1)
        with self.assertRaises(core.UpstreamError) as caught:
            core.forecast(JERUSALEM, up)
        self.assertEqual(caught.exception.code, "budget")
        self.assertEqual(self.fake.urls, [])
        self.fake.now += 86400
        up.budget = 100
        core.forecast(JERUSALEM, up)

    def test_unreadable_answer_is_not_cached(self):
        self.fake.body = b"<html>"
        with self.assertRaises(core.UpstreamError):
            core.forecast(JERUSALEM, self.up)
        self.fake.body = None
        self.fake.now += core.RETRY_AFTER_FAILURE_S + 1
        self.assertEqual(core.forecast(JERUSALEM, self.up)["current"]["temperature_2m"], 14.2)


class DataTests(unittest.TestCase):
    def setUp(self):
        self.fake = Fake()
        self.up = self.fake.upstream()

    def test_every_town_has_a_polygon_and_both_names(self):
        features = json.loads(core.areas_bytes())["features"]
        self.assertGreater(len(features), 250)
        self.assertEqual({f["properties"]["area_id"] for f in features},
                         {t["id"] for t in core.towns()})
        for feature in features:
            self.assertIn(feature["geometry"]["type"], ("Polygon", "MultiPolygon"))
        for t in core.towns():
            self.assertTrue(t["he"] and t["en"], t)

    def test_search_in_hebrew_and_english(self):
        for query in ("jerus", "ירושל", "tel aviv", "תל אביב", "beer sheva"):
            self.assertTrue(core.search(query), query)
        self.assertEqual(core.search("  "), [])

    def test_forecast_drops_past_hours_and_days_and_keeps_gaps(self):
        doc = core.forecast(JERUSALEM, self.up)
        self.assertEqual(doc["hourly"][0]["time"], "2026-12-31T12:00")
        self.assertEqual(len(doc["hourly"]), 24)
        self.assertEqual([d["time"] for d in doc["daily"]], ["2026-12-31", "2027-01-01"])
        self.assertIsNone(doc["daily"][1]["temperature_2m_max"])
        self.assertIsNone(doc["current"]["apparent_temperature"])
        self.assertIsNone(doc["hourly"][0]["precipitation_probability"])

    def test_overview_covers_all_towns_within_the_free_allowance(self):
        doc = core.overview(self.up)
        self.assertEqual(set(doc["towns"]), {t["id"] for t in core.towns()})
        self.assertEqual(doc["missing"], 0)
        self.assertGreaterEqual(doc["hottest"][0]["value"], doc["hottest"][-1]["value"])
        self.assertLessEqual(doc["coldest"][0]["value"], doc["coldest"][-1]["value"])
        # Hourly refresh, all day, must leave room under the daily budget.
        self.assertLess(self.up.used_today * 24, core.DAILY_BUDGET * 0.8)

    def test_overview_rejects_a_short_answer(self):
        self.fake.body = b"[{}]"
        with self.assertRaises(core.UpstreamError):
            core.overview(self.up)

    def test_sea_keeps_missing_values_empty(self):
        place = core.sea(self.up)["places"][0]
        self.assertEqual(place["wave_height"], 0.8)
        self.assertIsNone(place["sea_surface_temperature"])

    def test_shabbat_uses_local_candle_minutes(self):
        doc = core.shabbat(JERUSALEM, self.up)
        self.assertEqual(doc["candle_minutes"], 40)
        self.assertIn("b=40", self.fake.urls[-1])
        self.assertTrue(doc["approximate"])
        self.assertEqual([i["category"] for i in doc["items"]], ["candles", "havdalah"])

    def test_radar_only_passes_expected_tile_paths(self):
        self.assertEqual([f["path"] for f in core.radar(self.up)["frames"]],
                         ["/v2/radar/abc123"])
        self.fake.body = json.dumps({"host": "https://evil.example", "radar": {}}).encode()
        with self.assertRaises(core.UpstreamError):
            core.radar(self.fake.upstream())

    def test_status_reports_when_the_source_last_answered(self):
        status = core.Status(self.up)
        good = status.document()
        self.assertTrue(good["ok"])
        self.fake.fail = TimeoutError()
        self.fake.now += core.STATUS_TTL_S + 1
        bad = status.document()
        self.assertFalse(bad["ok"])
        self.assertEqual(bad["at"], good["at"])
        self.assertEqual(bad["stale_after_s"], core.STATUS_STALE_AFTER_S)

    def test_status_that_never_succeeded_is_already_stale(self):
        self.fake.fail = TimeoutError()
        doc = core.Status(self.up).document()
        self.assertLess(doc["at"], core.iso(NOW - core.STATUS_STALE_AFTER_S))


class HttpTests(unittest.TestCase):
    def setUp(self):
        self.fake = Fake()
        for target, name, value in (
            (core, "UPSTREAM", self.fake.upstream()),
            (server, "LIMITER", server.RateLimiter()),
        ):
            patcher = mock.patch.object(target, name, value)
            patcher.start()
            self.addCleanup(patcher.stop)
        self.httpd = ThreadingHTTPServer(("127.0.0.1", 0), server.Handler)
        threading.Thread(target=self.httpd.serve_forever, daemon=True).start()
        self.addCleanup(self.httpd.server_close)
        self.addCleanup(self.httpd.shutdown)

    def get(self, path, method="GET"):
        req = urllib.request.Request(
            f"http://127.0.0.1:{self.httpd.server_port}{path}", method=method
        )
        try:
            with urllib.request.urlopen(req, timeout=5) as resp:
                return resp.status, resp.headers, resp.read()
        except urllib.error.HTTPError as err:
            return err.code, err.headers, err.read()

    def test_health_is_exact_and_local(self):
        status, _, body = self.get("/api/health")
        self.assertEqual((status, body), (200, b'{"ok": true}'))
        self.assertEqual(self.fake.urls, [])

    def test_pages_and_files_carry_security_headers(self):
        for path in ("/", "/robots.txt", "/sitemap.xml", "/favicon.ico", "/api/towns",
                     "/api/areas", "/nope"):
            status, headers, _ = self.get(path)
            self.assertEqual(status, 404 if path == "/nope" else 200, path)
            self.assertIn("default-src 'self'", headers["Content-Security-Policy"], path)
            self.assertEqual(headers["X-Content-Type-Options"], "nosniff", path)

    def test_forecast_and_the_other_feeds(self):
        status, _, body = self.get(f"/api/forecast?town={JERUSALEM}")
        self.assertEqual(status, 200)
        self.assertEqual(json.loads(body)["current"]["temperature_2m"], 14.2)
        for path in ("/api/overview", "/api/sea", "/api/radar", "/api/status",
                     f"/api/shabbat?town={JERUSALEM}"):
            self.assertEqual(self.get(path)[0], 200, path)

    def test_only_known_towns_reach_upstream(self):
        for query in ("", "?town=r0", f"?town={JERUSALEM}&lat=1", "?town=a&town=b"):
            self.assertEqual(self.get("/api/forecast" + query)[0], 400, query)
        self.assertEqual(self.fake.urls, [])

    def test_upstream_429_becomes_503_with_retry_after(self):
        self.fake.fail = http_429()
        status, headers, body = self.get(f"/api/forecast?town={JERUSALEM}")
        self.assertEqual(status, 503)
        self.assertEqual(json.loads(body)["code"], "backoff")
        self.assertGreaterEqual(int(headers["Retry-After"]), 900)

    def test_head_and_post_never_call_upstream(self):
        self.assertEqual(self.get("/api/overview", "HEAD")[0], 405)
        self.assertEqual(self.get("/api/overview", "POST")[0], 405)
        self.assertEqual(self.fake.urls, [])

    def test_rate_limit(self):
        with mock.patch.object(server, "LIMITER", server.RateLimiter(limit=1)):
            self.assertEqual(self.get("/api/sea")[0], 200)
            status, headers, _ = self.get("/api/sea")
        self.assertEqual((status, headers["Retry-After"]), (429, "60"))


if __name__ == "__main__":
    unittest.main()
