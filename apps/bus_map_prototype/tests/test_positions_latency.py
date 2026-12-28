"""Latency fixes reconciled onto the stale-while-revalidate server:
the 6-minute ingestion window, quiet-bus dropping, delays expiry, the
line filter and /api/traces. No network: upstream calls are mocked.
(The SWR serving itself is covered by BusLatency in test_server.py.)"""

import sys
import time
import unittest
from datetime import UTC, datetime, timedelta
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from fastapi.testclient import TestClient  # noqa: E402

import server  # noqa: E402

NOW = datetime(2026, 12, 27, 19, 17, tzinfo=UTC)


def bus(bus_id, age_s, lat=32.075, lon=34.79, line_ref=9806, operator_ref="5", line="161"):
    return {
        "id": bus_id,
        "lat": lat,
        "lon": lon,
        "line": line,
        "line_ref": line_ref,
        "operator_ref": operator_ref,
        "delay_min": 0,
        "at": (NOW - timedelta(seconds=age_s)).isoformat(timespec="seconds"),
    }


def row(age_s, vehicle="100"):
    return {
        "id": 1, "lat": 32.07, "lon": 34.78, "velocity": 20,
        "recorded_at_time": (datetime.now(UTC) - timedelta(seconds=age_s)).isoformat(
            timespec="seconds"
        ),
        "siri_route__line_ref": 9806, "siri_route__operator_ref": 5,
        "siri_ride__vehicle_ref": vehicle, "siri_ride__id": 500,
    }


class PingStats(unittest.TestCase):
    def test_median_and_newest(self):
        newest, median = server.ping_stats([bus("a", 60), bus("b", 180), bus("c", 300)], NOW)
        self.assertEqual(median, 180)
        self.assertEqual(newest, (NOW - timedelta(seconds=60)).isoformat(timespec="seconds"))

    def test_empty_is_honest_none(self):
        self.assertEqual(server.ping_stats([], NOW), (None, None))


class ActiveBuses(unittest.TestCase):
    def test_buses_quiet_over_five_minutes_are_dropped(self):
        kept, dropped = server.active_buses([bus("a", 120), bus("b", 301), bus("c", 1800)], NOW)
        self.assertEqual([b["id"] for b in kept], ["a"])
        self.assertEqual(dropped, 2)

    def test_feed_behind_keeps_everything(self):
        # Newest report itself is 10 minutes old: emptying the map would
        # hide a feed problem behind "no buses".
        kept, dropped = server.active_buses([bus("a", 600), bus("b", 1800)], NOW)
        self.assertEqual(len(kept), 2)
        self.assertEqual(dropped, 0)


class FetchWindow(unittest.TestCase):
    def test_primary_window_is_six_minutes_and_does_not_widen_when_healthy(self):
        rows = [{}] * server.MIN_HEALTHY_ROWS
        with mock.patch.object(server, "stride_get", return_value=rows) as get:
            got, window_min, truncated = server.fetch_position_rows(NOW)
        self.assertEqual((len(got), window_min, truncated), (len(rows), 6, False))
        params = get.call_args[0][1]
        self.assertEqual(params["recorded_at_time_from"], "2026-12-27T19:11:00+00:00")

    def test_quiet_feed_widens_step_by_step(self):
        answers = [[{}] * 3, [{}] * 10, [{}] * 50]
        with mock.patch.object(server, "stride_get", side_effect=answers):
            got, window_min, _ = server.fetch_position_rows(NOW)
        self.assertEqual((len(got), window_min), (50, 30))


class CachedPositions(unittest.TestCase):
    def setUp(self):
        server._positions_cache.clear()
        self.saved = dict(server._last_good)

    def tearDown(self):
        server._positions_cache.clear()
        server._last_good.clear()
        server._last_good.update(self.saved)

    def load(self, rows, delays):
        with (
            mock.patch.object(server, "fetch_position_rows", return_value=(rows, 6, False)),
            mock.patch.object(server, "peek_routes", return_value=({}, False)),
            mock.patch.object(server, "peek_delays", return_value=delays),
            mock.patch.object(server, "delay_state", side_effect=AssertionError("scan ran")),
            mock.patch.object(server, "cached_delays", side_effect=AssertionError("scan ran")),
        ):
            return server.cached_positions()

    def test_positions_never_wait_for_the_delays_scan_and_quiet_buses_drop(self):
        payload = self.load([row(90), row(900, vehicle="200")], ({}, None))
        self.assertEqual(payload["count"], 1)  # the 15-minute-quiet bus is gone
        self.assertEqual(payload["quiet_dropped"], 1)
        self.assertEqual(payload["window_min"], 6)
        self.assertFalse(payload["names_available"])
        self.assertIsNotNone(payload["median_ping_age_s"])
        self.assertEqual(payload["newest_ping"], payload["newest_ping_at"])

    def test_expired_delays_list_no_longer_flags_buses(self):
        # A late list older than 2x DELAYS_TTL is frozen history: its hits
        # must not flag buses, and it must not clear the single-ping check
        # either. Its age is still reported honestly.
        stale = ({"vehicle-100": {"late_min": 9, "description": "left late"}}, 300)
        payload = self.load([row(90)], stale)
        self.assertEqual(payload["delays_age_s"], 300)
        self.assertNotEqual(payload["buses"][0]["delay_min"], 9)


class StatusAge(unittest.TestCase):
    def test_status_reports_positions_age_and_aged_median(self):
        saved = dict(server._last_good)
        server._positions_cache.clear()
        try:
            payload = {
                "fetched_at": NOW.isoformat(timespec="seconds"),
                "newest_ping_at": (NOW - timedelta(seconds=120)).isoformat(timespec="seconds"),
                "median_ping_age_s": 180,
                "buses": [],
            }
            server._last_good["payload"] = payload
            server._positions_cache._items["all"] = (time.time() - 30, payload)
            status = server.status_payload()
            self.assertGreaterEqual(status["positions_age_s"], 30)
            self.assertGreaterEqual(status["median_ping_age_s"], 210)
        finally:
            server._positions_cache.clear()
            server._last_good.clear()
            server._last_good.update(saved)


class PeekRoutesYesterday(unittest.TestCase):
    def test_yesterdays_names_beat_unnamed_buses_at_rollover(self):
        entries = [{"_line_ref": 9806, "_op_ref": 5, "line": "161"}]
        with (
            mock.patch.object(server._routes_cache, "peek_stale", side_effect=[None, (entries, 60)]),
            mock.patch.object(server.threading, "Thread") as thread,
        ):
            try:
                index, names_ok = server.peek_routes()
            finally:
                server._routes_refreshing = False  # the mocked thread never clears it
        self.assertTrue(names_ok)
        self.assertEqual(index[(9806, 5)]["line"], "161")
        thread.assert_called()  # today's index still loads behind us


class FilteredPayloads(unittest.TestCase):
    def payload(self):
        return {
            "fetched_at": NOW.isoformat(timespec="seconds"),
            "names_available": True,
            "stale": False,
            "cache_age_s": 0,
            "window_min": 6,
            "truncated": False,
            "quiet_dropped": 2,
            "buses": [bus("a", 60), bus("b", 240), bus("c", 120, line_ref=111, operator_ref="3")],
        }

    def test_area_carries_tile_ping_ages(self):
        area = server.area_payload(self.payload(), 320, 347)
        self.assertEqual(area["count"], 3)
        self.assertEqual(area["median_ping_age_s"], 120)
        self.assertEqual(area["window_min"], 6)
        self.assertNotIn("quiet_dropped", area)  # country count, not this square's
        self.assertEqual(area["newest_ping"], area["newest_ping_at"])

    def test_line_filter_keeps_one_route(self):
        payload = server.line_buses_payload(self.payload(), 9806, 5)
        self.assertEqual([b["id"] for b in payload["buses"]], ["a", "b"])
        self.assertEqual(payload["count"], 2)
        self.assertEqual(payload["median_ping_age_s"], 150)


class Traces(unittest.TestCase):
    def test_simplify_keeps_ends_and_caps_points(self):
        path = [[34.0 + i / 1000, 32.0] for i in range(500)]
        thinned = server.simplify_path(path, max_points=120)
        self.assertLessEqual(len(thinned), 120)
        self.assertEqual(thinned[0], path[0])
        self.assertEqual(thinned[-1], path[-1])

    def test_traces_cap_missing_and_honest_geometry(self):
        payload = {
            "fetched_at": NOW.isoformat(timespec="seconds"),
            "buses": [bus("a", 60), bus("b", 60, line_ref=111, operator_ref="3", line="5")],
        }
        index = {
            (9806, 5): {"gtfs_route_id": 7, "line": "161"},
            (111, 3): {"gtfs_route_id": 8, "line": "5"},
        }
        shapes = {7: {"path": [[34.78, 32.07], [34.785, 32.075], [34.79, 32.08]],
                      "geometry": "gtfs_shape",
                      "stops": [{"id": 1, "coordinates": [34.78, 32.07]},
                                {"id": 2, "coordinates": [34.79, 32.08]}]}}
        with mock.patch.object(server, "peek_routes", return_value=(index, True)):
            result = server.traces_payload(
                payload, 320, 347,
                shape_of=lambda rid, line_ref=None: shapes.get(rid))
        self.assertEqual(result["geometry"], "mixed")  # one street, one missing
        self.assertEqual(result["traces"][0]["geometry"], "gtfs_shape")
        self.assertEqual([t["line"] for t in result["traces"]], ["161"])
        self.assertEqual(result["missing"], 1)
        self.assertEqual(result["routes_in_square"], 2)
        self.assertFalse(result["truncated"])


class HttpWiring(unittest.TestCase):
    def setUp(self):
        self.client = TestClient(server.app)  # no "with": background loop does not start

    def payload(self):
        return {
            "fetched_at": NOW.isoformat(timespec="seconds"),
            "names_available": True,
            "stale": False,
            "cache_age_s": 0,
            "window_min": 6,
            "truncated": False,
            "count": 1,
            "late": 0,
            "buses": [bus("a", 60)],
        }

    def test_buses_line_filter(self):
        with mock.patch.object(server, "positions_or_last_good", return_value=self.payload()):
            r = self.client.get("/api/buses?line_ref=9806&operator_ref=5")
        self.assertEqual(r.status_code, 200)
        self.assertEqual(r.json()["count"], 1)

    def test_traces_endpoint_and_square_validation(self):
        with (
            mock.patch.object(server, "positions_or_last_good", return_value=self.payload()),
            mock.patch.object(server, "peek_routes", return_value=({}, False)),
        ):
            r = self.client.get("/api/traces?y=320&x=347")
            bad = self.client.get("/api/traces?y=100&x=347")
        self.assertEqual(r.status_code, 200)
        self.assertEqual(r.json()["geometry"], "missing")
        self.assertEqual(bad.status_code, 400)


if __name__ == "__main__":
    unittest.main()
