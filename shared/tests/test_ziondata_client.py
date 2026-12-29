#!/usr/bin/env python3
"""Tests for shared/ziondata_client.py (vendored byte-identical from core).

Run: python3 shared/tests/test_ziondata_client.py (or pytest).
Fake opener only: no live calls, no key.
"""
import io
import json
import sys
import unittest
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from shared.ziondata_client import ROUTE_STALE_AFTER_S, ZiondataClient  # noqa: E402

T0 = 1_800_000_000.0


class _Response(io.BytesIO):
    status = 200

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
        return False


class _FakeOpener:
    def __init__(self, body):
        self.body = body
        self.urls = []

    def open(self, request, timeout=None):
        self.urls.append(request.full_url)
        return _Response(json.dumps(self.body).encode())


def _body():
    iso = datetime.fromtimestamp(T0, timezone.utc).isoformat()
    return {
        "data": {
            "stop_id": "s1",
            "arrivals": [{"line_ref": 5, "basis": "live_prediction"}],
            "attribution": {"en": "Arrivals: Benjamin "
                                  "israel-public-transport-api"},
        },
        "meta": {
            "source": "benjamin-israel-public-transport-api",
            "source_time": iso,
            "fetched_at": iso,
            "published_at": iso,
            "status": "fresh",
            "reason": None,
            "coverage": {"basis": "live_prediction"},
            "version": "arrivals/1",
        },
    }


class BusArrivalsTests(unittest.TestCase):
    def _client(self, opener):
        return ZiondataClient(
            "http://127.0.0.1:8805", opener=opener,
            now=lambda: datetime.fromtimestamp(T0, timezone.utc))

    def test_method_path_params_and_attribution(self):
        opener = _FakeOpener(_body())
        result = self._client(opener).bus_arrivals("s1", lines=[5, 9])
        self.assertIn("/v1/buses/arrivals?", opener.urls[0])
        self.assertIn("stop=s1", opener.urls[0])
        self.assertIn("lines=5%2C9", opener.urls[0])
        self.assertEqual(result.data["arrivals"][0]["basis"],
                         "live_prediction")
        self.assertIn("attribution", result.data)
        self.assertEqual(result.meta["status"], "fresh")

    def test_no_lines_param_when_empty(self):
        opener = _FakeOpener(_body())
        self._client(opener).bus_arrivals(12345, lines=[])
        self.assertIn("stop=12345", opener.urls[0])
        self.assertNotIn("lines=", opener.urls[0])

    def test_validates_stop(self):
        client = self._client(_FakeOpener(_body()))
        with self.assertRaises(ValueError):
            client.bus_arrivals("  ")
        with self.assertRaises(ValueError):
            client.bus_arrivals(None)

    def test_stale_entry(self):
        self.assertIn(("/v1/buses/arrivals", 300), ROUTE_STALE_AFTER_S)


class _ClientCase(unittest.TestCase):
    def _client(self, opener):
        return ZiondataClient(
            "http://127.0.0.1:8805", opener=opener,
            now=lambda: datetime.fromtimestamp(T0, timezone.utc))


class BusPositionsTests(_ClientCase):
    def test_path_and_params(self):
        opener = _FakeOpener(_body())
        self._client(opener).bus_positions(
            lookback_min=5, bbox=(32.0, 32.2, 34.7, 34.9), line_ref=5)
        url = opener.urls[0]
        self.assertIn("/v1/buses/positions?", url)
        for part in ("lookback_min=5", "min_lat=32.0", "max_lat=32.2",
                     "min_lon=34.7", "max_lon=34.9", "line_ref=5"):
            self.assertIn(part, url)

    def test_defaults(self):
        opener = _FakeOpener(_body())
        self._client(opener).bus_positions()
        self.assertIn("lookback_min=10", opener.urls[0])
        self.assertNotIn("min_lat=", opener.urls[0])
        self.assertNotIn("line_ref=", opener.urls[0])

    def test_validates_lookback_and_bbox(self):
        client = self._client(_FakeOpener(_body()))
        for bad in (0, 31, True, 2.5):
            with self.assertRaises(ValueError):
                client.bus_positions(lookback_min=bad)
        with self.assertRaises(ValueError):
            client.bus_positions(bbox=(32.2, 32.0, 34.7, 34.9))
        with self.assertRaises(ValueError):
            client.bus_positions(bbox=(32.0, 32.2))

    def test_stale_entry_after_arrivals(self):
        # First prefix match wins in get(): arrivals keeps its own entry,
        # other /v1/buses/ routes fall through to the 300s prefix entry.
        entries = list(ROUTE_STALE_AFTER_S)
        self.assertIn(("/v1/buses/", 300), entries)
        self.assertLess(entries.index(("/v1/buses/arrivals", 300)),
                        entries.index(("/v1/buses/", 300)))


class AircraftTests(_ClientCase):
    def test_live_params(self):
        opener = _FakeOpener(_body())
        self._client(opener).aircraft_live(
            israeli_only=True, bbox=(29.0, 33.5, 34.0, 36.0))
        url = opener.urls[0]
        self.assertIn("/v1/aircraft/live?", url)
        for part in ("israeli_only=true", "min_lat=29.0", "max_lon=36.0"):
            self.assertIn(part, url)

    def test_live_defaults_no_params(self):
        opener = _FakeOpener(_body())
        self._client(opener).aircraft_live()
        self.assertTrue(opener.urls[0].endswith("/v1/aircraft/live"))

    def test_live_validates_bbox(self):
        client = self._client(_FakeOpener(_body()))
        with self.assertRaises(ValueError):
            client.aircraft_live(bbox=(33.5, 29.0, 34.0, 36.0))

    def test_world_path(self):
        opener = _FakeOpener(_body())
        self._client(opener).aircraft_world()
        self.assertTrue(opener.urls[0].endswith("/v1/aircraft/world"))


class PropertyTests(_ClientCase):
    def test_summaries_params(self):
        opener = _FakeOpener(_body())
        self._client(opener).property_summaries(
            kind="neighborhood", market="rent", rooms=3, q="yafo",
            limit=10, offset=20)
        url = opener.urls[0]
        self.assertIn("/v1/property/summaries?", url)
        for part in ("kind=neighborhood", "market=rent", "rooms=3",
                     "q=yafo", "limit=10", "offset=20"):
            self.assertIn(part, url)

    def test_summaries_defaults(self):
        opener = _FakeOpener(_body())
        self._client(opener).property_summaries()
        url = opener.urls[0]
        for part in ("kind=settlement", "market=buy", "rooms=all"):
            self.assertIn(part, url)
        self.assertNotIn("q=", url)

    def test_series_params(self):
        opener = _FakeOpener(_body())
        self._client(opener).property_series(
            kind="settlement", place_id=5000, market="rent", rooms="4")
        url = opener.urls[0]
        self.assertIn("/v1/property/series?", url)
        for part in ("kind=settlement", "id=5000", "market=rent",
                     "rooms=4"):
            self.assertIn(part, url)

    def test_validates_kind_market_rooms(self):
        client = self._client(_FakeOpener(_body()))
        for kwargs in ({"kind": "city"}, {"market": "lease"},
                       {"rooms": "2"}):
            with self.assertRaises(ValueError):
                client.property_summaries(**kwargs)
            with self.assertRaises(ValueError):
                client.property_series(kind=kwargs.get("kind", "settlement"),
                                       place_id=1,
                                       market=kwargs.get("market", "buy"),
                                       rooms=kwargs.get("rooms", "all"))


if __name__ == "__main__":
    unittest.main(verbosity=2)
