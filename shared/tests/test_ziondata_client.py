#!/usr/bin/env python3
"""Tests for shared/ziondata_client.py bus_arrivals (vendored from core).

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


if __name__ == "__main__":
    unittest.main(verbosity=2)
