"""Freshness honesty: cached answers carry their upstream fetch time,
status states layer dates are unpublished (null), client prefers the
server time. Fake upstream only, no live network."""
import io
import json
import pathlib
import sys
import time
import unittest
from datetime import datetime

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import server  # noqa: E402

INDEX = (pathlib.Path(__file__).resolve().parents[1] / "index.html").read_text()
PARCEL = json.dumps({"type": "FeatureCollection", "features": []}).encode()


class FakeResponse(io.BytesIO):
    status = 200

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()


class FreshnessHonesty(unittest.TestCase):
    def test_cache_hit_reports_original_fetch_time(self):
        calls = []

        def opener(req, timeout=None):
            calls.append(req.full_url)
            return FakeResponse(PARCEL)

        up = server.Upstream(opener=opener)
        body, cached, fetched_at = server.wfs_query_with_age(
            {"gush": ["6904"]}, up)
        self.assertFalse(cached)
        self.assertAlmostEqual(fetched_at, time.time(), delta=5)
        # Age the cache entry: a hit must report the store time, not now.
        url = next(iter(up._cache))
        expiry, stored_body, _ = up._cache[url]
        up._cache[url] = (expiry, stored_body, fetched_at - 300)
        _body, cached, fetched_at2 = server.wfs_query_with_age(
            {"gush": ["6904"]}, up)
        self.assertTrue(cached)
        self.assertEqual(fetched_at2, fetched_at - 300)
        self.assertEqual(len(calls), 1)  # no extra upstream call

    def test_old_two_tuple_contract_unchanged(self):
        up = server.Upstream(opener=lambda req, timeout=None: FakeResponse(PARCEL))
        body, cached = server.wfs_query({"gush": ["6904"]}, up)
        self.assertEqual(json.loads(body)["type"], "FeatureCollection")
        self.assertFalse(cached)

    def test_status_layer_dates_null_and_ttls(self):
        def opener(req, timeout=None):
            if "wms" in req.full_url:
                return FakeResponse(b"\x89PNG....")
            return FakeResponse(PARCEL)

        doc = server.Status(server.Upstream(opener=opener)).document()
        self.assertIsNone(doc["layer_update_dates"])
        self.assertEqual(doc["cache_ttl_s"]["wfs"], int(server.WFS_CACHE_TTL_S))
        self.assertEqual(doc["cache_ttl_s"]["wms_tile"],
                         int(server.WMS_CACHE_TTL_S))
        # checked_at stays a probe time, parseable, not a layer date
        datetime.fromisoformat(doc["checked_at"])

    def test_client_prefers_server_fetch_time(self):
        self.assertIn('resp.headers.get("X-Upstream-Fetched-At")', INDEX)
        self.assertIn("doc._upstreamFetchedAt || Date.now()", INDEX)
        # wording still retrieval-only, never a layer update claim
        self.assertIn("retrieval time only, not the layer's", INDEX)


if __name__ == "__main__":
    unittest.main()
