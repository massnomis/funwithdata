"""Tests for the Redis cache, the FastAPI layer, and the cached route table.

Redis tests need a Redis server: set TEST_REDIS_URL (for example redis://127.0.0.1:6390/15).
Without it they are skipped. The FastAPI tests need no network and no Redis.
Run with:  python3 -m unittest tests.test_backends
"""

import os
import sys
import time
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import redis  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

import cache  # noqa: E402
import server  # noqa: E402

TEST_REDIS_URL = os.environ.get("TEST_REDIS_URL", "").strip()


def real_client():
    client = redis.Redis.from_url(TEST_REDIS_URL, socket_timeout=2)
    client.ping()
    return client


@unittest.skipUnless(TEST_REDIS_URL, "set TEST_REDIS_URL to run the Redis cache tests")
class RedisCacheRoundTrip(unittest.TestCase):
    def setUp(self):
        self.client = real_client()
        self.cache = cache.RedisCache(self.client, "unit-test", ttl=60)
        self.cache.clear()

    def tearDown(self):
        self.cache.clear()

    def test_value_is_loaded_once_then_served_from_redis(self):
        calls = {"n": 0}

        def loader():
            calls["n"] += 1
            return {"buses": [{"id": "a", "lat": 32.1, "lon": 34.8, "late": None}]}

        first = self.cache.get("k", loader)
        second = self.cache.get("k", loader)
        self.assertEqual(first, second)
        self.assertEqual(calls["n"], 1)

    def test_none_is_a_cached_answer_not_a_miss(self):
        calls = {"n": 0}

        def loader():
            calls["n"] += 1
            return None

        self.assertIsNone(self.cache.get("shape-1", loader))
        self.assertIsNone(self.cache.get("shape-1", loader))
        self.assertEqual(calls["n"], 1)

    def test_tuple_and_int_keys_work(self):
        self.assertEqual(self.cache.get((1, 2, "day"), lambda: "trip"), "trip")
        self.assertEqual(self.cache.peek((1, 2, "day")), "trip")
        self.assertEqual(self.cache.get(161, lambda: [1, 2]), [1, 2])
        self.assertEqual(self.cache.peek(161), [1, 2])

    def test_failed_loader_stores_nothing(self):
        def boom():
            raise RuntimeError("upstream down")

        with self.assertRaises(RuntimeError):
            self.cache.get("bad", boom)
        self.assertIsNone(self.cache.peek("bad"))

    def test_age_and_clear(self):
        self.cache.get("all", lambda: {"x": 1})
        self.assertIsNotNone(self.cache.age("all"))
        self.assertIsNone(self.cache.age("missing"))
        self.cache.clear()
        self.assertIsNone(self.cache.peek("all"))

    def test_entries_expire_after_their_ttl(self):
        short = cache.RedisCache(self.client, "unit-test-short", ttl=1)
        short.get("k", lambda: "v")
        time.sleep(1.2)
        self.assertIsNone(short.peek("k"))
        short.clear()

    def test_value_that_is_not_json_friendly_is_an_error_not_a_silent_fallback(self):
        with self.assertRaises(TypeError):
            self.cache.get("bad-type", lambda: object())


class RedisDownFallsBackToLoading(unittest.TestCase):
    def test_unreachable_redis_still_answers(self):
        dead = redis.Redis.from_url("redis://127.0.0.1:1/0", socket_connect_timeout=0.2, socket_timeout=0.2)
        c = cache.RedisCache(dead, "down", ttl=60)
        self.assertEqual(c.get("k", lambda: "fresh"), "fresh")
        self.assertIsNone(c.peek("k"))
        self.assertIsNone(c.age("k"))


class MakeCache(unittest.TestCase):
    def test_no_redis_url_gives_memory_cache(self):
        with mock.patch.dict(os.environ, {"REDIS_URL": ""}), mock.patch.object(cache, "_client_checked", False):
            self.assertIsInstance(cache.make_cache("x", 60), cache.MemoryCache)

    def test_unreachable_redis_url_falls_back_to_memory(self):
        with mock.patch.dict(os.environ, {"REDIS_URL": "redis://127.0.0.1:1/0"}), \
                mock.patch.object(cache, "_client_checked", False), mock.patch.object(cache, "_client", None):
            self.assertIsInstance(cache.make_cache("x", 60), cache.MemoryCache)


class RouteTableThroughRedis(unittest.TestCase):
    @unittest.skipUnless(TEST_REDIS_URL, "set TEST_REDIS_URL to run the Redis cache tests")
    def test_route_index_keeps_tuple_keys_after_a_redis_round_trip(self):
        rows = [{"id": 7, "line_ref": 9806, "operator_ref": 5, "route_short_name": "161",
                 "agency_name": "Dan", "route_long_name": "A<->B-x-3#"}]
        saved = server._routes_cache
        server._routes_cache = cache.RedisCache(real_client(), "routes-test", ttl=60)
        server._routes_cache.clear()
        try:
            with mock.patch.object(server, "stride_list_all", return_value=rows):
                routes = server.reference_routes()
            self.assertIn((9806, 5), routes)
            self.assertEqual(routes[(9806, 5)]["line"], "161")
            self.assertEqual(routes[(9806, 5)]["gtfs_route_id"], 7)
            again = server.reference_routes()  # now from Redis
            self.assertEqual(again, routes)
        finally:
            server._routes_cache.clear()
            server._routes_cache = saved


class HttpLayer(unittest.TestCase):
    def setUp(self):
        self.client = TestClient(server.app)  # no "with": the feed watcher thread does not start

    def test_healthz(self):
        r = self.client.get("/healthz")
        self.assertEqual((r.status_code, r.json()), (200, {"ok": True}))
        self.assertEqual(r.headers["cache-control"], "no-store")

    def test_map_page_revalidates(self):
        r = self.client.get("/")
        self.assertEqual(r.status_code, 200)
        self.assertIn("text/html", r.headers["content-type"])
        self.assertEqual(r.headers["cache-control"], "no-cache")

    def test_manifest_has_its_own_type(self):
        r = self.client.get("/manifest.webmanifest")
        self.assertEqual(r.status_code, 200)
        self.assertIn("application/manifest+json", r.headers["content-type"])

    def test_bad_trip_request_is_400(self):
        r = self.client.get("/api/trips?from=5&to=5")
        self.assertEqual((r.status_code, r.json()), (400, {"error": "bad request"}))

    def test_missing_parameter_is_400(self):
        r = self.client.get("/api/stop-board")
        self.assertEqual(r.status_code, 400)

    def test_unknown_api_path_is_404_json(self):
        r = self.client.get("/api/nope")
        self.assertEqual((r.status_code, r.json()), (404, {"error": "not found"}))

    def test_upstream_failure_is_502_with_no_detail(self):
        from server import UpstreamError

        with mock.patch.object(server, "positions_or_last_good",
                               side_effect=UpstreamError("siri_vehicle_locations/list: SQL secret text")):
            r = self.client.get("/api/buses")
        self.assertEqual(r.status_code, 502)
        self.assertEqual(r.json(), {"error": "live data is unavailable right now"})
        self.assertNotIn("SQL", r.text)

    def test_rate_limited_client_gets_429_with_retry_after(self):
        with mock.patch.object(server, "allow_request", return_value=False):
            r = self.client.get("/api/status")
        self.assertEqual(r.status_code, 429)
        self.assertEqual(r.headers["retry-after"], "60")


if __name__ == "__main__":
    unittest.main()
