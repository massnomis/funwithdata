"""GovMap Explorer server tests. Stdlib unittest, no live network:
the upstream opener is always a fake."""

import io
import json
import sys
import threading
import unittest
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import server  # noqa: E402

PARCEL = {
    "type": "FeatureCollection",
    "features": [
        {
            "type": "Feature",
            "geometry": {
                "type": "Polygon",
                "coordinates": [[[34.78, 32.07], [34.79, 32.07], [34.79, 32.08], [34.78, 32.07]]],
            },
            "properties": {
                "gush_num": 6904,
                "parcel": 106,
                "legal_area": 263,
                "status_text": "מוסדר",
                "shape_area": 253.5,
                "globalid": "{SECRET-ISH}",
                "owner": 67809,
                "objectid": 1,
            },
        }
    ],
}


class FakeResponse(io.BytesIO):
    status = 200

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()


class FakeOpener:
    def __init__(self, body=b"{}", error=None):
        self.body = body
        self.error = error
        self.urls = []

    def __call__(self, req, timeout=None):
        self.urls.append(req.full_url)
        if self.error:
            raise self.error
        return FakeResponse(self.body)


def upstream_with(body=b"{}", error=None):
    opener = FakeOpener(body, error)
    return server.Upstream(opener=opener), opener


class ParseWfsQueryTest(unittest.TestCase):
    def test_bbox_ok(self):
        layer, params, limit = server.parse_wfs_query(
            {"layer": ["parcel_all"], "bbox": ["34.77,32.06,34.79,32.08"]}
        )
        self.assertEqual(layer, "parcel_all")
        self.assertEqual(params["typeNames"], "parcel_all")
        self.assertTrue(params["bbox"].endswith(",EPSG:4326"))
        self.assertEqual(limit, server.DEFAULT_FEATURES)

    def test_unknown_layer_rejected(self):
        with self.assertRaises(server.BadRequest):
            server.parse_wfs_query({"layer": ["opendata:PARCEL_ALL"], "gush": ["1"]})
        with self.assertRaises(server.BadRequest):
            server.parse_wfs_query({"layer": ["../../etc"], "gush": ["1"]})

    def test_all_fifteen_layers_allowlisted(self):
        self.assertEqual(len(server.LAYERS), 15)
        for layer in server.LAYERS:
            server.parse_wfs_query({"layer": [layer["name"]], "bbox": ["34.77,32.06,34.78,32.07"]})

    def test_bbox_validation(self):
        for bad in [
            "34.77,32.06,34.79",
            "a,b,c,d",
            "34.79,32.06,34.77,32.08",
            "10,10,11,11",
            "34.0,32.0,35.0,33.0",
        ]:
            with self.assertRaises(server.BadRequest, msg=bad):
                server.parse_wfs_query({"bbox": [bad]})

    def test_gush_parcel_cql_is_numbers_only(self):
        _layer, params, _limit = server.parse_wfs_query({"gush": ["6904"], "parcel": ["106"]})
        self.assertEqual(params["CQL_FILTER"], "name LIKE '106/6904/%'")
        for bad in [
            {"gush": ["6904 OR 1=1"]},
            {"gush": ["0"]},
            {"gush": ["6904"], "parcel": ["x"]},
            {"layer": ["tazars"], "gush": ["6904"]},
        ]:
            with self.assertRaises(server.BadRequest, msg=str(bad)):
                server.parse_wfs_query(bad)

    def test_exactly_one_selector_and_limit_cap(self):
        with self.assertRaises(server.BadRequest):
            server.parse_wfs_query({})
        with self.assertRaises(server.BadRequest):
            server.parse_wfs_query({"gush": ["1"], "bbox": ["34.77,32.06,34.78,32.07"]})
        _l, params, limit = server.parse_wfs_query({"gush": ["1"], "limit": ["99999"]})
        self.assertEqual(limit, server.MAX_FEATURES)
        self.assertEqual(params["count"], str(server.MAX_FEATURES))


class ProxyTest(unittest.TestCase):
    def test_wfs_proxy_cleans_properties_and_caches(self):
        upstream, opener = upstream_with(json.dumps(PARCEL).encode())
        body, cached = server.wfs_query({"gush": ["6904"], "parcel": ["106"]}, upstream)
        self.assertFalse(cached)
        props = json.loads(body)["features"][0]["properties"]
        self.assertEqual(props["gush_num"], 6904)
        for dropped in ("globalid", "owner", "objectid"):
            self.assertNotIn(dropped, props)
        _body, cached = server.wfs_query({"gush": ["6904"], "parcel": ["106"]}, upstream)
        self.assertTrue(cached)
        self.assertEqual(len(opener.urls), 1)

    def test_429_is_a_hard_stop(self):
        err = urllib.error.HTTPError("https://x", 429, "slow down", {}, None)
        upstream, opener = upstream_with(error=err)
        with self.assertRaises(server.UpstreamError) as ctx:
            server.wfs_query({"gush": ["6904"]}, upstream)
        self.assertEqual(ctx.exception.status, 503)
        # Second call must not touch the network while backing off.
        with self.assertRaises(server.UpstreamError):
            server.wfs_query({"gush": ["6905"]}, upstream)
        self.assertEqual(len(opener.urls), 1)

    def test_upstream_failure_is_honest_error(self):
        upstream, _opener = upstream_with(error=urllib.error.URLError("nope"))
        with self.assertRaises(server.UpstreamError) as ctx:
            server.wfs_query({"gush": ["6904"]}, upstream)
        self.assertEqual(ctx.exception.status, 502)

    def test_place_search_shape_and_validation(self):
        rows = [
            {"display_name": "חיפה, ישראל", "lat": "32.79", "lon": "34.99"},
            {"display_name": "broken"},
        ]
        upstream, opener = upstream_with(json.dumps(rows).encode())
        body, _cached = server.place_search("חיפה", upstream)
        self.assertEqual(
            json.loads(body)["results"], [{"name": "חיפה, ישראל", "lat": 32.79, "lon": 34.99}]
        )
        self.assertIn("countrycodes=il", opener.urls[0])
        with self.assertRaises(server.BadRequest):
            server.place_search("x", upstream)


class StatusTest(unittest.TestCase):
    def test_status_shape_when_open_services_live(self):
        def opener(req, timeout=None):
            if "/wms" in req.full_url:
                return FakeResponse(b"\x89PNG\r\n\x1a\nrest")
            return FakeResponse(b'{"type":"FeatureCollection","features":[]}')

        status = server.Status(server.Upstream(opener=opener))
        doc = status.document()
        self.assertTrue(doc["ok"])
        self.assertEqual(doc["stale_after_s"], server.STATUS_STALE_AFTER_S)
        self.assertIn("at", doc)
        self.assertEqual(doc["services"]["open_wms"]["state"], "live")
        self.assertEqual(doc["services"]["open_wfs"]["state"], "live")
        for key in ("govmap_tiles", "govmap_search", "govmap_catalogue"):
            self.assertEqual(doc["services"][key]["state"], "token_pending")
        self.assertEqual(len(doc["layers"]), 15)

    def test_status_marks_stale_when_open_services_down(self):
        upstream, _opener = upstream_with(error=urllib.error.URLError("down"))
        doc = server.Status(upstream).document()
        self.assertFalse(doc["ok"])
        self.assertEqual(doc["services"]["open_wfs"]["state"], "down")


class HttpTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.httpd = ThreadingHTTPServer(("127.0.0.1", 0), server.Handler)
        cls.port = cls.httpd.server_address[1]
        cls.thread = threading.Thread(target=cls.httpd.serve_forever, daemon=True)
        cls.thread.start()

    @classmethod
    def tearDownClass(cls):
        cls.httpd.shutdown()

    def get(self, path):
        with urllib.request.urlopen(f"http://127.0.0.1:{self.port}{path}", timeout=5) as resp:
            return resp.status, resp.headers, resp.read()

    def test_health_exact_shape(self):
        status, _headers, body = self.get("/api/health")
        self.assertEqual(status, 200)
        self.assertEqual(body, b'{"ok": true}')

    def test_index_and_security_headers(self):
        status, headers, body = self.get("/")
        self.assertEqual(status, 200)
        self.assertIn(b"GovMap Explorer", body)
        csp = headers["Content-Security-Policy"]
        self.assertIn("frame-ancestors https://ziondata.link", csp)
        self.assertIn("https://open.govmap.gov.il", csp)

    def test_layers_endpoint(self):
        _status, _headers, body = self.get("/api/layers")
        names = [layer["name"] for layer in json.loads(body)["layers"]]
        self.assertIn("parcel_all", names)
        self.assertEqual(len(names), 15)

    def test_bad_wfs_request_is_400_json(self):
        try:
            self.get("/api/wfs?layer=nope&gush=1")
            self.fail("expected HTTP 400")
        except urllib.error.HTTPError as err:
            self.assertEqual(err.code, 400)
            self.assertIn("error", json.loads(err.read()))


if __name__ == "__main__":
    unittest.main()
