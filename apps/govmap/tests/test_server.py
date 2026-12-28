"""GovMap Explorer server tests. Stdlib unittest, no live network:
the upstream opener is always a fake."""

import io
import json
import sys
import threading
import time
import unittest
from unittest import mock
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
        self.timeouts = []

    def __call__(self, req, timeout=None):
        self.urls.append(req.full_url)
        self.timeouts.append(timeout)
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

    def test_nominatim_queue_is_bounded(self):
        upstream, opener = upstream_with(b"[]")
        upstream._last_nominatim_at = time.time() + 30  # long queue ahead
        with self.assertRaises(server.UpstreamError) as ctx:
            server.place_search("Haifa", upstream)
        self.assertEqual(ctx.exception.status, 503)
        self.assertTrue(ctx.exception.retry_after_s)
        self.assertEqual(opener.urls, [])  # shed, never called upstream

    def test_backoff_rechecked_after_nominatim_wait(self):
        upstream, opener = upstream_with(b"[]")
        upstream._last_nominatim_at = time.time()  # ~1.1s wait, within cap

        def land_429(_seconds):
            upstream._backoff_until = time.time() + 60

        with mock.patch.object(server.time, "sleep", land_429):
            with self.assertRaises(server.UpstreamError) as ctx:
                server.place_search("Haifa", upstream)
        self.assertEqual(ctx.exception.status, 503)
        self.assertEqual(opener.urls, [])  # 429 during the wait stops the call

    def test_no_redirect_opener(self):
        handler = server._NoRedirect()
        self.assertIsNone(
            handler.redirect_request(None, None, 302, "found", {}, "https://elsewhere.example/")
        )

    def test_clean_geojson_rejects_non_list_features(self):
        for body in (
            b'{"type":"FeatureCollection","features":{"a":1}}',
            b'{"type":"FeatureCollection","features":"nope"}',
            b'{"type":"FeatureCollection","features":[42]}',
            b'{"type":"FeatureCollection"}',
        ):
            with self.assertRaises(server.UpstreamError, msg=body):
                server.clean_geojson(body)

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


PNG = b"\x89PNG\r\n\x1a\n" + b"tile-bytes"
TILE_BBOX = "3870000,3780000,3880000,3790000"  # EPSG:3857 metres, Tel Aviv


class ParseWmsQueryTest(unittest.TestCase):
    def test_tile_ok_and_upstream_params_fixed(self):
        params = server.parse_wms_query(
            {"layers": ["parcel_all"], "bbox": [TILE_BBOX], "width": ["256"], "height": ["256"]}
        )
        self.assertEqual(params["request"], "GetMap")
        self.assertEqual(params["layers"], "parcel_all")
        self.assertEqual(params["srs"], "EPSG:3857")
        self.assertEqual(params["format"], "image/png")
        self.assertEqual(params["bbox"], "3870000.00,3780000.00,3880000.00,3790000.00")

    def test_all_fifteen_layers_allowlisted(self):
        for layer in server.LAYERS:
            server.parse_wms_query({"layers": [layer["name"]], "bbox": [TILE_BBOX]})

    def test_layer_must_be_one_allowlisted_name(self):
        for bad in ["opendata:PARCEL_ALL", "parcel_all,sub_gush_all", "../../etc", "", "nope"]:
            with self.assertRaises(server.BadRequest, msg=bad):
                server.parse_wms_query({"layers": [bad], "bbox": [TILE_BBOX]})
        with self.assertRaises(server.BadRequest):
            server.parse_wms_query({"bbox": [TILE_BBOX]})

    def test_bbox_validation(self):
        for bad in [
            "3870000,3780000,3880000",  # too few
            "a,b,c,d",
            "3880000,3780000,3870000,3790000",  # inverted
            "0,0,100000,100000",  # outside the map area
            "3600000,3250000,4100000,3750000",  # 500 km span, over the cap
            "nan,3780000,3880000,3790000",
            "3870000,3780000,inf,3790000",
            "",
        ]:
            with self.assertRaises(server.BadRequest, msg=bad):
                server.parse_wms_query({"layers": ["parcel_all"], "bbox": [bad]})

    def test_size_bounds_and_no_extra_params(self):
        for bad in [
            {"width": ["0"]},
            {"width": ["513"]},
            {"height": ["-1"]},
            {"width": ["big"]},
            {"format": ["image/jpeg"]},  # format is fixed server-side
            {"request": ["GetCapabilities"]},
            {"styles": ["anything"]},
        ]:
            params = {"layers": ["parcel_all"], "bbox": [TILE_BBOX], **bad}
            with self.assertRaises(server.BadRequest, msg=str(bad)):
                server.parse_wms_query(params)


class WmsProxyTest(unittest.TestCase):
    def test_tile_proxy_url_cache_and_png(self):
        upstream, opener = upstream_with(PNG)
        body, cached = server.wms_tile(
            {"layers": ["parcel_all"], "bbox": [TILE_BBOX], "width": ["256"], "height": ["256"]},
            upstream,
        )
        self.assertEqual(body, PNG)
        self.assertFalse(cached)
        self.assertTrue(opener.urls[0].startswith(server.OPEN_WMS + "?"))
        self.assertIn("request=GetMap", opener.urls[0])
        self.assertIn("layers=parcel_all", opener.urls[0])
        _body, cached = server.wms_tile(
            {"layers": ["parcel_all"], "bbox": [TILE_BBOX], "width": ["256"], "height": ["256"]},
            upstream,
        )
        self.assertTrue(cached)
        self.assertEqual(len(opener.urls), 1)

    def test_non_png_upstream_is_honest_error_not_a_tile(self):
        upstream, _opener = upstream_with(b"<?xml version='1.0'?><ServiceException/>")
        with self.assertRaises(server.UpstreamError) as ctx:
            server.wms_tile({"layers": ["parcel_all"], "bbox": [TILE_BBOX]}, upstream)
        self.assertEqual(ctx.exception.status, 502)

    def test_upstream_failure_is_honest_error(self):
        upstream, _opener = upstream_with(error=urllib.error.URLError("nope"))
        with self.assertRaises(server.UpstreamError) as ctx:
            server.wms_tile({"layers": ["parcel_all"], "bbox": [TILE_BBOX]}, upstream)
        self.assertEqual(ctx.exception.status, 502)

    def test_upstream_endpoints_are_canonical_not_redirecting(self):
        # open.govmap.gov.il 301s to these and the opener refuses
        # redirects, so the constants must name the final hosts.
        self.assertEqual(server.OPEN_WMS, "https://www.govmap.gov.il/api/data/mapi/wms")
        self.assertEqual(server.OPEN_WFS, "https://www.govmap.gov.il/api/data/mapi/wfs")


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

    def test_status_wfs_probe_validates_feature_collection(self):
        def opener(req, timeout=None):
            if "/wms" in req.full_url:
                return FakeResponse(b"\x89PNG\r\n\x1a\nrest")
            return FakeResponse(b"<html>maintenance</html>")  # 200, wrong body

        doc = server.Status(server.Upstream(opener=opener)).document()
        self.assertFalse(doc["ok"])
        self.assertEqual(doc["services"]["open_wfs"]["state"], "down")

    def test_status_probes_do_not_stampede_and_time_out_fast(self):
        calls = []
        lock = threading.Lock()

        def opener(req, timeout=None):
            with lock:
                calls.append(timeout)
            time.sleep(0.05)
            if "/wms" in req.full_url:
                return FakeResponse(b"\x89PNG\r\n\x1a\nrest")
            return FakeResponse(b'{"type":"FeatureCollection","features":[]}')

        status = server.Status(server.Upstream(opener=opener))
        threads = [threading.Thread(target=status.document) for _ in range(6)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
        self.assertEqual(len(calls), 2)  # one WMS + one WFS probe total
        self.assertEqual(set(calls), {server.STATUS_PROBE_TIMEOUT_S})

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
        # Tiles and data are same-origin via /api/wms and /api/wfs; the
        # browser must never need the upstream host (it sends no CORS).
        self.assertNotIn("govmap.gov.il", csp)
        self.assertNotIn("cloudflareinsights", csp)  # no analytics script is loaded

    def test_layers_endpoint(self):
        _status, _headers, body = self.get("/api/layers")
        names = [layer["name"] for layer in json.loads(body)["layers"]]
        self.assertIn("parcel_all", names)
        self.assertEqual(len(names), 15)

    def test_bad_wms_request_is_400_json(self):
        try:
            self.get("/api/wms?layers=nope&bbox=3870000,3780000,3880000,3790000")
            self.fail("expected HTTP 400")
        except urllib.error.HTTPError as err:
            self.assertEqual(err.code, 400)
            self.assertIn("error", json.loads(err.read()))

    def test_index_tiles_go_through_proxy_and_panel_collapses_on_phone(self):
        _status, _headers, body = self.get("/")
        self.assertIn(b'const WMS = "/api/wms"', body)
        self.assertNotIn(b"open.govmap.gov.il/geoserver", body)
        self.assertIn(b'matchMedia("(max-width: 640px)")', body)

    def test_bad_wfs_request_is_400_json(self):
        try:
            self.get("/api/wfs?layer=nope&gush=1")
            self.fail("expected HTTP 400")
        except urllib.error.HTTPError as err:
            self.assertEqual(err.code, 400)
            self.assertIn("error", json.loads(err.read()))


if __name__ == "__main__":
    unittest.main()
