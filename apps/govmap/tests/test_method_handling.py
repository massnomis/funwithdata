"""Method handling, duplicate parameters and error shape.

Residuals from the data lane: HEAD ran the full GET path (rate-limit
budget + upstream fetches), non-GET methods got BaseHTTPRequestHandler's
501 HTML without security headers, unhandled exceptions dropped the
connection with no JSON, and duplicate query parameters were first-wins.
No live network: handler tests run against a local server with the
upstream/limiter/status objects mocked where a request could reach them.
"""

import http.client
import json
import sys
import threading
import unittest
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import server  # noqa: E402


class DuplicateParamsTest(unittest.TestCase):
    def test_wfs_duplicate_layer_refused(self):
        with self.assertRaises(server.BadRequest):
            server.parse_wfs_query({"layer": ["parcel_all", "parcel_all"], "gush": ["6904"]})

    def test_wfs_duplicate_gush_refused_even_if_same(self):
        with self.assertRaises(server.BadRequest):
            server.parse_wfs_query({"gush": ["6904", "6904"]})

    def test_wms_duplicate_bbox_refused(self):
        with self.assertRaises(server.BadRequest):
            server.parse_wms_query(
                {
                    "layers": ["parcel_all"],
                    "bbox": ["3870000,3780000,3880000,3790000"] * 2,
                }
            )

    def test_search_query_parse(self):
        self.assertEqual(server.parse_search_query({"q": ["Tel Aviv"]}), "Tel Aviv")
        with self.assertRaises(server.BadRequest):
            server.parse_search_query({"q": ["a", "b"]})
        with self.assertRaises(server.BadRequest):
            server.parse_search_query({"q": ["Tel Aviv"], "format": ["xml"]})


class IncompleteReadTest(unittest.TestCase):
    def test_incomplete_read_is_upstream_error_not_crash(self):
        def opener(req, timeout=None):
            raise http.client.IncompleteRead(b"partial")

        upstream = server.Upstream(opener=opener)
        with self.assertRaises(server.UpstreamError):
            upstream.fetch("https://example.invalid/x")


class HttpMethodTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.httpd = ThreadingHTTPServer(("127.0.0.1", 0), server.Handler)
        cls.port = cls.httpd.server_address[1]
        cls.thread = threading.Thread(target=cls.httpd.serve_forever, daemon=True)
        cls.thread.start()

    @classmethod
    def tearDownClass(cls):
        cls.httpd.shutdown()

    def request(self, method, path):
        req = urllib.request.Request(
            f"http://127.0.0.1:{self.port}{path}", method=method
        )
        try:
            with urllib.request.urlopen(req, timeout=5) as resp:
                return resp.status, resp.headers, resp.read()
        except urllib.error.HTTPError as err:
            return err.code, err.headers, err.read()

    def test_head_health_ok_no_body(self):
        status, headers, body = self.request("HEAD", "/api/health")
        self.assertEqual(status, 200)
        self.assertEqual(body, b"")
        self.assertEqual(headers["Content-Length"], str(len(b'{"ok": true}')))

    def test_head_proxy_refused_without_rate_limit_or_upstream(self):
        limiter = mock.Mock()
        limiter.allow.return_value = True
        with (
            mock.patch.object(server, "LIMITER", limiter),
            mock.patch.object(server, "wfs_query_with_age") as wfs,
        ):
            status, headers, body = self.request("HEAD", "/api/wfs?gush=6904")
        self.assertEqual(status, 405)
        self.assertEqual(headers["Allow"], "GET")
        self.assertIn("error", json.loads(body) if body else {"error": "head"})
        limiter.allow.assert_not_called()
        wfs.assert_not_called()

    def test_head_status_refused_without_probing(self):
        with mock.patch.object(server.STATUS, "document") as doc:
            status, _headers, _body = self.request("HEAD", "/api/status")
        self.assertEqual(status, 405)
        doc.assert_not_called()

    def test_post_is_405_json_with_security_headers(self):
        status, headers, body = self.request("POST", "/api/wfs?gush=6904")
        self.assertEqual(status, 405)
        self.assertEqual(headers["Allow"], "GET, HEAD")
        self.assertIn("error", json.loads(body))
        self.assertEqual(headers["X-Content-Type-Options"], "nosniff")
        self.assertIn("default-src 'self'", headers["Content-Security-Policy"])

    def test_unknown_method_is_json_not_html(self):
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=5)
        conn.request("BREW", "/api/health")
        resp = conn.getresponse()
        body = resp.read()
        conn.close()
        self.assertEqual(resp.status, 501)
        self.assertIn("error", json.loads(body))
        self.assertEqual(resp.getheader("X-Content-Type-Options"), "nosniff")

    def test_duplicate_param_400_before_rate_limit(self):
        limiter = mock.Mock()
        limiter.allow.return_value = True
        with mock.patch.object(server, "LIMITER", limiter):
            status, _headers, body = self.request(
                "GET", "/api/wfs?gush=6904&gush=6905"
            )
        self.assertEqual(status, 400)
        self.assertIn("duplicate", json.loads(body)["error"])
        limiter.allow.assert_not_called()

    def test_duplicate_search_q_400(self):
        status, _headers, body = self.request("GET", "/api/search?q=aa&q=bb")
        self.assertEqual(status, 400)
        self.assertIn("duplicate", json.loads(body)["error"])

    def test_unhandled_exception_is_500_json(self):
        with mock.patch.object(
            server.STATUS, "document", side_effect=RuntimeError("boom")
        ):
            status, headers, body = self.request("GET", "/api/status")
        self.assertEqual(status, 500)
        self.assertEqual(json.loads(body), {"error": "internal error"})
        self.assertEqual(headers["X-Content-Type-Options"], "nosniff")
        self.assertNotIn(b"boom", body)

    def test_get_health_still_works_after_errors(self):
        self.request("POST", "/api/health")
        status, _headers, body = self.request("GET", "/api/health")
        self.assertEqual((status, body), (200, b'{"ok": true}'))


if __name__ == "__main__":
    unittest.main()
