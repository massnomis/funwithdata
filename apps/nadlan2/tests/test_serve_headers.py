"""Header and cache contract for serve.py (local server, no live calls).

The site used to be served by ``python3 -m http.server``: no security
headers, no explicit caching, and every file in the folder public.
These tests pin the replacement: sibling security headers, a CSP that
matches what the page loads, cache policy by response kind, ETag
revalidation, and an allowlist of public paths.
"""

import http.client
import importlib.util
import json
import threading
from http.server import ThreadingHTTPServer
from pathlib import Path

import pytest

SITE = Path(__file__).resolve().parents[1]


def _load_serve():
    spec = importlib.util.spec_from_file_location("nadlan2_serve", SITE / "serve.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


serve = _load_serve()


@pytest.fixture(scope="module")
def port():
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), serve.Handler)
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    yield httpd.server_address[1]
    httpd.shutdown()


def _get(port, path, method="GET", headers=None):
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
    conn.request(method, path, headers=headers or {})
    resp = conn.getresponse()
    body = resp.read()
    conn.close()
    return resp.status, {k.lower(): v for k, v in resp.getheaders()}, body


def test_security_headers_on_shell(port):
    status, headers, body = _get(port, "/")
    assert status == 200
    assert b"Hot streets" in body
    assert headers["x-content-type-options"] == "nosniff"
    assert headers["referrer-policy"] == "strict-origin-when-cross-origin"
    assert headers["strict-transport-security"] == "max-age=31536000; includeSubDomains"
    assert "camera=()" in headers["permissions-policy"]
    assert "geolocation=()" in headers["permissions-policy"]
    # The hub embeds this page; framing is governed by CSP, not X-Frame-Options.
    assert "x-frame-options" not in headers
    csp = headers["content-security-policy"]
    assert "frame-ancestors https://ziondata.link https://www.ziondata.link" in csp
    assert "script-src 'self' https://unpkg.com" in csp
    assert "'unsafe-inline'" not in csp.split("script-src")[1].split(";")[0]
    # Inline styles in app.js templates and MapLibre's blob worker need these.
    assert "style-src 'self' 'unsafe-inline' https://unpkg.com" in csp
    assert "worker-src 'self' blob:" in csp
    assert "connect-src 'self' https://tiles.openfreemap.org" in csp
    assert "object-src 'none'" in csp


def test_shell_short_cache_meta_revalidates_both_etag(port):
    for path in ("/", "/index.html"):
        status, headers, _ = _get(port, path)
        assert status == 200, path
        assert headers["cache-control"] == (
            "public, max-age=120, stale-while-revalidate=600"
        ), path
        status, headers, body = _get(port, path, headers={"If-None-Match": headers["etag"]})
        assert status == 304, path
        assert body == b""
        assert headers["cache-control"] == (
            "public, max-age=120, stale-while-revalidate=600"
        ), path
    status, headers, _ = _get(port, "/data/meta.json")
    assert status == 200
    assert headers["cache-control"] == "public, max-age=0, must-revalidate"
    status, headers, body = _get(
        port, "/data/meta.json", headers={"If-None-Match": headers["etag"]}
    )
    assert status == 304 and body == b""


def test_hashed_assets_are_immutable_unhashed_revalidate(port):
    status, headers, _ = _get(port, "/assets/app.js?v=0123456789")
    assert status == 200
    assert headers["cache-control"] == "public, max-age=31536000, immutable"
    assert headers["content-type"].startswith("text/javascript")
    for path in ("/assets/app.js", "/assets/app.js?v=not-a-hash", "/assets/site.css"):
        status, headers, _ = _get(port, path)
        assert status == 200, path
        assert headers["cache-control"] == "public, max-age=0, must-revalidate", path


def test_data_files_cache_an_hour_then_revalidate(port):
    for path in ("/data/towns.json", "/data/hoods.geojson"):
        status, headers, _ = _get(port, path)
        assert status == 200, path
        assert headers["cache-control"] == "public, max-age=3600, must-revalidate", path
    _, headers, _ = _get(port, "/data/hoods.geojson")
    assert headers["content-type"].startswith("application/geo+json")


def test_only_public_paths_are_served(port):
    for path in (
        "/README.md",
        "/serve.py",
        "/tests/test_serve_headers.py",
        "/tools/check_freshness.py",
        "/.gitignore",
        "/assets/../README.md",
        "/data/../index.html",
        "/nope.json",
    ):
        status, headers, _ = _get(port, path)
        assert status == 404, path
        assert headers["cache-control"] == "no-store", path
        assert headers["x-content-type-options"] == "nosniff", path


def test_health_robots_sitemap_favicon(port):
    status, headers, body = _get(port, "/api/health")
    assert status == 200
    health = json.loads(body)
    assert health["ok"] is True
    assert set(health) == {"ok", "deals_through", "age_days", "stale", "max_age_days"}
    assert headers["cache-control"] == "no-store"
    status, headers, body = _get(port, "/robots.txt")
    assert status == 200 and b"Sitemap: https://nadlan2.ziondata.link/sitemap.xml" in body
    assert headers["cache-control"] == "public, max-age=3600"
    status, _, body = _get(port, "/sitemap.xml")
    assert status == 200 and b"<loc>https://nadlan2.ziondata.link/</loc>" in body
    status, headers, _ = _get(port, "/favicon.ico")
    assert status == 200 and headers["cache-control"] == "public, max-age=86400"


def test_head_and_method_not_allowed(port):
    status, headers, body = _get(port, "/", method="HEAD")
    assert status == 200 and body == b"" and int(headers["content-length"]) > 0
    status, headers, _ = _get(port, "/", method="POST")
    assert status == 405 and headers["allow"] == "GET, HEAD"


def test_cache_policy_unit():
    assert serve.cache_control("/", "") == serve.SHELL_CACHE
    assert serve.cache_control("/data/meta.json", "") == serve.REVALIDATE
    assert serve.cache_control("/api/health", "") == "no-store"
    assert serve.cache_control("/assets/app.js", "v=abcdef0123") == serve.IMMUTABLE
    assert serve.cache_control("/assets/app.js", "v=ABCDEF0123") == serve.REVALIDATE
    assert serve.cache_control("/data/towns.json", "") == serve.DATA_CACHE
    assert serve.cache_control("/api/health", "") == "no-store"
