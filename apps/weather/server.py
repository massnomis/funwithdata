"""weather.ziondata.link on 127.0.0.1:8832: Israel weather, phone first.

Standard library only. All upstream calls, caching and backoff live in
weather_core.py; this file is the HTTP face. Visitors can only ask about towns
by id, so nothing they send is put into an upstream URL.

Port 8832, not 8830: ops/systemd/ziondata-borsa-internal.service (a private,
Tailscale-only app) already binds 8830.
"""

from __future__ import annotations

import argparse
import base64
import gzip
import json
import logging
import os
import sys
import threading
import time
import urllib.parse
from functools import lru_cache
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

import weather_core as core  # noqa: E402

HOST = os.environ.get("WEATHER_HOST", "127.0.0.1")
PORT = int(os.environ.get("WEATHER_PORT", "8832"))
SITE = "https://weather.ziondata.link"

CSP = (
    "default-src 'self'; "
    "script-src 'self' 'unsafe-inline' https://unpkg.com; "
    "style-src 'self' 'unsafe-inline' https://unpkg.com; "
    "img-src 'self' data: blob: https://tiles.openfreemap.org https://tilecache.rainviewer.com; "
    "connect-src 'self' https://tiles.openfreemap.org https://tilecache.rainviewer.com; "
    "font-src 'self' data: https://tiles.openfreemap.org; "
    "worker-src 'self' blob:; "
    "frame-ancestors https://ziondata.link https://www.ziondata.link; "
    "base-uri 'self'; "
    "form-action 'self'; "
    "object-src 'none'"
)
FAVICON_PNG = base64.b64decode(
    "iVBORw0KGgoAAAANSUhEUgAAABAAAAAQCAYAAAAf8/9hAAAARklEQVR42mNg51djoAQz0NSAZ4ez"
    "/oMwWQbANBMyhCjN+AwhWjMuQ0jSjM0QkjWjG0I9Ayj2AlUCkSrRSJWERJWkTLfcCADq4ypIuziSIgAA"
    "AABJRU5ErkJggg=="
)
STATUS = core.Status()


def security_headers() -> list[tuple[str, str]]:
    return [
        ("X-Content-Type-Options", "nosniff"),
        ("Referrer-Policy", "strict-origin-when-cross-origin"),
        ("Content-Security-Policy", CSP),
        ("Permissions-Policy", "camera=(), microphone=(), geolocation=(self), payment=()"),
        ("Strict-Transport-Security", "max-age=31536000; includeSubDomains"),
    ]


class RateLimiter:
    def __init__(self, limit: int = 120, window_s: float = 60.0):
        self.limit = limit
        self.window_s = window_s
        self._lock = threading.Lock()
        self._hits: dict[str, list[float]] = {}

    def allow(self, key: str) -> bool:
        now = time.time()
        with self._lock:
            hits = [t for t in self._hits.get(key, []) if now - t < self.window_s]
            allowed = len(hits) < self.limit
            if allowed:
                hits.append(now)
            self._hits[key] = hits
            if len(self._hits) > 4096:
                self._hits = {
                    k: v for k, v in self._hits.items() if v and now - v[-1] < self.window_s
                }
            return allowed


LIMITER = RateLimiter()


@lru_cache(maxsize=1)
def _areas_gzip() -> bytes:
    return gzip.compress(core.areas_bytes(), 6)


def _town_param(params: dict[str, list[str]]) -> str:
    if set(params) - {"town"} or len(params.get("town", [])) != 1:
        raise core.UnknownTown("give exactly one town=")
    return core.town(params["town"][0])["id"]


# Routes that may call upstream: rate limited, and HEAD is refused on them.
API = {
    "/api/overview": lambda params: core.overview(),
    "/api/forecast": lambda params: core.forecast(_town_param(params)),
    "/api/shabbat": lambda params: core.shabbat(_town_param(params)),
    "/api/sea": lambda params: core.sea(),
    "/api/radar": lambda params: core.radar(),
    "/api/status": lambda params: STATUS.document(),
}


class Handler(BaseHTTPRequestHandler):
    server_version = "ZiondataWeather/1.0"

    def _send(self, status, body, ctype, cache="no-store", extra=()):
        self._response_started = True
        self.send_response(status)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", cache)
        for name, value in [*security_headers(), *extra]:
            self.send_header(name, value)
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(body)

    def _json(self, status, doc, cache="no-store", extra=()):
        body = json.dumps(doc, ensure_ascii=False, allow_nan=False).encode("utf-8")
        self._send(status, body, "application/json; charset=utf-8", cache, extra)

    def _client_key(self) -> str:
        # Behind the Cloudflare tunnel CF-Connecting-IP is the visitor.
        return self.headers.get("CF-Connecting-IP", "").strip() or self.client_address[0]

    def do_GET(self) -> None:  # noqa: N802
        self._response_started = False
        parsed = urllib.parse.urlsplit(self.path)
        path = parsed.path
        try:
            if path in ("/", "/index.html"):
                return self._send(
                    200,
                    (ROOT / "index.html").read_bytes(),
                    "text/html; charset=utf-8",
                    "public, max-age=300",
                )
            if path == "/api/health":
                return self._send(200, b'{"ok": true}', "application/json")
            if path == "/api/towns":
                return self._json(200, {"towns": list(core.towns())}, "public, max-age=86400")
            if path == "/api/areas":
                gz = "gzip" in self.headers.get("Accept-Encoding", "")
                extra = [("Vary", "Accept-Encoding")]
                if gz:
                    extra.append(("Content-Encoding", "gzip"))
                return self._send(
                    200,
                    _areas_gzip() if gz else core.areas_bytes(),
                    "application/geo+json",
                    "public, max-age=86400",
                    extra,
                )
            if path in API:
                if self.command == "HEAD":
                    return self._json(
                        405, {"error": "HEAD is not supported here"}, extra=[("Allow", "GET")]
                    )
                if not LIMITER.allow(self._client_key()):
                    return self._json(
                        429,
                        {"error": "too many requests", "code": "rate"},
                        extra=[("Retry-After", "60")],
                    )
                params = urllib.parse.parse_qs(parsed.query, keep_blank_values=True)
                return self._json(200, API[path](params))
            if path == "/robots.txt":
                body = f"User-agent: *\nAllow: /\n\nSitemap: {SITE}/sitemap.xml\n".encode()
                return self._send(200, body, "text/plain; charset=utf-8", "public, max-age=3600")
            if path == "/sitemap.xml":
                body = (
                    "<?xml version='1.0' encoding='UTF-8'?>\n"
                    "<urlset xmlns='http://www.sitemaps.org/schemas/sitemap/0.9'>\n"
                    f"<url><loc>{SITE}/</loc></url>\n</urlset>\n"
                ).encode()
                return self._send(
                    200, body, "application/xml; charset=utf-8", "public, max-age=3600"
                )
            if path in ("/favicon.ico", "/favicon.png"):
                return self._send(200, FAVICON_PNG, "image/png", "public, max-age=86400")
            return self._json(404, {"error": "not found"})
        except core.UnknownTown:
            return self._json(400, {"error": "unknown town", "code": "town"})
        except core.UpstreamError as err:
            return self._json(
                503,
                {"error": str(err), "code": err.code},
                extra=[("Retry-After", str(err.retry_after_s))],
            )
        except (BrokenPipeError, ConnectionResetError):
            return None
        except Exception:
            logging.getLogger("weather").exception("unhandled error serving %s", path)
            if self._response_started:
                self.close_connection = True
                return None
            return self._json(500, {"error": "internal error"})

    do_HEAD = do_GET  # noqa: N815

    def _method_not_allowed(self) -> None:
        self._response_started = False
        self._json(405, {"error": "method not allowed"}, extra=[("Allow", "GET, HEAD")])

    do_POST = do_PUT = do_PATCH = do_DELETE = do_OPTIONS = _method_not_allowed  # noqa: N815

    def send_error(self, code, message=None, explain=None) -> None:
        if getattr(self, "_response_started", False):
            self.close_connection = True
            return
        self._response_started = False
        self._json(code, {"error": message or self.responses.get(code, ("error",))[0]})

    def log_message(self, fmt: str, *args) -> None:
        logging.getLogger("weather").debug("%s - %s", self.address_string(), fmt % args)


def main() -> None:
    parser = argparse.ArgumentParser(description="ziondata weather")
    parser.add_argument("--port", type=int, default=PORT, help="default 8832, or WEATHER_PORT")
    port = parser.parse_args().port
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    core.towns()  # fail at start, not on the first visit, if boundaries are missing
    httpd = ThreadingHTTPServer((HOST, port), Handler)
    logging.getLogger("weather").info("weather on http://%s:%d", HOST, port)
    httpd.serve_forever()


if __name__ == "__main__":
    main()
