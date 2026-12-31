"""Nadlan (nadlan2.ziondata.link) static server on 127.0.0.1:8785.

Standard library only, following the sibling servers in this repo
(apps/govmap/server.py, apps/planes/server.py, apps/hub/serve.py): the
same security-header set, a Content-Security-Policy tailored to what the
page actually loads, and an explicit Cache-Control per response kind.
This replaces ``python3 -m http.server``, which sent none of those
headers and served every file in the folder.

Only the public site is served: the shell (``/``, ``/index.html``),
``assets/*.js|css``, ``data/**/*.json|geojson`` (including the
PC-built streets/comps/parcels subfolders), plus generated
``/robots.txt``, ``/sitemap.xml``, ``/favicon.ico`` and ``/api/health``.
Tests, tools, the README and this file answer 404.

Cache policy, from how the site is built:

- Shell: ``max-age=120, stale-while-revalidate=600`` with an ETag.
  The edge/browser may serve the shell for two minutes (then stale for
  up to ten while revalidating in the background) instead of paying a
  tunnel round trip per visit; a deploy or headline refresh is visible
  within that window, and revalidation is a 304 when nothing changed.
  ``data/meta.json`` stays ``max-age=0, must-revalidate``: it carries
  the deals-through date the trust line shows, so freshness wins there.
- Assets requested with ``?v=<10 hex>`` (the first ten characters of
  the file's sha256, pinned by tests): a year, ``immutable``. A changed
  asset gets a new URL from the shell, so the old one never needs
  revalidating. The same asset without ``?v=`` revalidates.
- Other data files: one hour, then revalidate. The deal archive is
  rebuilt weekly by ops/refresh_nadlan2.sh into the run-data overlay
  (the hub already calls the
  snapshot stale after 30 days), so an hour is fresh enough for the
  large town/hood files while a refresh still lands the same day.

The hub embeds this page, so CSP ``frame-ancestors`` allows
ziondata.link (the govmap/planes pattern) and there is deliberately no
``X-Frame-Options``. ``style-src`` keeps ``'unsafe-inline'`` because
app.js templates carry inline styles; ``script-src`` does not, because
the page has no inline script. If the optional nadlan2_service is ever
wired in via ``assets/config.js``, its origin must be added to
``connect-src`` in the same change or the browser will block it.
"""

from __future__ import annotations

import argparse
import base64
import json
import logging
import os
import re
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from datetime import date, datetime
from pathlib import Path
from zoneinfo import ZoneInfo
from urllib.parse import parse_qs, unquote, urlsplit

ROOT = Path(__file__).resolve().parent
# Weekly refresh overlay (ops/refresh_nadlan2.sh, mapping-refresh pattern):
# rebuilt shell + data land in ~/run-data/nadlan2/{index.html,data/} and are
# preferred over the committed snapshot when present, so a refresh never
# dirties the git checkout. Absent overlay = committed snapshot serves.
OVERLAY = Path(os.environ.get("NADLAN2_OVERLAY", Path.home() / "run-data" / "nadlan2"))
HOST = os.environ.get("NADLAN2_HOST", "127.0.0.1")
PORT = int(os.environ.get("NADLAN2_PORT", "8785"))

log = logging.getLogger("nadlan2")

CSP = (
    "default-src 'self'; "
    "script-src 'self' https://unpkg.com https://static.cloudflareinsights.com; "
    "style-src 'self' 'unsafe-inline' https://unpkg.com; "
    "img-src 'self' data: blob: https://tiles.openfreemap.org; "
    "connect-src 'self' https://tiles.openfreemap.org https://cloudflareinsights.com; "
    "font-src 'self' data: https://tiles.openfreemap.org; "
    "worker-src 'self' blob:; "
    "frame-ancestors https://ziondata.link https://www.ziondata.link; "
    "base-uri 'self'; "
    "form-action 'self'; "
    "object-src 'none'"
)

# Same 16x16 mark the sibling servers answer with; browsers request
# /favicon.ico even though the page carries a data-URI icon.
FAVICON_PNG = base64.b64decode(
    "iVBORw0KGgoAAAANSUhEUgAAABAAAAAQCAYAAAAf8/9hAAAARklEQVR42mNg51djoAQz0NSAZ4ez"
    "/oMwWQbANBMyhCjN+AwhWjMuQ0jSjM0QkjWjG0I9Ayj2AlUCkSrRSJWERJWkTLfcCADq4ypIuziSIgAA"
    "AABJRU5ErkJggg=="
)

CONTENT_TYPES = {
    ".html": "text/html; charset=utf-8",
    ".css": "text/css; charset=utf-8",
    ".js": "text/javascript; charset=utf-8",
    ".json": "application/json; charset=utf-8",
    ".geojson": "application/geo+json; charset=utf-8",
    ".png": "image/png",
    ".txt": "text/plain; charset=utf-8",
    ".xml": "application/xml; charset=utf-8",
}

REVALIDATE = "public, max-age=0, must-revalidate"
SHELL_CACHE = "public, max-age=120, stale-while-revalidate=600"
IMMUTABLE = "public, max-age=31536000, immutable"
DATA_CACHE = "public, max-age=3600, must-revalidate"

_HASHED = re.compile(r"^[0-9a-f]{10}$")

# Same limit as the hub's interpret_data and tools/check_freshness.py:
# records lagged 82 days at retrieval, the snapshot is stale 30 days
# after retrieval, plus margin. Keep the three in step.
DEALS_THROUGH_MAX_AGE_DAYS = 120


def health_payload(today: date | None = None, meta_path: Path | None = None) -> dict:
    """Liveness plus data age for /api/health.

    ``ok`` stays true even when the data is stale or meta.json is
    unreadable: this endpoint answers "is the process serving", and
    stale data is not fixed by restarting (ops/data_freshness.py
    alerts on it instead, via the hub's interpret_data). Freshness
    rides in the extra fields so a monitor can alert without a
    restart loop. Unreadable or future-dated meta reports
    ``stale: true`` with null age — unknown must never read as fresh.
    Extra fields only; ``{"ok": true}`` consumers keep working.
    """
    payload: dict = {
        "ok": True,
        "deals_through": None,
        "age_days": None,
        "stale": True,
        "max_age_days": DEALS_THROUGH_MAX_AGE_DAYS,
    }
    try:
        meta = json.loads((meta_path or _served_meta_path()).read_text(encoding="utf-8"))
        raw = meta["deals_through"]
        through = date.fromisoformat(raw)
    except (OSError, ValueError, KeyError, TypeError):
        return payload
    if today is None:
        today = datetime.now(ZoneInfo("Asia/Jerusalem")).date()
    age = (today - through).days
    payload.update(
        deals_through=raw,
        age_days=age,
        stale=age < 0 or age > DEALS_THROUGH_MAX_AGE_DAYS,
    )
    return payload


def _overlay_file(rel: str) -> Path | None:
    """A refresh-overlay file, or None. Same escape/dotfile rules as ROOT."""
    candidate = OVERLAY / rel
    try:
        resolved = candidate.resolve()
        resolved.relative_to(OVERLAY.resolve())
    except (OSError, ValueError):
        return None
    if any(part.startswith(".") for part in resolved.relative_to(OVERLAY.resolve()).parts):
        return None
    return resolved if resolved.is_file() else None


def _served_meta_path() -> Path:
    return _overlay_file("data/meta.json") or ROOT / "data" / "meta.json"


def security_headers() -> list[tuple[str, str]]:
    return [
        ("X-Content-Type-Options", "nosniff"),
        ("Referrer-Policy", "strict-origin-when-cross-origin"),
        ("Content-Security-Policy", CSP),
        ("Permissions-Policy", "camera=(), microphone=(), geolocation=(), payment=()"),
        ("Strict-Transport-Security", "max-age=31536000; includeSubDomains"),
    ]


def cache_control(path: str, query: str) -> str:
    """The Cache-Control for a public path; see the module docstring."""
    if path in ("/", "/index.html"):
        return SHELL_CACHE
    if path == "/data/meta.json":
        return REVALIDATE
    if path.startswith("/assets/"):
        version = parse_qs(query).get("v", [""])[0]
        return IMMUTABLE if _HASHED.match(version) else REVALIDATE
    if path.startswith("/data/"):
        return DATA_CACHE
    if path in ("/robots.txt", "/sitemap.xml"):
        return "public, max-age=3600"
    if path in ("/favicon.ico", "/favicon.png"):
        return "public, max-age=86400"
    return "no-store"


def public_file(path: str) -> Path | None:
    """Resolve a request path to a servable file, or None for a 404.

    Allowlist only: the shell, assets/*.js|css and data/**/*.json|geojson.
    Anything else in the folder (tests, tools, README, this server,
    dotfiles) is not public, and ``..`` cannot escape the site folder.
    """
    if path in ("/", "/index.html"):
        overlay = _overlay_file("index.html")
        if overlay is not None:
            return overlay
        candidate = ROOT / "index.html"
    elif path.startswith("/assets/") and Path(path).suffix in (".js", ".css"):
        candidate = ROOT / path.lstrip("/")
    elif path.startswith("/data/") and Path(path).suffix in (".json", ".geojson"):
        overlay = _overlay_file(path.lstrip("/"))
        if overlay is not None:
            return overlay
        candidate = ROOT / path.lstrip("/")
    else:
        return None
    try:
        resolved = candidate.resolve()
        resolved.relative_to(ROOT.resolve())
    except (OSError, ValueError):
        return None
    if any(part.startswith(".") for part in resolved.relative_to(ROOT.resolve()).parts):
        return None
    return resolved if resolved.is_file() else None


class Handler(BaseHTTPRequestHandler):
    server_version = "Nadlan/1.0"
    sys_version = ""

    def _send(
        self,
        status: int,
        body: bytes,
        ctype: str,
        cache: str = "no-store",
        etag: str | None = None,
    ) -> None:
        self.send_response(status)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", cache)
        if etag:
            self.send_header("ETag", etag)
        for name, value in security_headers():
            self.send_header(name, value)
        self.end_headers()
        if self.command != "HEAD" and body:
            self.wfile.write(body)

    def _send_file(self, file: Path, path: str, query: str) -> None:
        stat = file.stat()
        etag = f'"{stat.st_size:x}-{stat.st_mtime_ns:x}"'
        cache = cache_control(path, query)
        if self.headers.get("If-None-Match", "").strip() in (etag, "*"):
            return self._send(304, b"", CONTENT_TYPES[file.suffix], cache, etag)
        self._send(200, file.read_bytes(), CONTENT_TYPES[file.suffix], cache, etag)

    def do_GET(self) -> None:  # noqa: N802
        split = urlsplit(self.path)
        path = unquote(split.path)
        if path == "/api/health":
            body = json.dumps(health_payload()).encode()
            return self._send(200, body, "application/json")
        if path == "/robots.txt":
            body = b"User-agent: *\nAllow: /\n\nSitemap: https://nadlan2.ziondata.link/sitemap.xml\n"
            return self._send(200, body, CONTENT_TYPES[".txt"], cache_control(path, ""))
        if path == "/sitemap.xml":
            body = (
                b"<?xml version='1.0' encoding='UTF-8'?>\n"
                b"<urlset xmlns='http://www.sitemaps.org/schemas/sitemap/0.9'>\n"
                b"<url><loc>https://nadlan2.ziondata.link/</loc></url>\n"
                b"</urlset>\n"
            )
            return self._send(200, body, CONTENT_TYPES[".xml"], cache_control(path, ""))
        if path in ("/favicon.ico", "/favicon.png"):
            return self._send(200, FAVICON_PNG, CONTENT_TYPES[".png"], cache_control(path, ""))
        file = public_file(path)
        if file is None:
            return self._send(404, b"not found", "text/plain; charset=utf-8")
        return self._send_file(file, path, split.query)

    do_HEAD = do_GET  # noqa: N815

    def _method_not_allowed(self) -> None:
        body = b"method not allowed"
        self.send_response(405)
        self.send_header("Allow", "GET, HEAD")
        self.send_header("Content-Type", "text/plain; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        for name, value in security_headers():
            self.send_header(name, value)
        self.end_headers()
        self.wfile.write(body)

    do_POST = _method_not_allowed  # noqa: N815
    do_PUT = _method_not_allowed  # noqa: N815
    do_DELETE = _method_not_allowed  # noqa: N815
    do_PATCH = _method_not_allowed  # noqa: N815

    def log_message(self, fmt: str, *args) -> None:
        log.debug("%s - %s", self.address_string(), fmt % args)


def main() -> None:
    parser = argparse.ArgumentParser(description="Nadlan static site")
    parser.add_argument(
        "--port", type=int, default=PORT, help="port to listen on (default 8785, or NADLAN2_PORT)"
    )
    parser.add_argument("--host", default=HOST, help="host to bind (default 127.0.0.1)")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    httpd = ThreadingHTTPServer((args.host, args.port), Handler)
    log.info("nadlan2.ziondata.link on http://%s:%d", args.host, args.port)
    httpd.serve_forever()


if __name__ == "__main__":
    main()
