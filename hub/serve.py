"""ziondata.link front page on 127.0.0.1:8790.

Serves index.html, sites.json, and /api/status: every site's public URL is checked
(at most every TTL seconds, however many visitors there are) and reported as up,
redirecting, sign-in, down, or planned. Standard library only.

The page works without this server too (static hosting): it then just shows the
sites without live status."""
from __future__ import annotations

import json
import logging
import os
import sys
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlsplit
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parent
HOST, PORT = "127.0.0.1", int(os.environ.get("HUB_PORT", "8790"))  # or: serve.py --port N
TTL = 30.0
UA = "ziondata-hub/1.0"
TZ = ZoneInfo("Asia/Jerusalem")
log = logging.getLogger("hub")

_lock = threading.Lock()
_cache: dict = {"at": 0.0, "data": None}


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):  # report redirects instead of following them
        return None


_OPENER = urllib.request.build_opener(_NoRedirect)


def probe(site: dict) -> dict:
    if site.get("planned"):
        return {"state": "planned", "code": None, "ms": None}
    req = urllib.request.Request(site["url"], headers={"User-Agent": UA})
    started = time.time()
    location = None
    try:
        with _OPENER.open(req, timeout=6) as resp:
            code = resp.status
    except urllib.error.HTTPError as exc:  # redirects and errors arrive here (we do not follow redirects)
        code = exc.code
        location = exc.headers.get("Location")
    except Exception as exc:  # DNS, TLS, timeout, connection refused
        return {"state": "down", "code": None, "ms": None, "error": type(exc).__name__}
    ms = round((time.time() - started) * 1000)
    if 300 <= code < 400:
        # Access sign-in pages redirect to a login host; any other redirect is just a redirect.
        state = "sign-in" if location and "cloudflareaccess" in location else "redirect"
    elif 200 <= code < 300:
        state = "up"
    else:
        state = "down"
    return {"state": state, "code": code, "ms": ms}


def load_config(show_all: bool = False) -> dict:
    """sites.json; without show_all the private groups and their sites are left out entirely."""
    cfg = json.loads((ROOT / "sites.json").read_text(encoding="utf-8"))
    if show_all:
        return cfg
    hidden = {g["id"] for g in cfg["groups"] if g.get("private")}
    return {
        "groups": [g for g in cfg["groups"] if g["id"] not in hidden],
        "sites": [s for s in cfg["sites"] if s["group"] not in hidden],
    }


def wants_all(path: str) -> bool:
    return parse_qs(urlsplit(path).query).get("all", [""])[0] == "1"


def status(show_all: bool = False) -> dict:
    full = _status()
    if show_all:
        return full
    ids = {s["id"] for s in load_config(False)["sites"]}
    return {"checked": full["checked"], "sites": {k: v for k, v in full["sites"].items() if k in ids}}


def _status() -> dict:
    with _lock:
        if _cache["data"] is None or time.time() - _cache["at"] >= TTL:
            sites = load_config(True)["sites"]
            with ThreadPoolExecutor(max_workers=8) as pool:
                results = list(pool.map(probe, sites))
            _cache["data"] = {
                "checked": datetime.now(TZ).isoformat(timespec="seconds"),
                "sites": {s["id"]: r for s, r in zip(sites, results, strict=True)},
            }
            _cache["at"] = time.time()
        return _cache["data"]


CONTENT_TYPES = {".html": "text/html; charset=utf-8", ".json": "application/json; charset=utf-8"}


class Handler(BaseHTTPRequestHandler):
    server_version = "ziondata-hub/1.0"

    def _send(self, code: int, body: bytes, ctype: str, cache: str = "no-store") -> None:
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", cache)
        self.send_header("X-Content-Type-Options", "nosniff")
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(body)

    def do_GET(self) -> None:  # noqa: N802
        path = self.path.split("?", 1)[0]
        show_all = wants_all(self.path)
        if path in ("/", "/index.html"):
            return self._send(200, (ROOT / "index.html").read_bytes(), CONTENT_TYPES[".html"])
        if path == "/sites.json":
            return self._send(200, json.dumps(load_config(show_all), ensure_ascii=False).encode("utf-8"),
                              CONTENT_TYPES[".json"])
        if path == "/api/status":
            return self._send(200, json.dumps(status(show_all), ensure_ascii=False).encode("utf-8"),
                              CONTENT_TYPES[".json"])
        if path == "/api/health":
            return self._send(200, b'{"ok": true}', CONTENT_TYPES[".json"])
        return self._send(404, b"not found", "text/plain; charset=utf-8")

    do_HEAD = do_GET  # noqa: N815

    def log_message(self, fmt: str, *args) -> None:
        log.debug("%s - %s", self.address_string(), fmt % args)


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    global PORT
    if "--port" in sys.argv:
        PORT = int(sys.argv[sys.argv.index("--port") + 1])
    httpd = ThreadingHTTPServer((HOST, PORT), Handler)
    log.info("ziondata.link hub on http://%s:%d", HOST, PORT)
    httpd.serve_forever()


if __name__ == "__main__":
    main()
