"""Sky over Israel: serves the dashboard and a live JSON feed on 127.0.0.1:8750.

Standard library only. The upstream feed is polled at most every TTL seconds no
matter how many browsers are open; if the upstream fails, the last good snapshot
is served and marked stale."""

from __future__ import annotations

import argparse
import base64
import json
import logging
import os
import threading
import time
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from zoneinfo import ZoneInfo

import feeds
import store
import timetable
import world_feed

from sky import israel

ROOT = Path(__file__).resolve().parent
WEB = ROOT / "web"
DATA = ROOT / "data"
# The fleet registry is shared data (one file for the planes and flights apps):
# ~/funwithdata-data/israeli_registry.json, overridable with $ISRAELI_REGISTRY.
REGISTRY = israel.registry_path()
LOG_DB = DATA / "landings.sqlite"
# 127.0.0.1 on the Mac, where the tunnel connects locally. Docker sets PLANES_HOST=0.0.0.0.
HOST, PORT = os.environ.get("PLANES_HOST", "127.0.0.1"), int(os.environ.get("PLANES_PORT", "8750"))
TTL = 8.0
RETRY_S = 30.0  # after a failed positions fetch, wait this long before trying again
RATE_LIMIT_RETRY_S = 90.0  # after a 429, back off longer
TIMETABLE_TTL = 300.0  # the Airports Authority table changes slowly
TZ = ZoneInfo("Asia/Jerusalem")

log = logging.getLogger("planes")

# The hub embeds this page. Other sites must not. CSP frame-ancestors is what allows that
# without an X-Frame-Options header (SAMEORIGIN would block ziondata.link).
CSP = (
    "default-src 'self'; "
    "script-src 'self' 'unsafe-inline' https://unpkg.com https://cdn.jsdelivr.net https://static.cloudflareinsights.com; "
    "style-src 'self' 'unsafe-inline' https://unpkg.com; "
    "img-src 'self' data: blob: https://tile.openstreetmap.org https://unpkg.com; "
    "connect-src 'self'; "
    "font-src 'self' data:; "
    "worker-src 'self' blob:; "
    "frame-ancestors https://ziondata.link https://www.ziondata.link; "
    "base-uri 'self'; "
    "form-action 'none'; "
    "object-src 'none'"
)
FAVICON_PNG = base64.b64decode(
    "iVBORw0KGgoAAAANSUhEUgAAABAAAAAQCAYAAAAf8/9hAAAARklEQVR42mNg51djoAQz0NSAZ4ez"
    "/oMwWQbANBMyhCjN+AwhWjMuQ0jSjM0QkjWjG0I9Ayj2AlUCkSrRSJWERJWkTLfcCADq4ypIuziSIgAA"
    "AABJRU5ErkJggg=="
)


def public_feed_error(internal: str | None) -> str | None:
    """A sentence for the page. The exception text stays in the log (it can contain upstream URLs)."""
    if not internal:
        return None
    return "Aircraft positions are temporarily unavailable."


class Board:
    def __init__(self) -> None:
        self._lock = threading.RLock()  # guards state only; never held through network calls
        self._refresh_lock = threading.Lock()  # one live refresh at a time
        self._timetable_lock = threading.Lock()  # one timetable refresh at a time
        self._snap: dict | None = None
        self._at = 0.0
        self._error: str | None = None
        self._retry_at = 0.0
        self._legs: list[dict] | None = None
        self._legs_at = 0.0
        self._legs_error: str | None = None
        self._rate_limited = False
        self.routes = feeds.RouteCache()
        self.registry = israel.load_registry(REGISTRY)
        self._reg_mtime = self._registry_mtime()
        self.landings = store.LandingLog(LOG_DB)
        if not self.registry:
            log.warning(
                "no registry at %s; run tools/fetch_aircraft_db.py for owner details", REGISTRY
            )

    @staticmethod
    def _registry_mtime() -> float:
        try:
            return REGISTRY.stat().st_mtime
        except OSError:
            return 0.0

    def _reload_registry(self) -> None:
        """Pick up a rebuilt registry or a fresh owners file without a restart."""
        mtime = self._registry_mtime()
        if mtime != self._reg_mtime:
            self.registry = israel.load_registry(REGISTRY)
            self._reg_mtime = mtime

    def fleets(self) -> dict:
        """Israeli 4X- aircraft grouped into fleets by owner (shared sky/israel.py grouping)."""
        with self._lock:
            self._reload_registry()
            reg = self.registry
        out = []
        for f in israel.fleets(reg) if reg else []:
            out.append(
                {
                    "key": f["key"],
                    "label": f["label"],
                    "kind": f["kind"],
                    "count": f["count"],
                    "types": f["types"][:5],
                    "aircraft": [
                        {
                            "hex": h,
                            "reg": reg[h].get("reg"),
                            "type": reg[h].get("type"),
                            "model": reg[h].get("model"),
                            "year": reg[h].get("year"),
                            "military": bool(reg[h].get("military")),
                        }
                        for h in f["hexes"]
                    ],
                }
            )
        return {
            "updated": datetime.now(TZ).isoformat(timespec="seconds"),
            "registry": {"loaded": bool(reg), "entries": len(reg)},
            "fleets": out,
        }

    def _timetable(self) -> list[dict] | None:
        """The Airports Authority legs, refetched every few minutes; the last good copy is kept.

        The fetch happens outside the state lock, and only one caller fetches:
        everyone else is served the last copy instead of queueing behind a
        slow network call.
        """
        with self._lock:
            due = self._legs is None or time.time() - self._legs_at >= TIMETABLE_TTL
            legs = self._legs
        if not due or not self._timetable_lock.acquire(blocking=False):
            return legs
        try:
            fresh, error = timetable.fetch(), None
        except Exception as exc:
            fresh, error = None, f"{type(exc).__name__}: {exc}"
            log.warning("timetable fetch failed: %s", error)
        with self._lock:
            if fresh is not None:
                self._legs = fresh
            self._legs_error = error
            self._legs_at = time.time()  # do not retry on every request
            legs = self._legs
        self._timetable_lock.release()
        return legs

    def _feed_state(self, base: dict) -> dict:
        """What the page should say about the live feed: ok, empty (no Israeli aircraft), waiting, delayed or down."""
        last_good = base["fetched_at"]
        if self._error and self._snap is None:
            state = "down"
        elif self._error:
            state = "delayed"
        elif self._snap is None:
            state = (
                "waiting"  # nothing fetched yet; the shared quota pacing (sky/adsb.py) says wait
            )
        elif base["summary"]["israeli"] == 0:
            state = "no_israeli"
        else:
            state = "ok"
        return {"state": state, "rate_limited": self._rate_limited, "last_good": last_good}

    def _refresh_live(self) -> None:
        """Fetch fresh positions if due. Network outside the state lock; only
        one caller refreshes, the rest serve the last snapshot meanwhile."""
        now = time.time()
        with self._lock:
            due = (self._snap is None or now - self._at >= TTL) and now >= self._retry_at
            registry = self.registry
        if not due or not self._refresh_lock.acquire(blocking=False):
            return
        try:
            ac, now_ms = feeds.fetch_live()
            if ac is not None:
                planes = [p for p in (feeds.normalize(a, registry) for a in ac) if p]
                planes.sort(key=lambda p: (p["on_ground"], -p["alt"]))
                self.landings.record(planes)
                snap = {
                    "fetched_at": datetime.now(TZ).isoformat(timespec="seconds"),
                    "feed_time_ms": now_ms,
                    "planes": planes,
                    "summary": israel.summarize(planes),
                }
                with self._lock:
                    self._snap = snap
                    self._at = time.time()
                    self._error = None
                    self._rate_limited = False
            else:
                call = feeds.adsb.last_call()
                failed = call.get("ok") is False and now - (call.get("at") or 0) < 3 * TTL
                if failed:  # a request that was sent failed (network or HTTP, 429 included)
                    limited = call.get("status") == 429 or feeds.adsb.quota_wait_seconds() > 0
                    with self._lock:
                        self._error = f"adsb.lol request failed ({call.get('status') or 'network'})"
                        self._rate_limited = limited
                        self._retry_at = time.time() + (RATE_LIMIT_RETRY_S if limited else RETRY_S)
                    log.warning(
                        "live feed failed: %s (retry in %ds)",
                        self._error,
                        RATE_LIMIT_RETRY_S if limited else RETRY_S,
                    )
                else:
                    # Paced by the shared quota (sky/adsb.py): keep the last snapshot, look again next tick.
                    with self._lock:
                        self._at = now
        finally:
            self._refresh_lock.release()

    def snapshot(self) -> dict:
        self._refresh_live()
        legs = self._timetable()
        with self._lock:
            base = self._snap or {
                "fetched_at": None,
                "feed_time_ms": None,
                "planes": [],
                "summary": israel.summarize([]),
            }
            planes = base["planes"]
            ask = sorted(
                (p for p in planes if p["flight"]), key=lambda p: (not p["israeli"], p["dist_tlv"])
            )
            self.routes.want([p["flight"] for p in ask])
            planes = [
                {**p, "route": self.routes.get(p["flight"]) if p["flight"] else None}
                for p in planes
            ]
            return {
                **base,
                "planes": planes,
                "feed": self._feed_state(base),
                "stale": self._error is not None,
                "radius_nm": feeds.RADIUS_NM,
                "center": feeds.CENTER,
                "airport": {"name": "Ben Gurion (TLV)", "lat": feeds.TLV[0], "lon": feeds.TLV[1]},
                "landings": {
                    "today": self.landings.counts_today(),
                    "recent": self.landings.recent(),
                },
                "registry": {"loaded": bool(self.registry), "entries": len(self.registry)},
                "schedule": _public_schedule(
                    timetable.summary(base["planes"], legs, datetime.now(TZ), self._legs_error)
                ),
                "error": public_feed_error(self._error),
            }


def _public_schedule(schedule: dict) -> dict:
    """The page uses `message`. Drop the raw exception, which can name the upstream host."""
    if not schedule.get("error"):
        return schedule
    return {**schedule, "error": None}


BOARD: Board | None = None

CONTENT_TYPES = {
    ".html": "text/html; charset=utf-8",
    ".js": "text/javascript",
    ".css": "text/css",
    ".png": "image/png",
    ".txt": "text/plain; charset=utf-8",
    ".xml": "application/xml; charset=utf-8",
}


def security_headers() -> list[tuple[str, str]]:
    return [
        ("X-Content-Type-Options", "nosniff"),
        ("Referrer-Policy", "strict-origin-when-cross-origin"),
        ("Content-Security-Policy", CSP),
        ("Permissions-Policy", "camera=(), microphone=(), geolocation=(), payment=()"),
        ("Strict-Transport-Security", "max-age=31536000; includeSubDomains"),
    ]


class Handler(BaseHTTPRequestHandler):
    server_version = "SkyOverIsrael/1.0"

    def _send(self, status: int, body: bytes, ctype: str, cache: str = "no-store") -> None:
        self.send_response(status)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", cache)
        for name, value in security_headers():
            self.send_header(name, value)
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(body)

    def do_GET(self) -> None:  # noqa: N802
        path = self.path.split("?", 1)[0]
        if path in ("/", "/index.html"):
            return self._send(
                200,
                (WEB / "index.html").read_bytes(),
                CONTENT_TYPES[".html"],
                "public, max-age=300",
            )
        if path == "/api/live":
            body = json.dumps(BOARD.snapshot(), ensure_ascii=False).encode("utf-8")
            return self._send(200, body, "application/json; charset=utf-8")
        if path == "/api/fleets":
            body = json.dumps(BOARD.fleets(), ensure_ascii=False).encode("utf-8")
            return self._send(200, body, "application/json; charset=utf-8")
        if path == "/api/world":
            # Worldwide OpenSky snapshot shared with the flights app; refreshed at most every 15 min.
            world_feed.refresh_in_background(log.info)
            try:
                body = world_feed.PATH.read_bytes()
            except FileNotFoundError:
                body = b'{"fields": [], "aircraft": [], "fetched_at": null}'
            return self._send(200, body, "application/json; charset=utf-8")
        if path == "/api/health":
            return self._send(200, b'{"ok": true}', "application/json")
        if path == "/robots.txt":
            body = b"User-agent: *\nAllow: /\n\nSitemap: https://planes.ziondata.link/sitemap.xml\n"
            return self._send(200, body, CONTENT_TYPES[".txt"], "public, max-age=3600")
        if path == "/sitemap.xml":
            body = (
                b"<?xml version='1.0' encoding='UTF-8'?>\n"
                b"<urlset xmlns='http://www.sitemaps.org/schemas/sitemap/0.9'>\n"
                b"<url><loc>https://planes.ziondata.link/</loc></url>\n"
                b"</urlset>\n"
            )
            return self._send(200, body, CONTENT_TYPES[".xml"], "public, max-age=3600")
        if path in ("/favicon.ico", "/favicon.png"):
            return self._send(200, FAVICON_PNG, CONTENT_TYPES[".png"], "public, max-age=86400")
        return self._send(404, b"not found", "text/plain; charset=utf-8")

    do_HEAD = do_GET  # noqa: N815

    def log_message(self, fmt: str, *args) -> None:  # keep the log quiet
        log.debug("%s - %s", self.address_string(), fmt % args)


def main() -> None:
    global BOARD, PORT
    parser = argparse.ArgumentParser(description="Sky over Israel")
    parser.add_argument(
        "--port", type=int, default=PORT, help="port to listen on (default 8750, or PLANES_PORT)"
    )
    PORT = parser.parse_args().port
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    BOARD = Board()
    httpd = ThreadingHTTPServer((HOST, PORT), Handler)
    log.info("Sky over Israel on http://%s:%d", HOST, PORT)
    httpd.serve_forever()


if __name__ == "__main__":
    main()
