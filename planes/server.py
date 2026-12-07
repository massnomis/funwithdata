"""Sky over Israel: serves the dashboard and a live JSON feed on 127.0.0.1:8750.

Standard library only. The upstream feed is polled at most every TTL seconds no
matter how many browsers are open; if the upstream fails, the last good snapshot
is served and marked stale."""
from __future__ import annotations

import json
import logging
import threading
import time
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from zoneinfo import ZoneInfo

import feeds
import store
import world_feed

ROOT = Path(__file__).resolve().parent
WEB = ROOT / "web"
DATA = ROOT / "data"
REGISTRY = DATA / "israeli_registry.json"
LOG_DB = DATA / "landings.sqlite"
HOST, PORT = "127.0.0.1", 8750
TTL = 8.0
TZ = ZoneInfo("Asia/Jerusalem")

log = logging.getLogger("planes")


class Board:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._snap: dict | None = None
        self._at = 0.0
        self._error: str | None = None
        self.registry = feeds.load_registry(REGISTRY)
        self.landings = store.LandingLog(LOG_DB)
        if not self.registry:
            log.warning("no registry at %s; run tools/fetch_aircraft_db.py for owner details", REGISTRY)

    def snapshot(self) -> dict:
        with self._lock:
            if self._snap is None or time.time() - self._at >= TTL:
                try:
                    ac, now_ms = feeds.fetch_live()
                    planes = [p for p in (feeds.normalize(a, self.registry) for a in ac) if p]
                    planes.sort(key=lambda p: (p["on_ground"], -p["alt"]))
                    self.landings.record(planes)
                    self._snap = {
                        "fetched_at": datetime.now(TZ).isoformat(timespec="seconds"),
                        "feed_time_ms": now_ms,
                        "planes": planes,
                        "summary": feeds.summarize(planes),
                    }
                    self._at = time.time()
                    self._error = None
                except Exception as exc:  # network, JSON, anything upstream
                    self._error = f"{type(exc).__name__}: {exc}"
                    log.warning("live feed failed: %s", self._error)
            base = self._snap or {"fetched_at": None, "feed_time_ms": None, "planes": [], "summary": feeds.summarize([])}
            return {
                **base,
                "stale": self._error is not None,
                "error": self._error,
                "radius_nm": feeds.RADIUS_NM,
                "center": feeds.CENTER,
                "airport": {"name": "Ben Gurion (TLV)", "lat": feeds.TLV[0], "lon": feeds.TLV[1]},
                "landings": {"today": self.landings.counts_today(), "recent": self.landings.recent()},
                "registry": {"loaded": bool(self.registry), "entries": len(self.registry)},
                "schedule": feeds.schedule_status(),
            }


BOARD: Board | None = None

CONTENT_TYPES = {".html": "text/html; charset=utf-8", ".js": "text/javascript", ".css": "text/css"}


class Handler(BaseHTTPRequestHandler):
    server_version = "SkyOverIsrael/1.0"

    def _send(self, status: int, body: bytes, ctype: str, cache: str = "no-store") -> None:
        self.send_response(status)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", cache)
        self.send_header("X-Content-Type-Options", "nosniff")
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(body)

    def do_GET(self) -> None:  # noqa: N802
        path = self.path.split("?", 1)[0]
        if path in ("/", "/index.html"):
            return self._send(200, (WEB / "index.html").read_bytes(), CONTENT_TYPES[".html"])
        if path == "/api/live":
            body = json.dumps(BOARD.snapshot(), ensure_ascii=False).encode("utf-8")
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
        return self._send(404, b"not found", "text/plain; charset=utf-8")

    do_HEAD = do_GET  # noqa: N815

    def log_message(self, fmt: str, *args) -> None:  # keep the log quiet
        log.debug("%s - %s", self.address_string(), fmt % args)


def main() -> None:
    global BOARD
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    BOARD = Board()
    httpd = ThreadingHTTPServer((HOST, PORT), Handler)
    log.info("Sky over Israel on http://%s:%d", HOST, PORT)
    httpd.serve_forever()


if __name__ == "__main__":
    main()
