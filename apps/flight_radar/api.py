"""Read-only JSON API beside the Sky Radar Streamlit page, for the iPhone app.

    python api.py                 # http://127.0.0.1:8765
    python api.py --port 9000

GET /api/live    live aircraft around Israel, plus Israeli airlines anywhere
GET /api/world   the shared OpenSky snapshot, at most 15 minutes old
GET /api/board   Ben Gurion arrivals and departures (data.gov.il)
GET /api/health  process up, plus last-fetch age and stale flag per feed
                 (live tiles, world snapshot, board) and adsb.lol quota wait;
                 reads cached state only, never triggers an upstream fetch

It uses the same modules as app.py (adsb, israel, schedule, world_feed), so the feed
quota, the live tiles and the world snapshot are shared with the other sky apps.
Nothing here writes anything those modules do not already write.
"""

from __future__ import annotations

import argparse
import json
import logging
import threading
import time
from collections.abc import Callable
from datetime import UTC, datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any
from zoneinfo import ZoneInfo

import adsb
import freshness
import israel
import pandas as pd
import schedule
import world_feed

log = logging.getLogger("sky_radar_api")

TZ = ZoneInfo("Asia/Jerusalem")
CENTER = (31.5, 34.9)  # app.py's default live centre
RADIUS_NM = 250  # one adsb.lol cell
BOARD_TTL_S = 300
# A feed older than this reads stale in /api/health: live tiles use
# 5 minutes (a missed quota slot; the reader-facing stale line in
# sky/adsb STALE_TILE_S is 150 s), the world snapshot the same
# 20 minutes freshness.publish uses, the board twice its cache TTL.
LIVE_STALE_S = 300
WORLD_STALE_S = 20 * 60
BOARD_STALE_S = 2 * BOARD_TTL_S
# A fetch timestamp further ahead than this is a wrong clock, not a fresh
# feed: report the negative age, flag it, and read stale (trust.py uses
# the same tolerance for the page's wording).
FUTURE_TOLERANCE_S = 120
DEFAULT_PORT = 8765


def _number(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, int | float):
        return None
    return value if value == value else None  # drop NaN


def aircraft(record: dict, route: dict | None, registry: dict, world: bool) -> dict | None:
    """One aircraft in the shape the app reads. None without a position."""
    lat, lon = _number(record.get("lat")), _number(record.get("lon"))
    if lat is None or lon is None:
        return None
    hex_id = str(record.get("hex") or "").lower()
    callsign = str(record.get("flight") or "").strip()
    reg = str(record.get("r") or "")
    route = route or {}
    israeli, airline = adsb.aircraft_flags(
        hex_id, reg, callsign, route.get("airline_country") or ""
    )
    on_ground = record.get("alt_baro") == "ground"
    entry = registry.get(hex_id) or {}
    progress = None
    ends = [route.get(k) for k in ("From_lat", "From_lon", "To_lat", "To_lon")]
    if all(_number(v) is not None for v in ends):
        progress = round(100 * adsb.route_progress(*ends, lat, lon))
    return {
        "hex": hex_id,
        "flight": callsign,
        "reg": reg or entry.get("reg"),
        "type": record.get("t") or entry.get("type"),
        "lat": lat,
        "lon": lon,
        "alt": 0 if on_ground else _number(record.get("alt_baro")),
        "on_ground": on_ground,
        "gs": _number(record.get("gs")),
        "track": _number(record.get("track")),
        "israeli": israeli,
        "israeli_airline": airline,
        "world": world,
        "airline": route.get("Airline") or None,
        "from": route.get("From"),
        "from_city": route.get("From_City"),
        "to": route.get("To"),
        "to_city": route.get("To_City"),
        "progress": progress,
    }


class Radar:
    """The live picture and the airport board. Feeds are injected so tests need no network."""

    def __init__(
        self,
        live_feed: Any | None = None,
        route_cache: Any | None = None,
        load_world: Callable[[], tuple[list[dict], str | None]] | None = None,
        fetch_schedule: Callable[[], pd.DataFrame] | None = None,
        registry: dict | None = None,
        quota_wait: Callable[[], float] | None = None,
    ) -> None:
        self.live_feed = live_feed or adsb.LiveFeed()
        self.route_cache = route_cache or adsb.RouteCache()
        self.load_world = load_world or self._shared_world
        self.fetch_schedule = fetch_schedule or schedule.fetch
        self.registry = israel.load_registry() if registry is None else registry
        self._board_lock = threading.Lock()
        self._board: tuple[float, pd.DataFrame] | None = None
        self.quota_wait = quota_wait or adsb.quota_wait_seconds
        # Last live-tile state this process actually served, for /api/health.
        # Health reads this instead of fetching, so checking health is free.
        self._live_state: dict | None = None

    @staticmethod
    def _shared_world() -> tuple[list[dict], str | None]:
        world_feed.refresh_in_background(log.info)  # fetches only when the snapshot is due
        return world_feed.load()

    def live(self) -> dict:
        records, info = self.live_feed.within(*CENTER, RADIUS_NM)
        world, world_at = self.load_world()
        near = records or []
        seen = {str(r.get("hex") or "").lower() for r in near}
        # Israeli airlines outside the live circle come from the snapshot.
        away = [
            w
            for w in world
            if str(w.get("hex") or "").lower() not in seen
            and adsb.is_israeli(str(w.get("flight") or "").strip())
        ]
        pairs = [(r, False) for r in near] + [(w, True) for w in away]
        wanted = sorted({str(r.get("flight") or "").strip() for r, _ in pairs} - {""})
        routes = self.route_cache.lookup(wanted)
        planes = [
            aircraft(r, routes.get(str(r.get("flight") or "").strip()), self.registry, is_world)
            for r, is_world in pairs
        ]
        fetched = info.get("fetched_at")
        oldest = info.get("oldest_fetched_at")
        self._live_state = {
            "available": records is not None,
            "fetched_at": fetched,
            "oldest_fetched_at": oldest,
            "stale_cells": info.get("stale_cells", 0),
        }
        return {
            "fetched_at": datetime.fromtimestamp(fetched, TZ).isoformat(timespec="seconds")
            if fetched
            else None,
            # Oldest live tile: the honest freshness of the whole view.
            "oldest_fetched_at": datetime.fromtimestamp(oldest, TZ).isoformat(timespec="seconds")
            if oldest
            else None,
            "stale_cells": info.get("stale_cells", 0),
            "world_at": world_at,
            "live_available": records is not None,
            "center": list(CENTER),
            "radius_nm": RADIUS_NM,
            "planes": [p for p in planes if p],
        }

    def _schedule(self) -> tuple[pd.DataFrame | None, float | None]:
        """The flight table and when it was read. A failed read keeps the last one."""
        with self._board_lock:
            now = time.time()
            if self._board is None or now - self._board[0] > BOARD_TTL_S:
                try:
                    self._board = (now, self.fetch_schedule())
                except Exception as exc:  # the data portal fails in many ways
                    log.warning("schedule fetch failed: %s", exc)
            if self._board is None:
                return None, None
            return self._board[1], self._board[0]

    def board(self, now: datetime | None = None) -> dict:
        now = now or datetime.now(TZ)
        table, at = self._schedule()
        if table is None:
            return {"available": False, "fetched_at": None, "flights": []}
        flights = []
        for leg in schedule.board(table, now).to_dict("records"):
            delay = schedule.delay_minutes(leg)
            expected = leg.get("expected")
            flights.append(
                {
                    "flight": f"{leg['airline']} {leg['number']}",
                    "direction": "arrival" if leg["direction"] == "A" else "departure",
                    "scheduled": leg["scheduled"].strftime("%H:%M"),
                    "expected": None if pd.isna(expected) else expected.strftime("%H:%M"),
                    "delay_min": None if delay is None else int(delay),
                    "status": leg["status"],
                    "city": leg["other_city"],
                    "code": leg["other_iata"],
                    "terminal": leg["terminal"],
                    "operator": leg["operator"],
                }
            )
        return {
            "available": True,
            "fetched_at": datetime.fromtimestamp(at, TZ).isoformat(timespec="seconds"),
            "flights": flights,
        }


    @staticmethod
    def _feed(at: float | None, now_epoch: float, stale_after_s: int) -> dict:
        """One feed's health line: when it was fetched, its age, stale or not.

        ``at`` None means this process has not fetched it yet: age is
        unknown (null), never faked as fresh, and stale reads True so a
        monitor cannot mistake 'never fetched' for 'fine'.
        """
        if not at:
            return {"fetched_at": None, "age_s": None, "stale": True}
        raw_age = int(now_epoch - at)
        if raw_age < -FUTURE_TOLERANCE_S:
            return {
                "fetched_at": datetime.fromtimestamp(at, TZ).isoformat(timespec="seconds"),
                "age_s": raw_age,
                "stale": True,
                "future_dated": True,
            }
        age = max(0, raw_age)
        return {
            "fetched_at": datetime.fromtimestamp(at, TZ).isoformat(timespec="seconds"),
            "age_s": age,
            "stale": age > stale_after_s,
        }

    def health(self, now: datetime | None = None) -> dict:
        """Process up, plus how old each feed's last fetch is.

        Reads cached state only (last live tiles served, the world
        snapshot file's own time, the board cache): a health check
        never spends adsb.lol quota or calls a feed. ``ok`` stays
        True while the process answers; a stale or never-fetched
        feed says so in its own line instead of hiding behind ok.
        """
        now = now or datetime.now(TZ)
        epoch = now.timestamp()
        live_state = self._live_state or {}
        live = self._feed(live_state.get("oldest_fetched_at"), epoch, LIVE_STALE_S)
        live["available"] = bool(live_state.get("available"))
        live["stale_cells"] = live_state.get("stale_cells", 0)
        try:
            _records, world_at = self.load_world()
            world_epoch = (
                datetime.fromisoformat(world_at).timestamp() if world_at else None
            )
        except Exception:
            world_epoch = None
        board_at = self._board[0] if self._board else None
        try:
            quota_wait_s: float | None = round(float(self.quota_wait()), 1)
        except Exception:
            quota_wait_s = None
        return {
            "ok": True,
            "checked_at": now.isoformat(timespec="seconds"),
            "feeds": {
                "live": live,
                "world": self._feed(world_epoch, epoch, WORLD_STALE_S),
                "board": self._feed(board_at, epoch, BOARD_STALE_S),
            },
            "adsb_quota_wait_s": quota_wait_s,
        }


def world_document() -> bytes:
    """The world snapshot document, the same answer planes.ziondata.link gives.

    Served through sky/world_feed.document_bytes (B6): the snapshot file
    today and in file/shadow mode; a validated core document only if
    core ever publishes world rows newer than the file's.
    """
    return world_feed.document_bytes()



def publish_freshness_once(load=None, publish=None) -> bool:
    """Publish static/freshness.json from the shared snapshot's own time.

    This API process runs from boot; the Streamlit page's refresher
    thread only starts on a visitor session, so after a restart with no
    visitor freshness.json aged 12 hours (2026-12-27/28) while the
    snapshot itself was fresh every 15 minutes. No snapshot, no
    publish: the old timestamp stays and reads honestly stale."""
    load = load or world_feed.load
    publish = publish or freshness.publish
    _records, world_at = load()
    if not world_at:
        return False
    world_dt = datetime.fromisoformat(world_at)
    if world_dt.tzinfo is None:
        world_dt = world_dt.replace(tzinfo=UTC)
    publish(world_dt, "OpenSky snapshot", 20 * 60)
    return True


def start_freshness_refresher(interval_s: float = 300) -> threading.Thread:
    """Keep the world snapshot due and freshness.json current, visitor or not."""

    def loop() -> None:
        while True:
            try:
                world_feed.ensure_fresh()
                publish_freshness_once()
            except Exception:
                log.exception("freshness refresher step failed")
            time.sleep(interval_s)

    thread = threading.Thread(target=loop, name="freshness-refresher", daemon=True)
    thread.start()
    return thread


def make_handler(radar: Radar, world: Callable[[], bytes] = world_document) -> type:
    class Handler(BaseHTTPRequestHandler):
        server_version = "SkyRadarAPI/1.0"

        def do_GET(self) -> None:  # noqa: N802
            path = self.path.split("?", 1)[0]
            try:
                if path == "/api/live":
                    body = json.dumps(radar.live(), ensure_ascii=False).encode()
                elif path == "/api/board":
                    body = json.dumps(radar.board(), ensure_ascii=False).encode()
                elif path == "/api/world":
                    body = world()
                elif path == "/api/health":
                    body = json.dumps(radar.health()).encode()
                else:
                    return self._send(404, b'{"error": "not found"}')
            except Exception:
                log.exception("%s failed", path)
                return self._send(500, b'{"error": "temporarily unavailable"}')
            self._send(200, body)

        do_HEAD = do_GET  # noqa: N815

        def _send(self, status: int, body: bytes) -> None:
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.end_headers()
            if self.command != "HEAD":
                self.wfile.write(body)

        def log_message(self, fmt: str, *args: Any) -> None:
            log.debug(fmt, *args)

    return Handler


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=DEFAULT_PORT)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    start_freshness_refresher()
    server = ThreadingHTTPServer((args.host, args.port), make_handler(Radar()))
    log.info("listening on http://%s:%s", args.host, args.port)
    server.serve_forever()


if __name__ == "__main__":
    main()
