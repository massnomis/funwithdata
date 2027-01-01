"""Client for the adsb.lol aircraft API and the adsbdb route lookup, shared by the planes and flights apps.

Every call returns plain Python data, or ``None`` when the request failed. An empty
list or dict means the API answered with nothing, so the caller can tell the two apart.

adsb.lol meters its calls (500 a day per IP without a key; set ADSB_API_KEY for more)
and answers 429 when the quota is spent. Calls are paced against the x-ratelimit-*
headers: a call is sent only when the budget stretches to the next reset, and callers keep
their last reading otherwise. The quota belongs to the IP, so its state lives in a file
(``ADSB_QUOTA_FILE``, default ``~/funwithdata-data/adsb_quota.json``). Live cells are
kept in ``ADSB_TILES_FILE`` (default ``~/funwithdata-data/adsb_tiles.json``) so a cell
fetched by one app is served to the other without another call.

Standard library only at import time (pandas is imported inside the two DataFrame
helpers), so the stdlib-only planes server can use this module as it is.
"""

from __future__ import annotations

import fcntl
import json
import logging
import math
import os
import re
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import TYPE_CHECKING, Any
from urllib.parse import quote

from .israel import ISRAELI_AIRLINES

# Live positions from ziondata-core (shared/aircraft.py, B6), guarded like
# the other apps' shared imports: a container with only the app folder has
# no shared/ package and stays on the direct adsb.lol path below.
try:
    _ROOT = Path(__file__).resolve().parents[1]
    if str(_ROOT) not in sys.path:
        sys.path.append(str(_ROOT))
    from shared import aircraft as aircraft_core
except ImportError:  # no shared package: positions stay on adsb.lol
    aircraft_core = None  # type: ignore[assignment]
    if os.environ.get("ZIONDATA_AIRCRAFT_SOURCE", "file").strip().lower() != "file":
        logging.getLogger(__name__).warning(
            "ZIONDATA_AIRCRAFT_SOURCE is set but shared/aircraft.py is not "
            "importable; serving the direct adsb.lol path"
        )

if TYPE_CHECKING:
    import pandas as pd

log = logging.getLogger(__name__)

BASE_URL = "https://api.adsb.lol"
ROUTE_URL = "https://api.adsbdb.com/v0/callsign/{callsign}"
TIMEOUT_S = 8
ROUTE_TTL_S = 3600
MAX_ROUTE_LOOKUPS = 30  # per refresh, so a busy sky cannot flood the route service
USER_AGENT = "funwithdata-flight-radar/1.0"
NUMERIC_FIELDS = ("lat", "lon", "alt_baro", "gs", "track")
OPTIONAL_FIELDS = (
    "baro_rate",
    "geom_rate",
    "squawk",
    "seen_pos",
    "seen",
    "emergency",
    "tile_fetched_at",  # epoch seconds of the live tile a record came from (LiveFeed only)
)
REQUIRED_FIELDS = (*NUMERIC_FIELDS, "hex", "flight", "r", "t")
# ICAO codes of Israeli carriers come from the one list in sky/israel.py: ELY El Al, AIZ Arkia,
# ISR Israir, ERO Sun d'Or, HFA Air Haifa, AYT Ayit Aviation, ICL Challenge Airlines (CAL Cargo).
# SDR is NOT Israeli: it is City Airline of Sweden (callsign SWEDESTAR), not Sun d'Or.
ISRAELI_PREFIXES = tuple(ISRAELI_AIRLINES)
# Israel's block of ICAO 24-bit aircraft addresses (ICAO Annex 10): 738000 to 73FFFF.
ISRAELI_HEX_RANGE = (0x738000, 0x73FFFF)
TLV = (32.0114, 34.8867)  # Ben Gurion airport

API_KEY = os.environ.get("ADSB_API_KEY", "").strip()

# --- quota and pacing -------------------------------------------------------
# One metered call every (time left in the window / calls left in the window), never faster
# than MIN_CALL_GAP_S. With no key that is about one call every three minutes at 500 a day;
# a feeder key (7,200 a day) makes it about every 12 seconds.
QUOTA_FILE = Path(
    os.environ.get("ADSB_QUOTA_FILE", Path.home() / "funwithdata-data" / "adsb_quota.json")
)
MIN_CALL_GAP_S = 1.0
DEFAULT_RETRY_S = 60.0
CELL_NM = 250  # adsb.lol's maximum radius for one point query
LATTICE_SHRINK = 0.94  # shaves the cell lattice so its covering radius stays < 250 NM on a sphere
# Live cells shared between the apps on this machine (a cell fetched by one serves the other).
TILES_FILE = Path(
    os.environ.get("ADSB_TILES_FILE", Path.home() / "funwithdata-data" / "adsb_tiles.json")
)
SHARED_TILES_MAX = 24  # newest cells kept in the shared file
MAX_TILES_IN_MEMORY = 200
MAX_TILE_AGE_S = 1800  # a live tile older than this is expired, never served as live
STALE_TILE_S = 150  # a served tile older than this is reported as stale (local traffic churns inside one ~170s quota cycle)


def _quota_doc() -> dict:
    try:
        doc = json.loads(QUOTA_FILE.read_text(encoding="utf-8"))
        return doc if isinstance(doc, dict) else {}
    except (OSError, ValueError):
        return {}


def _quota_store(doc: dict) -> None:
    try:
        QUOTA_FILE.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp = tempfile.mkstemp(dir=QUOTA_FILE.parent, suffix=".tmp")
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(doc, f)
        os.replace(tmp, QUOTA_FILE)
    except OSError as exc:
        log.warning("adsb.lol quota file could not be written: %s", exc)


@contextmanager
def _quota_flock() -> Iterator[None]:
    """Lock shared by every process on this machine that talks to adsb.lol."""
    fh = None
    try:
        QUOTA_FILE.parent.mkdir(parents=True, exist_ok=True)
        fh = open(QUOTA_FILE.with_suffix(".lock"), "w")  # noqa: SIM115 (held across the yield)
        fcntl.flock(fh, fcntl.LOCK_EX)
    except OSError as exc:
        log.warning("adsb.lol quota lock unavailable: %s", exc)
        if fh is not None:
            fh.close()
            fh = None
    try:
        yield
    finally:
        if fh is not None:
            fcntl.flock(fh, fcntl.LOCK_UN)
            fh.close()


def quota_wait_seconds(now: float | None = None) -> float:
    """Seconds until the pacing allows the next metered call (0 when a call is due)."""
    doc = _quota_doc()
    now = time.time() if now is None else now
    retry_after = doc.get("retry_after") or 0
    if retry_after > now:
        return float(retry_after - now)
    remaining = doc.get("remaining")
    reset_at = doc.get("reset_at") or 0
    last_call = float(doc.get("last_call") or 0)
    if remaining is None or not reset_at:
        gap = MIN_CALL_GAP_S
    elif remaining <= 0:
        return max(float(reset_at - now), 0.0)
    else:
        gap = max(MIN_CALL_GAP_S, float(reset_at - now) / float(remaining))
    return max(0.0, gap - (now - last_call))


def _note_quota(headers: Any, retry_after_s: float = 0.0) -> None:
    """Remember the x-ratelimit-* numbers from an adsb.lol response."""
    doc = _quota_doc()
    try:
        remaining = headers.get("x-ratelimit-remaining")
        if remaining is not None:
            doc["remaining"] = int(remaining)
        reset = headers.get("x-ratelimit-reset")
        if reset is not None:
            doc["reset_at"] = time.time() + float(reset)
        limit = headers.get("x-ratelimit-limit")
        if limit:
            doc["limit"] = int(str(limit).split(",")[0])
    except (TypeError, ValueError) as exc:
        log.warning("adsb.lol rate-limit headers not understood: %s", exc)
    doc["retry_after"] = (time.time() + retry_after_s) if retry_after_s else 0
    _quota_store(doc)


def _claim_call() -> bool:
    """Take the next metered call slot when the pacing allows it."""
    with _quota_flock():
        if quota_wait_seconds() > 0:
            return False
        doc = _quota_doc()
        doc["last_call"] = time.time()
        _quota_store(doc)
        return True


_last_call: dict[str, Any] = {"at": None, "ok": None, "status": None}


def last_call() -> dict[str, Any]:
    """How the most recent request that was actually sent ended: ok, HTTP status, when.

    A call skipped by the pacing changes nothing here, so a caller can tell "paced" from
    "failed": paced leaves the fields of the previous call as they were.
    """
    return dict(_last_call)


def _headers() -> dict[str, str]:
    headers = {"User-Agent": USER_AGENT}
    if API_KEY:
        headers["x-api-key"] = API_KEY
    return headers


def _request(method: str, path: str, **kwargs: Any) -> Any | None:
    if not _claim_call():
        return None  # paced; the caller keeps its last reading
    request = urllib.request.Request(BASE_URL + path, headers=_headers(), method=method)
    try:
        with urllib.request.urlopen(request, timeout=TIMEOUT_S) as response:
            status = response.status
            headers = response.headers
            body = response.read()
    except urllib.error.HTTPError as exc:
        _last_call.update(at=time.time(), ok=False, status=exc.code)
        if exc.code == 429:
            try:
                retry_s = float(exc.headers.get("Retry-After") or DEFAULT_RETRY_S)
            except (TypeError, ValueError):
                retry_s = DEFAULT_RETRY_S
            _note_quota(exc.headers, retry_after_s=retry_s)
            log.warning("adsb.lol %s %s: quota spent, retry in %ds", method, path, retry_s)
        else:
            _note_quota(exc.headers)
            log.warning("adsb.lol %s %s failed: HTTP %s", method, path, exc.code)
        return None
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        _last_call.update(at=time.time(), ok=False, status=None)
        log.warning("adsb.lol %s %s failed: %s", method, path, exc)
        return None
    _last_call.update(at=time.time(), ok=True, status=status)
    _note_quota(headers)
    if status >= 400:
        log.warning("adsb.lol %s %s failed: HTTP %s", method, path, status)
        return None
    try:
        return json.loads(body)
    except ValueError as exc:
        log.warning("adsb.lol %s %s failed: %s", method, path, exc)
        return None


def _aircraft(payload: Any | None) -> list[dict] | None:
    if payload is None:
        return None
    if not isinstance(payload, dict) or not isinstance(payload.get("ac"), list):
        # A renamed or gutted answer is a failure (keep the last reading),
        # never an empty sky.
        log.warning("adsb.lol answer had no aircraft list")
        return None
    return [a for a in payload["ac"] if isinstance(a, dict)]


def nearby(lat: float, lon: float, radius_nm: int) -> list[dict] | None:
    """Aircraft within ``radius_nm`` nautical miles of a point."""
    return _aircraft(_request("GET", f"/v2/point/{lat:.4f}/{lon:.4f}/{radius_nm}"))


def military() -> list[dict] | None:
    """Military aircraft that the feed currently sees, worldwide."""
    return _aircraft(_request("GET", "/v2/mil"))


def _destination(lat: float, lon: float, d_nm: float, bearing: float) -> tuple[float, float]:
    """Point ``d_nm`` from ``(lat, lon)`` along ``bearing`` radians clockwise from north.

    Azimuthal-equidistant projection: distance from the start is exact in every direction,
    which is what the cell lattice needs to keep its covering radius at large distances.
    """
    earth_nm = 3440.065
    rho = d_nm / earth_nm
    sin_lat, cos_lat = math.sin(math.radians(lat)), math.cos(math.radians(lat))
    end_lat = math.asin(sin_lat * math.cos(rho) + cos_lat * math.sin(rho) * math.cos(bearing))
    end_lon = math.radians(lon) + math.atan2(
        math.sin(bearing) * math.sin(rho) * cos_lat,
        math.cos(rho) - sin_lat * math.sin(end_lat),
    )
    lon_deg = (math.degrees(end_lon) + 180.0) % 360.0 - 180.0
    return round(math.degrees(end_lat), 4), round(lon_deg, 4)


def cover_cells(
    lat: float, lon: float, radius_nm: int, cell_nm: int = CELL_NM
) -> list[tuple[float, float]]:
    """Cell centres whose ``cell_nm`` circles cover a disc of ``radius_nm`` around a point.

    adsb.lol answers at most 250 NM per point query, so a wider disc is covered with a
    triangular lattice of cells (neighbour spacing sqrt(3) * cell, whose covering radius is
    thus the cell radius). The lattice is shaved by six percent (LATTICE_SHRINK) so the
    covering radius stays under 250 NM on the sphere even out at 2,000 NM. Within a radius
    of one cell the answer is the point itself. Centres come nearest-first.
    """
    if radius_nm <= cell_nm:
        return [(lat, lon)]
    spacing = cell_nm * LATTICE_SHRINK * math.sqrt(3)
    row_nm = spacing * math.sqrt(3) / 2
    reach = radius_nm + cell_nm
    rows = int(math.ceil(reach / row_nm))
    cols = int(math.ceil(reach / spacing)) + 1
    cells: list[tuple[float, float]] = []
    for j in range(-rows, rows + 1):
        y = j * row_nm
        x_offset = spacing / 2 if j % 2 else 0.0
        for k in range(-cols, cols + 1):
            x = k * spacing + x_offset
            d = math.hypot(x, y)
            if d <= reach:
                cells.append(_destination(lat, lon, d, math.atan2(x, y)))
    unique = sorted(set(cells), key=lambda c: distance_nm(lat, lon, c[0], c[1]))
    return unique


class LiveFeed:
    """Live aircraft from adsb.lol in 250 NM cells, refreshed one cell at a time.

    A disc wider than one cell is covered by :func:`cover_cells`. Every refresh spends at
    most one metered call, on the stalest cell, if the quota pacing allows a call now, so
    the tiles fill in nearest-first and the quota is never spent in a burst. Data from a
    cell is kept until that cell is refreshed again; when the quota is spent the last
    readings are served. Tiles are also kept in ``TILES_FILE`` so the planes and flights
    apps on this machine share what either one fetched.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._tiles: dict[tuple[float, float], tuple[float, list[dict]]] = {}
        self._shared_mtime = 0.0

    def within(self, lat: float, lon: float, radius_nm: int) -> tuple[list[dict] | None, dict]:
        """Aircraft within ``radius_nm``, and how fresh they are.

        Source switch (shared/aircraft.py, B6): ``file`` (default) is the
        legacy tile path below, exactly as before, and core is never
        called. ``core`` serves ziondata-core's snapshot when it
        validates (disc fits core's snapshot disc, meta fresh/late and
        young, not truncated/partial/empty/cached) and falls back to the
        legacy tiles on any rejection, so a core outage degrades to
        today's pacing, never a burst or an error. ``shadow`` serves the
        legacy path and logs how core differs. The military layer is
        not switched: it still spends adsb.lol quota in every mode.
        """
        mode = aircraft_core.source_mode() if aircraft_core is not None else "file"
        if mode == "core" and aircraft_core is not None:
            try:
                core = aircraft_core.fetch_live(lat, lon, radius_nm)
            except Exception as exc:
                if "backoff" not in str(exc):
                    log.warning(
                        "aircraft core unavailable (%s); falling back to adsb.lol tiles", exc
                    )
            else:
                age_s = time.time() - core.source_time
                info = {
                    "cells_live": 1,
                    "cells_total": 1,
                    "fetched_at": core.source_time,
                    "oldest_fetched_at": core.source_time,
                    "stale_cells": 1 if age_s > STALE_TILE_S else 0,
                }
                return core.records, info
        records, info = self._within_legacy(lat, lon, radius_nm)
        if mode == "shadow" and aircraft_core is not None:
            try:
                aircraft_core.shadow_compare_live(lat, lon, radius_nm, records)
            except Exception:
                log.exception("aircraft shadow compare failed")
        return records, info

    def _within_legacy(
        self, lat: float, lon: float, radius_nm: int
    ) -> tuple[list[dict] | None, dict]:
        """Aircraft within ``radius_nm`` from the fetched live cells, and how fresh they are.

        ``None`` when no cell has been fetched yet; an empty list means the feed answered
        with nothing in the fetched cells.
        """
        cells = cover_cells(lat, lon, radius_nm)
        with self._lock:
            self._merge_shared()
            self._refresh_one(cells)
            records = self._collect(cells, lat, lon, radius_nm)
            now = time.time()
            fetched = [self._tiles[c][0] for c in cells if c in self._tiles]
            served = [t for t in fetched if now - t <= MAX_TILE_AGE_S]
            info = {
                "cells_live": len(served),
                "cells_total": len(cells),
                # Newest tile, kept for existing callers; oldest is the honest
                # freshness of the whole view and what the status line shows.
                "fetched_at": max(served) if served else None,
                "oldest_fetched_at": min(served) if served else None,
                "stale_cells": sum(1 for t in fetched if now - t > STALE_TILE_S),
            }
        return records, info

    def _refresh_one(self, cells: list[tuple[float, float]]) -> None:
        if quota_wait_seconds() > 0:
            return
        stalest = min(cells, key=lambda c: self._tiles.get(c, (0.0, None))[0])
        fresh = nearby(stalest[0], stalest[1], CELL_NM)
        if fresh is not None:
            self._tiles[stalest] = (time.time(), fresh)
            self._save_shared()

    def _merge_shared(self) -> None:
        """Take in the cells another app wrote, so a cell either app fetched serves both."""
        try:
            mtime = TILES_FILE.stat().st_mtime
        except OSError:
            return
        if mtime <= self._shared_mtime:
            return
        try:
            doc = json.loads(TILES_FILE.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return
        self._shared_mtime = mtime
        for key, entry in (doc.get("tiles") or {}).items() if isinstance(doc, dict) else ():
            try:
                lat_s, lon_s = key.split(",")
                cell = (round(float(lat_s), 4), round(float(lon_s), 4))
                at, records = float(entry["at"]), entry["ac"]
            except (KeyError, TypeError, ValueError, AttributeError):
                continue
            if not isinstance(records, list):
                continue
            mine = self._tiles.get(cell)
            if mine is None or at > mine[0]:
                self._tiles[cell] = (at, records)
        if len(self._tiles) > MAX_TILES_IN_MEMORY:
            newest = sorted(self._tiles.items(), key=lambda kv: kv[1][0], reverse=True)
            self._tiles = dict(newest[:MAX_TILES_IN_MEMORY])

    def _save_shared(self) -> None:
        """Write the newest cells for the other app, keeping the cells it wrote meanwhile."""
        try:
            existing = json.loads(TILES_FILE.read_text(encoding="utf-8")).get("tiles") or {}
        except (OSError, ValueError, AttributeError):
            existing = {}
        merged: dict[str, dict] = dict(existing) if isinstance(existing, dict) else {}
        for (cell_lat, cell_lon), (at, records) in self._tiles.items():
            key = f"{cell_lat:.4f},{cell_lon:.4f}"
            have = merged.get(key) or {}
            if not isinstance(have, dict) or float(have.get("at") or 0) < at:
                merged[key] = {"at": at, "ac": records}
        newest = sorted(
            merged.items(), key=lambda kv: float((kv[1] or {}).get("at") or 0), reverse=True
        )[:SHARED_TILES_MAX]
        try:
            TILES_FILE.parent.mkdir(parents=True, exist_ok=True)
            fd, tmp = tempfile.mkstemp(dir=TILES_FILE.parent, suffix=".tmp")
            with os.fdopen(fd, "w", encoding="utf-8") as f:
                json.dump({"tiles": dict(newest)}, f, separators=(",", ":"))
            os.replace(tmp, TILES_FILE)
            self._shared_mtime = TILES_FILE.stat().st_mtime
        except OSError as exc:
            log.warning("adsb.lol tiles file could not be written: %s", exc)

    def _collect(
        self, cells: list[tuple[float, float]], lat: float, lon: float, radius_nm: int
    ) -> list[dict] | None:
        fetched = False
        merged: dict[str, dict] = {}
        now = time.time()
        # Newest tile first, so a duplicated aircraft keeps its newest record.
        ordered = sorted(
            (c for c in cells if c in self._tiles),
            key=lambda c: self._tiles[c][0],
            reverse=True,
        )
        for cell in ordered:
            tile = self._tiles[cell]
            if now - tile[0] > MAX_TILE_AGE_S:
                continue  # expired: an hour-old position is not live
            fetched = True
            for rec in tile[1]:
                hex_id = rec.get("hex")
                if not hex_id or hex_id in merged:
                    continue
                rec_lat, rec_lon = rec.get("lat"), rec.get("lon")
                if rec_lat is None or rec_lon is None:
                    continue
                if distance_nm(lat, lon, rec_lat, rec_lon) <= radius_nm:
                    # A copy stamped with its own tile's fetch time: the stored tile is
                    # shared with the other app and must not change.
                    merged[hex_id] = {**rec, "tile_fetched_at": tile[0]}
        if not fetched:
            return None
        return list(merged.values())


class PacedCache:
    """One metered response, kept until the quota pacing allows another call."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._value: list[dict] | None = None

    def get(self, fetch: Callable[[], list[dict] | None]) -> list[dict] | None:
        with self._lock:
            fresh = fetch()
            if fresh is not None:
                self._value = fresh
            return self._value


def _route_lookup(callsign: str) -> tuple[bool, dict | None]:
    """``(answered, flightroute)``. ``answered`` is False when the request failed."""
    request = urllib.request.Request(ROUTE_URL.format(callsign=quote(callsign)), headers=_headers())
    try:
        with urllib.request.urlopen(request, timeout=TIMEOUT_S) as response:
            payload = json.loads(response.read())
    except urllib.error.HTTPError as exc:
        if exc.code == 404:  # the service does not know this callsign
            return True, None
        log.warning("route lookup for %s failed: HTTP %s", callsign, exc.code)
        return False, None
    except (urllib.error.URLError, TimeoutError, OSError, ValueError) as exc:
        log.warning("route lookup for %s failed: %s", callsign, exc)
        return False, None
    body = payload.get("response") if isinstance(payload, dict) else None
    flightroute = body.get("flightroute") if isinstance(body, dict) else None
    return True, flightroute if isinstance(flightroute, dict) else None


def routes(callsigns: list[str]) -> dict[str, dict] | None:
    """Flight route records (origin, destination, airline) for the callsigns that have one.

    ``None`` if every lookup failed. A callsign that fails on its own is left out.
    """
    if not callsigns:
        return {}
    found: dict[str, dict] = {}
    answered = 0
    for callsign in callsigns:
        ok, route = _route_lookup(callsign)
        if ok:
            answered += 1
            if route:
                found[callsign] = route
    if answered == 0:
        return None
    return found


def route_summary(route: dict) -> dict[str, Any]:
    """Codes, names, coordinates and airline of a route record. Missing parts are blank."""
    origin = route.get("origin") or {}
    destination = route.get("destination") or {}
    airline = route.get("airline") or {}
    return {
        "From": origin.get("iata_code") or "???",
        "From_Name": origin.get("name") or "Unknown",
        "From_City": origin.get("municipality") or "",
        "From_lat": origin.get("latitude"),
        "From_lon": origin.get("longitude"),
        "To": destination.get("iata_code") or "???",
        "To_Name": destination.get("name") or "Unknown",
        "To_City": destination.get("municipality") or "",
        "To_lat": destination.get("latitude"),
        "To_lon": destination.get("longitude"),
        "Airline": airline.get("name") or "",
        "airline_country": airline.get("country_iso") or "",
    }


def is_israeli(callsign: str, airline_country: str = "") -> bool:
    """True for an Israeli carrier, by its registered country or its callsign prefix."""
    return airline_country == "IL" or str(callsign)[:3].upper() in ISRAELI_PREFIXES


def aircraft_flags(
    hex_id: str = "", reg: str = "", callsign: str = "", airline_country: str = ""
) -> tuple[bool, bool]:
    """(Israeli aircraft, Israeli airline), the same aircraft rule as Sky over Israel.

    An aircraft is Israeli with a 4X- tail, an address in 738000–73FFFF, or an Israeli
    airline callsign. The airline flag is only the callsign or an IL-registered carrier,
    so a private 4X- is Israeli and not an Israeli airline.
    """
    airline = is_israeli(callsign, airline_country)
    return is_israeli_aircraft(hex_id, reg, callsign, airline_country), airline


def is_israeli_aircraft(
    hex_id: str = "", reg: str = "", callsign: str = "", airline_country: str = ""
) -> bool:
    """Same rule as Sky over Israel: a 4X- tail, an Israeli ICAO address, or an Israeli airline.

    Wider than ``is_israeli`` (which is about airlines): it also catches private and state aircraft."""
    if str(reg or "").upper().startswith("4X-") or is_israeli(callsign, airline_country):
        return True
    try:
        return ISRAELI_HEX_RANGE[0] <= int(str(hex_id), 16) <= ISRAELI_HEX_RANGE[1]
    except (TypeError, ValueError):
        return False


def distance_nm(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Great-circle distance in nautical miles."""
    p1, p2 = math.radians(lat1), math.radians(lat2)
    h = (
        math.sin((p2 - p1) / 2) ** 2
        + math.cos(p1) * math.cos(p2) * math.sin(math.radians(lon2 - lon1) / 2) ** 2
    )
    return 2 * 3440.065 * math.asin(math.sqrt(min(1.0, h)))


def route_progress(
    from_lat: float, from_lon: float, to_lat: float, to_lon: float, lat: float, lon: float
) -> float:
    """How far along its route an aircraft is, from 0 (at origin) to 1 (at destination).

    Distance flown over distance flown plus distance to go, so a plane off the straight
    line still gets a sensible figure.
    """
    flown = distance_nm(from_lat, from_lon, lat, lon)
    to_go = distance_nm(lat, lon, to_lat, to_lon)
    if flown + to_go == 0:
        return 1.0
    return max(0.0, min(1.0, flown / (flown + to_go)))


def great_circle(
    from_lat: float, from_lon: float, to_lat: float, to_lon: float, points: int = 64
) -> list[list[float]]:
    """Points ``[lon, lat]`` along the shortest path over the Earth between two places."""
    p1, l1 = math.radians(from_lat), math.radians(from_lon)
    p2, l2 = math.radians(to_lat), math.radians(to_lon)
    d = 2 * math.asin(
        math.sqrt(
            math.sin((p2 - p1) / 2) ** 2
            + math.cos(p1) * math.cos(p2) * math.sin((l2 - l1) / 2) ** 2
        )
    )
    if d == 0:
        return [[from_lon, from_lat], [to_lon, to_lat]]
    path = []
    for i in range(points + 1):
        f = i / points
        a = math.sin((1 - f) * d) / math.sin(d)
        b = math.sin(f * d) / math.sin(d)
        x = a * math.cos(p1) * math.cos(l1) + b * math.cos(p2) * math.cos(l2)
        y = a * math.cos(p1) * math.sin(l1) + b * math.cos(p2) * math.sin(l2)
        z = a * math.sin(p1) + b * math.sin(p2)
        path.append([math.degrees(math.atan2(y, x)), math.degrees(math.atan2(z, math.hypot(x, y)))])
    return path


_ROUTE_CALLSIGN = re.compile(r"^[A-Z]{3}\d{1,4}[A-Z]?$")


def is_route_callsign(callsign: str) -> bool:
    """True for airline-style callsigns (ELY1234, THY21). Registrations and short codes are skipped:
    the route service answers them with an error, and asking again each refresh only adds load."""
    return bool(_ROUTE_CALLSIGN.match(str(callsign or "").strip().upper()))


class RouteCache:
    """Route summaries per callsign, shared by every visitor.

    A flight without a known route is remembered too, so it is not asked for again on
    every refresh. A failed request caches nothing, so it is retried next time. At most
    ``MAX_ROUTE_LOOKUPS`` new callsigns are looked up per call; the rest wait for the next.
    """

    def __init__(self, fetch: Callable[[list[str]], dict[str, dict] | None] = routes) -> None:
        self._fetch = fetch
        self._lock = threading.Lock()
        self._entries: dict[str, tuple[float, dict | None]] = {}
        self._inflight: set[str] = set()
        self._threads: list[threading.Thread] = []

    def lookup(self, callsigns: list[str]) -> dict[str, dict]:
        """Route summaries (see ``route_summary``) for the callsigns that have one.

        Never blocks on the network: missing callsigns are fetched on a
        background thread and appear on a later refresh. Callsigns already
        being fetched are not fetched again, so concurrent visitors cannot
        stampede the route service with duplicates.
        """
        now = time.time()
        with self._lock:
            missing = [
                c
                for c in callsigns
                if is_route_callsign(c) and self._stale(c, now) and c not in self._inflight
            ][:MAX_ROUTE_LOOKUPS]
            self._inflight.update(missing)
            result = {c: self._entries[c][1] for c in callsigns if self._has_route(c)}
        if missing:
            thread = threading.Thread(
                target=self._fetch_missing, args=(missing,), name="route-lookup", daemon=True
            )
            with self._lock:
                self._threads = [t for t in self._threads if t.is_alive()] + [thread]
            thread.start()
        return result

    def _fetch_missing(self, missing: list[str]) -> None:
        try:
            fetched = self._fetch(missing)
        except Exception:  # a background fetch must never take the app down
            log.warning("route lookup failed", exc_info=True)
            fetched = None
        now = time.time()
        with self._lock:
            if fetched is not None:
                for c in missing:
                    route = fetched.get(c)
                    self._entries[c] = (now, route_summary(route) if route else None)
            self._inflight.difference_update(missing)

    def wait_idle(self, timeout: float | None = None) -> None:
        """Wait for background fetches (tests and shutdown; not the request path)."""
        with self._lock:
            threads = list(self._threads)
        for thread in threads:
            thread.join(timeout)

    def _stale(self, callsign: str, now: float) -> bool:
        return callsign not in self._entries or now - self._entries[callsign][0] > ROUTE_TTL_S

    def _has_route(self, callsign: str) -> bool:
        entry = self._entries.get(callsign)
        return entry is not None and entry[1] is not None


def aircraft_frame(records: list[dict]) -> pd.DataFrame:
    """Tidy table of aircraft: every expected column present, numbers numeric, no blanks.

    Aircraft without a position are dropped. ``alt_baro`` is the string ``"ground"`` for
    aircraft on the ground: they get altitude 0 and ``on_ground`` set to True.
    """
    import pandas as pd

    df = pd.DataFrame(records)
    for column in (*REQUIRED_FIELDS, *OPTIONAL_FIELDS):
        if column not in df.columns:
            df[column] = None

    df["on_ground"] = df["alt_baro"].astype(str).eq("ground")
    for column in (*NUMERIC_FIELDS, "tile_fetched_at"):
        df[column] = pd.to_numeric(df[column], errors="coerce")
    df.loc[df["on_ground"], "alt_baro"] = 0
    df = df.dropna(subset=["lat", "lon"])
    df[["alt_baro", "gs", "track"]] = df[["alt_baro", "gs", "track"]].fillna(0)
    df["flight"] = df["flight"].fillna("").astype(str).str.strip()
    return df.reset_index(drop=True)


def query_mask(frame: pd.DataFrame, query: str, columns: tuple[str, ...]) -> pd.Series:
    """Rows whose chosen columns contain the query. A blank query matches every row.

    The match is case-insensitive and literal, so a search for a flight code
    such as ``ELY`` is not treated as a pattern.
    """
    import pandas as pd

    if frame.empty or not str(query or "").strip():
        return pd.Series(True, index=frame.index)
    q = " ".join(str(query).casefold().split())
    blob = pd.Series("", index=frame.index, dtype="object")
    for col in columns:
        if col in frame.columns:
            blob = blob.str.cat(frame[col].fillna("").astype(str).str.casefold(), sep=" ")
    return blob.str.contains(q, regex=False)
