"""Live bus map prototype: a small API in front of the Stride open-bus data.

The browser never calls Stride directly. Each endpoint caches its answer, so a
busy page costs a few upstream requests per interval, not one per visitor.

Route lines follow the streets: geometry comes from the GTFS shapes
store the buses app builds (see street_shapes.py), keyed by line_ref.
When that store (or a route in it) is missing, geometry is labelled
"missing" and no line is drawn — straight stop-to-stop lines are never
presented as a route. certifi (TLS certificates) and tzdata (Israel
time) are listed in requirements.txt and used when present.

Run:  python3 server.py   then open http://127.0.0.1:8080
"""

from __future__ import annotations

import asyncio
import base64
import html
import hashlib
import http.client
import json
import math
import mimetypes
import os
import re
import secrets
import ssl
import sys
import threading
import unicodedata
import time
import urllib.error
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from contextlib import asynccontextmanager
from datetime import UTC, datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

import street_shapes as _street_shapes
import uvicorn
from cache import MemoryCache, make_cache
from fastapi import FastAPI, Request
from fastapi.responses import HTMLResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles

BASE_URL = "https://open-bus-stride-api.hasadna.org.il"
PUBLIC_DIR = Path(__file__).resolve().parent / "public"
# Stride ingestion lags the vehicles' own timestamps by about two minutes
# (measured 2026-12-27: 14 rows recorded in the last 2 minutes were
# available, 11,399 from 5-2 minutes ago), so a 2-minute recorded-at window
# is nearly empty and every fetch fell through to the wide window. Six
# minutes covers the ingestion frontier plus a few reports per bus; the
# newest-first row cap then keeps the freshest reports. Wider windows are
# only for a feed that has gone quiet (night, Shabbat, an outage), and the
# payload says which window it used.
WINDOW = timedelta(minutes=6)
WIDE_WINDOWS = (timedelta(minutes=15), timedelta(minutes=30))
MIN_HEALTHY_ROWS = 200
# A bus whose latest report is older than this has stopped reporting (or
# finished its ride): drawing it where it was minutes ago is the "positions
# are too late" complaint. Same 5 minutes the OG site calls active. When
# the newest report of all is itself old the feed is behind, and dropping
# everything would show an empty map instead of honestly old positions.
ACTIVE_MAX_AGE = timedelta(minutes=5)
FEED_BEHIND_NEWEST = timedelta(minutes=4)
POSITIONS_TTL = 10  # seconds; past this the last answer is served stale while a refresh runs
POSITIONS_DEADLINE_S = 8  # one positions fetch, no retry: a late answer is a wrong answer
POSITIONS_STALE_GRACE = 3600  # how long the last good answer may be served when upstream is down
REFERENCE_TTL = 6 * 3600  # routes and stops change once a day
SHAPE_TTL = 3600
ROW_CAP = 15000  # the upstream's largest page
MAX_PAGES = 20
ISRAEL_BOX = (29.0, 34.0, 34.0, 36.0)  # lat min, lat max, lon min, lon max
MAX_QUERY_CHARS = 80
SEARCH_LIMIT = 25
# Delay rule, after modes/unusual.py: a bus still at its first stop this long after its
# scheduled start is late. Only the live check is ported (see README).
AT_START_M = 300
DELAY_WARNING_MIN = 5
DELAY_CRITICAL_MIN = 15
MAX_PLAUSIBLE_LATE_MIN = 120
# Trips: rides leaving the origin stop in the next hours, then checked at the destination.
TRIP_WINDOW = timedelta(hours=3)
TRIP_RIDE_CAP = 1000
TRIP_CHUNK = 100
TRIPS_TTL = 60
# "Left late" rule, after modes/unusual.py: pings from the last LATE_LOOKBACK, fetched in slices.
LATE_LOOKBACK = timedelta(minutes=30)
LATE_SLICE = timedelta(minutes=2)
START_DISTANCE_M = 1000  # a first ping this close to the start: we (almost) saw the start
STILL_REPORTING_MIN = 3  # a bus whose last ping is older than this has gone quiet
DELAYS_TTL = 120
TRIP_LOOKBACK = timedelta(hours=1)
TRIP_LOOKAHEAD = timedelta(hours=12)
# Other rules from modes/unusual.py
BUNCH_MAX_GAP_MIN = 2  # two buses of one line this close in time...
BUNCH_MAX_M = 800  # ...and this close in space count as bunched
WAIT_LIMIT_MIN = 10  # standing in one place for longer than this
STOP_RADIUS_M = 75  # pings this close together count as one place
END_MARGIN_M = 300  # this close to the end of the route is the last stop, not mid-route
OFF_ROUTE_M = 150.0  # GPS noise and map differences are well under this
OFF_ROUTE_CRITICAL_M = 400.0
OFF_ROUTE_MIN_PINGS = 2  # off the route on at least this many recent pings
OFF_ROUTE_RECENT_MIN = 10  # "recent" window for the off-route check
# Feed-stopped alert. The destination is not chosen yet: set ALERT_WEBHOOK_URL to any endpoint that
# accepts JSON POSTs (email, chat or pager bridge). Without it the alert is only logged.
FEED_ALERT_AFTER = timedelta(minutes=10)  # unhealthy this long before the alert fires
ALERT_WEBHOOK_URL = os.environ.get("ALERT_WEBHOOK_URL", "").strip()
# Admin page password (HTTP Basic, any user name). Empty means the admin page does not exist.
ADMIN_TOKEN = os.environ.get("ADMIN_TOKEN", "").strip()
SHAPE_WARM_EVERY_S = 60  # the background shape warmer runs once a minute ...
SHAPE_WARM_PER_CYCLE = 60  # ... fetching at most this many missing shapes
SHAPE_WARM_GAP_S = 1.0  # and pausing between fetches, so the upstream is not hammered

try:
    LOCAL_TZ = ZoneInfo("Asia/Jerusalem")
except ZoneInfoNotFoundError:  # no tzdata installed: fall back to UTC
    LOCAL_TZ = UTC


def _tls_context() -> ssl.SSLContext:
    try:
        import certifi  # some python.org builds on macOS ship without CA certificates

        return ssl.create_default_context(cafile=certifi.where())
    except ImportError:
        return ssl.create_default_context()


_TLS = _tls_context()


class UpstreamError(Exception):
    """Stride did not give a usable answer. The detail goes to the log, not the browser."""


# ---------------------------------------------------------------------------
# Upstream access
# ---------------------------------------------------------------------------


def stride_get(endpoint: str, params: dict, attempts: int = 2, timeout: float = 30) -> list[dict]:
    """One GET to Stride. Retries once on a server-side error or a dropped connection,
    unless the caller asks for a single attempt under a deadline (live positions)."""
    url = f"{BASE_URL}/{endpoint}?{urllib.parse.urlencode(params)}"
    for attempt in range(attempts):
        try:
            with urllib.request.urlopen(url, timeout=timeout, context=_TLS) as resp:  # noqa: S310 fixed https host
                data = json.load(resp)
            break
        except urllib.error.HTTPError as exc:
            if exc.code < 500 or attempt == attempts - 1:
                raise UpstreamError(f"{endpoint}: HTTP {exc.code}") from exc
        except (
            OSError,
            ValueError,
            http.client.HTTPException,
        ) as exc:  # IncompleteRead: connection dropped mid-body
            if attempt == attempts - 1:
                raise UpstreamError(f"{endpoint}: {type(exc).__name__}") from exc
        time.sleep(1)
    if not isinstance(data, list):
        detail = data.get("message", "") if isinstance(data, dict) else ""
        raise UpstreamError(f"{endpoint}: {str(detail)[:200]}")
    return [row for row in data if isinstance(row, dict)]


def stride_list_all(endpoint: str, params: dict) -> list[dict]:
    rows: list[dict] = []
    for page_no in range(MAX_PAGES):
        page = stride_get(endpoint, {**params, "limit": ROW_CAP, "offset": page_no * ROW_CAP})
        rows.extend(page)
        if len(page) < ROW_CAP:
            return rows
    # A partial answer shown as the whole fleet is a silent lie; fail instead.
    raise UpstreamError(f"{endpoint}: more than {MAX_PAGES * ROW_CAP} rows; refusing a partial answer")


def _num(value) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if number == number else None  # drop NaN


def _ts(value) -> datetime | None:
    if not value:
        return None
    try:
        parsed = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
    except ValueError:
        return None
    return parsed if parsed.tzinfo else parsed.replace(tzinfo=UTC)


VEHICLE_FIELDS = (
    "vehicle_plate", "vehicle_year", "vehicle_country", "vehicle_flag",
    "vehicle_propulsion", "vehicle_seats", "vehicle_accessible", "vehicle_urban",
)


def _vehicle_text(value, max_len: int, *, allow_int: bool = False):
    if isinstance(value, bool):
        return None
    if allow_int and isinstance(value, int):
        value = str(value)
    if not isinstance(value, str):
        return None
    text = value.strip()
    if not text or len(text) > max_len or "<" in text or ">" in text:
        return None
    return text


def _vehicle_int(value, low: int, high: int):
    if isinstance(value, bool):
        return None
    if isinstance(value, str):
        text = value.strip()
        if not text.lstrip("-").isdigit():
            return None
        value = int(text)
    if isinstance(value, float):
        if value != value or value != int(value):
            return None
        value = int(value)
    if not isinstance(value, int):
        return None
    return value if low <= value <= high else None


def vehicle_fields(row: dict) -> dict:
    """Optional vehicle enrichment, same names as the core contract.

    This copy reads Stride directly, whose rows do not carry these
    today, so they are None (unknown) until an upstream row does.
    Bad values become None; the bus is always kept.
    """
    propulsion = _vehicle_text(row.get("vehicle_propulsion"), 40)
    if propulsion is not None and propulsion.lower() in ("electric", "diesel"):
        propulsion = propulsion.lower()
    accessible = row.get("vehicle_accessible")
    urban = row.get("vehicle_urban")
    return {
        "vehicle_plate": _vehicle_text(row.get("vehicle_plate"), 32, allow_int=True),
        "vehicle_year": _vehicle_int(row.get("vehicle_year"), 1950, 2100),
        "vehicle_country": _vehicle_text(row.get("vehicle_country"), 80),
        "vehicle_flag": _vehicle_text(row.get("vehicle_flag"), 16),
        "vehicle_propulsion": propulsion,
        "vehicle_seats": _vehicle_int(row.get("vehicle_seats"), 1, 200),
        "vehicle_accessible": accessible if isinstance(accessible, bool) else None,
        "vehicle_urban": urban if isinstance(urban, bool) else None,
    }


def vehicle_key(r: dict) -> str:
    """Stable id for a vehicle. Some rows have no vehicle id: fall back to the ride, then the row."""
    if r.get("siri_ride__vehicle_ref"):
        return f"vehicle-{r['siri_ride__vehicle_ref']}"
    if r.get("siri_ride__id") is not None:
        return f"ride-{r['siri_ride__id']}"
    return f"row-{r.get('id')}"


def _metres(lat1, lon1, lat2, lon2) -> float:
    """Distance in metres between two points (haversine, Earth radius 6,371 km)."""
    from math import asin, cos, radians, sin, sqrt

    p1, p2 = radians(lat1), radians(lat2)
    a = sin((p2 - p1) / 2) ** 2 + cos(p1) * cos(p2) * sin(radians(lon2 - lon1) / 2) ** 2
    return 2 * 6371000 * asin(sqrt(a))


def _spread_m(pings: list[dict]) -> float:
    """Largest distance from the first ping to any other: how far the bus moved while waiting."""
    first = pings[0]
    return max(_metres(first["lat"], first["lon"], p["lat"], p["lon"]) for p in pings)


def left_late_delays(rows: list[dict], now: datetime, window_start: datetime) -> dict[str, dict]:
    """Late rides, keyed by vehicle, after the rules in modes/unusual.py (detect_late_starts).

    A bus usually reports its next ride while it still waits at the first stop, so the
    first ping of a ride says little. What counts is the first ping away from the start
    after pings at the start. A ride still at the start well after its scheduled time is
    late too. A ride first seen already under way is judged only when it was near the start."""
    rides: dict = {}
    for r in rows:
        sched, rec = _ts(r.get("siri_ride__scheduled_start_time")), _ts(r.get("recorded_at_time"))
        dist, lat, lon = (
            _num(r.get("distance_from_journey_start")),
            _num(r.get("lat")),
            _num(r.get("lon")),
        )
        if r.get("siri_ride__id") is None or None in (sched, rec, dist, lat, lon):
            continue
        rides.setdefault(r["siri_ride__id"], []).append(
            {"sched": sched, "rec": rec, "dist": dist, "lat": lat, "lon": lon, "row": r}
        )

    best: dict[str, dict] = {}
    for pings in rides.values():
        pings.sort(key=lambda p: p["rec"])
        sched = pings[0]["sched"]
        if sched > now:
            continue
        starts = [p["dist"] <= AT_START_M for p in pings]
        if any(starts):
            rest = pings[starts.index(True) :]
            away = next((i for i, p in enumerate(rest) if p["dist"] > AT_START_M), None)
            waiting = rest if away is None else rest[:away]
            if _spread_m(waiting) > AT_START_M:
                continue  # it moved while the feed said it hadn't: the distance is unreliable
            if away is not None:
                # Left between the last ping at the start and the first one away: the earlier
                # time, so the delay is never overstated.
                ping = rest[away]
                late = (waiting[-1]["rec"] - sched).total_seconds() / 60
                kind = "left"
                text = f"Left its first stop {int(late)} min late"
            else:
                ping = rest[-1]
                if now - ping["rec"] > timedelta(minutes=STILL_REPORTING_MIN):
                    continue  # gone quiet: we can't tell when, or if, it left
                late = (ping["rec"] - sched).total_seconds() / 60
                kind = "still"
                text = f"Still at its first stop {int(late)} min after its scheduled start"
        else:
            ping = pings[0]
            if ping["rec"] <= window_start + timedelta(minutes=2):
                continue  # already running before the window opened
            if ping["dist"] > START_DISTANCE_M:
                continue  # we did not see the start of this ride
            late = (ping["rec"] - sched).total_seconds() / 60
            kind = "first_seen"
            text = f"First seen {int(late)} min after its scheduled start"

        if not DELAY_WARNING_MIN < late <= MAX_PLAUSIBLE_LATE_MIN:
            continue
        key = vehicle_key(ping["row"])
        entry = {
            "bus_id": key,
            "late_min": int(late),
            "kind": kind,
            "severity": "critical" if late > DELAY_CRITICAL_MIN else "warning",
            "description": text,
            "lat": round(ping["lat"], 6),
            "lon": round(ping["lon"], 6),
            "line_ref": ping["row"].get("siri_route__line_ref"),
            "operator_ref": ping["row"].get("siri_route__operator_ref"),
            "at": ping["rec"].isoformat(timespec="seconds"),
            **vehicle_fields(ping["row"]),
        }
        if key not in best or entry["at"] > best[key]["at"]:
            best[key] = entry  # one entry per vehicle: its most recent late ride
    return best


def _pings_by_vehicle(rows: list[dict]) -> dict[str, list[dict]]:
    """Time-sorted pings per vehicle. Rows without a vehicle id or a usable position are left out."""
    pings: dict[str, list[dict]] = {}
    for r in rows:
        if not r.get("siri_ride__vehicle_ref"):
            continue
        rec, lat, lon = _ts(r.get("recorded_at_time")), _num(r.get("lat")), _num(r.get("lon"))
        if rec is None or lat is None or lon is None:
            continue
        pings.setdefault(vehicle_key(r), []).append(
            {
                "rec": rec,
                "lat": lat,
                "lon": lon,
                "row": r,
                "dist": _num(r.get("distance_from_journey_start")),
            }
        )
    for group in pings.values():
        group.sort(key=lambda p: p["rec"])
    return pings


def bunched_buses(rows: list[dict]) -> list[dict]:
    """Two buses of one line close together in space and time, from each bus's latest ping.

    Each bus is paired with the first later bus of its line that is close enough, so a pair is reported once."""
    latest = {key: group[-1] for key, group in _pings_by_vehicle(rows).items()}
    by_line: dict = {}
    for key, p in latest.items():
        line = p["row"].get("siri_route__line_ref")
        if line is not None:
            by_line.setdefault(line, []).append((key, p))
    found = []
    for line, group in by_line.items():
        for i, (key_a, a) in enumerate(group):
            for key_b, b in group[i + 1 :]:
                gap = abs((a["rec"] - b["rec"]).total_seconds()) / 60
                if gap > BUNCH_MAX_GAP_MIN:
                    continue
                dist = _metres(a["lat"], a["lon"], b["lat"], b["lon"])
                if dist > BUNCH_MAX_M:
                    continue
                newer = a if a["rec"] >= b["rec"] else b
                found.append(
                    {
                        "kind": "bunched",
                        "severity": "info",
                        "bus_id": f"{key_a} + {key_b}",
                        "line_ref": line,
                        "description": f"{dist:.0f} m apart, {gap:.0f} min between reports"
                        if gap >= 1
                        else f"{dist:.0f} m apart",
                        "lat": round((a["lat"] + b["lat"]) / 2, 6),
                        "lon": round((a["lon"] + b["lon"]) / 2, 6),
                        "at": newer["rec"].isoformat(timespec="seconds"),
                        **vehicle_fields(newer["row"]),
                    }
                )
                break
    return found


def _longest_stop_run(group: list[dict]) -> tuple[dict, dict] | None:
    """(first, last) ping of the longest run of pings within STOP_RADIUS_M of the run's first ping."""
    best, best_span = None, timedelta(0)
    i = 0
    while i < len(group):
        j = i
        while (
            j + 1 < len(group)
            and _metres(group[i]["lat"], group[i]["lon"], group[j + 1]["lat"], group[j + 1]["lon"])
            <= STOP_RADIUS_M
        ):
            j += 1
        span = group[j]["rec"] - group[i]["rec"]
        if j > i and span > best_span:
            best, best_span = (group[i], group[j]), span
        i = j + 1
    return best


def long_stops(rows: list[dict], length_of=lambda row: None) -> list[dict]:
    """Buses standing in one place mid-route for longer than WAIT_LIMIT_MIN.

    Judged by position: the ride id stays the same while a bus drives between stops, so it cannot
    tell a stop from a drive. Waiting at the first stop is a layover, and at the last stop the trip
    is over: both are skipped when we can tell. length_of(row) gives the route length in metres
    when it is known; without it the last-stop check is skipped."""
    pings = _pings_by_vehicle(rows)
    if not pings:
        return []
    data_end = max(group[-1]["rec"] for group in pings.values())
    found = []
    for key, group in pings.items():
        if len(group) < 3:
            continue
        run = _longest_stop_run(group)
        if run is None:
            continue
        first, last = run
        minutes = (last["rec"] - first["rec"]).total_seconds() / 60
        if minutes <= WAIT_LIMIT_MIN:
            continue
        if last["dist"] is not None:
            if last["dist"] <= AT_START_M:
                continue  # at the first stop
            length = length_of(last["row"])
            if length is not None and last["dist"] >= length - END_MARGIN_M:
                continue  # at the last stop
        still = data_end - last["rec"] <= timedelta(minutes=STILL_REPORTING_MIN)
        found.append(
            {
                "kind": "long_stop",
                "severity": "info",
                "bus_id": key,
                "line_ref": last["row"].get("siri_route__line_ref"),
                "description": f"Stood {minutes:.0f} min in one place mid-route"
                + (", still there" if still else ""),
                "lat": round(last["lat"], 6),
                "lon": round(last["lon"], 6),
                "at": last["rec"].isoformat(timespec="seconds"),
                **vehicle_fields(last["row"]),
            }
        )
    return found


def distance_to_path_m(path: list[list[float]], lat: float, lon: float) -> float:
    """Shortest distance in metres from a point to a [lon, lat] polyline. Flat-earth maths, fine at city scale."""
    kx = 111_320.0 * math.cos(math.radians(lat))
    ky = 110_574.0
    xs = [(p[0] - lon) * kx for p in path]
    ys = [(p[1] - lat) * ky for p in path]
    if len(path) == 1:
        return math.hypot(xs[0], ys[0])
    best = math.inf
    for i in range(len(path) - 1):
        x1, y1 = xs[i], ys[i]
        dx, dy = xs[i + 1] - x1, ys[i + 1] - y1
        seg2 = dx * dx + dy * dy
        t = 0.0 if seg2 == 0 else max(0.0, min(1.0, -(x1 * dx + y1 * dy) / seg2))
        best = min(best, math.hypot(x1 + t * dx, y1 + t * dy))
    return best


def path_length_m(path: list[list[float]]) -> float:
    """Length of a [lon, lat] polyline in metres."""
    return sum(_metres(a[1], a[0], b[1], b[0]) for a, b in zip(path, path[1:], strict=False))


def off_route_buses(rows: list[dict], now: datetime, path_of) -> list[dict]:
    """Buses away from their route's shape on several recent pings, after having been on it.

    path_of(row) gives the [lon, lat] path of the row's route, or None when it is unknown.
    One far-off fix is GPS noise; a bus off its route for more than one ping is reported. A bus that
    never matched its route is a route-variant mismatch, not a deviation, so it is left out."""
    recent_from = now - timedelta(minutes=OFF_ROUTE_RECENT_MIN)
    found = []
    for key, group in _pings_by_vehicle(rows).items():
        for p in group:
            path = path_of(p["row"])
            p["off"] = distance_to_path_m(path, p["lat"], p["lon"]) if path else None
        measured = [p for p in group if p["off"] is not None]
        recent = [p for p in measured if p["rec"] >= recent_from]
        if not recent or recent[-1]["off"] <= OFF_ROUTE_M:
            continue  # no recent judgement, or back on the route
        off = [p for p in recent if p["off"] > OFF_ROUTE_M]
        if len(off) < OFF_ROUTE_MIN_PINGS:
            continue  # a single noisy fix
        last = recent[-1]
        left_at = off[0]["rec"]
        line = last["row"].get("siri_route__line_ref")
        was_on = any(
            p["off"] <= OFF_ROUTE_M and p["row"].get("siri_route__line_ref") == line
            for p in measured
            if p["rec"] < left_at
        )
        if not was_on:
            continue
        minutes = (last["rec"] - left_at).total_seconds() / 60
        found.append(
            {
                "kind": "off_route",
                "severity": "critical" if last["off"] > OFF_ROUTE_CRITICAL_M else "warning",
                "bus_id": key,
                "line_ref": line,
                "description": f"{last['off']:.0f} m from its route, off it for {minutes:.0f} min",
                "lat": round(last["lat"], 6),
                "lon": round(last["lon"], 6),
                "at": last["rec"].isoformat(timespec="seconds"),
                **vehicle_fields(last["row"]),
            }
        )
    return found


def late_at_start(dist_m, scheduled, reported) -> int:
    """Whole minutes late for a bus still at its first stop, or 0.

    `reported` is the ping's own time, so the clock on this machine does not matter."""
    if dist_m is None or scheduled is None or reported is None or dist_m > AT_START_M:
        return 0
    late = (reported - scheduled).total_seconds() / 60
    if DELAY_WARNING_MIN < late <= MAX_PLAUSIBLE_LATE_MIN:
        return int(late)
    return 0


def local_today(now: datetime | None = None) -> str:
    now = now or datetime.now(UTC)
    return now.astimezone(LOCAL_TZ).date().isoformat()


# ---------------------------------------------------------------------------
# Pure transforms (no network, covered by tests/test_server.py)
# ---------------------------------------------------------------------------

_DIRECTION_SUFFIX = re.compile(r"-\d+[#\w]*$")  # e.g. "-3#" at the end of a route name


_UNKNOWN_LINE_WORDS = {"", "nan", "none", "null", "nat", "<na>"}


def clean_line(value) -> str:
    """A display line number, or "" when upstream has none.

    Upstream rows can carry a float NaN or the literal string "nan" for a
    missing route_short_name; stringifying that put "NaN" on map markers.
    Unknown stays empty here and the client shows a deliberate "?".
    """
    if value is None:
        return ""
    if isinstance(value, float) and value != value:  # NaN
        return ""
    text = str(value).strip()
    return "" if text.lower() in _UNKNOWN_LINE_WORDS else text


def split_route_name(long_name) -> tuple[str, str]:
    """'origin<->destination-city-3#' -> ('origin', 'destination-city')."""
    if not isinstance(long_name, str) or "<->" not in long_name:
        return "", ""
    origin, dest = long_name.split("<->", 1)
    return origin.strip(), _DIRECTION_SUFFIX.sub("", dest.strip())


def build_route_index(rows: list[dict]) -> dict[tuple, dict]:
    """(line_ref, operator_ref) -> one route variant. The first variant of a line wins."""
    index: dict[tuple, dict] = {}
    for r in rows:
        key = (r.get("line_ref"), r.get("operator_ref"))
        if None in key or key in index:
            continue
        origin, dest = split_route_name(r.get("route_long_name"))
        index[key] = {
            "gtfs_route_id": r.get("id"),
            # line_ref is the GTFS route_id: the key into the street
            # shapes store. gtfs_route_id above is Stride's internal id.
            "line_ref": r.get("line_ref"),
            "line": clean_line(r.get("route_short_name")) or clean_line(r.get("line_ref")),
            "operator_ref": str(r.get("operator_ref")),
            "operator_name": str(r.get("agency_name") or "").strip(),
            "from": origin,
            "to": dest,
        }
    return index


def build_operators(index: dict[tuple, dict]) -> list[dict]:
    names: dict[str, str] = {}
    for route in index.values():
        names.setdefault(route["operator_ref"], route["operator_name"])
    return sorted(
        ({"ref": ref, "name": name or f"Operator {ref}"} for ref, name in names.items()),
        key=lambda op: op["name"],
    )


def build_buses(rows: list[dict], index: dict[tuple, dict]) -> list[dict]:
    """One entry per vehicle: its newest report inside the box, whatever order
    the rows arrive in (upstream ordering is not a contract)."""
    lat0, lat1, lon0, lon1 = ISRAEL_BOX
    # One dict entry per vehicle, replaced only by a newer report. The old
    # list-rebuild per row was O(rows x buses): 0.67 s for a full window,
    # paid by whoever refreshed the positions.
    by_id: dict[str, dict] = {}
    seen: dict[str, datetime | None] = {}
    for r in rows:
        lat, lon = _num(r.get("lat")), _num(r.get("lon"))
        if lat is None or lon is None or not (lat0 <= lat <= lat1 and lon0 <= lon <= lon1):
            continue
        key = vehicle_key(r)
        at = _ts(r.get("recorded_at_time"))
        if key in seen and (seen[key] is not None and (at is None or at <= seen[key])):
            continue
        seen[key] = at
        line_ref, op_ref = r.get("siri_route__line_ref"), r.get("siri_route__operator_ref")
        route = index.get((line_ref, op_ref), {})
        delay = late_at_start(
            _num(r.get("distance_from_journey_start")),
            _ts(r.get("siri_ride__scheduled_start_time")),
            _ts(r.get("recorded_at_time")),
        )
        by_id[key] = {
            "id": key,
            "lon": round(lon, 6),
            "lat": round(lat, 6),
            "speed": _num(r.get("velocity")) or 0,
            "line": clean_line(route.get("line")) or clean_line(line_ref),
            "line_ref": line_ref,
            "operator_ref": "" if op_ref is None else str(op_ref),
            "operator": route.get("operator_name")
            or ("" if op_ref is None else f"Operator {op_ref}"),
            "from": route.get("from", ""),
            "to": route.get("to", ""),
            "at": r.get("recorded_at_time"),
            "delay_min": delay,
            # Additive, for live-race matching and forward projection. A
            # missing bearing/start stays None: unknown, never invented.
            "bearing": _num(r.get("bearing")),
            "distance_from_journey_start_m": _num(r.get("distance_from_journey_start")),
            "scheduled_start_time": r.get("siri_ride__scheduled_start_time"),
            **vehicle_fields(r),
        }
    return list(by_id.values())


def active_buses(buses: list[dict], now: datetime) -> tuple[list[dict], int]:
    """Drop buses that stopped reporting over ACTIVE_MAX_AGE ago.

    Returns (kept, dropped). When the newest report of all is old the feed
    itself is behind: keep everything, so the map shows honestly old
    positions (labelled by ping_stats) instead of going empty."""
    dated = [(bus, _ts(bus.get("at"))) for bus in buses]
    newest = max((at for _bus, at in dated if at is not None), default=None)
    if newest is None or now - newest > FEED_BEHIND_NEWEST:
        return buses, 0
    kept = [bus for bus, at in dated if at is not None and now - at <= ACTIVE_MAX_AGE]
    return kept, len(buses) - len(kept)


def build_stop_index(rows: list[dict]) -> list[dict]:
    stops = []
    for r in rows:
        lat, lon = _num(r.get("lat")), _num(r.get("lon"))
        if lat is None or lon is None:
            continue
        stops.append(
            {
                "id": r.get("id"),
                "code": str(r.get("code") or ""),
                "name": str(r.get("name") or "").strip(),
                "city": str(r.get("city") or "").strip(),
                "lon": round(lon, 6),
                "lat": round(lat, 6),
            }
        )
    return stops


# Stop names and cities come from the timetable in Hebrew, so an English or
# Arabic visitor typing a city name matched nothing, and a Hebrew typo or a
# missing final letter matched nothing either. Search therefore folds every
# name and query to a comparable form (niqqud and accents dropped, Hebrew
# final letters unified, punctuation treated as spaces), translates common
# English/Arabic place names to the Hebrew the data uses, and ranks exact,
# prefix, substring and near-miss (small edit distance) matches in that order.
CITY_ALIASES = {
    "jerusalem": "ירושלים", "tel aviv": "תל אביב", "tel-aviv": "תל אביב",
    "telaviv": "תל אביב", "jaffa": "יפו", "yafo": "יפו", "haifa": "חיפה",
    "beer sheva": "באר שבע", "beersheba": "באר שבע", "be'er sheva": "באר שבע",
    "rishon lezion": "ראשון לציון", "petah tikva": "פתח תקווה",
    "bnei brak": "בני ברק", "netanya": "נתניה", "ashdod": "אשדוד",
    "ashkelon": "אשקלון", "eilat": "אילת", "nazareth": "נצרת",
    "acre": "עכו", "akko": "עכו", "tiberias": "טבריה", "safed": "צפת",
    "tzfat": "צפת", "herzliya": "הרצליה", "raanana": "רעננה",
    "ra'anana": "רעננה", "kfar saba": "כפר סבא", "hod hasharon": "הוד השרון",
    "ramla": "רמלה", "lod": "לוד", "rehovot": "רחובות", "bat yam": "בת ים",
    "holon": "חולון", "ramat gan": "רמת גן", "givatayim": "גבעתיים",
    "modiin": "מודיעין", "beit shemesh": "בית שמש", "hadera": "חדרה",
    "nahariya": "נהריה", "afula": "עפולה", "dimona": "דימונה",
    "arad": "ערד", "mitzpe ramon": "מצפה רמון", "kiryat gat": "קריית גת",
    "kiryat shmona": "קריית שמונה", "sderot": "שדרות", "ofakim": "אופקים",
    "yavne": "יבנה", "nes ziona": "נס ציונה", "rosh haayin": "ראש העין",
    "maale adumim": "מעלה אדומים", "ariel": "אריאל", "karmiel": "כרמיאל",
    "nof hagalil": "נוף הגליל", "yokneam": "יקנעם", "tirat carmel": "טירת כרמל",
    "nesher": "נשר", "kiryat motzkin": "קריית מוצקין",
    "kiryat bialik": "קריית ביאליק", "kiryat yam": "קריית ים",
    "kiryat ata": "קריית אתא", "beit shean": "בית שאן",
    "givat shmuel": "גבעת שמואל", "or yehuda": "אור יהודה",
    "yehud": "יהוד", "ramat hasharon": "רמת השרון",
    "caesarea": "קיסריה", "zikhron yaakov": "זכרון יעקב",
    "zichron yaakov": "זכרון יעקב", "pardes hana": "פרדס חנה",
    "sakhnin": "סחנין", "shfaram": "שפרעם", "shefa amr": "שפרעם",
    "tayibe": "טייבה", "umm al fahm": "אום אל פחם", "rahat": "רהט",
    "atlit": "עתלית", "tiberia": "טבריה", "kiryat ono": "קריית אונו",
    "even yehuda": "אבן יהודה", "kadima": "קדימה", "tel mond": "תל מונד",
    "mazkeret batya": "מזכרת בתיה", "gedera": "גדרה", "kiryat malakhi": "קריית מלאכי",
    "netivot": "נתיבות", "yeruham": "ירוחם", "kiryat arba": "קריית ארבע",
    "gush etzion": "גוש עציון", "efrat": "אפרת", "beitar illit": "ביתר עילית",
    "modiin illit": "מודיעין עילית", "elad": "אלעד", "shoham": "שוהם",
    "beer yaakov": "באר יעקב", "ramat yishai": "רמת ישי", "migdal haemek": "מגדל העמק",
    "yokneam illit": "יקנעם עילית", "harish": "חריש", "or akiva": "אור עקיבא",
    "binyamina": "בנימינה", "givat ada": "גבעת עדה", "katzrin": "קצרין",
    "maalot": "מעלות", "shlomi": "שלומי", "rosh pina": "ראש פינה",
    "hazor": "חצור", "metula": "מטולה", "beit jann": "בית ג'ן",
    # Common places and streets, so English finds stops and not only cities.
    "central station": "תחנה מרכזית", "train station": "תחנת רכבת",
    "university": "אוניברסיטה", "hospital": "בית חולים", "airport": "תעופה",
    "market": "שוק", "beach": "חוף", "mall": "קניון", "station": "תחנה",
    "dizengoff": "דיזנגוף", "rothschild": "רוטשילד", "allenby": "אלנבי",
    "arlozorov": "ארלוזורוב", "sarona": "שרונה", "florentin": "פלורנטין",
    "herzl": "הרצל", "king george": "המלך ג'ורג", "ibn gabirol": "אבן גבירול",
    "weizmann": "ויצמן", "jabotinsky": "ז'בוטינסקי", "ayalon": "איילון",
    "namal": "נמל", "carmel": "כרמל", "hadar": "הדר", "malha": "מלחה",
    "gilo": "גילה", "pisgat zeev": "פסגת זאב", "ramot": "רמות",
    "har homa": "חומת שמואל", "neve shaanan": "נווה שאנן",
    # Arabic names for the same places.
    "القدس": "ירושלים", "تل أبيب": "תל אביב", "حيفا": "חיפה",
    "بئر السبع": "באר שבע", "الناصرة": "נצרת", "عكا": "עכו",
    "طبريا": "טבריה", "صفد": "צפת", "الرملة": "רמלה", "اللد": "לוד",
    "يافا": "יפו", "عسقلان": "אשקלון", "أشدود": "אשדוד", "إيلات": "אילת",
    "نتانيا": "נתניה", "هرتسليا": "הרצליה", "الخضيرة": "חדרה",
    "نهاريا": "נהריה", "العفولة": "עפולה", "كفر سابا": "כפר סבא",
    "رحوفوت": "רחובות", "بات يام": "בת ים", "حولون": "חולון",
    "رمات غان": "רמת גן", "بني براك": "בני ברק", "بتاح تكفا": "פתח תקווה",
    "ريشون لتسيون": "ראשון לציון", "موديعين": "מודיעין",
    "بيت شيمش": "בית שמש", "كرميئيل": "כרמיאל", "سخنين": "סחנין",
    "شفاعمرو": "שפרעם", "الطيبة": "טייבה", "أم الفحم": "אום אל פחם",
    "رهط": "רהט", "ديمونا": "דימונה", "عراد": "ערד", "سديروت": "שדרות",
    "أوفاكيم": "אופקים", "يفنه": "יבנה", "نيس تسيونا": "נס ציונה",
    "روش هعاين": "ראש העין", "معاليه أدوميم": "מעלה אדומים",
    "أريئيل": "אריאל", "يكنعام": "יקנעם", "عتليت": "עתלית",
    "قيساريا": "קיסריה", "زخرون يعقوب": "זכרון יעקב",
    "برديس حنا": "פרדס חנה", "المحطة المركزية": "תחנה מרכזית",
    "محطة القطار": "תחנת רכבת", "الجامعة": "אוניברסיטה",
    "المستشفى": "בית חולים", "السوق": "שוק", "الشاطئ": "חוף",
}

_HEBREW_FINALS = str.maketrans("םןףץך", "מנפצכ")
_ARABIC_FOLD = str.maketrans("ةىإأآؤئ", "هيييييي")


@lru_cache(maxsize=65536)
def _fold(text: str) -> str:
    """One comparable form for names and queries in any of the three scripts."""
    text = unicodedata.normalize("NFKD", text or "")
    text = "".join(c for c in text if not unicodedata.combining(c))
    text = text.casefold().translate(_HEBREW_FINALS).translate(_ARABIC_FOLD)
    text = re.sub(r"[^0-9a-z\u0590-\u05ff\u0600-\u06ff]+", " ", text)
    return " ".join(text.split())


def _latin_fold(term: str) -> str:
    """Transliteration variants collapse: ph/f, kh/ch/h, tz/ts, doubled letters."""
    term = term.replace("ph", "f").replace("kh", "h").replace("ch", "h")
    term = term.replace("tz", "ts").replace("q", "k").replace("y", "i")
    return re.sub(r"(.)\1+", r"\1", term)


def _edit(a: str, b: str, cap: int) -> int:
    """Levenshtein distance, giving up above cap (returns cap + 1)."""
    if abs(len(a) - len(b)) > cap:
        return cap + 1
    row = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        prev, row[0] = row[0], i
        best = row[0]
        for j, cb in enumerate(b, 1):
            cur = min(row[j] + 1, row[j - 1] + 1, prev + (ca != cb))
            prev, row[j] = row[j], cur
            best = min(best, cur)
        if best > cap:
            return cap + 1
    return row[-1]


_QUERY_FILLER = {"bus", "stop", "stops", "the", "in", "near", "at", "to", "from", "a"}

_ALIASES_FOLDED = {_fold(k): _fold(v) for k, v in CITY_ALIASES.items()}
_ALIAS_WORDS = [
    (alias, _latin_fold(alias), hebrew)
    for alias, hebrew in _ALIASES_FOLDED.items()
    if " " not in alias
]


def _alias_for(term: str) -> str | None:
    """Hebrew for one typed term, allowing a partial or mistyped alias."""
    if term in _ALIASES_FOLDED:
        return _ALIASES_FOLDED[term]
    folded = _latin_fold(term)
    best, best_score = None, None
    for alias, alias_folded, hebrew in _ALIAS_WORDS:
        score = None
        if len(term) >= 4 and alias.startswith(term):
            score = 1  # still typing: "jerus", "dizeng"
        elif alias_folded == folded:
            score = 0  # transliteration variant: "dizengof", "hertslia"
        elif len(term) >= 4:
            cap = 1 if len(term) < 7 else 2
            dist = _edit(folded, alias_folded, cap)
            if dist <= cap:
                score = 2 + dist  # typo: "jerusalm", "haiffa"
        if score is not None and (best_score is None or score < best_score):
            best, best_score = hebrew, score
    return best


def _search_groups(query: str) -> list[list[list[str]]]:
    """Query words as groups of alternatives.

    Each group must match; within a group any alternative may match, so
    "herzl" finds both הרצל in the Hebrew data and a stop literally named
    Herzl, and "tel aviv" matches תל אביב as one place.
    """
    text = _fold(query)
    if not text:
        return []
    # A whole query that is the start of a place name ("tel a", "beer sh")
    # means that place.
    if len(text) >= 3:
        # Dictionary order puts the larger places first.
        for alias in _ALIASES_FOLDED:
            if alias.startswith(text) and alias != text:
                return [[_ALIASES_FOLDED[alias].split(), text.split()]]
    padded = f" {text} "
    groups: list[list[list[str]]] = []
    # Finished multi-word aliases inside a longer query become one group.
    for alias in sorted(_ALIASES_FOLDED, key=len, reverse=True):
        if " " in alias and f" {alias} " in padded:
            padded = padded.replace(f" {alias} ", " \x00 ")
            groups.append([_ALIASES_FOLDED[alias].split(), alias.split()])
    words = [w for w in padded.split() if w != "\x00"]
    if len(words) > 1:
        # "bus station jerusalem", "stop near haifa": filler, not a place.
        words = [w for w in words if w not in _QUERY_FILLER] or words
    for term in words:
        if (term.isascii() and not term.isdigit()) or any(
            "\u0600" <= c <= "\u06ff" for c in term
        ):
            hebrew = _alias_for(term)
            groups.append([hebrew.split(), [term]] if hebrew else [[term]])
        else:
            groups.append([[term]])
    return groups


def _group_score(group: list[list[str]], tokens: list[str], code: str) -> int | None:
    best = None
    for alternative in group:
        scores = [_term_score(term, tokens, code) for term in alternative]
        if any(score is None for score in scores):
            continue
        total = sum(scores)
        best = total if best is None else min(best, total)
    return best


def _term_score(term: str, tokens: list[str], code: str) -> int | None:
    """0 exact, 1 prefix, 2 typed past the word, 3 substring, 4+ near miss."""
    if term.isdigit():
        if code == term:
            return 0
        if code.startswith(term):
            return 1
        if term in code:
            return 3
    best = None
    for token in tokens:
        if token == term:
            return 0
        if token.startswith(term):
            best = 1 if best is None else min(best, 1)
        elif len(token) >= 3 and term.startswith(token):
            best = 2 if best is None else min(best, 2)
        elif term in token:
            best = 3 if best is None else min(best, 3)
    if best is not None or len(term) < 4:
        return best
    cap = 1 if len(term) < 7 else 2
    for token in tokens:
        dist = _edit(term, token, cap)
        if dist <= cap:
            best = 4 + dist if best is None else min(best, 4 + dist)
    return best


_search_cache: dict = {}


def _stop_index(stops: list[dict]) -> dict:
    """Folded-token index over the stop list, built once per list object.

    Without this, folding 30k Hebrew names per keystroke took over a
    second; with it, a query is a scan of the distinct name words.
    """
    cached = _search_cache.get("index")
    if cached is not None and cached[0] is stops:
        return cached[2]
    # A Redis-backed cache hands back a fresh list per request, so identity
    # alone would rebuild the index every time. Fingerprint the content
    # (a few ms) and reuse the index when the stops are the same.
    fingerprint = hashlib.blake2b(
        "\n".join(
            f"{stop['id']}|{stop['code']}|{stop['name']}|{stop['city']}" for stop in stops
        ).encode(),
        digest_size=16,
    ).digest()
    if cached is not None and cached[1] == fingerprint:
        _search_cache["index"] = (stops, fingerprint, cached[2])
        return cached[2]
    token_stops: dict[str, list[int]] = {}
    city_token_cities: dict[str, set[str]] = {}
    city_stops: dict[str, list[int]] = {}
    codes: dict[str, list[int]] = {}
    for idx, stop in enumerate(stops):
        tokens = set(_fold(f"{stop['name']} {stop['city']}").split())
        for token in tokens:
            token_stops.setdefault(token, []).append(idx)
        if stop["city"]:
            city_stops.setdefault(stop["city"], []).append(idx)
            for token in set(_fold(stop["city"]).split()):
                city_token_cities.setdefault(token, set()).add(stop["city"])
        if stop["code"]:
            codes.setdefault(stop["code"], []).append(idx)
    index = {
        "token_stops": token_stops,
        "city_token_cities": city_token_cities,
        "city_stops": city_stops,
        "codes": codes,
    }
    _search_cache["index"] = (stops, fingerprint, index)
    return index


def _cheap_score(term: str, token: str) -> int | None:
    if token == term:
        return 0
    if token.startswith(term):
        return 1
    if len(token) >= 3 and term.startswith(token):
        return 2
    if term in token:
        return 3
    return None


def _term_stop_scores(term: str, index: dict) -> dict[int, int]:
    """Stop index -> best score for one query word, via the token index."""
    scores: dict[int, int] = {}

    def offer(idxs, score):
        for idx in idxs:
            if idx not in scores or score < scores[idx]:
                scores[idx] = score

    if term.isdigit():
        for code, idxs in index["codes"].items():
            if code == term:
                offer(idxs, 0)
            elif code.startswith(term):
                offer(idxs, 1)
            elif term in code:
                offer(idxs, 3)
    fuzzy_tokens = []
    for token, idxs in index["token_stops"].items():
        score = _cheap_score(term, token)
        if score is not None:
            offer(idxs, score)
        elif len(term) >= 4:
            fuzzy_tokens.append((token, idxs))
    # Near misses only matter when cheap matches are scarce; with hundreds
    # of exact/prefix hits a typo match (score 5+) cannot reach the top.
    if fuzzy_tokens and len(scores) < 200:
        cap = 1 if len(term) < 7 else 2
        for token, idxs in fuzzy_tokens:
            if abs(len(token) - len(term)) > cap:
                continue
            dist = _edit(term, token, cap)
            if dist <= cap:
                offer(idxs, 4 + dist)
    return scores


def _group_stop_scores(group: list[list[str]], index: dict) -> dict[int, int]:
    best: dict[int, int] = {}
    for alternative in group:
        combined: dict[int, int] | None = None
        for term in alternative:
            term_scores = _term_stop_scores(term, index)
            if combined is None:
                combined = dict(term_scores)
            else:
                combined = {
                    idx: score + term_scores[idx]
                    for idx, score in combined.items()
                    if idx in term_scores
                }
            if not combined:
                break
        for idx, score in (combined or {}).items():
            if idx not in best or score < best[idx]:
                best[idx] = score
    return best


def _matching_cities(groups: list[list[list[str]]], index: dict) -> set[str]:
    """Cities whose name matches every query group well (exact or prefix)."""
    matched: set[str] | None = None
    for group in groups:
        group_cities: set[str] = set()
        for alternative in group:
            alt_cities: set[str] | None = None
            for term in alternative:
                term_cities = set()
                for token, cities in index["city_token_cities"].items():
                    score = _cheap_score(term, token)
                    if score is not None and score <= 1:
                        term_cities |= cities
                alt_cities = term_cities if alt_cities is None else alt_cities & term_cities
            group_cities |= alt_cities or set()
        matched = group_cities if matched is None else matched & group_cities
        if not matched:
            break
    return matched or set()


def search_stops(stops: list[dict], query: str, limit: int = SEARCH_LIMIT) -> list[dict]:
    """Stops matching every word of the query, best match first.

    Hebrew, English and Arabic queries all work (see CITY_ALIASES); a missing
    final letter, a final-letter form typed mid-word, niqqud, and small typos
    still match. Stops in a named city rank before stops that mention it.
    """
    groups = _search_groups(query)
    if not groups or limit <= 0:
        return []
    index = _stop_index(stops)
    combined: dict[int, int] | None = None
    for group in groups:
        group_scores = _group_stop_scores(group, index)
        if combined is None:
            combined = group_scores
        else:
            combined = {
                idx: score + group_scores[idx]
                for idx, score in combined.items()
                if idx in group_scores
            }
        if not combined:
            return []
    in_city: set[int] = set()
    for city in _matching_cities(groups, index):
        in_city.update(index["city_stops"].get(city, []))
    ranked = sorted(
        combined.items(),
        key=lambda item: (
            item[1],
            0 if item[0] in in_city else 1,
            len(stops[item[0]]["name"]),
            item[0],
        ),
    )
    return [stops[idx] for idx, _score in ranked[:limit]]


def suggest_stops(stops: list[dict], query: str, limit: int = 8) -> dict:
    """Typeahead suggestions: matching cities first, then the best stops."""
    limit = min(max(limit, 1), 10)
    groups = _search_groups(query)
    if not groups:
        return {"query": query, "suggestions": []}
    index = _stop_index(stops)
    folded_query = _fold(query)
    cities = [
        city
        for city in _matching_cities(groups, index)
        if _fold(city) != folded_query  # typed in full: offer its stops
    ]
    cities.sort(key=lambda city: -len(index["city_stops"].get(city, [])))
    suggestions = [
        {
            "kind": "city",
            "name": city,
            "city": city,
            "count": len(index["city_stops"].get(city, [])),
        }
        for city in cities[:2]
    ]
    seen = set()
    for stop in search_stops(stops, query, limit=limit * 3):
        key = (stop["code"], stop["name"], stop["city"])
        if key in seen:
            continue
        seen.add(key)
        suggestions.append({"kind": "stop", **stop})
        if len(suggestions) >= limit:
            break
    return {"query": query, "suggestions": suggestions[:limit]}

def shape_from_ride_stops(ride_id, rows: list[dict]) -> dict | None:
    """The street path and stop list of one trip, in stop order."""
    stops = []
    for r in sorted(rows, key=lambda r: _num(r.get("stop_sequence")) or 0):
        lat, lon = _num(r.get("gtfs_stop__lat")), _num(r.get("gtfs_stop__lon"))
        if lat is None or lon is None:
            continue
        stops.append(
            {
                "id": r.get("gtfs_stop_id"),
                "seq": r.get("stop_sequence"),
                "name": str(r.get("gtfs_stop__name") or "").strip(),
                "city": str(r.get("gtfs_stop__city") or "").strip(),
                "coordinates": [round(lon, 6), round(lat, 6)],
            }
        )
    if len(stops) < 2:
        return None
    return {"ride_id": ride_id, "path": [s["coordinates"] for s in stops], "stops": stops}


# ---------------------------------------------------------------------------
# Street geometry (GTFS shapes.txt, via the buses app's store)
#
# Normal geometry is "gtfs_shape": the polyline follows the streets the
# bus drives. When the store or the route's shape is unavailable the
# geometry is "missing" and the polyline is empty — a straight line
# joining stops is never drawn as if it were the route.
# ---------------------------------------------------------------------------

GEOMETRY_STREET = "gtfs_shape"
GEOMETRY_MISSING = "missing"
GEOMETRY_LABELS = {
    GEOMETRY_STREET: "Street route path (GTFS shape); arrows show direction",
    GEOMETRY_MISSING: "Street route path unavailable (no GTFS shape); no line drawn",
}
# A stop this far from the representative shape still slices onto it
# (termini and variant stops sit a little off the common shape).
STREET_SLICE_MAX_OFF_M = 150.0


def street_store():
    """The GTFS shapes store, or None when it is not on this machine."""
    try:
        return _street_shapes.street_shapes()
    except Exception:  # a broken store is missing geometry, not a 500
        return None


def street_path(line_ref, store=None) -> list | None:
    """The full street polyline for a line_ref, or None."""
    store = store if store is not None else street_store()
    if store is None or line_ref is None:
        return None
    try:
        return store.path(line_ref)
    except Exception:
        return None


def street_slice(line_ref, a, b, store=None, max_off_m=STREET_SLICE_MAX_OFF_M):
    """Street polyline between two [lon, lat] points along a route.

    Sliced on the store's own distances when the store is available;
    None when either point is not on the route."""
    store = store if store is not None else street_store()
    if store is None or line_ref is None or not a or not b:
        return None
    try:
        return store.between(line_ref, (a[1], a[0]), (b[1], b[0]), max_off_m=max_off_m)
    except Exception:
        return None


def _project_on_path(path, lat, lon):
    """(metres off, metres along, [lon, lat] projected) for a point."""
    kx = 111_320.0 * math.cos(math.radians(lat))
    ky = 110_574.0
    best = (math.inf, 0.0, None)
    along = 0.0
    for a, b in zip(path, path[1:], strict=False):
        seg_m = _metres(a[1], a[0], b[1], b[0])
        ax, ay = (a[0] - lon) * kx, (a[1] - lat) * ky
        dx, dy = (b[0] - a[0]) * kx, (b[1] - a[1]) * ky
        seg2 = dx * dx + dy * dy
        t = 0.0 if seg2 == 0 else max(0.0, min(1.0, -(ax * dx + ay * dy) / seg2))
        off = math.hypot(ax + t * dx, ay + t * dy)
        if off < best[0]:
            best = (off, along + t * seg_m,
                    [round(a[0] + t * (b[0] - a[0]), 6),
                     round(a[1] + t * (b[1] - a[1]), 6)])
        along += seg_m
    return best


def slice_path(path, a, b, max_off_m=STREET_SLICE_MAX_OFF_M):
    """The part of a [lon, lat] street polyline from a to b, or None.

    Pure counterpart of street_slice for a polyline already in hand
    (an enriched shape). b must lie after a along the path, and the
    cut must not be absurdly longer than the straight distance."""
    if not path or len(path) < 2 or not a or not b:
        return None
    off_a, m_a, start = _project_on_path(path, a[1], a[0])
    if off_a > max_off_m:
        return None
    # Project b onto the part of the path at/after a (loops pass twice).
    off_b, m_b, end = math.inf, None, None
    along = 0.0
    kx = 111_320.0 * math.cos(math.radians(b[1]))
    ky = 110_574.0
    for p, q in zip(path, path[1:], strict=False):
        seg_m = _metres(p[1], p[0], q[1], q[0])
        ax, ay = (p[0] - b[0]) * kx, (p[1] - b[1]) * ky
        dx, dy = (q[0] - p[0]) * kx, (q[1] - p[1]) * ky
        seg2 = dx * dx + dy * dy
        t = 0.0 if seg2 == 0 else max(0.0, min(1.0, -(ax * dx + ay * dy) / seg2))
        here = along + t * seg_m
        if here >= m_a - 5:
            off = math.hypot(ax + t * dx, ay + t * dy)
            if off < off_b:
                off_b, m_b = off, here
                end = [round(p[0] + t * (q[0] - p[0]), 6),
                       round(p[1] + t * (q[1] - p[1]), 6)]
        along += seg_m
    if m_b is None or off_b > max_off_m:
        return None
    if m_b - m_a > 3 * _metres(a[1], a[0], b[1], b[0]) + 400:
        return None
    out, walked = [start], 0.0
    for p, q in zip(path, path[1:], strict=False):
        walked += _metres(p[1], p[0], q[1], q[0])
        if m_a < walked < m_b:
            out.append(q)
    out.append(end)
    return out if len(out) >= 2 else None


def enrich_shape(shape, line_ref, store=None) -> dict | None:
    """A ride-stop shape with street geometry, or labelled missing.

    The stop list stays; `path` becomes the street polyline sliced
    between the first and last stops (the whole representative shape
    when the termini sit just off it), and `stop_path` keeps the stop
    coordinates for next-stop logic. Without a street shape, `path`
    is empty: no straight stop-to-stop line is drawn."""
    if not shape:
        return None
    if shape.get("geometry") == GEOMETRY_STREET and len(shape.get("path") or []) >= 2:
        return shape  # already street-true (enriched upstream or injected)
    stops = shape.get("stops") or []
    stop_path = shape.get("stop_path") or [s["coordinates"] for s in stops] \
        or shape.get("path") or []
    path = None
    if len(stop_path) >= 2:
        path = street_slice(line_ref, stop_path[0], stop_path[-1], store=store)
        if path is None:
            whole = street_path(line_ref, store=store)
            if whole and len(whole) >= 2 and \
                    _metres(whole[0][1], whole[0][0],
                            stop_path[0][1], stop_path[0][0]) <= 500 and \
                    _metres(whole[-1][1], whole[-1][0],
                            stop_path[-1][1], stop_path[-1][0]) <= 500:
                path = whole
    geometry = GEOMETRY_STREET if path else GEOMETRY_MISSING
    return {**shape, "path": path or [], "stop_path": stop_path,
            "geometry": geometry, "geometry_label": GEOMETRY_LABELS[geometry]}


def geometry_summary(geometries) -> str:
    """Top-level geometry for a list: gtfs_shape, missing, or mixed."""
    seen = {g for g in geometries if g}
    if seen == {GEOMETRY_STREET}:
        return GEOMETRY_STREET
    if not seen or seen == {GEOMETRY_MISSING}:
        return GEOMETRY_MISSING
    return "mixed"


def leg_geometry(line_ref, a, b, store=None) -> dict:
    """Planner/race direction for one leg between two [lon, lat] stops."""
    path = street_slice(line_ref, a, b, store=store) if a and b else None
    geometry = GEOMETRY_STREET if path else GEOMETRY_MISSING
    return {"geometry": geometry, "geometry_label": GEOMETRY_LABELS[geometry],
            "polyline": simplify_path(path) if path else [],
            "arrows": _arrows_for_path(path) if path else []}


# ---------------------------------------------------------------------------
# Caches
# ---------------------------------------------------------------------------


# The cache classes live in cache.py: Redis when REDIS_URL is set, memory otherwise.
# TTLCache is the memory class, kept under its old name for the tests.
TTLCache = MemoryCache

_positions_cache = make_cache("positions", POSITIONS_TTL, stale_grace=POSITIONS_STALE_GRACE)
_routes_cache = make_cache("routes", REFERENCE_TTL, stale_grace=REFERENCE_TTL)
_stops_cache = make_cache("stops", REFERENCE_TTL)
_shapes_cache = make_cache("shapes", SHAPE_TTL)


def _route_index(entries: list[dict]) -> dict[tuple, dict]:
    return {
        (e["_line_ref"], e["_op_ref"]): {
            k: v for k, v in e.items() if k not in ("_line_ref", "_op_ref")
        }
        for e in entries
    }


def reference_routes() -> dict[tuple, dict]:
    """(line_ref, operator_ref) -> route variant. Cached as a list, because Redis cannot hold tuple keys."""
    day = local_today()

    def load() -> list[dict]:
        index = build_route_index(
            stride_list_all("gtfs_routes/list", {"date_from": day, "date_to": day})
        )
        return [{"_line_ref": k[0], "_op_ref": k[1], **route} for k, route in index.items()]

    return _route_index(_routes_cache.get(day, load))


_background_lock = threading.Lock()
_background_running: set[str] = set()


def run_background(name: str, work) -> bool:
    """Run work() in a daemon thread, at most one at a time per name.

    Returns False when that job is already running. Errors are logged, not
    raised: background warming must never take a request down with it."""
    with _background_lock:
        if name in _background_running:
            return False
        _background_running.add(name)

    def run() -> None:
        try:
            work()
        except Exception as exc:  # noqa: BLE001 - logged; the next cycle retries
            print(f"background {name}: {exc}", file=sys.stderr)
        finally:
            with _background_lock:
                _background_running.discard(name)

    threading.Thread(target=run, daemon=True, name=f"busmap-{name}").start()
    return True


_routes_refresh_lock = threading.Lock()
_routes_refreshing = False


def peek_routes() -> tuple[dict[tuple, dict], bool]:
    """Route names for the positions answer, without ever waiting on the timetable fetch.

    Fresh or stale names are used as they are (they change once a day); a miss or an
    expired entry starts one background refresh and positions go out unnamed until it
    lands, rather than every bus waiting on a reference fetch."""
    global _routes_refreshing
    entry = _routes_cache.peek_stale(local_today())
    if entry is None or entry[1] >= REFERENCE_TTL:
        with _routes_refresh_lock:
            start = not _routes_refreshing
            _routes_refreshing = True
        if start:

            def refresh() -> None:
                global _routes_refreshing
                try:
                    reference_routes()
                except Exception as exc:  # names only; the next positions load retries
                    print(f"route names refresh failed: {exc}", file=sys.stderr)
                finally:
                    with _routes_refresh_lock:
                        _routes_refreshing = False

            threading.Thread(target=refresh, daemon=True).start()
    if entry is None:
        # Midnight rollover or cold start: yesterday's names (they barely
        # change) beat unnamed buses while today's index loads behind us.
        yesterday = (datetime.now(UTC).astimezone(LOCAL_TZ).date() - timedelta(days=1)).isoformat()
        old = _routes_cache.peek_stale(yesterday)
        if old is not None:
            return _route_index(old[0]), True
        return {}, False
    return _route_index(entry[0]), True


def reference_stops() -> list[dict]:
    day = local_today()
    return _stops_cache.get(
        day,
        lambda: build_stop_index(
            stride_list_all("gtfs_stops/list", {"date_from": day, "date_to": day})
        ),
    )


_delays_cache = make_cache("delays", DELAYS_TTL, stale_grace=1800)


def _fetch_slice(start: datetime, end: datetime) -> list[dict]:
    return stride_list_all(
        "siri_vehicle_locations/list",
        {
            "recorded_at_time_from": start.isoformat(timespec="seconds"),
            "recorded_at_time_to": end.isoformat(timespec="seconds"),
            "order_by": "recorded_at_time desc",
        },
    )


def fetch_window() -> tuple[list[dict], datetime, datetime]:
    """Position rows for the last LATE_LOOKBACK. Not cached itself: too large for Redis."""
    now = datetime.now(UTC)
    start = now - LATE_LOOKBACK
    edges = [start + LATE_SLICE * i for i in range(int(LATE_LOOKBACK / LATE_SLICE) + 1)]
    edges[-1] = now
    windows = list(zip(edges[:-1], edges[1:], strict=False))
    with ThreadPoolExecutor(max_workers=6) as pool:
        chunks = list(pool.map(lambda w: _fetch_slice(*w), windows))
    return [row for chunk in chunks for row in chunk], now, start


def delay_state() -> dict:
    """The late list and the unusual list, from one 30-minute fetch. Cached as small JSON."""

    def load() -> dict:
        global _active_routes
        rows, now, start = fetch_window()
        _active_routes = active_route_keys(
            rows
        )  # small: the shape warmer reads it, the rows are dropped
        late = list(left_late_delays(rows, now, start).values())
        return {"late": late, "unusual": unusual_list(rows, now)}

    state = _delays_cache.get("state", load)
    _remember_delays(state, _delays_cache.age("state") or 0)
    return state


def cached_delays() -> dict[str, dict]:
    return {entry["bus_id"]: entry for entry in delay_state()["late"]}


# The late list rests on a 30-minute fetch that can take far longer than the positions
# fetch. Positions must never wait for it: they read the last known list and a stale or
# missing one is refreshed in the background, at most one refresh at a time, with a
# pause after a failure so a down upstream is not hammered by every positions load.
_last_delays: dict[str, dict] = {}
_last_delays_at: float | None = None  # time.monotonic() when the list was computed
_delays_lock = threading.Lock()
_delays_refreshing = False
_delays_retry_after = 0.0


def _remember_delays(state: dict, age_s: float = 0) -> None:
    global _last_delays, _last_delays_at
    with _delays_lock:
        _last_delays = {entry["bus_id"]: entry for entry in state["late"]}
        _last_delays_at = time.monotonic() - age_s


def _refresh_delays_background() -> None:
    global _delays_refreshing, _delays_retry_after
    with _delays_lock:
        if _delays_refreshing or time.monotonic() < _delays_retry_after:
            return
        _delays_refreshing = True

    def refresh() -> None:
        global _delays_refreshing, _delays_retry_after
        try:
            delay_state()
        except Exception as exc:  # positions keep the last known list meanwhile
            print(f"late-rule refresh failed: {exc}", file=sys.stderr)
            with _delays_lock:
                _delays_retry_after = time.monotonic() + 60
        finally:
            with _delays_lock:
                _delays_refreshing = False

    threading.Thread(target=refresh, daemon=True).start()


def peek_delays() -> tuple[dict[str, dict], float | None]:
    """(late list by bus id, its age in seconds) for positions, never blocking.

    A fresh cached state wins; otherwise the last known list (possibly empty before
    the first refresh lands) is returned and a background refresh is started."""
    entry = _delays_cache.peek_stale("state")
    if entry is not None and entry[1] < DELAYS_TTL:
        _remember_delays(entry[0], entry[1])
        with _delays_lock:
            return dict(_last_delays), entry[1]
    if entry is not None:
        with _delays_lock:
            known = _last_delays_at is not None
        if not known:  # another process computed it; adopt it as last known
            _remember_delays(entry[0], entry[1])
    _refresh_delays_background()
    with _delays_lock:
        age = None if _last_delays_at is None else time.monotonic() - _last_delays_at
        return dict(_last_delays), age


_active_routes: set = set()  # (line_ref, operator_ref) pairs with a bus in the last window


def active_route_keys(rows: list[dict]) -> set:
    return {(r.get("siri_route__line_ref"), r.get("siri_route__operator_ref")) for r in rows}


def path_of_route(row: dict, index: dict) -> list | None:
    """Street path of the row's route for off-route/length checks.

    The GTFS street shape when the store has it; otherwise the cached
    stop-to-stop path (internal judgement only, never drawn). Never
    fetches upstream, so delays stay cheap."""
    line_ref = row.get("siri_route__line_ref")
    path = street_path(line_ref)
    if path:
        return path
    route = index.get((line_ref, row.get("siri_route__operator_ref")), {})
    gtfs_route_id = route.get("gtfs_route_id")
    shape = _shapes_cache.peek(int(gtfs_route_id)) if gtfs_route_id is not None else None
    return shape["path"] if shape else None


def path_length_of_route(row: dict, index: dict) -> float | None:
    path = path_of_route(row, index)
    return path_length_m(path) if path else None


def shape_warm_targets(keys: set, index: dict) -> list[int]:
    """gtfs_route_ids of the routes with a bus in the window whose shape is not cached yet."""
    wanted = set()
    for key in keys:
        gtfs_route_id = index.get(key, {}).get("gtfs_route_id")
        if gtfs_route_id is not None and _shapes_cache.age(int(gtfs_route_id)) is None:
            wanted.add(int(gtfs_route_id))
    return sorted(wanted)


def shape_warm_loop() -> None:
    """Fetch missing route shapes slowly in the background, so off-route checks have them."""
    while True:
        time.sleep(SHAPE_WARM_EVERY_S)
        try:
            index = reference_routes()
            for gtfs_route_id in shape_warm_targets(set(_active_routes), index)[
                :SHAPE_WARM_PER_CYCLE
            ]:
                cached_shape(gtfs_route_id)
                time.sleep(SHAPE_WARM_GAP_S)
        except Exception as exc:  # never stop the warmer; the next cycle retries
            print(f"shape warmer: {exc}", file=sys.stderr)


def unusual_list(rows: list[dict], now: datetime | None = None) -> list[dict]:
    """Bunched buses, long stops and off-route buses from these rows. Off-route uses cached shapes only."""
    try:
        index = reference_routes()
    except UpstreamError:
        index = {}  # route lengths unknown: the last-stop and off-route checks are skipped
    names: dict = {}
    for (line_ref, _operator_ref), route in index.items():
        names.setdefault(
            line_ref, route.get("line")
        )  # line number for display; operators can share one
    now = now or datetime.now(UTC)
    found = (
        bunched_buses(rows)
        + long_stops(rows, lambda row: path_length_of_route(row, index))
        + off_route_buses(rows, now, lambda row: path_of_route(row, index))
    )
    for entry in found:
        entry["line"] = clean_line(names.get(entry["line_ref"])) or clean_line(entry["line_ref"])
    return found


def cached_unusual() -> list[dict]:
    return delay_state()["unusual"]


_last_good: dict = {}


def ping_stats(buses: list[dict], at: datetime) -> tuple[str | None, float | None]:
    """(newest report time, median report age in seconds) as of `at`.

    The median is the age a rider actually sees; fetched_at alone hides how far
    behind the feed itself is."""
    stamps = sorted(ts for ts in (_ts(b.get("at")) for b in buses) if ts is not None)
    if not stamps:
        return None, None
    mid = len(stamps) // 2
    median = (
        stamps[mid] if len(stamps) % 2 else stamps[mid - 1] + (stamps[mid] - stamps[mid - 1]) / 2
    )
    return (
        stamps[-1].isoformat(timespec="seconds"),
        round(max(0.0, (at - median).total_seconds()), 1),
    )


def annotate_positions(payload: dict, cache_age_s: float) -> dict:
    """The served answer: the cached payload plus honest freshness fields.

    Additive only. `stale` means served past POSITIONS_TTL (while a refresh runs or
    upstream is down), `cache_age_s` says by how much, and the ping ages are aged by
    the same amount so they describe the moment of serving, not of fetching."""
    median = payload.get("median_ping_age_s")
    return {
        **payload,
        "stale": cache_age_s >= POSITIONS_TTL,
        "cache_age_s": round(cache_age_s, 1),
        "newest_ping_at": payload.get("newest_ping_at"),
        # Alias: clients built against the shorter name keep working.
        "newest_ping": payload.get("newest_ping_at"),
        "median_ping_age_s": None if median is None else round(median + cache_age_s, 1),
    }


_positions_lock = threading.Lock()
_positions_refreshing = False
_positions_retry_after = 0.0


def _refresh_positions_background() -> None:
    """One background refresh at a time; after a failure, a short pause before the
    next request may start another, so a down upstream is not hammered."""
    global _positions_refreshing, _positions_retry_after
    with _positions_lock:
        if _positions_refreshing or time.monotonic() < _positions_retry_after:
            return
        _positions_refreshing = True

    def refresh() -> None:
        global _positions_refreshing, _positions_retry_after
        try:
            cached_positions()
        except Exception as exc:  # the stale answer keeps being served meanwhile
            print(f"positions refresh failed: {exc}", file=sys.stderr)
            with _positions_lock:
                _positions_retry_after = time.monotonic() + POSITIONS_TTL
        finally:
            with _positions_lock:
                _positions_refreshing = False

    threading.Thread(target=refresh, daemon=True).start()


def positions_or_last_good() -> dict:
    """Live positions, stale-while-revalidate.

    A fresh cached answer is served as is. Past POSITIONS_TTL the last answer is
    served at once, marked stale with its age, while one background refresh runs —
    a request never queues behind a slow upstream fetch. Only a cold start (nothing
    cached at all) waits, under the positions deadline."""
    entry = _positions_cache.peek_stale("all")
    if entry is not None:
        payload, age = entry
        if age >= POSITIONS_TTL:
            _refresh_positions_background()
        return annotate_positions(payload, age)
    try:
        payload = cached_positions()
    except UpstreamError:
        if not _last_good:
            raise
        fetched = _ts(_last_good["payload"].get("fetched_at"))
        age = (datetime.now(UTC) - fetched).total_seconds() if fetched else POSITIONS_TTL
        return annotate_positions(_last_good["payload"], max(age, POSITIONS_TTL))
    return annotate_positions(payload, _positions_cache.age("all") or 0)


def fetch_position_rows(now: datetime) -> tuple[list[dict], int, bool]:
    """Position rows, the window used in minutes, and whether the row cap cut it.

    One newest-first page of the last WINDOW minutes, sized for the feed's
    ingestion lag (see WINDOW), not the reporting interval. The window
    widens step by step only when the answer is both sparse and stale --
    a quiet night or a stopped feed -- so last-known positions show
    instead of an empty map, labelled with the window actually used. A
    sparse but fresh window is not widened: that filled a lagging feed's
    answer with minutes-old ghosts and dragged the median age up, and
    active_buses drops the quiet ones anyway. The whole fetch shares one
    deadline and never retries: past it, the stale answer the caller
    already has is worth more than a fresher one arriving late."""
    deadline = time.monotonic() + POSITIONS_DEADLINE_S
    rows: list[dict] = []
    window = WINDOW
    for window in (WINDOW, *WIDE_WINDOWS):
        remaining = deadline - time.monotonic()
        if rows and remaining <= 0:
            break
        rows = stride_get(
            "siri_vehicle_locations/list",
            {
                "recorded_at_time_from": (now - window).isoformat(timespec="seconds"),
                "recorded_at_time_to": now.isoformat(timespec="seconds"),
                "order_by": "recorded_at_time desc",
                "limit": ROW_CAP,
            },
            attempts=1,
            timeout=max(1.0, remaining),
        )
        newest = max(
            (ts for ts in (_ts(r.get("recorded_at_time")) for r in rows) if ts is not None),
            default=None,
        )
        if len(rows) >= MIN_HEALTHY_ROWS:
            break
        if newest is not None and now - newest <= FEED_BEHIND_NEWEST:
            break  # sparse but fresh: the honest answer, not ghosts
    return rows, int(window.total_seconds() // 60), len(rows) >= ROW_CAP


FEED_STATE_LOCK = threading.Lock()


class FeedWatch:
    """Tracks whether the live feed is healthy. Reports "stopped" once it has been unhealthy for
    `after`, and "recovered" once when it is healthy again. A short blip reports nothing."""

    def __init__(self, after: timedelta):
        self.after = after
        self.bad_since: datetime | None = None
        self.stopped = False

    def note(self, healthy: bool, now: datetime) -> str | None:
        if healthy:
            self.bad_since = None
            if self.stopped:
                self.stopped = False
                return "recovered"
            return None
        if self.bad_since is None:
            self.bad_since = now
        if not self.stopped and now - self.bad_since >= self.after:
            self.stopped = True
            return "stopped"
        return None


_feed = FeedWatch(FEED_ALERT_AFTER)


def post_alert(event: str, since: datetime | None) -> None:
    """POST the event to ALERT_WEBHOOK_URL if one is set. The body holds no visitor data."""
    if not ALERT_WEBHOOK_URL:
        return
    body = json.dumps(
        {
            "event": f"feed_{event}",
            "since": since.isoformat(timespec="seconds") if since else None,
            "at": datetime.now(UTC).isoformat(timespec="seconds"),
            "service": "bus-map",
        }
    ).encode()
    req = urllib.request.Request(
        ALERT_WEBHOOK_URL, data=body, headers={"Content-Type": "application/json"}, method="POST"
    )
    try:
        urllib.request.urlopen(req, timeout=5, context=_TLS).close()
    except (urllib.error.URLError, OSError, ValueError) as exc:
        print(f"alert webhook failed: {exc}", file=sys.stderr)


def note_feed(healthy: bool) -> None:
    with FEED_STATE_LOCK:
        event = _feed.note(healthy, datetime.now(UTC))
        since = _feed.bad_since
    if event:
        print(
            f"ALERT feed {event}"
            + (f" (unhealthy since {since.isoformat(timespec='seconds')})" if since else ""),
            file=sys.stderr,
        )
        threading.Thread(target=post_alert, args=(event, since), daemon=True).start()


def positions_age_s() -> float | None:
    """Age of the served positions answer, or None before the first load."""
    entry = _positions_cache.peek_stale("all")
    if entry is not None:
        return entry[1]
    payload = _last_good.get("payload") or {}
    fetched = _ts(payload.get("fetched_at"))
    return (datetime.now(UTC) - fetched).total_seconds() if fetched else None


def background_loop() -> None:
    """Keep positions, delays and reference data warm off the request path.

    Positions refresh proactively past POSITIONS_TTL, so a request serves
    the last good answer and never queues behind the upstream fetch; the
    delays scan refreshes before its cache expires; route names and stops
    warm at startup so the first search or map load does not pay for the
    full download. This replaces the old feed-watch fetch, which called
    the upstream every minute without warming anything: feed health is
    noted by each positions load itself (see cached_positions), and a
    failed refresh backs off instead of hammering a down upstream."""
    run_background("routes", reference_routes)
    run_background("stops", reference_stops)
    _refresh_delays_background()
    last_failure = 0.0
    last_delays_warm = 0.0
    while True:
        try:
            age = positions_age_s()
            if (age is None or age > POSITIONS_TTL) and time.monotonic() - last_failure > 30:
                cached_positions()
        except Exception as exc:  # the loop must outlive any one failure
            last_failure = time.monotonic()
            print(f"positions refresh failed: {exc}", file=sys.stderr)
            note_feed(False)
        delays_age = _delays_cache.age("state")
        if (delays_age is None or delays_age > DELAYS_TTL - 30) and (
            time.monotonic() - last_delays_warm > 60
        ):
            last_delays_warm = time.monotonic()
            _refresh_delays_background()  # self-guards: one at a time, pause after failure
        time.sleep(5)


def cached_positions() -> dict:
    """The positions payload, from cache or one bounded upstream fetch.

    The loader only waits on the positions fetch itself. Route names and the
    "left late" list are peeked (last known, refreshed in the background), so a
    slow timetable or 30-minute delay fetch can no longer hold every bus hostage;
    `delays_age_s` says how old the late list behind delay_min is."""

    def load() -> dict:
        rows, window_min, truncated = fetch_position_rows(datetime.now(UTC))
        fetched = datetime.now(UTC)  # when the rows actually arrived, not load start
        index, names_ok = peek_routes()
        buses, quiet_dropped = active_buses(build_buses(rows, index), fetched)
        delays, delays_age = peek_delays()
        if delays_age is not None and delays_age > 2 * DELAYS_TTL:
            # Frozen late flags are worse than the single-ping check: a
            # list this old no longer describes these buses. Its age is
            # still reported below, and peek_delays already started the
            # background refresh that replaces it.
            delays = {}
        # A fresh late list is authoritative: no hit means not late, clearing the
        # single-ping check. A stale or missing list cannot clear anything, so the
        # single-ping check from build_buses stands until the refresh lands.
        delays_fresh = delays_age is not None and delays_age < DELAYS_TTL
        for bus in buses:
            hit = delays.get(bus["id"])
            if hit:
                bus["delay_min"] = hit["late_min"]
                bus["delay_note"] = hit["description"]
            elif delays_fresh:
                bus["delay_min"] = 0
                bus["delay_note"] = ""
            else:
                bus.setdefault("delay_note", "")
        newest_ping_at, median_ping_age_s = ping_stats(buses, fetched)
        newest = _ts(newest_ping_at)
        note_feed(newest is not None and fetched - newest <= FEED_BEHIND_NEWEST)
        return {
            "fetched_at": fetched.isoformat(timespec="seconds"),
            "count": len(buses),
            "late": sum(1 for b in buses if b["delay_min"] >= DELAY_WARNING_MIN),
            "names_available": names_ok,
            "window_min": window_min,
            "truncated": truncated,
            "quiet_dropped": quiet_dropped,
            "newest_ping_at": newest_ping_at,
            "newest_ping": newest_ping_at,
            "median_ping_age_s": median_ping_age_s,
            "delays_age_s": None if delays_age is None else round(delays_age, 1),
            "buses": buses,
        }

    payload = _positions_cache.get("all", load)
    _last_good["payload"] = payload
    return payload


def cached_shape(gtfs_route_id, line_ref=None) -> dict | None:
    """One route variant's stops plus street geometry.

    The cached value is the ride-stop shape (stops in order); street
    geometry is sliced from the GTFS shapes store by line_ref on every
    read, so a store that appears or is rebuilt is picked up without
    waiting for the shape cache. Missing street geometry comes back
    labelled "missing" with an empty path, never stop-to-stop."""
    def load() -> dict | None:
        rides = stride_get(
            "gtfs_rides/list",
            {"gtfs_route_id": int(gtfs_route_id), "order_by": "start_time asc", "limit": 1},
        )
        if not rides:
            return None
        ride_id = rides[0].get("id")
        ride_stops = stride_get(
            "gtfs_ride_stops/list",
            {"gtfs_ride_ids": ride_id, "order_by": "stop_sequence asc", "limit": 1000},
        )
        return shape_from_ride_stops(ride_id, ride_stops)

    return enrich_shape(_shapes_cache.get(int(gtfs_route_id), load), line_ref)


def _stop_point(row: dict) -> list | None:
    lat, lon = _num(row.get("gtfs_stop__lat")), _num(row.get("gtfs_stop__lon"))
    return None if lat is None or lon is None else [round(lon, 6), round(lat, 6)]


TRIP_SEARCH_RADIUS_M = 500
TRIP_CANDIDATE_CAP = 10  # per end, exact stop included, nearest first;
# 10 because at a dense junction the useful boarding stop can be the
# 9th nearest (Ben Gurion/Shlomo Hamelech for the Ibn Gvirol pair)
TRIP_NEARBY_NOTE = (
    "Nearby stops within 500 m of each end are included; "
    "walk times are estimates."
)


def candidate_stops(
    stops: list[dict], exact_id: int,
    radius_m: float = TRIP_SEARCH_RADIUS_M, cap: int = TRIP_CANDIDATE_CAP,
) -> list[dict]:
    """The exact stop plus its nearest neighbours within radius_m.

    A picked stop is often a drop-off-only record or the wrong side of
    the street, while the boarding stop is a minute's walk away; the
    planner searches the neighbours too and labels the walk. When the
    exact stop is not in the reference index there are no coordinates
    to expand from, so the exact stop alone is returned."""
    exact = next((s for s in stops if s.get("id") == exact_id), None)
    if exact is None or exact.get("lat") is None or exact.get("lon") is None:
        return [{"id": exact_id, "name": "", "distance_m": 0,
                 "walk": {"metres": 0, "minutes": 0, "estimate": True}}]
    found = nearby_stops(stops, exact["lat"], exact["lon"], radius_m,
                         limit=max(cap * 4, cap))
    deduped, seen = [], set()
    for stop in found:
        if stop.get("id") in seen:
            continue
        seen.add(stop.get("id"))
        deduped.append(stop)
    # The exact stop always leads (walk 0), even if a neighbour shares
    # its coordinates; the rest stay nearest-first.
    deduped.sort(key=lambda s: (s.get("id") != exact_id, s.get("distance_m", 0)))
    return deduped[:cap]


def _walk_leg(exact_id, stop_id, candidates: list[dict] | None, *, to_exact: bool) -> dict:
    """Estimated walk between the picked stop and the stop actually used."""
    cand = next((c for c in candidates or [] if c.get("id") == stop_id), None)
    walk = (cand or {}).get("walk") or {}
    metres = walk.get("metres", 0) if stop_id != exact_id else 0
    minutes = walk.get("minutes", 0) if stop_id != exact_id else 0
    return {
        "metres": metres,
        "minutes": minutes,
        "estimate": True,
        "from_stop_id": stop_id if to_exact else exact_id,
        "to_stop_id": exact_id if to_exact else stop_id,
    }


def _annotate_trip(trip: dict, walk_from: dict, walk_to: dict) -> dict:
    trip["walk_from"] = walk_from
    trip["walk_to"] = walk_to
    trip["total_minutes"] = walk_from["minutes"] + trip["minutes"] + walk_to["minutes"]
    trip["expanded"] = bool(walk_from["minutes"] or walk_to["minutes"])
    return trip


def _final_arrival(trip: dict) -> datetime:
    arrive = _ts(trip.get("arrive")) or datetime.max.replace(tzinfo=UTC)
    return arrive + timedelta(minutes=(trip.get("walk_to") or {}).get("minutes", 0))


def _trip_rank(trip: dict) -> tuple:
    """Arrival at the picked destination (final walk included), then total."""
    return (_final_arrival(trip), trip.get("total_minutes", trip.get("minutes", 0)),
            _ts(trip.get("depart")) or datetime.max.replace(tzinfo=UTC))


def filter_absurd_detours(
    trips: list[dict], connections: list[dict], straight_m: float | None,
    trip_limit: int = 20, connection_limit: int = 15,
) -> tuple[list[dict], list[dict]]:
    """Drop wild detours when a sensible option exists.

    A ride that loops via the far side of the city can technically
    connect two nearby stops; shown beside a sensible ride it reads as
    the planner being broken. It is only dropped when another option
    is both within a generous straight-line budget and much shorter;
    if everything is slow (late night), everything stays."""
    items = trips + connections
    if not items or not straight_m:
        return trips[:trip_limit], connections[:connection_limit]
    totals = [t.get("total_minutes", t.get("minutes", 0)) for t in items]
    budget = max(60.0, straight_m / 1000 * 20 + 30)
    best = min(totals)
    if best > budget:
        return trips[:trip_limit], connections[:connection_limit]
    ceiling = min(budget, max(1.8 * best, best + 20))
    keep = lambda t: t.get("total_minutes", t.get("minutes", 0)) <= ceiling
    return ([t for t in trips if keep(t)][:trip_limit],
            [c for c in connections if keep(c)][:connection_limit])


def plan_direct_trips(
    origin_rows: list[dict], dest_rows: list[dict], now: datetime, limit: int = 20,
    store=None, origin_candidates: list[dict] | None = None,
    dest_candidates: list[dict] | None = None,
    from_id: int | None = None, to_id: int | None = None,
) -> list[dict]:
    """Rides that call at an origin candidate and later at a destination one.

    origin_rows and dest_rows are ride-stop visits (gtfs_ride_stops) for
    every candidate stop at each end. A ride counts only if it reaches a
    destination candidate after the origin candidate, and only if the
    walk to the boarding stop can still be made. Each trip carries its
    walk legs; ordering is by arrival at the picked destination."""
    dest_by_ride: dict = {}
    for d in dest_rows:
        dest_by_ride.setdefault(d.get("gtfs_ride_id"), []).append(d)

    def walk_from(o):
        return _walk_leg(from_id, o.get("gtfs_stop_id"), origin_candidates,
                         to_exact=False)

    # Nearest boarding stop first, so when one ride calls at two origin
    # candidates the shorter walk wins the dedupe below.
    ordered = sorted(
        origin_rows,
        key=lambda o: (walk_from(o)["minutes"],
                       _ts(o.get("departure_time") or o.get("arrival_time"))
                       or datetime.max.replace(tzinfo=UTC)),
    )
    trips, seen = [], set()
    for o in ordered:
        depart = _ts(o.get("departure_time") or o.get("arrival_time"))
        wf = walk_from(o)
        if depart is None or depart < now + timedelta(minutes=wf["minutes"]):
            continue
        o_seq = _num(o.get("stop_sequence")) or 0
        # Best alighting candidate for this ride: earliest arrival at
        # the picked destination, final walk included.
        best = None
        for d in dest_by_ride.get(o.get("gtfs_ride_id"), []):
            if (_num(d.get("stop_sequence")) or 0) <= o_seq:
                continue
            arrive = _ts(d.get("arrival_time") or d.get("departure_time"))
            if arrive is None or arrive <= depart:
                continue
            wt = _walk_leg(to_id, d.get("gtfs_stop_id"), dest_candidates,
                           to_exact=True)
            rank = (arrive + timedelta(minutes=wt["minutes"]), wt["minutes"])
            if best is None or rank < best[0]:
                best = (rank, d, arrive, wt)
        if best is None:
            continue
        _rank, d, arrive, wt = best
        key = (str(o.get("gtfs_route__route_short_name") or "").strip(),
               depart.isoformat(), o.get("gtfs_stop_id"))
        # One entry per ride (nearest boarding candidate, per the sort
        # above) and per line+depart+board.
        if key in seen or o.get("gtfs_ride_id") in seen:
            continue
        seen.add(key)
        seen.add(o.get("gtfs_ride_id"))
        trips.append(
            _annotate_trip(
                {
                    "ride_id": o.get("gtfs_ride_id"),
                    "route_id": o.get("gtfs_ride__gtfs_route_id"),
                    "line": str(o.get("gtfs_route__route_short_name") or "").strip(),
                    "operator": str(o.get("gtfs_route__agency_name") or "").strip(),
                    "line_ref": o.get("gtfs_route__line_ref"),
                    "operator_ref": None
                    if o.get("gtfs_route__operator_ref") is None
                    else str(o.get("gtfs_route__operator_ref")),
                    "depart": depart.isoformat(timespec="minutes"),
                    "arrive": arrive.isoformat(timespec="minutes"),
                    "minutes": round((arrive - depart).total_seconds() / 60),
                    "board": {"id": o.get("gtfs_stop_id"),
                              "name": str(o.get("gtfs_stop__name") or "").strip(),
                              "coordinates": _stop_point(o)},
                    "alight": {"id": d.get("gtfs_stop_id"),
                               "name": str(d.get("gtfs_stop__name") or "").strip(),
                               "coordinates": _stop_point(d)},
                    # Street slice between the two stops, or labelled
                    # missing with an empty polyline (never straight).
                    "direction": leg_geometry(
                        o.get("gtfs_route__line_ref"),
                        _stop_point(o), _stop_point(d), store=store),
                }, wf, wt)
        )
    trips.sort(key=_trip_rank)
    return trips[:limit]


_trips_cache = make_cache("trips", TRIPS_TTL)


MIN_TRANSFER = timedelta(minutes=3)  # time to change buses at a stop
MAX_TRANSFER_WAIT = timedelta(minutes=45)
CONNECTION_LIMIT = 15
B_WINDOW = timedelta(hours=5)  # rides arriving at the destination within this many hours
VISIT_LOOKBACK = timedelta(hours=1)
VISIT_LOOKAHEAD = timedelta(hours=12)


def plan_connections(
    a_rides: dict, b_rides: dict, a_id, b_id, now: datetime,
    limit: int = CONNECTION_LIMIT, store=None,
    origin_candidates: list[dict] | None = None,
    dest_candidates: list[dict] | None = None,
    from_id: int | None = None, to_id: int | None = None,
) -> list[dict]:
    """Trips with one change: ride 1 from A to a stop X, then ride 2 from X to B.

    a_id/b_id are a stop id or a set of candidate stop ids (the picked
    stop plus nearby neighbours); from_id/to_id are the picked stops the
    walks are measured from/to. a_rides and b_rides map ride id -> its
    stop visits. A ride that reaches a B candidate by itself after
    boarding is a direct trip, not a connection, so it is skipped."""
    a_ids = {a_id} if isinstance(a_id, int) else set(a_id)
    b_ids = {b_id} if isinstance(b_id, int) else set(b_id)
    exact_from = from_id if from_id is not None else (a_id if isinstance(a_id, int) else None)
    exact_to = to_id if to_id is not None else (b_id if isinstance(b_id, int) else None)

    def walk_from(stop_id):
        return _walk_leg(exact_from, stop_id, origin_candidates, to_exact=False)

    def walk_to(stop_id):
        return _walk_leg(exact_to, stop_id, dest_candidates, to_exact=True)

    # Index second-ride candidates by boarding stop. A ride may call at
    # several B candidates; each is an alighting option with its walk.
    boardable: dict = {}
    for ride, visits in b_rides.items():
        b_visits = [v for v in visits if v.get("gtfs_stop_id") in b_ids]
        if not b_visits:
            continue
        for v in visits:
            if v.get("gtfs_stop_id") in b_ids:
                continue
            seq = _num(v.get("stop_sequence")) or 0
            dep = _ts(v.get("departure_time") or v.get("arrival_time"))
            if dep is None:
                continue
            for b_visit in b_visits:
                if seq >= (_num(b_visit.get("stop_sequence")) or 0):
                    continue
                arrive = _ts(b_visit.get("arrival_time")
                             or b_visit.get("departure_time"))
                if arrive is None or arrive <= dep:
                    continue
                wt = walk_to(b_visit.get("gtfs_stop_id"))
                boardable.setdefault(v.get("gtfs_stop_id"), []).append(
                    (arrive + timedelta(minutes=wt["minutes"]), dep, ride, v,
                     b_visit, arrive, wt))
    for options in boardable.values():
        options.sort(key=lambda o: (o[0], o[1]))

    found, seen = [], set()
    for ride, visits in a_rides.items():
        # Every origin candidate this ride calls at, nearest walk first.
        starts = [v for v in visits if v.get("gtfs_stop_id") in a_ids]
        starts.sort(key=lambda v: walk_from(v.get("gtfs_stop_id"))["minutes"])
        for a_visit in starts:
            a_seq = _num(a_visit.get("stop_sequence")) or 0
            depart = _ts(a_visit.get("departure_time")
                         or a_visit.get("arrival_time"))
            wf = walk_from(a_visit.get("gtfs_stop_id"))
            if depart is None or depart < now + timedelta(minutes=wf["minutes"]):
                continue
            if any(v.get("gtfs_stop_id") in b_ids
                   and (_num(v.get("stop_sequence")) or 0) > a_seq
                   for v in visits):
                continue  # direct from this boarding stop
            for v in visits:
                if (_num(v.get("stop_sequence")) or 0) <= a_seq:
                    continue
                change_at = _ts(v.get("arrival_time") or v.get("departure_time"))
                x = v.get("gtfs_stop_id")
                if change_at is None or x is None or x in b_ids or x in a_ids:
                    continue
                for _final, dep2, ride2, boarding, b_visit, arrive, wt in boardable.get(x, []):
                    if ride2 == ride:
                        continue
                    wait = dep2 - change_at
                    if not MIN_TRANSFER <= wait <= MAX_TRANSFER_WAIT:
                        continue
                    key = (ride, ride2, x)
                    if key in seen:
                        break
                    seen.add(key)
                    legs = [
                        _leg(visits, a_seq, _num(v.get("stop_sequence")) or 0,
                             a_visit, v, store=store),
                        _leg(b_rides[ride2],
                             _num(boarding.get("stop_sequence")) or 0,
                             _num(b_visit.get("stop_sequence")) or 0,
                             boarding, b_visit, store=store),
                    ]
                    found.append(_annotate_trip({
                        "change_stop": {
                            "id": x,
                            "name": str(v.get("gtfs_stop__name") or "").strip(),
                            "city": str(v.get("gtfs_stop__city") or "").strip(),
                        },
                        "legs": legs,
                        "board": legs[0]["board"],
                        "alight": legs[1]["alight"],
                        "depart": depart.isoformat(timespec="minutes"),
                        "arrive": arrive.isoformat(timespec="minutes"),
                        "minutes": round((arrive - depart).total_seconds() / 60),
                        "changes": 1,
                    }, wf, wt))
                    break
    # Dedupe same first line + depart + board, keeping the best rank.
    found.sort(key=_trip_rank)
    deduped, seen_keys = [], set()
    for c in found:
        leg = c["legs"][0] if c.get("legs") else {}
        key = (leg.get("line"), c.get("depart"),
               (c.get("board") or {}).get("id"),
               (c.get("change_stop") or {}).get("id"),
               c["legs"][1].get("line") if len(c.get("legs", [])) > 1 else None)
        if key in seen_keys:
            continue
        seen_keys.add(key)
        deduped.append(c)
    return deduped[:limit]

def _leg(visits, from_seq, to_seq, board, alight, store=None) -> dict:
    head = board
    return {
        "line": str(head.get("gtfs_route__route_short_name") or "").strip(),
        "operator": str(head.get("gtfs_route__agency_name") or "").strip(),
        "line_ref": head.get("gtfs_route__line_ref"),
        "operator_ref": None
        if head.get("gtfs_route__operator_ref") is None
        else str(head.get("gtfs_route__operator_ref")),
        "route_id": head.get("gtfs_ride__gtfs_route_id"),
        "board": {
            "id": board.get("gtfs_stop_id"),
            "name": str(board.get("gtfs_stop__name") or "").strip(),
            "coordinates": _stop_point(board),
        },
        "alight": {
            "id": alight.get("gtfs_stop_id"),
            "name": str(alight.get("gtfs_stop__name") or "").strip(),
            "coordinates": _stop_point(alight),
        },
        "direction": leg_geometry(
            head.get("gtfs_route__line_ref"),
            _stop_point(board), _stop_point(alight), store=store),
        "depart": (
            _ts(board.get("departure_time") or board.get("arrival_time")) or datetime.now(UTC)
        ).isoformat(timespec="minutes"),
        "arrive": (
            _ts(alight.get("arrival_time") or alight.get("departure_time")) or datetime.now(UTC)
        ).isoformat(timespec="minutes"),
    }


def _group_by_ride(rows: list[dict]) -> dict:
    rides: dict = {}
    for r in rows:
        rides.setdefault(r.get("gtfs_ride_id"), []).append(r)
    for visits in rides.values():
        visits.sort(key=lambda v: _num(v.get("stop_sequence")) or 0)
    return rides


_stop_visits_cache = make_cache("stop_visits", TRIPS_TTL)


def stop_visits(stop_id: int, window: timedelta, now: datetime) -> list[dict]:
    """Rides calling at one stop in the next `window`, fetched once per TRIPS_TTL.

    Trips that share an end (two racers to one destination, say) reuse this answer
    instead of each asking upstream for the same stop."""
    day = local_today(now)

    def load() -> list[dict]:
        return stride_list_all(
            "gtfs_ride_stops/list",
            {
                "gtfs_stop_ids": stop_id,
                "arrival_time_from": now.isoformat(timespec="seconds"),
                "arrival_time_to": (now + window).isoformat(timespec="seconds"),
                "gtfs_stop__date_from": day,
                "gtfs_stop__date_to": day,
            },
        )

    return _stop_visits_cache.get((stop_id, int(window.total_seconds()), day), load)


def _candidate_visits(candidates: list[dict], window: timedelta,
                      now: datetime, exact_id: int) -> list[dict]:
    """Visits for every candidate stop in one upstream call.

    Stride accepts a comma list for gtfs_stop_ids (verified live: both
    stops' rows come back), so expanding to ten stops costs one call
    per end, not ten. The answer is cached per candidate set. If that
    call fails, fall back to the exact stop alone: a degraded nearby
    search beats no answer at all."""
    if len(candidates) == 1:
        return stop_visits(exact_id, window, now)
    day = local_today(now)
    ids = tuple(sorted(c["id"] for c in candidates))

    def load() -> list[dict]:
        return stride_list_all(
            "gtfs_ride_stops/list",
            {
                "gtfs_stop_ids": ",".join(map(str, ids)),
                "arrival_time_from": now.isoformat(timespec="seconds"),
                "arrival_time_to": (now + window).isoformat(timespec="seconds"),
                "gtfs_stop__date_from": day,
                "gtfs_stop__date_to": day,
            },
        )

    try:
        return _stop_visits_cache.get(
            ("candidates", ids, int(window.total_seconds()), day), load)
    except Exception:
        return stop_visits(exact_id, window, now)


def _ride_ids_by_time(rows: list[dict], cap: int) -> list:
    """Ride ids soonest first (earliest call at any candidate), capped.

    With nearby expansion a dense end can name more rides than the cap;
    keeping the soonest is what a rider leaving now can actually use."""
    earliest: dict = {}
    for r in rows:
        rid = r.get("gtfs_ride_id")
        if rid is None:
            continue
        when = _ts(r.get("departure_time") or r.get("arrival_time"))
        if when is not None and (rid not in earliest or when < earliest[rid]):
            earliest[rid] = when
    ordered = sorted(earliest, key=lambda rid: (earliest[rid], str(rid)))
    return ordered[:cap]


def trips_payload(from_id: int, to_id: int) -> dict:
    def load() -> dict:
        now = datetime.now(UTC)
        # Expand both ends to nearby stops. If the reference index is
        # unavailable the planner still answers for the exact stops.
        try:
            stops = reference_stops()
        except Exception:
            stops = []
        origin_candidates = candidate_stops(stops, from_id)
        dest_candidates = candidate_stops(stops, to_id)
        origin_ids = {c["id"] for c in origin_candidates}
        dest_ids = {c["id"] for c in dest_candidates}
        expanded = len(origin_candidates) > 1 or len(dest_candidates) > 1

        origin = _candidate_visits(origin_candidates, TRIP_WINDOW, now, from_id)
        arriving = _candidate_visits(dest_candidates, B_WINDOW, now, to_id)
        # Soonest rides only: with ten candidate stops per end the
        # uncapped set makes the visits fetch time out upstream, and a
        # rider leaving now cannot use the 401st soonest ride anyway.
        a_ids = _ride_ids_by_time(origin, 400)
        b_ids = _ride_ids_by_time(arriving, 400)
        all_ids = sorted(set(a_ids) | set(b_ids), key=str)
        chunks = [all_ids[i : i + TRIP_CHUNK] for i in range(0, len(all_ids), TRIP_CHUNK)]
        visits: list[dict] = []
        if chunks:
            with ThreadPoolExecutor(max_workers=6) as pool:
                for rows in pool.map(
                    lambda chunk: stride_list_all(
                        "gtfs_ride_stops/list",
                        {
                            "gtfs_ride_ids": ",".join(map(str, chunk)),
                            "arrival_time_from": (now - VISIT_LOOKBACK).isoformat(
                                timespec="seconds"
                            ),
                            "arrival_time_to": (now + VISIT_LOOKAHEAD).isoformat(
                                timespec="seconds"
                            ),
                        },
                    ),
                    chunks,
                ):
                    visits.extend(rows)
        by_ride = _group_by_ride(visits)
        a_rides = {rid: by_ride[rid] for rid in a_ids if rid in by_ride}
        b_rides = {rid: by_ride[rid] for rid in b_ids if rid in by_ride}

        direct_origin = [
            v for rid, vs in a_rides.items() for v in vs
            if v.get("gtfs_stop_id") in origin_ids
        ]
        direct_dest = [
            v for rid, vs in a_rides.items() for v in vs
            if v.get("gtfs_stop_id") in dest_ids
        ]
        # Plan a few extra, then drop absurd detours across both lists.
        trips = plan_direct_trips(
            direct_origin, direct_dest, now, limit=40,
            origin_candidates=origin_candidates,
            dest_candidates=dest_candidates, from_id=from_id, to_id=to_id)
        connections = plan_connections(
            a_rides, b_rides, origin_ids, dest_ids, now, limit=30,
            origin_candidates=origin_candidates,
            dest_candidates=dest_candidates, from_id=from_id, to_id=to_id)
        exact_from = next((c for c in origin_candidates
                           if c["id"] == from_id), None)
        exact_to = next((c for c in dest_candidates if c["id"] == to_id), None)
        straight_m = None
        if exact_from and exact_to and "lat" in exact_from and "lat" in exact_to:
            straight_m = _metres(exact_from["lat"], exact_from["lon"],
                                 exact_to["lat"], exact_to["lon"])
        trips, connections = filter_absurd_detours(trips, connections, straight_m)
        return {
            "trips": trips,
            "connections": connections,
            "searched_rides": len(a_ids) + len(b_ids),
            "expanded": expanded,
            "search_radius_m": TRIP_SEARCH_RADIUS_M if expanded else 0,
            "note": TRIP_NEARBY_NOTE if expanded else (
                "Exact stops only: a picked stop is not in the stop index, "
                "so nearby stops could not be searched."),
            "nearby_from": [
                {"id": c["id"], "name": c.get("name", ""),
                 "distance_m": c.get("distance_m", 0), "walk": c.get("walk")}
                for c in origin_candidates
            ],
            "nearby_to": [
                {"id": c["id"], "name": c.get("name", ""),
                 "distance_m": c.get("distance_m", 0), "walk": c.get("walk")}
                for c in dest_candidates
            ],
        }

    # Versioned key: answers cached before nearby expansion must not
    # be served as if nearby stops had been searched.
    return _trips_cache.get((from_id, to_id, local_today(), "nearby500"), load)


# ---------------------------------------------------------------------------
# Race: two trips side by side, who arrives first by the timetable
# ---------------------------------------------------------------------------

RACE_NOTE = (
    "Scheduled timetable times. Live delays are not included, "
    "so the real race may end differently."
)


def best_option(result: dict, now: datetime) -> dict | None:
    """A racer's best way to go from a trips_payload() answer, or None.

    Earliest arrival at the picked destination first (final walk from a
    nearby alighting stop included), then the shorter trip, then fewer
    changes. Departures already gone, or no longer reachable after the
    walk to a nearby boarding stop, are skipped."""
    base = now.replace(second=0, microsecond=0)
    candidates = [("direct", t, [t]) for t in result.get("trips", [])]
    candidates += [("transfer", c, c.get("legs", [])) for c in result.get("connections", [])]
    best = None
    for kind, trip, legs in candidates:
        depart, arrive = _ts(trip.get("depart")), _ts(trip.get("arrive"))
        walk_from = (trip.get("walk_from") or {}).get("minutes", 0)
        if depart is None or arrive is None or depart - timedelta(minutes=walk_from) < base:
            continue
        rank = (_final_arrival(trip),
                trip.get("total_minutes", round((arrive - depart).total_seconds() / 60)),
                len(legs))
        if best is None or rank < best[0]:
            best = (rank, kind, trip, legs, depart, arrive)
    if best is None:
        return None
    _rank, kind, trip, legs, depart, arrive = best
    minutes = trip.get("total_minutes",
                       round((arrive - depart).total_seconds() / 60))
    journey = round((_final_arrival(trip) - base).total_seconds() / 60)
    change = trip.get("change_stop") or {}
    return {
        "kind": kind,
        "depart": trip["depart"],
        "arrive": trip["arrive"],
        "minutes": minutes,
        "wait_minutes": journey - minutes,
        "journey_minutes": journey,
        "changes": len(legs) - 1,
        "change_stop": change.get("name") or None,
        "lines": [str(leg.get("line") or "") for leg in legs],
        "legs": [
            {
                k: leg.get(k)
                for k in (
                    "line",
                    "operator",
                    "line_ref",
                    "operator_ref",
                    "route_id",
                    "depart",
                    "arrive",
                    "board",
                    "alight",
                    "direction",
                )
            }
            for leg in legs
        ],
    }


def race_payload(entries: list[tuple], now: datetime) -> dict:
    """The race answer for two racers, each (from_id, to_id, trips_payload() answer).

    Pure. A racer with no ride loses to one that has a ride; winner is None when
    neither has one."""
    racers = [
        {"racer": number, "from": from_id, "to": to_id, "option": best_option(result, now)}
        for number, (from_id, to_id, result) in enumerate(entries, start=1)
    ]
    first, second = (r["option"] for r in racers)
    margin = None
    if first and second:
        a, b = _ts(first["arrive"]), _ts(second["arrive"])
        margin = round(abs((a - b).total_seconds()) / 60)
        winner = "tie" if a == b else (1 if a < b else 2)
        reason = "tie" if winner == "tie" else "arrives_first"
    elif first or second:
        winner, reason = (1 if first else 2), "only_option"
    else:
        winner, reason = None, "no_trips"
    return {
        "generated_at": now.isoformat(timespec="seconds"),
        "basis": "scheduled",
        "note": RACE_NOTE + (" Too close to call: a small delay could flip it." if margin is not None and 0 < margin <= 3 else ""),
        "close_call": bool(margin is not None and 0 < margin <= 3),
        "winner": winner,
        "reason": reason,
        "margin_minutes": margin,
        "racers": racers,
    }


# ---- Live race: estimated ETAs from matched buses, honestly labelled ----
#
# A scheduled option only moves when a live bus can be matched to its leg
# (same line/operator, fresh ping, plausible journey start or near the
# boarding stop) AND its delay is actually known: either the delay list is
# fresh (then "not on the late list" really means delay 0), or this bus was
# observed late (delay_min > 0 / a delay note), or it is still approaching
# the boarding stop after its scheduled departure. Otherwise delay is None
# (unknown), the scheduled time is kept, and uncertainty grows. A delay is
# never faked as zero.

RACE_LIVE_MAX_PING_AGE_S = 600  # older than this a ping cannot move an ETA
RACE_PROJECT_TAU_S = 120.0  # decay for projecting a bus forward from its ping
RACE_PROJECT_MAX_M = 1000.0
RACE_HEAD_START_MAX_MIN = 120


def _project_bus(bus: dict, now: datetime) -> dict:
    """Reported position projected forward along its bearing, decayed.

    Projection is labelled (projected=True) and capped; without a bearing
    or speed the reported position stands, labelled as reported."""
    lat, lon = _num(bus.get("lat")), _num(bus.get("lon"))
    at = _ts(bus.get("at"))
    age = None if at is None else max(0.0, (now - at).total_seconds())
    out = {
        "lat": lat,
        "lon": lon,
        "predicted_lat": lat,
        "predicted_lon": lon,
        "projected": False,
        "ping_age_s": None if age is None else round(age),
        "speed_kmh": _num(bus.get("speed")),
    }
    bearing, speed = _num(bus.get("bearing")), _num(bus.get("speed"))
    if None in (lat, lon, age, bearing, speed) or speed <= 0 or age <= 0:
        return out
    effective_s = RACE_PROJECT_TAU_S * (1 - math.exp(-age / RACE_PROJECT_TAU_S))
    metres = min(speed / 3.6 * effective_s, RACE_PROJECT_MAX_M)
    if metres < 10:
        return out
    rad = math.radians(bearing)
    out["predicted_lat"] = round(lat + math.degrees(metres * math.cos(rad) / 6371000), 6)
    out["predicted_lon"] = round(
        lon + math.degrees(metres * math.sin(rad) / (6371000 * max(0.2, math.cos(math.radians(lat))))),
        6,
    )
    out["projected"] = True
    out["projected_m"] = round(metres)
    return out


def _bus_delay_known(bus: dict, delays_age_s) -> float | None:
    """This bus's delay in minutes, or None when it is genuinely unknown."""
    delay = _num(bus.get("delay_min"))
    if delay is not None and delay > 0:
        return delay  # observed late (left-late list or still at its start)
    if bus.get("delay_note"):
        return delay or 0.0
    if delays_age_s is not None and delays_age_s < DELAYS_TTL:
        return delay or 0.0  # fresh late list: absence really means not late
    return None


def _match_leg_bus(leg: dict, buses: list[dict], board_stop: dict | None, now: datetime):
    """Best live bus for one leg, or None. Pure; scoring prefers a plausible
    journey start, proximity to the boarding stop, and a fresh ping."""
    depart = _ts(leg.get("depart"))
    best, best_score = None, None
    for bus in buses:
        if leg.get("line_ref") is not None and bus.get("line_ref") is not None:
            if str(bus["line_ref"]) != str(leg["line_ref"]):
                continue
        elif str(bus.get("line") or "") != str(leg.get("line") or "") or not leg.get("line"):
            continue
        if leg.get("operator_ref") is not None and bus.get("operator_ref"):
            if str(bus["operator_ref"]) != str(leg["operator_ref"]):
                continue
        elif leg.get("operator") and bus.get("operator") and bus["operator"] != leg["operator"]:
            continue
        at = _ts(bus.get("at"))
        if at is None or not (-60 <= (now - at).total_seconds() <= RACE_LIVE_MAX_PING_AGE_S):
            continue
        start = _ts(bus.get("scheduled_start_time"))
        start_gap_min = None
        if start is not None and depart is not None:
            start_gap_min = (depart - start).total_seconds() / 60
            # The ride must have started at or before this boarding (a late
            # start may slip a little past it), not hours before it.
            if start_gap_min < -30 or start_gap_min > 4 * 60:
                continue
        projected = _project_bus(bus, now)
        dist_m = None
        if board_stop and _num(board_stop.get("lat")) is not None and projected["predicted_lat"] is not None:
            dist_m = _metres(
                projected["predicted_lat"], projected["predicted_lon"],
                board_stop["lat"], board_stop["lon"],
            )
        if start is None and (dist_m is None or dist_m > 5000):
            continue  # no journey start and not near the stop: too weak to claim
        score = (
            0 if start is not None else 1,
            abs(start_gap_min) if start_gap_min is not None else 999,
            dist_m if dist_m is not None else 99999,
            projected["ping_age_s"] or 9999,
        )
        if best_score is None or score < best_score:
            best, best_score = (bus, projected, dist_m), score
    return best


# ---- Direction: which way each bus/leg is going on its route ----
#
# Geometry honesty: the polyline is the GTFS shapes.txt street path
# (geometry "gtfs_shape"), sliced between the relevant stops. When no
# street shape is available the geometry is "missing" and the polyline
# is empty — no straight stop-to-stop line is drawn. Arrows sit on the
# street polyline and point along travel; next stops come from the
# trip's stop order.

_COMPASS = ("N", "NE", "E", "SE", "S", "SW", "W", "NW")


def _bearing_between(lat1, lon1, lat2, lon2) -> float:
    """Initial bearing degrees clockwise from north, point 1 -> point 2."""
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dl = math.radians(lon2 - lon1)
    y = math.sin(dl) * math.cos(p2)
    x = math.cos(p1) * math.sin(p2) - math.sin(p1) * math.cos(p2) * math.cos(dl)
    return round((math.degrees(math.atan2(y, x)) + 360) % 360, 1)


def _compass(bearing) -> str | None:
    if bearing is None:
        return None
    return _COMPASS[round(bearing / 45) % 8]


def _arrows_for_path(path: list, max_arrows: int = 12) -> list[dict]:
    """Direction arrows sampled along a [lon, lat] polyline, in travel order."""
    segments = [
        (a, b) for a, b in zip(path, path[1:], strict=False)
        if _metres(a[1], a[0], b[1], b[0]) >= 30
    ]
    if not segments:
        return []
    step = max(1, math.ceil(len(segments) / max_arrows))
    arrows = []
    for a, b in segments[::step][:max_arrows]:
        arrows.append({
            "lon": round((a[0] + b[0]) / 2, 6),
            "lat": round((a[1] + b[1]) / 2, 6),
            "bearing_deg": _bearing_between(a[1], a[0], b[1], b[0]),
        })
    return arrows


def leg_direction(leg: dict, board_stop: dict | None, alight_stop: dict | None,
                  shape: dict | None, projected: dict | None,
                  bus_bearing=None) -> dict:
    """Direction of travel for one leg: street polyline, arrows, next stops.

    With street geometry: the GTFS shape sliced from the bus (or the
    boarding stop when no bus is matched) to the alighting stop. The
    planner direction already sliced for this leg is the fallback when
    the shape itself was not loaded. Without street geometry:
    geometry "missing", an empty polyline, and the next stops still
    named — never a straight line pretending to be the route."""
    shape = enrich_shape(shape, leg.get("line_ref")) if shape else None
    stops = (shape or {}).get("stops") or []
    street = (shape or {}).get("path") or []
    board_id = (leg.get("board") or {}).get("id") or (board_stop or {}).get("id")
    alight_id = (leg.get("alight") or {}).get("id") or (alight_stop or {}).get("id")
    ids = [s.get("id") for s in stops]
    end = ids.index(alight_id) if alight_id in ids else len(stops) - 1
    if projected and projected.get("predicted_lat") is not None:
        here = [projected["predicted_lon"], projected["predicted_lat"]]
        if stops and street:
            # Next stops are those still ahead of the bus along the street.
            bus_along = _project_on_path(street, here[1], here[0])[1]
            ahead = [i for i in range(max(end, 0) + 1)
                     if _project_on_path(street, stops[i]["coordinates"][1],
                                         stops[i]["coordinates"][0])[1]
                     > bus_along + 25]
            next_from = ahead[0] if ahead else max(end, 0)
        elif stops:
            nearest = min(range(len(stops)), key=lambda i: _metres(
                here[1], here[0],
                stops[i]["coordinates"][1], stops[i]["coordinates"][0]))
            next_from = min(nearest + 1, max(end, 0))
        else:
            next_from = 0
    elif board_id in ids:
        here = stops[ids.index(board_id)]["coordinates"]
        next_from = ids.index(board_id) + 1
    elif board_stop and _num(board_stop.get("lat")) is not None:
        here = [board_stop["lon"], board_stop["lat"]]
        next_from = 0
    elif (leg.get("board") or {}).get("coordinates"):
        here = leg["board"]["coordinates"]
        next_from = 0
    elif stops:
        here, next_from = stops[0]["coordinates"], 1
    else:
        here, next_from = None, 0
    alight_point = None
    if 0 <= end < len(stops):
        alight_point = stops[end]["coordinates"]
    elif alight_stop and _num(alight_stop.get("lat")) is not None:
        alight_point = [alight_stop["lon"], alight_stop["lat"]]
    elif (leg.get("alight") or {}).get("coordinates"):
        alight_point = leg["alight"]["coordinates"]

    polyline = None
    if street and here and alight_point:
        # The bus may sit a little off the shape; allow more slack for
        # it than for a stop, and start at its projection on the street.
        polyline = slice_path(street, here, alight_point,
                              max_off_m=250.0 if projected else STREET_SLICE_MAX_OFF_M)
    if polyline is None:
        # The planner already sliced this leg board->alight; that street
        # path is honest even when the shape load failed or the bus
        # sits too far off the shape to slice from.
        planned = leg.get("direction") or {}
        if planned.get("geometry") == GEOMETRY_STREET and \
                len(planned.get("polyline") or []) >= 2:
            polyline = planned["polyline"]
    if polyline is None and street and not projected and here:
        # Boarding stop off the representative shape: the whole street
        # path still shows the route honestly.
        polyline = street
    geometry = GEOMETRY_STREET if polyline else GEOMETRY_MISSING
    if bus_bearing is not None:
        bearing = bus_bearing
    elif polyline and len(polyline) >= 2:
        bearing = _bearing_between(polyline[0][1], polyline[0][0],
                                   polyline[1][1], polyline[1][0])
    elif here and alight_point:
        bearing = _bearing_between(here[1], here[0], alight_point[1], alight_point[0])
    else:
        bearing = None
    next_stops = []
    if stops and here:
        next_stops = [
            {"id": s.get("id"), "name": s.get("name", ""), "city": s.get("city", ""),
             "seq": s.get("seq"), "coordinates": s["coordinates"],
             "distance_m": round(_metres(here[1], here[0],
                                         s["coordinates"][1], s["coordinates"][0]))}
            for s in stops[next_from:end + 1][:5]
        ]
    elif alight_stop and here:
        next_stops = [{"id": alight_stop.get("id"), "name": alight_stop.get("name", ""),
                       "city": alight_stop.get("city", ""), "seq": None,
                       "coordinates": alight_point,
                       "distance_m": round(_metres(here[1], here[0],
                                                   alight_point[1], alight_point[0]))}]
    return {
        "geometry": geometry,
        "geometry_label": GEOMETRY_LABELS[geometry],
        "bearing_deg": bearing,
        "compass": _compass(bearing),
        "polyline": simplify_path(polyline) if polyline else [],
        "arrows": _arrows_for_path(polyline) if polyline else [],
        "next_stops": next_stops,
        "stops_total": len(stops) or None,
    }

def _live_racer(racer: dict, positions: dict, stops_by_id: dict, now: datetime,
                shape_of=None) -> dict:
    option = racer.get("option")
    if not option:
        return {"status": "no_ride", "basis": "scheduled", "eta_arrive": None,
                "delay_min": None, "delay_known": False, "confidence": "low",
                "uncertainty_min": None, "matched_buses": [], "directions": []}
    buses = positions.get("buses") or []
    delays_age = positions.get("delays_age_s")
    legs = option.get("legs") or [option]
    matched, shifts, directions = [], [], []
    any_live, any_unknown, ping_ages = False, False, []
    est_depart = _ts(option["depart"])
    est_arrive = _ts(option["arrive"])
    connection_at_risk = False
    prev_est_arrive = None
    for i, leg in enumerate(legs):
        leg_depart, leg_arrive = _ts(leg.get("depart")), _ts(leg.get("arrive"))
        if leg_depart is None or leg_arrive is None:
            continue
        board_id = (leg.get("board") or {}).get("id") or (racer["from"] if i == 0 else None)
        board_stop = stops_by_id.get(board_id) if board_id else None
        alight_id = (leg.get("alight") or {}).get("id") or (
            racer["to"] if i == len(legs) - 1 else None)
        alight_stop = stops_by_id.get(alight_id) if alight_id else None
        found = _match_leg_bus(leg, buses, board_stop, now)
        shape = None
        if shape_of is not None and leg.get("route_id") is not None:
            try:
                shape = shape_of(leg["route_id"], leg.get("line_ref"))
            except Exception:  # direction is an extra; never fail the race for it
                shape = None
        directions.append({
            "leg": i + 1,
            **leg_direction(
                leg, board_stop, alight_stop, shape,
                found[1] if found else None,
                _num(found[0].get("bearing")) if found else None,
            ),
        })
        shift = None  # minutes this leg moves, None = unknown
        if found:
            bus, projected, dist_m = found
            ping_ages.append(projected["ping_age_s"] or 0)
            delay = _bus_delay_known(bus, delays_age)
            # Still approaching the boarding stop after scheduled departure
            # is a lower bound on lateness, even when delay is unknown.
            approach_shift = None
            speed = projected["speed_kmh"] or 0
            if dist_m is not None and dist_m > 150 and speed >= 5:
                eta_board = now + timedelta(minutes=dist_m / (max(speed, 15) / 3.6) / 60)
                if eta_board > leg_depart:
                    approach_shift = (eta_board - leg_depart).total_seconds() / 60
            known = [v for v in (delay, approach_shift) if v is not None]
            if known:
                shift = max(known)
                any_live = True
            matched.append({
                "leg": i + 1, "bus_id": bus.get("id"), "line": bus.get("line"),
                "ping_age_s": projected["ping_age_s"], "projected": projected["projected"],
                "lat": projected["lat"], "lon": projected["lon"],
                "predicted_lat": projected["predicted_lat"],
                "predicted_lon": projected["predicted_lon"],
                "speed_kmh": projected["speed_kmh"],
                "distance_to_board_m": None if dist_m is None else round(dist_m),
                "delay_min": delay, "delay_known": delay is not None,
                "bearing_deg": _num(bus.get("bearing")),
                "compass": _compass(_num(bus.get("bearing"))),
                "direction_geometry": directions[-1]["geometry"],
            })
        if shift is None:
            any_unknown = True
            shift = 0.0  # scheduled time kept; uncertainty carries the unknown
        shifts.append(shift)
        leg_est_depart = leg_depart + timedelta(minutes=shift)
        if prev_est_arrive is not None and prev_est_arrive + MIN_TRANSFER > leg_est_depart:
            connection_at_risk = True
            # Earliest it could still work, not a promise: ride the second
            # leg's duration from the earliest possible boarding.
            leg_est_depart = prev_est_arrive + MIN_TRANSFER
        leg_est_arrive = leg_est_depart + (leg_arrive - leg_depart)
        if i == 0:
            est_depart = leg_est_depart
        est_arrive = leg_est_arrive
        prev_est_arrive = leg_est_arrive
    delay_known = not any_unknown
    uncertainty = 2.0 + (max(ping_ages) / 120 if ping_ages else 3.0)
    if any_unknown:
        uncertainty += 5.0
    if len(legs) > 1:
        uncertainty += 3.0
    if connection_at_risk:
        uncertainty += 10.0
    if positions.get("stale"):
        uncertainty += 3.0
    uncertainty = round(min(uncertainty, 30.0), 1)
    confidence = (
        "high" if any_live and delay_known and uncertainty <= 4 and not connection_at_risk
        else "medium" if any_live and uncertainty <= 10 and not connection_at_risk
        else "low"
    )
    minutes_to_depart = (est_depart - now).total_seconds() / 60
    status = (
        "finished_estimated" if est_arrive <= now
        else "en_route_estimated" if minutes_to_depart <= 0
        else "leave_now" if minutes_to_depart <= 5
        else "approaching" if minutes_to_depart <= 10 or any(
            (m["distance_to_board_m"] or 10**9) <= 800 for m in matched)
        else "waiting"
    )
    return {
        "status": status,
        "basis": "live_estimated" if any_live and delay_known else
                 "mixed_live_scheduled" if any_live else "scheduled",
        "eta_depart": est_depart.isoformat(timespec="minutes"),
        "eta_arrive": est_arrive.isoformat(timespec="minutes"),
        "eta_earliest": (est_arrive - timedelta(minutes=uncertainty)).isoformat(timespec="minutes"),
        "eta_latest": (est_arrive + timedelta(minutes=uncertainty)).isoformat(timespec="minutes"),
        "delay_min": round(sum(shifts), 1) if delay_known else None,
        "delay_known": delay_known,
        "connection_at_risk": connection_at_risk,
        "confidence": confidence,
        "uncertainty_min": uncertainty,
        "matched_buses": matched,
        "directions": directions,
    }


def enrich_race_live(payload: dict, positions: dict | None, stops_by_id: dict,
                     now: datetime, head_starts=(0, 0), rematch_of=None,
                     shape_of=None) -> dict:
    """Add per-racer live ETAs and a live verdict. Scheduled fields stay as
    they were; everything live lives under racer["live"] and payload["live"]."""
    if positions is None:
        payload["live"] = {"available": False, "basis": "scheduled",
                           "note": "Live positions are unavailable; scheduled times only."}
        for racer in payload["racers"]:
            racer["live"] = {"status": "unavailable", "basis": "scheduled",
                             "eta_arrive": None, "delay_min": None, "delay_known": False,
                             "confidence": "low", "uncertainty_min": None, "matched_buses": [],
                             "directions": []}
        return payload
    for racer in payload["racers"]:
        racer["live"] = _live_racer(racer, positions, stops_by_id, now, shape_of)
    etas = []
    for racer, head in zip(payload["racers"], head_starts, strict=True):
        eta = _ts(racer["live"].get("eta_arrive"))
        etas.append(None if eta is None else eta - timedelta(minutes=head))
    leader = margin = None
    too_close = False
    if etas[0] and etas[1]:
        margin = round(abs((etas[0] - etas[1]).total_seconds()) / 60, 1)
        leader = "tie" if etas[0] == etas[1] else (1 if etas[0] < etas[1] else 2)
        combined = sum(r["live"]["uncertainty_min"] or 0 for r in payload["racers"]) / 2
        too_close = leader != "tie" and margin <= max(3.0, combined)
    elif etas[0] or etas[1]:
        leader = 1 if etas[0] else 2
    unknown = [r["racer"] for r in payload["racers"]
               if r.get("option") and not r["live"]["delay_known"]]
    payload["live"] = {
        "available": True,
        "basis": "live_estimated" if any(r["live"]["basis"] != "scheduled" for r in payload["racers"])
                 else "scheduled",
        "leader": leader,
        "winner": "too_close_to_call" if too_close else leader,
        "too_close_to_call": too_close,
        "margin_minutes": margin,
        "head_start_min": {"1": head_starts[0], "2": head_starts[1]},
        "rematch_of": rematch_of,
        "positions": {
            "fetched_at": positions.get("fetched_at"),
            "stale": bool(positions.get("stale")),
            "cache_age_s": positions.get("cache_age_s"),
            "median_ping_age_s": positions.get("median_ping_age_s"),
            "delays_age_s": positions.get("delays_age_s"),
        },
        "note": (
            "Live estimate from matched bus positions (projected positions are labelled). "
            + (f"Delay unknown for racer {', '.join(map(str, unknown))}: scheduled time kept, "
               "uncertainty widened. " if unknown else "Delays are known for both racers. ")
            + ("Too close to call: the uncertainty ranges overlap." if too_close else "")
        ).strip(),
    }
    return payload


def _known_stop(stops_by_id: dict, stop_id: int) -> dict:
    stop = stops_by_id.get(stop_id) or {}
    return {"id": stop_id, "name": stop.get("name", ""), "city": stop.get("city", "")}


def race_response(pairs: list[tuple[int, int]], live: bool = False,
                  head_starts=(0, 0), rematch_of=None) -> dict:
    """Load both legs (one after the other, so a shared leg or stop is fetched once
    and upstream never sees two searches at once) and judge them.

    With live=True one shared positions load (the same cached snapshot the
    map uses) estimates both racers' ETAs; if positions fail, the scheduled
    answer stands and says so."""
    entries = [(a, b, trips_payload(a, b)) for a, b in pairs]
    now = datetime.now(UTC)
    payload = race_payload(entries, now)
    # Names for a shared link, from the stop list only if it is already loaded.
    loaded = _stops_cache.peek_stale(local_today())
    by_id = {s["id"]: s for s in loaded[0]} if loaded else {}
    for racer in payload["racers"]:
        racer["from_stop"] = _known_stop(by_id, racer["from"])
        racer["to_stop"] = _known_stop(by_id, racer["to"])
    if live:
        try:
            positions = positions_or_last_good()
        except UpstreamError:
            positions = None
        # Route paths for direction arrows/next stops: cached stop
        # shapes (1 h TTL, shared with the map) plus GTFS street
        # geometry by line_ref; missing street geometry is labelled
        # "missing" with no line drawn, inside leg_direction.
        payload = enrich_race_live(payload, positions, by_id, now, head_starts, rematch_of,
                                   shape_of=cached_shape)
    return payload


def delays_payload() -> dict:
    try:
        found = cached_delays()
        unusual = cached_unusual()
    except UpstreamError:
        return {"available": False, "delays": [], "unusual": []}
    return {
        "available": True,
        "delays": sorted(found.values(), key=lambda d: -d["late_min"]),
        "unusual": unusual,  # added after the late list: bunched, long_stop (off_route later)
    }


BOARD_WINDOW = timedelta(minutes=90)
BOARD_LIMIT = 20
_board_cache = make_cache("board", TRIPS_TTL)


def build_stop_board(rows: list[dict], now: datetime, limit: int = BOARD_LIMIT) -> list[dict]:
    """Next departures from one stop: one row per ride, soonest first, duplicates removed."""
    seen, board = set(), []
    for r in rows:
        depart = _ts(r.get("departure_time") or r.get("arrival_time"))
        if depart is None or depart < now:
            continue
        key = (r.get("gtfs_ride__gtfs_route_id"), depart.isoformat(timespec="minutes"))
        if key in seen:
            continue
        seen.add(key)
        board.append(
            {
                "line": str(r.get("gtfs_route__route_short_name") or "").strip(),
                "operator": str(r.get("gtfs_route__agency_name") or "").strip(),
                "line_ref": r.get("gtfs_route__line_ref"),
                "operator_ref": None
                if r.get("gtfs_route__operator_ref") is None
                else str(r.get("gtfs_route__operator_ref")),
                "depart": depart.isoformat(timespec="minutes"),
                "in_min": max(0, round((depart - now).total_seconds() / 60)),
                "to": split_route_name(r.get("gtfs_route__route_long_name"))[1],
            }
        )
    board.sort(key=lambda b: b["depart"])
    return board[:limit]


def stop_board_payload(stop_id: int) -> dict:
    def load() -> dict:
        now = datetime.now(UTC)
        day = local_today(now)
        rows = stride_list_all(
            "gtfs_ride_stops/list",
            {
                "gtfs_stop_ids": stop_id,
                "arrival_time_from": now.isoformat(timespec="seconds"),
                "arrival_time_to": (now + BOARD_WINDOW).isoformat(timespec="seconds"),
                "gtfs_stop__date_from": day,
                "gtfs_stop__date_to": day,
            },
        )
        stop_name = ""
        if rows:
            stop_name = str(rows[0].get("gtfs_stop__name") or "").strip()
        return {
            "stop": {"id": stop_id, "name": stop_name},
            "departures": build_stop_board(rows, now),
            "as_of": now.isoformat(timespec="seconds"),
        }

    return _board_cache.get(("board", stop_id, local_today()), load)


WALK_METRES_PER_MIN = 83.0  # about 5 km/h
WALK_DETOUR = (
    1.3  # straight-line distance times this approximates the street walk; labelled as an estimate
)
NEARBY_MAX_M = 1500


def walk_estimate(metres: float) -> dict:
    """Walking distance and time for a straight-line gap. An estimate, not a street route."""
    street = metres * WALK_DETOUR
    return {
        "metres": round(street),
        "minutes": max(1, round(street / WALK_METRES_PER_MIN)) if street > 0 else 0,
        "estimate": True,
    }


def nearby_stops(
    stops: list[dict], lat: float, lon: float, radius_m: float = 800, limit: int = 8
) -> list[dict]:
    """Stops within radius_m of a point, nearest first, each with a walking estimate."""
    found = []
    for stop in stops:
        d = _metres(lat, lon, stop["lat"], stop["lon"])
        if d <= radius_m:
            found.append({**stop, "distance_m": round(d), "walk": walk_estimate(d)})
    found.sort(key=lambda s: s["distance_m"])
    return found[:limit]


def nearby_payload(lat: float, lon: float, radius_m: float, limit: int) -> dict:
    radius_m = min(max(radius_m, 50), NEARBY_MAX_M)
    return {
        "stops": nearby_stops(reference_stops(), lat, lon, radius_m, limit),
        "radius_m": radius_m,
    }


ROUTE_CHANGES_TTL = 3600
ROUTE_CHANGE_MAX_VARIANTS = 2  # more than this on one line is coverage noise
ROUTE_BASE_MAX_WEEKS = 4  # how many weeks back to look for a comparable timetable
_route_changes_cache = make_cache("route_changes", ROUTE_CHANGES_TTL)


def route_changes(today: list[dict], previous: list[dict]) -> list[dict]:
    """Lines whose set of route variants differs between two days' timetables.

    A variant is identified by its long name (origin and destination stops, direction).
    A variant only in today is 'added'; only in the previous day, 'removed'. Coverage can
    differ between days, so the caller also reports how many rows each day had."""

    def by_line(rows: list[dict]) -> dict:
        lines: dict = {}
        for r in rows:
            short = str(r.get("route_short_name") or "").strip()
            key = (short, r.get("operator_ref"))
            if short.lower() in ("", "nan", "none") or key[1] is None:
                continue
            entry = lines.setdefault(
                key, {"names": set(), "agency": "", "line_ref": r.get("line_ref")}
            )
            origin, dest = split_route_name(str(r.get("route_long_name") or "").strip())
            entry["names"].add(
                (origin, dest)
            )  # the id suffix on the raw name changes between feeds
            entry["agency"] = entry["agency"] or str(r.get("agency_name") or "").strip()
            entry["line_ref"] = entry["line_ref"] or r.get("line_ref")
        return lines

    now, before = by_line(today), by_line(previous)
    out = []
    for key in sorted(set(now) & set(before)):
        added = sorted(now[key]["names"] - before[key]["names"])
        removed = sorted(before[key]["names"] - now[key]["names"])
        # Only small swaps count as a route change. A line whose whole variant list moved is
        # almost always a feed or coverage difference, not a reroute.
        if (
            not added
            and not removed
            or len(added) > ROUTE_CHANGE_MAX_VARIANTS
            or len(removed) > ROUTE_CHANGE_MAX_VARIANTS
        ):
            continue
        out.append(
            {
                "line": key[0],
                "operator_ref": str(key[1]),
                "operator": now[key]["agency"] or before[key]["agency"],
                "line_ref": now[key]["line_ref"],
                "added": [{"from": o, "to": d} for o, d in added],
                "removed": [{"from": o, "to": d} for o, d in removed],
            }
        )
    out.sort(key=lambda c: len(c["added"]) + len(c["removed"]), reverse=True)
    return out


def route_changes_payload() -> dict:
    def load() -> dict:
        today = datetime.now(UTC).astimezone(ZoneInfo("Asia/Jerusalem")).date()
        rows_today = stride_list_all(
            "gtfs_routes/list", {"date_from": today.isoformat(), "date_to": today.isoformat()}
        )
        # Compare with the same weekday in an earlier week whose timetable is about as complete as
        # today's. Weekday schedules differ, and a partial day would show most lines as changed.
        base_day, base_rows = None, []
        for back in range(1, ROUTE_BASE_MAX_WEEKS + 1):
            day = today - timedelta(days=7 * back)
            rows = stride_list_all(
                "gtfs_routes/list", {"date_from": day.isoformat(), "date_to": day.isoformat()}
            )
            if rows_today and 0.8 <= len(rows) / len(rows_today) <= 1.25:
                base_day, base_rows = day, rows
                break
        if base_day is None:
            return {
                "changes": [],
                "compared": None,
                "rows": [len(rows_today)],
                "reason": "no comparable earlier timetable",
            }
        return {
            "changes": route_changes(rows_today, base_rows),
            "compared": [base_day.isoformat(), today.isoformat()],
            "rows": [len(base_rows), len(rows_today)],
            "reason": None,
        }

    return _route_changes_cache.get(local_today(), load)


def area_payload(payload: dict, y: int, x: int) -> dict:
    """The buses in one 0.1-degree square, for the iOS live map.

    The phone asks for the squares covering its view instead of the whole
    country. Same shape as /api/buses (fetched_at, stale, buses) so the app
    decodes both the same way; count and late describe this square only.
    Square y covers latitude y/10 to (y+1)/10, x the same for longitude.
    """
    lat0, lon0 = y / 10, x / 10
    buses = [
        b
        for b in payload.get("buses", [])
        if lat0 <= b["lat"] < lat0 + 0.1 and lon0 <= b["lon"] < lon0 + 0.1
    ]
    # Ping ages describe this square, aged to serving time like /api/buses.
    fetched = _ts(payload.get("fetched_at"))
    cache_age = payload.get("cache_age_s") or 0
    newest_ping_at, median_ping_age_s = (
        ping_stats(buses, fetched + timedelta(seconds=cache_age)) if fetched else (None, None)
    )
    return {
        **{
            k: payload[k]
            for k in (
                "fetched_at", "names_available", "stale", "cache_age_s", "delays_age_s",
                # No quiet_dropped here: that count is country-wide, and
                # this square's share of it is not known.
                "window_min", "truncated",
            )
            if k in payload
        },
        "newest_ping_at": newest_ping_at,
        "newest_ping": newest_ping_at,
        "median_ping_age_s": median_ping_age_s,
        "count": len(buses),
        "late": sum(1 for b in buses if b.get("delay_min", 0) >= DELAY_WARNING_MIN),
        "buses": buses,
    }


def line_buses_payload(payload: dict, line_ref: int, operator_ref: int) -> dict:
    """Just one route's live buses, for the iOS route screen.

    The route screen used to download the whole country every poll to
    keep a handful of buses. Same shape as /api/buses, filtered; ping
    ages describe this route, aged to serving time like /api/area."""
    buses = [
        b
        for b in payload.get("buses", [])
        if b.get("line_ref") == line_ref and str(b.get("operator_ref")) == str(operator_ref)
    ]
    fetched = _ts(payload.get("fetched_at"))
    cache_age = payload.get("cache_age_s") or 0
    newest_ping_at, median_ping_age_s = (
        ping_stats(buses, fetched + timedelta(seconds=cache_age)) if fetched else (None, None)
    )
    return {
        **{
            k: payload[k]
            for k in (
                "fetched_at", "names_available", "stale", "cache_age_s", "delays_age_s",
                "window_min", "truncated",
            )
            if k in payload
        },
        "newest_ping_at": newest_ping_at,
        "newest_ping": newest_ping_at,
        "median_ping_age_s": median_ping_age_s,
        "count": len(buses),
        "late": sum(1 for b in buses if b.get("delay_min", 0) >= DELAY_WARNING_MIN),
        "buses": buses,
    }


TRACES_MAX_ROUTES = 60  # most routes drawn under one zoomed-in view
TRACES_MAX_POINTS = 120  # per path, after simplification


def simplify_path(path: list, max_points: int = TRACES_MAX_POINTS) -> list:
    """Thin a [lon, lat] street path to at most max_points, keeping the ends.

    Douglas-Peucker, tolerance doubling until the cap fits: street
    corners survive, unlike an even stride which cuts across blocks."""
    if not path or len(path) <= 2:
        return list(path or [])
    tolerance = 8.0  # metres; the store itself is simplified to ~4 m
    while True:
        keep = [False] * len(path)
        keep[0] = keep[-1] = True
        stack = [(0, len(path) - 1)]
        while stack:
            a, b = stack.pop()
            if b <= a + 1:
                continue
            lat0, lon0 = path[a][1], path[a][0]
            kx = 111_320.0 * math.cos(math.radians(lat0))
            dx = (path[b][0] - lon0) * kx
            dy = (path[b][1] - lat0) * 110_574.0
            length = math.hypot(dx, dy)
            worst_i, worst_d = None, tolerance
            for i in range(a + 1, b):
                px = (path[i][0] - lon0) * kx
                py = (path[i][1] - lat0) * 110_574.0
                d = math.hypot(px, py) if length == 0 else abs(dx * py - dy * px) / length
                if d > worst_d:
                    worst_i, worst_d = i, d
            if worst_i is not None:
                keep[worst_i] = True
                stack.append((a, worst_i))
                stack.append((worst_i, b))
        out = [pt for pt, k in zip(path, keep, strict=True) if k]
        if len(out) <= max_points or tolerance > 640:
            return out[:max_points] if len(out) > max_points else out
        tolerance *= 2

def traces_payload(payload: dict, y: int, x: int, shape_of=None, store=None) -> dict:
    """Street route paths for the lines running in one square.

    Geometry is the GTFS street shape by line_ref ("gtfs_shape"); a
    route with no street shape is counted in `missing` and not drawn —
    no straight stop-to-stop line stands in for it. The store is local
    disk, so a request never fans out upstream; the background warmer
    still fills the stop-shape cache other endpoints need."""
    serving = shape_of is None
    shape_of = shape_of or (
        lambda gtfs_route_id, line_ref=None: _shapes_cache.peek(int(gtfs_route_id)))
    lat0, lon0 = y / 10, x / 10
    counts: dict[tuple, int] = {}
    names: dict[tuple, str] = {}
    for bus in payload.get("buses", []):
        if not (lat0 <= bus["lat"] < lat0 + 0.1 and lon0 <= bus["lon"] < lon0 + 0.1):
            continue
        key = (bus.get("line_ref"), bus.get("operator_ref"))
        if key[0] is None:
            continue
        counts[key] = counts.get(key, 0) + 1
        names.setdefault(key, bus.get("line") or "")
    index, _names_ok = peek_routes()
    traces, missing, to_warm = [], 0, []
    for (line_ref, operator_ref), _count in sorted(counts.items(), key=lambda kv: -kv[1]):
        if len(traces) >= TRACES_MAX_ROUTES:
            break
        route = index.get((line_ref, _int_or_none(operator_ref)), {})
        gtfs_route_id = route.get("gtfs_route_id")
        path = street_path(line_ref, store=store)
        if not path:
            # An injected/already-enriched shape may carry the street
            # path; a plain stop shape does not count as geometry.
            shape = shape_of(gtfs_route_id, line_ref) \
                if gtfs_route_id is not None else None
            enriched = enrich_shape(shape, line_ref, store=store) if shape else None
            path = enriched["path"] if enriched and \
                enriched["geometry"] == GEOMETRY_STREET else None
        if not path:
            missing += 1
            if gtfs_route_id is not None:
                to_warm.append(int(gtfs_route_id))
            continue
        traces.append(
            {
                "line": names.get((line_ref, operator_ref)) or route.get("line", ""),
                "line_ref": line_ref,
                "operator_ref": operator_ref,
                "path": simplify_path(path),
                "geometry": GEOMETRY_STREET,
                "geometry_label": GEOMETRY_LABELS[GEOMETRY_STREET],
                "arrows": _arrows_for_path(path),
            }
        )
    if serving and to_warm:
        # Fill the stop-shape cache for this square in the background,
        # busiest first. The shape warmer alone walks every active
        # route in the country in id order.
        wanted = to_warm[:20]
        run_background("trace-shapes", lambda: [cached_shape(i) for i in wanted])
    return {
        "fetched_at": payload.get("fetched_at"),
        "geometry": geometry_summary(
            [t["geometry"] for t in traces] + [GEOMETRY_MISSING] * bool(missing)),
        "geometry_label": GEOMETRY_LABELS[GEOMETRY_STREET] if traces
        else GEOMETRY_LABELS[GEOMETRY_MISSING],
        "traces": traces,
        "routes_in_square": len(counts),
        "missing": missing,
        "truncated": len(counts) > TRACES_MAX_ROUTES,
    }

def _int_or_none(value) -> int | None:
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def operators_payload() -> dict:
    return {"operators": build_operators(reference_routes())}


def stops_payload(query: str, limit: int = SEARCH_LIMIT) -> dict:
    limit = min(max(limit, 1), SEARCH_LIMIT)
    return {"stops": search_stops(reference_stops(), query[:MAX_QUERY_CHARS], limit)}


def suggest_payload(query: str, limit: int = 8) -> dict:
    return suggest_stops(reference_stops(), query[:MAX_QUERY_CHARS], limit)


SHAPES_PER_LINE = 20  # a line number can have one variant per operator; cap the upstream work


def routes_named(index: dict, line: str, limit: int = SHAPES_PER_LINE) -> tuple[list[dict], bool]:
    """Route variants (one per line and operator) with this line number, capped. Returns (routes, truncated)."""
    matches = [
        route
        for route in index.values()
        if route.get("gtfs_route_id") is not None and str(route.get("line", "")).strip() == line
    ]
    return matches[:limit], len(matches) > limit


def shapes_payload(line: str) -> dict:
    """Street paths of every route variant with this line number.

    For the map's line filter. A variant with no GTFS street shape
    comes back with geometry "missing" and an empty path, so the
    client labels it instead of drawing stop-to-stop lines."""
    line = line.strip()
    if not line or len(line) > 12:
        return {"line": line, "shapes": [], "truncated": False,
                "geometry": GEOMETRY_MISSING,
                "geometry_label": GEOMETRY_LABELS[GEOMETRY_MISSING]}
    routes, truncated = routes_named(reference_routes(), line)
    with ThreadPoolExecutor(max_workers=4) as pool:
        found = list(pool.map(
            lambda r: (r, cached_shape(r["gtfs_route_id"], r.get("line_ref"))), routes))
    shapes = [
        {"operator_name": r["operator_name"], "line_ref": r.get("line_ref"),
         "path": simplify_path(s["path"], max_points=400),
         "geometry": s["geometry"], "geometry_label": s["geometry_label"],
         "arrows": _arrows_for_path(s["path"])}
        for r, s in found if s
    ]
    return {
        "line": line,
        "truncated": truncated,
        "geometry": geometry_summary([s["geometry"] for s in shapes]),
        "geometry_label": GEOMETRY_LABELS[GEOMETRY_STREET]
        if any(s["geometry"] == GEOMETRY_STREET for s in shapes)
        else GEOMETRY_LABELS[GEOMETRY_MISSING],
        "shapes": shapes,
    }


def line_payload(line_ref: int, operator_ref: int) -> dict:
    route = reference_routes().get((line_ref, operator_ref))
    if not route or route["gtfs_route_id"] is None:
        return {"found": False}
    shape = cached_shape(route["gtfs_route_id"], line_ref)
    if shape:
        shape = {**shape, "path": simplify_path(shape["path"], max_points=600),
                 "arrows": _arrows_for_path(shape["path"])}
    return {
        "found": shape is not None,
        **{k: route[k] for k in ("line", "operator_name", "from", "to")},
        "shape": shape,
    }


# ---------------------------------------------------------------------------
# Busy corridors: where the timetable itself is busiest
#
# A corridor is a stop-to-stop segment (or a short chain of adjacent
# segments carrying exactly the same lines) that several lines share.
# Segments come from route shapes already in the shape cache, seeded by
# the routes with a live bus near the requested centre — the same
# peek-only, warm-in-background rule as traces_payload, so a request
# never fans out upstream for shapes. Departures are scheduled timetable
# departures of the corridor's known route variants, counted at the
# corridor's first stop for today's morning peak (07:00-09:00 Israel
# time) and for the current hour. That is a scheduled basis, never live:
# delays and cancellations are not in it, and route variants this server
# has not loaded are not counted, so a busy street can only be
# understated, not overstated. The drawn path is the GTFS street shape
# sliced between the corridor's end stops ("gtfs_shape"); a corridor
# with no street shape is labelled "missing" and draws no line.
# ---------------------------------------------------------------------------

CORRIDOR_MAX_ROUTES = 60  # routes seeded from live buses near the centre
CORRIDOR_CANDIDATES = 20  # corridors whose departures are counted per request
CORRIDOR_MIN_SEGMENT_M = 50  # shorter hops are stop clusters, not a corridor
CORRIDOR_MAX_SEGMENT_M = 2000  # longer hops are depot/express jumps
CORRIDOR_MAX_LENGTH_M = 3000  # a merged chain stays a street, not a whole route
CORRIDOR_MAX_STOPS = 12
CORRIDOR_PEAK = (7, 9)  # morning peak hours, Israel time
# Scheduled rows for one stop and window do not change during the day.
_corridor_rows_cache = make_cache("corridor_rows", 3600)


def corridor_score(departures_per_hour: float | None) -> float:
    """0-10 busyness from scheduled departures/hour, log-scaled so the
    difference between 2 and 6 an hour matters as much as 30 to 90.
    2/h scores about 2.3, 12/h about 5.4, 60/h about 8.6, 120/h is 10."""
    if not departures_per_hour or departures_per_hour <= 0:
        return 0.0
    return round(min(10.0, 10 * math.log1p(departures_per_hour) / math.log1p(120)), 1)


def corridor_color(score: float) -> str:
    """Solid green (quiet) through yellow to red (busiest) for a 0-10 score."""
    import colorsys

    hue = (130 * (1 - max(0.0, min(10.0, score)) / 10)) / 360
    r, g, b = colorsys.hls_to_rgb(hue, 0.45, 0.75)
    return f"#{round(r * 255):02x}{round(g * 255):02x}{round(b * 255):02x}"


def build_corridors(entries: list[dict], lat: float, lon: float,
                    radius_m: float, store=None) -> list[dict]:
    """Aggregate shared stop-to-stop segments near a centre into corridors.

    entries: [{line, operator, line_ref, operator_ref, gtfs_route_id,
    shape}] with shape as enrich_shape returns it (stops plus street
    geometry). Pure: no network. Adjacent segments carrying exactly the same route variants
    merge into one chain, so a street reads as one corridor, not five
    identical rows. Candidates come back busiest-lines first; departure
    counts and the score are added by corridors_payload."""
    segments: dict[tuple, dict] = {}
    street_paths: dict = {}  # variant -> street polyline, when known
    for entry in entries:
        shape = entry.get("shape") or {}
        stops = shape.get("stops") or []
        variant = entry.get("gtfs_route_id")
        if variant is None:
            continue
        if shape.get("geometry") == GEOMETRY_STREET and shape.get("path"):
            street_paths[variant] = shape["path"]
        info = {
            "line": str(entry.get("line") or "").strip(),
            "operator": str(entry.get("operator") or "").strip(),
            "line_ref": entry.get("line_ref"),
            "operator_ref": entry.get("operator_ref"),
            "gtfs_route_id": variant,
        }
        for a, b in zip(stops, stops[1:], strict=False):
            if a.get("id") is None or b.get("id") is None or a["id"] == b["id"]:
                continue
            (alon, alat), (blon, blat) = a["coordinates"], b["coordinates"]
            length = _metres(alat, alon, blat, blon)
            if not CORRIDOR_MIN_SEGMENT_M <= length <= CORRIDOR_MAX_SEGMENT_M:
                continue
            if _metres(lat, lon, (alat + blat) / 2, (alon + blon) / 2) > radius_m:
                continue
            key = tuple(sorted((a["id"], b["id"])))
            seg = segments.setdefault(key, {
                "stops": [a, b] if key == (a["id"], b["id"]) else [b, a],
                "variants": {}, "dir_variants": {}, "length_m": length,
            })
            seg["variants"][variant] = info
            seg["dir_variants"].setdefault((a["id"], b["id"]), set()).add(variant)

    def try_extend(corridor: dict, seg: dict) -> bool:
        if set(corridor["variants"]) != set(seg["variants"]):
            return False
        if corridor["length_m"] + seg["length_m"] > CORRIDOR_MAX_LENGTH_M:
            return False
        if len(corridor["stops"]) >= CORRIDOR_MAX_STOPS:
            return False
        have = {s["id"] for s in corridor["stops"]}
        a, b = seg["stops"]
        # Attach at either end, in whichever orientation shares the stop;
        # the far stop must be new, so a loop route cannot fold onto itself.
        if corridor["stops"][-1]["id"] == a["id"] and b["id"] not in have:
            corridor["stops"].append(b)
        elif corridor["stops"][-1]["id"] == b["id"] and a["id"] not in have:
            corridor["stops"].append(a)
        elif corridor["stops"][0]["id"] == b["id"] and a["id"] not in have:
            corridor["stops"].insert(0, a)
        elif corridor["stops"][0]["id"] == a["id"] and b["id"] not in have:
            corridor["stops"].insert(0, b)
        else:
            return False
        corridor["length_m"] += seg["length_m"]
        for direction, variants in seg["dir_variants"].items():
            corridor["dir_variants"].setdefault(direction, set()).update(variants)
        return True

    ordered = sorted(segments.values(),
                     key=lambda s: (-len(s["variants"]), s["stops"][0]["id"], s["stops"][1]["id"]))
    corridors: list[dict] = []
    remaining = ordered
    while remaining:
        seed, rest = remaining[0], remaining[1:]
        corridor = {**seed, "stops": list(seed["stops"]),
                    "variants": dict(seed["variants"]),
                    "dir_variants": {k: set(v) for k, v in seed["dir_variants"].items()}}
        changed = True
        while changed:
            changed = False
            for seg in list(rest):
                if try_extend(corridor, seg):
                    rest.remove(seg)
                    changed = True
        corridors.append(corridor)
        remaining = rest

    out = []
    for corridor in corridors:
        stops = corridor["stops"]
        pairs = [(a["id"], b["id"]) for a, b in zip(stops, stops[1:], strict=False)]
        forward = set().union(*(corridor["dir_variants"].get(p, set()) for p in pairs))
        backward = set().union(
            *(corridor["dir_variants"].get((b, a), set()) for a, b in pairs))
        if len(backward) > len(forward):  # orient along the dominant direction
            stops = stops[::-1]
            forward, backward = backward, forward
        # Drawn geometry: the street shape of a variant running the
        # corridor's dominant direction, sliced between its end stops.
        # No street shape -> "missing" and an empty path, never the
        # straight stop-to-stop chain.
        path = None
        for variant in forward:
            candidate = street_paths.get(variant)
            if candidate:
                path = slice_path(candidate, stops[0]["coordinates"],
                                  stops[-1]["coordinates"])
            if path is None:
                info = corridor["variants"].get(variant) or {}
                path = street_slice(info.get("line_ref"),
                                    stops[0]["coordinates"],
                                    stops[-1]["coordinates"], store=store)
            if path:
                break
        geometry = GEOMETRY_STREET if path else GEOMETRY_MISSING
        path = path or []
        bearing = _bearing_between(stops[0]["coordinates"][1],
                                   stops[0]["coordinates"][0],
                                   stops[-1]["coordinates"][1],
                                   stops[-1]["coordinates"][0])
        lines: dict[tuple, dict] = {}
        for info in corridor["variants"].values():
            key = (info["line"], str(info["operator_ref"]))
            line = lines.setdefault(key, {**info, "_variant_ids": []})
            line["_variant_ids"].append(info["gtfs_route_id"])
        out.append({
            "id": f"{stops[0]['id']}-{stops[-1]['id']}-{len(stops)}",
            "name": f"{stops[0].get('name') or 'Stop'} → {stops[-1].get('name') or 'Stop'}",
            "from": {"id": stops[0]["id"], "name": stops[0].get("name", ""),
                     "city": stops[0].get("city", ""), "coordinates": stops[0]["coordinates"]},
            "to": {"id": stops[-1]["id"], "name": stops[-1].get("name", ""),
                   "city": stops[-1].get("city", ""), "coordinates": stops[-1]["coordinates"]},
            "stops": [{"id": s["id"], "name": s.get("name", ""), "city": s.get("city", ""),
                       "coordinates": s["coordinates"]} for s in stops],
            "path": simplify_path(path),
            "geometry": geometry,
            "geometry_label": GEOMETRY_LABELS[geometry],
            "length_m": round(path_length_m(path)) if path
            else round(corridor["length_m"]),
            "bearing_deg": bearing,
            "compass": _compass(bearing),
            "arrows": _arrows_for_path(path),
            "directions": [
                {"from_id": stops[0]["id"], "to_id": stops[-1]["id"],
                 "lines_count": len({(corridor["variants"][v]["line"],
                                      str(corridor["variants"][v]["operator_ref"]))
                                     for v in forward}),
                 "bearing_deg": bearing, "compass": _compass(bearing)},
                {"from_id": stops[-1]["id"], "to_id": stops[0]["id"],
                 "lines_count": len({(corridor["variants"][v]["line"],
                                      str(corridor["variants"][v]["operator_ref"]))
                                     for v in backward}),
                 "bearing_deg": round((bearing + 180) % 360, 1),
                 "compass": _compass((bearing + 180) % 360)},
            ],
            "lines": sorted(lines.values(), key=lambda l: (len(l["line"]), l["line"])),
            "lines_count": len(lines),
            "_variant_ids": set(corridor["variants"]),
        })
    out.sort(key=lambda c: (-c["lines_count"], -c["length_m"], c["id"]))
    return out


def count_departures(rows: list[dict], variant_ids: set,
                     start: datetime, end: datetime) -> dict:
    """Scheduled departures of the given route variants in [start, end).

    One count per ride variant per minute, the stop board's dedupe rule,
    so a duplicated timetable row cannot inflate a corridor."""
    seen, per_variant = set(), {}
    for r in rows:
        variant = r.get("gtfs_ride__gtfs_route_id")
        if variant not in variant_ids:
            continue
        depart = _ts(r.get("departure_time") or r.get("arrival_time"))
        if depart is None or not start <= depart < end:
            continue
        key = (variant, depart.isoformat(timespec="minutes"))
        if key in seen:
            continue
        seen.add(key)
        per_variant[variant] = per_variant.get(variant, 0) + 1
    return {"total": sum(per_variant.values()), "per_variant": per_variant}


def _corridor_departure_rows(stop_id: int, start: datetime, end: datetime,
                             day: str) -> list[dict]:
    """Timetable rows at one stop in one window, cached for the day."""

    def load() -> list[dict]:
        return stride_list_all(
            "gtfs_ride_stops/list",
            {
                "gtfs_stop_ids": stop_id,
                "arrival_time_from": start.astimezone(UTC).isoformat(timespec="seconds"),
                "arrival_time_to": end.astimezone(UTC).isoformat(timespec="seconds"),
                "gtfs_stop__date_from": day,
                "gtfs_stop__date_to": day,
            },
        )

    return _corridor_rows_cache.get((stop_id, start.isoformat(), end.isoformat()), load)


def corridors_payload(lat: float, lon: float, radius_m: float = 1500,
                      limit: int = 12, now: datetime | None = None,
                      positions: dict | None = None, shape_of=None,
                      departures_of=None, store=None) -> dict:
    """Busy corridors near a centre, scheduled basis (see the section note).

    positions/shape_of/departures_of are injectable for tests, as in
    traces_payload; serving defaults reuse the positions answer, peek the
    shape cache (warming misses in the background), and count timetable
    departures at each corridor's first stop."""
    now = now or datetime.now(UTC)
    local = now.astimezone(LOCAL_TZ)
    day = local.date().isoformat()
    peak_start = local.replace(hour=CORRIDOR_PEAK[0], minute=0, second=0, microsecond=0)
    peak_end = local.replace(hour=CORRIDOR_PEAK[1], minute=0, second=0, microsecond=0)
    hour_start = local.replace(minute=0, second=0, microsecond=0)
    hour_end = hour_start + timedelta(hours=1)
    base = {
        "basis": "scheduled",
        "basis_label": (
            "Scheduled timetable departures, counted at each corridor's first stop "
            "for the route variants this server has loaded. Not live: delays and "
            "cancellations are not included."
        ),
        "geometry": GEOMETRY_MISSING,
        "geometry_label": GEOMETRY_LABELS[GEOMETRY_MISSING],
        "as_of": now.isoformat(timespec="seconds"),
        "date": day,
        "timezone": "Asia/Jerusalem",
        "center": {"lat": lat, "lon": lon},
        "radius_m": radius_m,
        "windows": {
            "morning_peak": {"label": "07:00–09:00",
                             "start": peak_start.isoformat(timespec="minutes"),
                             "end": peak_end.isoformat(timespec="minutes")},
            "current_hour": {"label": f"{hour_start:%H:%M}–{hour_end:%H:%M}",
                             "start": hour_start.isoformat(timespec="minutes"),
                             "end": hour_end.isoformat(timespec="minutes")},
        },
    }
    serving = positions is None
    if serving:
        try:
            positions = positions_or_last_good()
        except UpstreamError:
            return {**base, "available": False, "corridors": [], "routes_considered": 0,
                    "shapes_missing": 0, "warming": False, "truncated": False,
                    "note": "Live positions are unavailable, so corridors cannot be seeded right now."}
    shape_of = shape_of or (
        lambda gtfs_route_id, line_ref=None: _shapes_cache.peek(int(gtfs_route_id)))
    departures_of = departures_of or _corridor_departure_rows

    # Seed routes: lines with a live bus near the centre, busiest first.
    counts: dict[tuple, int] = {}
    for bus in positions.get("buses", []):
        if bus.get("line_ref") is None:
            continue
        if _metres(lat, lon, bus["lat"], bus["lon"]) <= radius_m + 1000:
            key = (bus.get("line_ref"), bus.get("operator_ref"))
            counts[key] = counts.get(key, 0) + 1
    index, _names_ok = peek_routes()
    entries, missing, to_warm = [], 0, []
    seeded = sorted(counts.items(), key=lambda kv: -kv[1])[:CORRIDOR_MAX_ROUTES]
    for (line_ref, operator_ref), _count in seeded:
        route = index.get((line_ref, _int_or_none(operator_ref)), {})
        gtfs_route_id = route.get("gtfs_route_id")
        shape = shape_of(gtfs_route_id, line_ref) if gtfs_route_id is not None else None
        shape = enrich_shape(shape, line_ref, store=store) if shape else None
        if not shape or not shape.get("stops"):
            missing += 1
            if gtfs_route_id is not None:
                to_warm.append(int(gtfs_route_id))
            continue
        entries.append({
            "line": route.get("line", ""), "operator": route.get("operator_name", ""),
            "line_ref": line_ref, "operator_ref": operator_ref,
            "gtfs_route_id": gtfs_route_id, "shape": shape,
        })
    if serving and to_warm:
        wanted = to_warm[:20]
        run_background("corridor-shapes", lambda: [cached_shape(i) for i in wanted])

    candidates = build_corridors(entries, lat, lon, radius_m, store=store)
    pool = candidates[:CORRIDOR_CANDIDATES]

    # Count departures at each candidate's first stop, both windows.
    # Stops are deduplicated and fetched in parallel; one stop failing
    # costs that corridor its counts, not the whole answer.
    jobs = {(c["from"]["id"], label): (c["from"]["id"], start, end)
            for c in pool
            for label, start, end in (("peak", peak_start, peak_end),
                                      ("hour", hour_start, hour_end))}

    def fetch(job):
        stop_id, start, end = job
        try:
            return departures_of(stop_id, start, end, day)
        except UpstreamError:
            return None

    rows_by_job: dict[tuple, list[dict] | None] = {}
    if jobs:
        with ThreadPoolExecutor(max_workers=6) as pool_exec:
            for key, rows in zip(jobs, pool_exec.map(fetch, jobs.values()), strict=True):
                rows_by_job[key] = rows

    corridors = []
    for candidate in pool:
        variant_ids = candidate.pop("_variant_ids")
        peak_rows = rows_by_job.get((candidate["from"]["id"], "peak"))
        hour_rows = rows_by_job.get((candidate["from"]["id"], "hour"))
        peak = count_departures(peak_rows, variant_ids, peak_start, peak_end) \
            if peak_rows is not None else None
        hour = count_departures(hour_rows, variant_ids, hour_start, hour_end) \
            if hour_rows is not None else None
        peak_per_hour = round(peak["total"] / 2, 1) if peak else None
        hour_per_hour = float(hour["total"]) if hour else None
        for line in candidate["lines"]:
            ids = line.pop("_variant_ids")
            line["departures_morning_peak_per_hour"] = (
                round(sum(peak["per_variant"].get(v, 0) for v in ids) / 2, 1)
                if peak else None)
            line["departures_current_hour"] = (
                sum(hour["per_variant"].get(v, 0) for v in ids) if hour else None)
        candidate["lines"].sort(
            key=lambda l: (-(l["departures_morning_peak_per_hour"] or 0),
                           len(l["line"]), l["line"]))
        if peak_per_hour:
            score, score_basis = corridor_score(peak_per_hour), "morning_peak_departures"
        elif hour_per_hour:
            score, score_basis = corridor_score(hour_per_hour), "current_hour_departures"
        else:  # no counted departures (quiet day, or the count failed)
            score = round(min(8.0, candidate["lines_count"] * 0.8), 1)
            score_basis = "lines_only"
        candidate.update({
            "departures_morning_peak_per_hour": peak_per_hour,
            "departures_morning_peak_total": peak["total"] if peak else None,
            "departures_current_hour": hour["total"] if hour else None,
            "departures_current_hour_per_hour": hour_per_hour,
            "headway_min_morning_peak": (
                round(60 / peak_per_hour, 1) if peak_per_hour else None),
            "counted_at_stop_id": candidate["from"]["id"],
            "score": score,
            "score_basis": score_basis,
            "color": corridor_color(score),
        })
        corridors.append(candidate)
    corridors.sort(key=lambda c: (-c["score"],
                                  -(c["departures_morning_peak_per_hour"] or 0),
                                  -c["lines_count"], c["id"]))
    note = None
    if not corridors and not seeded:
        note = ("No live buses near here right now to seed corridors from. "
                "Try a busier area, or a time when buses are running.")
    elif not corridors and missing:
        note = "Route paths near here are still loading; try again in a few seconds."
    served = corridors[:limit]
    return {
        **base,
        "geometry": geometry_summary([c["geometry"] for c in served]),
        "geometry_label": GEOMETRY_LABELS[GEOMETRY_STREET]
        if any(c["geometry"] == GEOMETRY_STREET for c in served)
        else GEOMETRY_LABELS[GEOMETRY_MISSING],
        "available": True,
        "corridors": served,
        "routes_considered": len(seeded),
        "shapes_missing": missing,
        "warming": bool(missing),
        "truncated": len(candidates) > limit,
        "note": note,
    }


# ---------------------------------------------------------------------------
# HTTP
# ---------------------------------------------------------------------------


STARTED = datetime.now(UTC)
RATE_LIMIT_PER_MIN = 120
_stats = {"requests": 0, "upstream_errors": 0, "rate_limited": 0, "last_success": None}
_stats_lock = threading.Lock()
_buckets: dict[str, tuple[float, float]] = {}  # client ip -> (tokens, last seen)


def allow_request(client: str, now: float | None = None) -> bool:
    """Token bucket: RATE_LIMIT_PER_MIN requests a minute per client, with a burst of the same size."""
    now = time.time() if now is None else now
    with _stats_lock:
        tokens, last = _buckets.get(client, (float(RATE_LIMIT_PER_MIN), now))
        tokens = min(float(RATE_LIMIT_PER_MIN), tokens + (now - last) * RATE_LIMIT_PER_MIN / 60)
        allowed = tokens >= 1
        _buckets[client] = (tokens - 1 if allowed else tokens, now)
        if len(_buckets) > 10000:  # forget idle clients so memory stays bounded
            for key in [k for k, (_, seen) in _buckets.items() if now - seen > 600]:
                del _buckets[key]
        return allowed


def _street_store_status() -> dict:
    """Coverage of the GTFS street-shapes store, for /api/status.

    Routes/version only: the directory itself is not published."""
    store = street_store()
    if store is None:
        return {"available": False, "routes": 0, "version": None,
                "geometry": GEOMETRY_MISSING}
    return {"available": True, "routes": store.routes,
            "version": store.version or None, "geometry": GEOMETRY_STREET}


def status_payload() -> dict:
    now = datetime.now(UTC)
    payload = _last_good.get("payload") or {}
    newest = _ts(payload.get("newest_ping_at"))
    if newest is None and payload.get("buses"):
        ats = [a for a in (_ts(b.get("at")) for b in payload["buses"]) if a]
        newest = max(ats) if ats else None
    age_s = positions_age_s()
    median = payload.get("median_ping_age_s")
    with _stats_lock:
        counters = dict(_stats)
    return {
        "started": STARTED.isoformat(timespec="seconds"),
        "uptime_s": int((now - STARTED).total_seconds()),
        "feed_newest_ping": newest.isoformat(timespec="seconds") if newest else None,
        "feed_age_s": int((now - newest).total_seconds()) if newest else None,
        "requests": counters["requests"],
        "upstream_errors": counters["upstream_errors"],
        "rate_limited": counters["rate_limited"],
        "last_upstream_success": counters["last_success"],
        "positions_stale": positions_stale(),
        "positions_age_s": round(age_s, 1) if age_s is not None else None,
        # Aged to now, like the served answer: the stored median alone
        # understates how old the typical position is.
        "median_ping_age_s": (round(median + (age_s or 0), 1) if median is not None else None),
        "gtfs_shapes": _street_store_status(),
        "feed_stopped": _feed.stopped,
        "feed_unhealthy_since": _feed.bad_since.isoformat(timespec="seconds")
        if _feed.bad_since
        else None,
    }


def cached_ok() -> bool:
    return _positions_cache.age("all") is not None


def positions_stale() -> bool:
    """True when the served answer is well past its TTL: upstream is down or stuck.
    The brief stale-while-revalidate window past POSITIONS_TTL is normal and must
    not raise the feed-behind warning in the apps."""
    entry = _positions_cache.peek_stale("all")
    if entry is not None:
        return entry[1] >= POSITIONS_TTL + POSITIONS_DEADLINE_S + 30
    return bool(_last_good.get("payload"))


class BadRequest(Exception):
    pass


def _float_param(query: dict, name: str, default: float | None = None) -> float:
    if name not in query:
        if default is None:
            raise BadRequest(name)
        return default
    try:
        value = float(query[name][0])
    except (IndexError, ValueError) as exc:
        raise BadRequest(name) from exc
    if value != value or value in (float("inf"), float("-inf")):
        raise BadRequest(name)
    return value


def _int_param(query: dict, name: str) -> int:
    try:
        return int(query[name][0])
    except (KeyError, IndexError, ValueError) as exc:
        raise BadRequest(name) from exc


mimetypes.add_type("application/manifest+json", ".webmanifest")


def _json(status: int, payload: dict, headers: dict | None = None) -> JSONResponse:
    return JSONResponse(
        payload, status_code=status, headers={"Cache-Control": "no-store", **(headers or {})}
    )


def _query(request: Request) -> dict:
    return urllib.parse.parse_qs(request.url.query)


def _run(call) -> JSONResponse:
    """Run one payload function and turn its errors into the same short answers as before."""
    try:
        return _json(200, call())
    except BadRequest:
        return _json(400, {"error": "bad request"})
    except UpstreamError as exc:
        with _stats_lock:
            _stats["upstream_errors"] += 1
        print(f"upstream error: {exc}", file=sys.stderr)  # the detail stays on the server
        return _json(502, {"error": "live data is unavailable right now"})


# Hits per route, in memory since start. No visitor addresses are kept.
_hits: dict[str, int] = {}


def _hit_key(path: str) -> str:
    if path in {getattr(r, "path", None) for r in app.routes}:
        return path
    return "/api/(other)" if path.startswith("/api/") else "(page)"


def admin_payload() -> dict:
    with _stats_lock:
        hits = dict(sorted(_hits.items(), key=lambda kv: -kv[1]))
    try:
        missing = len(shape_warm_targets(set(_active_routes), reference_routes()))
    except UpstreamError:
        missing = None
    return {
        "status": status_payload(),
        "hits": hits,
        "active_routes": len(_active_routes),
        "shapes_missing": missing,
        "shape_warmer": f"{SHAPE_WARM_PER_CYCLE} per {SHAPE_WARM_EVERY_S} s, {SHAPE_WARM_GAP_S} s apart",
    }


def admin_html(data: dict) -> str:
    rows = []
    for name, value in data["status"].items():
        rows.append(f"<tr><th>{html.escape(name)}</th><td>{html.escape(str(value))}</td></tr>")
    for name in ("active_routes", "shapes_missing", "shape_warmer"):
        rows.append(f"<tr><th>{html.escape(name)}</th><td>{html.escape(str(data[name]))}</td></tr>")
    hit_rows = (
        "".join(f"<tr><th>{html.escape(k)}</th><td>{v}</td></tr>" for k, v in data["hits"].items())
        or "<tr><td colspan=2>no requests yet</td></tr>"
    )
    return (
        '<!DOCTYPE html><html lang="en"><head><meta charset="utf-8">'
        '<meta name="robots" content="noindex"><title>Bus map admin</title>'
        "<style>body{font:14px system-ui;margin:24px}table{border-collapse:collapse;margin-bottom:24px}"
        "th,td{border-bottom:1px solid #ddd;padding:4px 12px;text-align:left}th{font-weight:600}</style>"
        "</head><body><h1>Bus map admin</h1>"
        f"<h2>Status</h2><table>{''.join(rows)}</table>"
        f"<h2>Hits since start</h2><table>{hit_rows}</table>"
        "<p>Counted in memory since this process started. Visitor addresses are not stored.</p>"
        "</body></html>"
    )


def _admin_signed_in(request: Request) -> bool:
    scheme, _, value = request.headers.get("authorization", "").partition(" ")
    if scheme.lower() != "basic":
        return False
    try:
        decoded = base64.b64decode(value, validate=True).decode("utf-8")
    except (ValueError, UnicodeDecodeError):
        return False
    _user, _, password = decoded.partition(":")
    return secrets.compare_digest(password.encode(), ADMIN_TOKEN.encode())


@asynccontextmanager
async def lifespan(_app: FastAPI):
    threading.Thread(target=background_loop, daemon=True).start()
    threading.Thread(target=shape_warm_loop, daemon=True).start()
    yield


# No interactive API docs: the public surface is the map and its /api/ calls.
app = FastAPI(lifespan=lifespan, docs_url=None, redoc_url=None, openapi_url=None)


@app.middleware("http")
async def limit_and_headers(request: Request, call_next):
    path = request.url.path
    api = path.startswith("/api/")
    admin = path == "/admin"
    if api or admin or path == "/healthz":
        client = request.client.host if request.client else "unknown"
        if (api or admin) and not allow_request(client):
            with _stats_lock:
                _stats["rate_limited"] += 1
            return _json(429, {"error": "too many requests, slow down"}, {"Retry-After": "60"})
        with _stats_lock:
            _stats["requests"] += 1
    with _stats_lock:
        key = _hit_key(path)
        _hits[key] = _hits.get(key, 0) + 1
    response = await call_next(request)
    if not (api or admin or path == "/healthz"):
        # HTML shell: two fresh minutes at edge/browser, then stale while
        # revalidating (StaticFiles already sends ETag and answers 304).
        # Other static files are unhashed, so they revalidate every time;
        # /api/, /admin and /healthz are never given shell caching.
        response.headers["Cache-Control"] = (
            "public, max-age=120, stale-while-revalidate=600"
            if path == "/" or path.endswith(".html")
            else "no-cache"
        )
    return response


@app.get("/healthz")
def healthz() -> JSONResponse:
    return _json(200, {"ok": True})


@app.get("/api/buses")
def api_buses(request: Request) -> JSONResponse:
    """All live buses, or one route's with ?line_ref=&operator_ref=."""

    def call() -> dict:
        payload = positions_or_last_good()
        with _stats_lock:
            if not payload.get("stale"):
                _stats["last_success"] = datetime.now(UTC).isoformat(timespec="seconds")
        query = _query(request)
        if "line_ref" in query or "operator_ref" in query:
            return line_buses_payload(
                payload, _int_param(query, "line_ref"), _int_param(query, "operator_ref")
            )
        return payload

    return _run(call)


@app.get("/api/traces")
def api_traces(request: Request) -> JSONResponse:
    """Route paths under the buses in one square (see traces_payload)."""

    def call() -> dict:
        query = _query(request)
        y, x = _int_param(query, "y"), _int_param(query, "x")
        if not (290 <= y <= 334 and 340 <= x <= 360):
            raise BadRequest("square outside Israel")
        return traces_payload(positions_or_last_good(), y, x)

    return _run(call)


@app.get("/api/area")
def api_area(request: Request) -> JSONResponse:
    def call() -> dict:
        query = _query(request)
        y, x = _int_param(query, "y"), _int_param(query, "x")
        # Squares outside Israel are a client bug, not an empty answer.
        if not (290 <= y <= 334 and 340 <= x <= 360):
            raise BadRequest("square outside Israel")
        return area_payload(positions_or_last_good(), y, x)

    return _run(call)


@app.get("/api/status")
def api_status() -> JSONResponse:
    return _run(status_payload)


@app.get("/api/delays")
def api_delays() -> JSONResponse:
    return _run(delays_payload)


@app.get("/api/operators")
def api_operators() -> JSONResponse:
    return _run(operators_payload)


@app.get("/api/route-changes")
def api_route_changes() -> JSONResponse:
    return _run(route_changes_payload)


@app.get("/api/nearby")
def api_nearby(request: Request) -> JSONResponse:
    def call() -> dict:
        query = _query(request)
        lat, lon = _float_param(query, "lat"), _float_param(query, "lon")
        radius = _float_param(query, "radius", default=800)
        limit = int(_float_param(query, "limit", default=8))
        return nearby_payload(lat, lon, radius, min(max(limit, 1), 20))

    return _run(call)


@app.get("/api/stops")
def api_stops(request: Request) -> JSONResponse:
    def call() -> dict:
        query = _query(request)
        limit = int(_float_param(query, "limit", default=SEARCH_LIMIT))
        return stops_payload(query.get("q", [""])[0], limit)

    return _run(call)


@app.get("/api/suggest")
def api_suggest(request: Request) -> JSONResponse:
    """Typeahead suggestions for a stop/city search box. Additive endpoint:
    /api/stops keeps its shape for existing callers."""
    def call() -> dict:
        query = _query(request)
        limit = int(_float_param(query, "limit", default=8))
        return suggest_payload(query.get("q", [""])[0], limit)

    return _run(call)


@app.get("/api/stop-board")
def api_stop_board(request: Request) -> JSONResponse:
    return _run(lambda: stop_board_payload(_int_param(_query(request), "stop_id")))


@app.get("/api/trips")
def api_trips(request: Request) -> JSONResponse:
    def call() -> dict:
        query = _query(request)
        from_id, to_id = _int_param(query, "from"), _int_param(query, "to")
        if from_id == to_id:
            raise BadRequest("from == to")
        return trips_payload(from_id, to_id)

    return _run(call)


def _race_params(query: dict):
    """Shared /api/race and /api/race/events parameters.

    head_start1_min/head_start2_min (alias handicap1_min/handicap2_min, and
    handicap_min for racer 2) give a racer that many minutes of head start
    in the live verdict. rematch_of is an opaque label echoed back so a
    shared rematch link keeps its identity; it is never stored."""
    pairs = [
        (_int_param(query, "from1"), _int_param(query, "to1")),
        (_int_param(query, "from2"), _int_param(query, "to2")),
    ]
    if any(a == b for a, b in pairs):
        raise BadRequest("from == to")

    def head_start(*names):
        for name in names:
            if name in query:
                value = _float_param(query, name)
                if not 0 <= value <= RACE_HEAD_START_MAX_MIN:
                    raise BadRequest(name)
                return value
        return 0.0

    head_starts = (
        head_start("head_start1_min", "handicap1_min"),
        head_start("head_start2_min", "handicap2_min", "handicap_min"),
    )
    rematch_of = query.get("rematch_of", [None])[0]
    if rematch_of is not None and not re.fullmatch(r"[A-Za-z0-9_-]{1,64}", rematch_of):
        raise BadRequest("rematch_of")
    live = query.get("live", ["0"])[0] in ("1", "true", "yes")
    return pairs, live, head_starts, rematch_of


@app.get("/api/race")
def api_race(request: Request) -> JSONResponse:
    def call() -> dict:
        pairs, live, head_starts, rematch_of = _race_params(_query(request))
        return race_response(pairs, live=live, head_starts=head_starts, rematch_of=rematch_of)

    return _run(call)


@app.get("/api/race/events")
async def api_race_events(request: Request):
    """Server-sent live race updates: one `race` event per interval.

    Same parameters as /api/race (live is implied), plus interval_s
    (5-60, default 15) and once=1 for a single event then close. Each
    event is the full race answer, so a shared link and a live stream
    describe the same race. Heartbeat comments keep proxies from
    closing an idle stream; EventSource reconnects on its own."""
    try:
        pairs, _live, head_starts, rematch_of = _race_params(_query(request))
        query = _query(request)
        interval = _float_param(query, "interval_s", default=15)
        if not 5 <= interval <= 60:
            raise BadRequest("interval_s")
        once = query.get("once", ["0"])[0] in ("1", "true", "yes")
    except BadRequest:
        return _json(400, {"error": "bad request"})

    async def stream():
        yield "retry: 15000\n\n"
        while True:
            try:
                payload = await asyncio.to_thread(
                    race_response, pairs, True, head_starts, rematch_of
                )
                yield f"event: race\ndata: {json.dumps(payload, separators=(',', ':'))}\n\n"
            except UpstreamError:
                yield 'event: race-error\ndata: {"error":"live data is unavailable right now"}\n\n'
            if once or await request.is_disconnected():
                return
            await asyncio.sleep(interval)
            if await request.is_disconnected():
                return
            yield ": heartbeat\n\n"

    return StreamingResponse(
        stream(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-store",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


@app.get("/api/shapes")
def api_shapes(request: Request) -> JSONResponse:
    return _run(lambda: shapes_payload(_query(request).get("line", [""])[0]))


@app.get("/api/line")
def api_line(request: Request) -> JSONResponse:
    def call() -> dict:
        query = _query(request)
        return line_payload(_int_param(query, "line_ref"), _int_param(query, "operator_ref"))

    return _run(call)


@app.get("/api/corridors")
def api_corridors(request: Request) -> JSONResponse:
    """Busy corridors near a centre (see corridors_payload). Defaults to
    central Tel Aviv so a bare call still answers; the map sends its centre."""

    def call() -> dict:
        query = _query(request)
        lat = _float_param(query, "lat", default=32.08)
        lon = _float_param(query, "lon", default=34.78)
        lat0, lat1, lon0, lon1 = ISRAEL_BOX
        if not (lat0 <= lat <= lat1 and lon0 <= lon <= lon1):
            raise BadRequest("centre outside Israel")
        radius = min(max(_float_param(query, "radius", default=1500), 300), 5000)
        limit = min(max(int(_float_param(query, "limit", default=12)), 1), 20)
        return corridors_payload(lat, lon, radius, limit)

    return _run(call)


@app.get("/admin")
def admin_page(request: Request):
    if not ADMIN_TOKEN:
        return _json(404, {"error": "not found"})  # no password set: the page does not exist
    if not _admin_signed_in(request):
        return _json(
            401, {"error": "sign in required"}, {"WWW-Authenticate": 'Basic realm="bus map admin"'}
        )
    return HTMLResponse(admin_html(admin_payload()), headers={"Cache-Control": "no-store"})


@app.get("/api/{rest:path}")
def api_not_found(rest: str) -> JSONResponse:
    return _json(404, {"error": "not found"})


# The map itself. Mounted last so the /api/ and /healthz routes above win.
app.mount("/", StaticFiles(directory=str(PUBLIC_DIR), html=True), name="public")


if __name__ == "__main__":
    host = os.environ.get("HOST", "127.0.0.1")  # 0.0.0.0 inside a container
    port = int(os.environ.get("PORT", "8080"))
    print(f"Bus map prototype on http://{host}:{port}")
    # One worker: the rate limiter and the status counters live in this process.
    uvicorn.run(app, host=host, port=port, workers=1, log_level="info")
