"""Client for the adsb.lol aircraft API and the adsbdb route lookup. No Streamlit here, so it can be tested alone.

Every call returns plain Python data, or ``None`` when the request failed. An empty
list or dict means the API answered with nothing, so the caller can tell the two apart.
"""

from __future__ import annotations

import logging
import math
import re
import threading
import time
from collections.abc import Callable
from typing import Any
from urllib.parse import quote

import pandas as pd
import requests

log = logging.getLogger(__name__)

BASE_URL = "https://api.adsb.lol"
ROUTE_URL = "https://api.adsbdb.com/v0/callsign/{callsign}"
TIMEOUT_S = 8
ROUTE_TTL_S = 3600
MAX_ROUTE_LOOKUPS = 30  # per refresh, so a busy sky cannot flood the route service
USER_AGENT = "funwithdata-flight-radar/1.0"
NUMERIC_FIELDS = ("lat", "lon", "alt_baro", "gs", "track")
OPTIONAL_FIELDS = ("baro_rate", "geom_rate", "squawk", "seen_pos", "seen", "emergency")
REQUIRED_FIELDS = (*NUMERIC_FIELDS, "hex", "flight", "r", "t")
# ICAO codes of Israeli carriers, checked against adsbdb's airline table (country IL there):
# ELY El Al, AIZ Arkia, ISR Israir, ERO Sun d'Or. HFA Air Haifa (IATA E2) is not in adsbdb; its code
# comes from the Wikipedia/CAPA airline profile and 4X-IHA flies as HFA704. SDR is NOT Israeli:
# it is City Airline of Sweden (callsign SWEDESTAR), which this list used to count as Sun d'Or.
ISRAELI_PREFIXES = ("ELY", "AIZ", "ISR", "ERO", "HFA")
# Israel's block of ICAO 24-bit aircraft addresses (ICAO Annex 10): 738000 to 73FFFF.
ISRAELI_HEX_RANGE = (0x738000, 0x73FFFF)
TLV = (32.0114, 34.8867)  # Ben Gurion airport

_session = requests.Session()
_session.headers["User-Agent"] = USER_AGENT


def _request(method: str, path: str, **kwargs: Any) -> Any | None:
    try:
        response = _session.request(method, BASE_URL + path, timeout=TIMEOUT_S, **kwargs)
        response.raise_for_status()
        return response.json()
    except (requests.RequestException, ValueError) as exc:
        log.warning("adsb.lol %s %s failed: %s", method, path, exc)
        return None


def _aircraft(payload: Any | None) -> list[dict] | None:
    if payload is None:
        return None
    if not isinstance(payload, dict):
        return []
    return [a for a in (payload.get("ac") or []) if isinstance(a, dict)]


def nearby(lat: float, lon: float, radius_nm: int) -> list[dict] | None:
    """Aircraft within ``radius_nm`` nautical miles of a point."""
    return _aircraft(_request("GET", f"/v2/point/{lat:.4f}/{lon:.4f}/{radius_nm}"))


def military() -> list[dict] | None:
    """Military aircraft that the feed currently sees, worldwide."""
    return _aircraft(_request("GET", "/v2/mil"))


def _route_lookup(callsign: str) -> tuple[bool, dict | None]:
    """``(answered, flightroute)``. ``answered`` is False when the request failed."""
    try:
        response = _session.get(ROUTE_URL.format(callsign=quote(callsign)), timeout=TIMEOUT_S)
        if response.status_code == 404:  # the service does not know this callsign
            return True, None
        response.raise_for_status()
        flightroute = response.json().get("response", {}).get("flightroute")
        return True, flightroute if isinstance(flightroute, dict) else None
    except (requests.RequestException, ValueError, AttributeError) as exc:
        log.warning("route lookup for %s failed: %s", callsign, exc)
        return False, None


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

    def lookup(self, callsigns: list[str]) -> dict[str, dict]:
        """Route summaries (see ``route_summary``) for the callsigns that have one."""
        now = time.time()
        with self._lock:
            missing = [c for c in callsigns if is_route_callsign(c) and self._stale(c, now)][
                :MAX_ROUTE_LOOKUPS
            ]
        if missing:
            fetched = self._fetch(missing)  # the network call happens outside the lock
            if fetched is not None:
                with self._lock:
                    for c in missing:
                        route = fetched.get(c)
                        self._entries[c] = (now, route_summary(route) if route else None)
        with self._lock:
            return {c: self._entries[c][1] for c in callsigns if self._has_route(c)}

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
    df = pd.DataFrame(records)
    for column in (*REQUIRED_FIELDS, *OPTIONAL_FIELDS):
        if column not in df.columns:
            df[column] = None

    df["on_ground"] = df["alt_baro"].astype(str).eq("ground")
    for column in NUMERIC_FIELDS:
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
    if frame.empty or not str(query or "").strip():
        return pd.Series(True, index=frame.index)
    q = " ".join(str(query).casefold().split())
    blob = pd.Series("", index=frame.index, dtype="object")
    for col in columns:
        if col in frame.columns:
            blob = blob.str.cat(frame[col].fillna("").astype(str).str.casefold(), sep=" ")
    return blob.str.contains(q, regex=False)
