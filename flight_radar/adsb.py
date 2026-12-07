"""Client for the adsb.lol aircraft API. No Streamlit here, so it can be tested alone.

Every call returns plain Python data, or ``None`` when the request failed. An empty
list or dict means the API answered with nothing, so the caller can tell the two apart.
"""

from __future__ import annotations

import logging
import threading
import time
from collections.abc import Callable
from typing import Any

import pandas as pd
import requests

log = logging.getLogger(__name__)

BASE_URL = "https://api.adsb.lol"
TIMEOUT_S = 8
ROUTE_TTL_S = 3600
USER_AGENT = "funwithdata-flight-radar/1.0"
NUMERIC_FIELDS = ("lat", "lon", "alt_baro", "gs", "track")
REQUIRED_FIELDS = (*NUMERIC_FIELDS, "hex", "flight", "r", "t")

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


def routes(callsigns: list[str]) -> dict[str, dict] | None:
    """Origin and destination airports for each callsign. ``None`` if the request failed."""
    if not callsigns:
        return {}
    body = {"planes": [{"callsign": c, "lat": 0, "lng": 0} for c in callsigns]}
    payload = _request("POST", "/api/0/routeset", json=body)
    if payload is None:
        return None
    return parse_routes(payload)


def parse_routes(payload: Any) -> dict[str, dict]:
    """Route records keyed by callsign.

    The API answers either with a list of route objects that carry a ``callsign``, or with
    a dict keyed by callsign, whose values are a route object or a one-item list of them.
    """
    if isinstance(payload, list):
        items = [(item.get("callsign"), item) for item in payload if isinstance(item, dict)]
    elif isinstance(payload, dict):
        items = []
        for callsign, info in payload.items():
            if isinstance(info, list):
                info = info[0] if info else None
            items.append((callsign, info))
    else:
        return {}

    found: dict[str, dict] = {}
    for callsign, info in items:
        if callsign and isinstance(info, dict) and info.get("_airports"):
            found[str(callsign).strip()] = info
    return found


def route_summary(route: dict) -> dict[str, str]:
    """Origin and destination codes and names, from a route record."""
    airports = route.get("_airports") or []
    origin = airports[0] if len(airports) > 0 else {}
    destination = airports[1] if len(airports) > 1 else {}
    return {
        "From": origin.get("iata") or "???",
        "From_Name": origin.get("name") or "Unknown",
        "To": destination.get("iata") or "???",
        "To_Name": destination.get("name") or "Unknown",
    }


class RouteCache:
    """Origin and destination per callsign, shared by every visitor.

    A flight without a known route is remembered too, so it is not asked for again on
    every refresh. A failed request caches nothing, so it is retried next time.
    """

    def __init__(self, fetch: Callable[[list[str]], dict[str, dict] | None] = routes) -> None:
        self._fetch = fetch
        self._lock = threading.Lock()
        self._entries: dict[str, tuple[float, dict | None]] = {}

    def lookup(self, callsigns: list[str]) -> dict[str, dict]:
        """Route summaries (see ``route_summary``) for the callsigns that have one."""
        now = time.time()
        with self._lock:
            missing = [c for c in callsigns if self._stale(c, now)]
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
    for column in REQUIRED_FIELDS:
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
