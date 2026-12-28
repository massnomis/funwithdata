"""Live aircraft over Israel: positions from the community ADS-B feed (adsb.lol),
the Israeli aircraft registry (built by tools/fetch_aircraft_db.py), and the
derived fields the dashboard needs (operator, phase, distance to Ben Gurion).

Positions come through the shared paced client in sky/adsb.py (the same one the flights
app uses), so both apps on this machine spend one adsb.lol quota and share live cells.
Positions only: the free ADS-B feed has no schedules; on-time status comes from the
Airports Authority table (timetable.py)."""

from __future__ import annotations

import json
import logging
import os
import re
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))  # the repo root, for the shared sky package

from sky import adsb  # noqa: E402
from sky.israel import (  # noqa: E402
    EMERGENCY_SQUAWKS,
    ISRAELI_AIRLINES,
    NOTABLE_SQUAWKS,
    TLV,
    bearing_deg,
    eta_minutes,
    haversine_nm,
    israeli_reason,
    phase,
    where_text,
)

log = logging.getLogger(__name__)

# Live positions from ziondata-core (shared/aircraft.py, B6), guarded like
# the other apps' shared imports: a container with only the app folder
# stays on the direct adsb.lol path.
try:
    from shared import aircraft as aircraft_core
except ImportError:  # no shared package: positions stay on adsb.lol
    aircraft_core = None  # type: ignore[assignment]
    if os.environ.get("ZIONDATA_AIRCRAFT_SOURCE", "file").strip().lower() != "file":
        log.warning(
            "ZIONDATA_AIRCRAFT_SOURCE is set but shared/aircraft.py is not "
            "importable; serving the direct adsb.lol path"
        )

UA = "sky-over-israel/1.0 (personal dashboard)"
CENTER = (31.6, 34.9)  # middle of Israel
RADIUS_NM = 250  # the feed's maximum radius
ROUTE_URL = "https://api.adsbdb.com/v0/callsign/{callsign}"


def fetch_live() -> tuple[list[dict] | None, int | None]:
    """Aircraft near the centre, and the feed time in epoch ms.

    Source switch (shared/aircraft.py, B6): ``file`` (default) is the
    direct adsb.lol call through the paced shared client (sky/adsb.py),
    exactly as before, and core is never called. ``core`` serves
    ziondata-core's validated snapshot with feed_time from core's own
    source_time (no adsb.lol quota spent); on any rejection it falls
    through to the legacy call, still quota-guarded, so the caller's
    paced-vs-failed logic (adsb.last_call) only ever reflects real
    adsb.lol requests. ``shadow`` serves legacy and logs how core
    differs. Returns (None, None) when pacing says wait or the legacy
    request failed; the caller keeps its last good snapshot.
    """
    mode = aircraft_core.source_mode() if aircraft_core is not None else "file"
    if mode == "core" and aircraft_core is not None:
        try:
            core = aircraft_core.fetch_live(CENTER[0], CENTER[1], RADIUS_NM)
        except Exception as exc:
            if "backoff" not in str(exc):
                log.warning("aircraft core unavailable (%s); falling back to adsb.lol", exc)
        else:
            return core.records, int(core.source_time * 1000)
    records = adsb.nearby(CENTER[0], CENTER[1], RADIUS_NM)
    if mode == "shadow" and aircraft_core is not None:
        try:
            aircraft_core.shadow_compare_live(CENTER[0], CENTER[1], RADIUS_NM, records)
        except Exception:
            log.exception("aircraft shadow compare failed")
    if records is None:
        return None, None
    return records, int(time.time() * 1000)


_AIRLINE_CALLSIGN = re.compile(r"^[A-Z]{3}\d{1,4}[A-Z]?$")


def fetch_route(callsign: str, timeout: float = 6.0) -> tuple[bool, dict | None]:
    """(answered, route) from adsbdb. A 404 is an answer: no route known for this callsign."""
    req = urllib.request.Request(
        ROUTE_URL.format(callsign=urllib.parse.quote(callsign)), headers={"User-Agent": UA}
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            fr = json.load(resp).get("response") or {}
    except urllib.error.HTTPError as exc:
        return exc.code == 404, None
    except Exception:
        return False, None
    fr = fr.get("flightroute") if isinstance(fr, dict) else None
    if not isinstance(fr, dict):
        return True, None
    o, d, a = fr.get("origin") or {}, fr.get("destination") or {}, fr.get("airline") or {}
    return True, {
        "flight_iata": fr.get("callsign_iata") or None,
        "airline": a.get("name") or None,
        "from": o.get("iata_code") or o.get("icao_code"),
        "from_name": o.get("name"),
        "from_city": o.get("municipality"),
        "to": d.get("iata_code") or d.get("icao_code"),
        "to_name": d.get("name"),
        "to_city": d.get("municipality"),
    }


class RouteCache:
    """Origin, destination and airline per callsign from adsbdb, filled in the background.

    The live snapshot never waits for it: planes whose route is not cached yet simply have none
    until the next refresh. At most ``MAX_PER_PASS`` new callsigns are asked for per pass, a second
    apart, nearest-to-Ben-Gurion first, so a busy sky cannot flood the service. A callsign with no
    route is remembered for an hour, a failed request is retried after ten minutes."""

    TTL_S, MISS_TTL_S, FAIL_TTL_S, MAX_PER_PASS = 6 * 3600, 3600, 600, 12

    def __init__(self, fetch=fetch_route) -> None:
        self._fetch = fetch
        self._lock = threading.Lock()
        self._busy = False
        self._items: dict[str, tuple[float, dict | None]] = {}

    def get(self, callsign: str) -> dict | None:
        with self._lock:
            entry = self._items.get(callsign)
        return entry[1] if entry else None

    def want(self, callsigns: list[str]) -> None:
        """Start a background pass for callsigns not cached (or expired). Returns at once."""
        now = time.time()
        with self._lock:
            todo = [
                c
                for c in dict.fromkeys(callsigns)
                if _AIRLINE_CALLSIGN.match(c) and (c not in self._items or self._items[c][0] <= now)
            ][: self.MAX_PER_PASS]
            if not todo or self._busy:
                return
            self._busy = True
        threading.Thread(target=self._run, args=(todo,), name="route-lookup", daemon=True).start()

    def _run(self, todo: list[str]) -> None:
        try:
            for i, cs in enumerate(todo):
                if i:
                    time.sleep(1.0)
                ok, route = self._fetch(cs)
                ttl = (self.TTL_S if route else self.MISS_TTL_S) if ok else self.FAIL_TTL_S
                with self._lock:
                    self._items[cs] = (time.time() + ttl, route)
        finally:
            with self._lock:
                self._busy = False


def normalize(ac: dict, registry: dict[str, dict]) -> dict | None:
    lat, lon = ac.get("lat"), ac.get("lon")
    if lat is None or lon is None:
        return None
    hex_ = (ac.get("hex") or "").lower()
    reg = (ac.get("r") or "").strip()
    flight = (ac.get("flight") or "").strip()
    if not any(c.isalnum() for c in flight):
        flight = ""  # a transponder with no callsign set sends "@@@@@@@@"
    prefix = flight[:3].upper() if len(flight) >= 3 and flight[:3].isalpha() else ""

    alt_raw = ac.get("alt_baro")
    on_ground = alt_raw == "ground"
    if on_ground:
        alt = 0
    elif isinstance(alt_raw, (int, float)):
        alt = alt_raw
    else:
        alt = ac.get("alt_geom") or 0

    gs = float(ac.get("gs") or 0)
    track = ac.get("track")
    if track is None:
        track = ac.get("true_heading") or ac.get("mag_heading") or 0
    baro = float(ac.get("baro_rate") or ac.get("geom_rate") or 0)
    squawk = ac.get("squawk") or ""
    emergency = squawk in EMERGENCY_SQUAWKS or (ac.get("emergency") not in (None, "none"))

    entry = registry.get(hex_) or {}
    why = israeli_reason(hex_, reg, prefix, bool(entry))
    israeli = why is not None
    group = "el_al" if prefix == "ELY" else ("israeli" if israeli else "foreign")
    operator = ISRAELI_AIRLINES.get(prefix) or (entry.get("owner") if israeli else None)

    dist = haversine_nm((lat, lon), TLV)
    where = where_text(dist, bearing_deg(TLV, (lat, lon)))
    flight_phase = phase(dist, alt, baro, on_ground)
    eta = eta_minutes(dist, gs) if flight_phase == "Inbound TLV" else None

    return {
        "hex": hex_,
        "reg": reg or None,
        "flight": flight or None,
        "type": ac.get("t") or entry.get("type"),
        "model": entry.get("model"),
        "operator": operator,
        "group": group,
        "israeli": israeli,
        "israeli_why": why,
        "owner": entry.get("owner"),
        "military": bool(entry.get("military")),
        "lat": round(lat, 4),
        "lon": round(lon, 4),
        "alt": int(alt),
        "on_ground": on_ground,
        "gs": round(gs),
        "track": round(float(track)) % 360,
        "squawk": squawk or None,
        "squawk_notable": squawk in NOTABLE_SQUAWKS,
        "seen_s": round(
            float(ac["seen_pos"] if ac.get("seen_pos") is not None else (ac.get("seen") or 0)), 1
        ),
        "emergency": emergency,
        "baro": round(baro),
        "dist_tlv": round(dist, 1),
        "where": where,
        "phase": flight_phase,
        "eta_min": eta,
        # Low descent near Ben Gurion: used to count approximate arrivals.
        "low_descent": dist <= 6 and 0 < alt <= 1500 and baro <= 0 and not on_ground,
    }
