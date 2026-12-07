"""Live aircraft over Israel: positions from the community ADS-B feed (adsb.lol),
the Israeli aircraft registry (built by tools/fetch_aircraft_db.py), and the
derived fields the dashboard needs (operator, phase, distance to Ben Gurion).

Positions only: the free ADS-B feed has no schedules, so on-time status is a
separate, optional schedule feed (see schedule_status)."""
from __future__ import annotations

import json
import math
import urllib.request
from collections import Counter
from pathlib import Path

ADSB_POINT = "https://api.adsb.lol/v2/point/{lat}/{lon}/{radius}"
UA = "sky-over-israel/1.0 (personal dashboard)"
CENTER = (31.6, 34.9)        # middle of Israel
RADIUS_NM = 250              # the feed's maximum radius
TLV = (32.0114, 34.8867)     # Ben Gurion airport (LLBG)

# Callsign prefixes confirmed against live traffic (the Israeli registration
# 4X-IHA is listed as airHaifa in the registry, and it flies as HFA704).
OPERATORS = {
    "ELY": "El Al",
    "HFA": "Air Haifa",
    "AIZ": "Arkia",
}
EMERGENCY_SQUAWKS = {"7500", "7600", "7700"}


def haversine_nm(a: tuple[float, float], b: tuple[float, float]) -> float:
    r = 3440.065
    la1, lo1, la2, lo2 = map(math.radians, (a[0], a[1], b[0], b[1]))
    h = math.sin((la2 - la1) / 2) ** 2 + math.cos(la1) * math.cos(la2) * math.sin((lo2 - lo1) / 2) ** 2
    return 2 * r * math.asin(math.sqrt(h))


COMPASS = ["north", "north-north-east", "north-east", "east-north-east", "east",
           "east-south-east", "south-east", "south-south-east", "south",
           "south-south-west", "south-west", "west-south-west", "west",
           "west-north-west", "north-west", "north-north-west"]


def bearing_deg(a: tuple[float, float], b: tuple[float, float]) -> float:
    """Initial compass bearing from a to b, in degrees clockwise from north."""
    la1, lo1, la2, lo2 = map(math.radians, (a[0], a[1], b[0], b[1]))
    x = math.sin(lo2 - lo1) * math.cos(la2)
    y = math.cos(la1) * math.sin(la2) - math.sin(la1) * math.cos(la2) * math.cos(lo2 - lo1)
    return (math.degrees(math.atan2(x, y)) + 360) % 360


def where_text(dist_nm: float, bearing: float) -> str:
    """Plain-language position relative to Ben Gurion, e.g. '42 nm (78 km) north-west of Ben Gurion'."""
    if dist_nm < 1:
        return "at Ben Gurion airport"
    direction = COMPASS[round(bearing / 22.5) % 16]
    return f"{round(dist_nm)} nm ({round(dist_nm * 1.852)} km) {direction} of Ben Gurion"


def fetch_live(timeout: float = 8.0) -> tuple[list[dict], int | None]:
    url = ADSB_POINT.format(lat=CENTER[0], lon=CENTER[1], radius=RADIUS_NM)
    req = urllib.request.Request(url, headers={"User-Agent": UA})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        data = json.load(resp)
    return data.get("ac") or [], data.get("now")


def load_registry(path: Path) -> dict[str, dict]:
    """Israeli registrations keyed by ICAO hex. Empty if the file hasn't been built yet."""
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return {}
    return {a["hex"]: a for a in data.get("aircraft", [])}


def normalize(ac: dict, registry: dict[str, dict]) -> dict | None:
    lat, lon = ac.get("lat"), ac.get("lon")
    if lat is None or lon is None:
        return None
    hex_ = (ac.get("hex") or "").lower()
    reg = (ac.get("r") or "").strip()
    flight = (ac.get("flight") or "").strip()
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
    israeli = reg.startswith("4X-") or bool(entry)
    group = "el_al" if prefix == "ELY" else ("israeli" if israeli else "foreign")
    operator = OPERATORS.get(prefix) or (entry.get("owner") if israeli else None)

    dist = haversine_nm((lat, lon), TLV)
    where = where_text(dist, bearing_deg(TLV, (lat, lon)))
    if on_ground:
        phase = "On ground"
    elif dist <= 40 and alt <= 10000 and baro < 0:
        phase = "Inbound TLV"
    elif dist <= 40 and alt <= 10000 and baro > 0:
        phase = "Leaving TLV"
    else:
        phase = "Enroute"
    eta = round(dist / gs * 60) if phase == "Inbound TLV" and gs > 0 else None

    return {
        "hex": hex_,
        "reg": reg or None,
        "flight": flight or None,
        "type": ac.get("t") or entry.get("type"),
        "model": entry.get("model"),
        "operator": operator,
        "group": group,
        "israeli": israeli,
        "owner": entry.get("owner"),
        "lat": round(lat, 4),
        "lon": round(lon, 4),
        "alt": int(alt),
        "on_ground": on_ground,
        "gs": round(gs),
        "track": round(float(track)) % 360,
        "squawk": squawk or None,
        "emergency": emergency,
        "baro": round(baro),
        "dist_tlv": round(dist, 1),
        "where": where,
        "phase": phase,
        "eta_min": eta,
        # Low descent near Ben Gurion: used to count approximate arrivals.
        "low_descent": dist <= 6 and 0 < alt <= 1500 and baro <= 0 and not on_ground,
    }


def altitude_band(p: dict) -> str:
    if p["on_ground"]:
        return "Ground"
    a = p["alt"]
    if a < 5000:
        return "Under 5k ft"
    if a < 15000:
        return "5–15k ft"
    if a < 25000:
        return "15–25k ft"
    if a < 35000:
        return "25–35k ft"
    return "35k ft+"


BANDS = ["Ground", "Under 5k ft", "5–15k ft", "15–25k ft", "25–35k ft", "35k ft+"]


def summarize(planes: list[dict]) -> dict:
    groups = Counter(p["group"] for p in planes)
    bands = Counter(altitude_band(p) for p in planes)
    operators = Counter(p["operator"] for p in planes if p["israeli"] and p["operator"])
    return {
        "total": len(planes),
        "israeli": sum(1 for p in planes if p["israeli"]),
        "el_al": groups.get("el_al", 0),
        "other_israeli": groups.get("israeli", 0),
        "foreign": groups.get("foreign", 0),
        "inbound_tlv": sum(1 for p in planes if p["israeli"] and p["phase"] == "Inbound TLV"),
        "emergencies": sum(1 for p in planes if p["emergency"]),
        "on_ground": sum(1 for p in planes if p["on_ground"]),
        "bands": [{"label": b, "count": bands.get(b, 0)} for b in BANDS],
        "operators": [{"label": k, "count": v} for k, v in operators.most_common()],
    }


def schedule_status() -> dict:
    """On-time status needs scheduled and estimated times, which ADS-B does not carry.
    Until a schedule provider is connected, the dashboard says so rather than guessing."""
    return {
        "connected": False,
        "message": "On-time status is not connected yet. It needs a flight-timetable service, "
                   "because the live radar only shows where planes are, not when they were due. "
                   "Once a timetable key is added, this table fills in with scheduled and actual times.",
    }
