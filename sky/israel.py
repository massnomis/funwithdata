"""Israeli aircraft knowledge shared by the planes and flights apps.

One implementation of: the Israeli aircraft registry lookup (built from the public
4X- registration database by planes/tools/fetch_aircraft_db.py into the shared data
directory), the "why is this plane Israeli" rule, the position-in-words text relative
to Ben Gurion, altitude bands, the TLV flight phase (inbound / leaving / enroute) and
the minutes-to-land estimate, and the dashboard summary counts (bands, operators).

Plain Python data in and out, standard library only. No Streamlit, no pandas.

Both apps keep their own names for these (planes/feeds.py re-exports them,
flight_radar/israel.py is an alias), so this module is the one place to fix a rule.
"""

from __future__ import annotations

import json
import math
import os
import re
from collections import Counter
from pathlib import Path

TLV = (32.0114, 34.8867)  # Ben Gurion airport (LLBG)

# Israeli airlines by ICAO callsign prefix. Checked against adsbdb's airline table
# (api.adsbdb.com/v0/airline/<code>): ELY El Al, AIZ Arkia, ISR Israir and ERO Sun d'Or are all
# country IL there. HFA (Air Haifa, IATA E2) is not in adsbdb; its ICAO code comes from the
# Wikipedia/CAPA airline profile, and 4X-IHA, listed as airHaifa in the registry, flies as HFA704.
# SDR is NOT Israeli: it is City Airline of Sweden (callsign SWEDESTAR), not Sun d'Or.
ISRAELI_AIRLINES = {
    "ELY": "El Al",
    "AIZ": "Arkia",
    "ISR": "Israir",
    "ERO": "Sun d'Or",
    "HFA": "Air Haifa",
    "AYT": "Ayit Aviation",  # domestic airline, Rosh Pinna (ICAO AYT, callsign AYIT)
    "ICL": "Challenge Airlines",  # Israeli cargo airline, formerly CAL Cargo (ICAO ICL, callsign CAL)
}

# Cargo carriers seen around Israel and the world, not Israeli airlines themselves:
# Challenge Airlines IL is already in ISRAELI_AIRLINES; Atlas Air (US) flies freighters to TLV.
CARGO_AIRLINES = {
    "ICL": "Challenge Airlines",
    "GTI": "Atlas Air",
}

# Israel's block of ICAO 24-bit aircraft addresses (ICAO Annex 10, Vol. III): 738000 to 73FFFF.
ISRAELI_HEX_RANGE = (0x738000, 0x73FFFF)

EMERGENCY_SQUAWKS = {"7500", "7600", "7700"}
NOTABLE_SQUAWKS = EMERGENCY_SQUAWKS | {
    "7400",
    "7777",
}  # 7400 lost drone link, 7777 military intercept

BANDS = ["Ground", "Under 5k ft", "5–15k ft", "15–25k ft", "25–35k ft", "35k ft+"]

COMPASS = [
    "north",
    "north-north-east",
    "north-east",
    "east-north-east",
    "east",
    "east-south-east",
    "south-east",
    "south-south-east",
    "south",
    "south-south-west",
    "south-west",
    "west-south-west",
    "west",
    "west-north-west",
    "north-west",
    "north-north-west",
]

# The registry is shared data: one file for both apps, next to the shared quota and
# OpenSky snapshot. Env var first, then the shared directory, then a checkout-local copy.
SHARED_REGISTRY = Path.home() / "funwithdata-data" / "israeli_registry.json"
LOCAL_REGISTRY = Path(__file__).resolve().parents[1] / "planes" / "data" / "israeli_registry.json"
SHARED_OWNERS = Path.home() / "funwithdata-data" / "israeli_owners.json"


def registry_path() -> Path:
    """Where the Israeli registry is: $ISRAELI_REGISTRY, the shared data dir, or the checkout."""
    override = os.environ.get("ISRAELI_REGISTRY", "").strip()
    if override:
        return Path(override)
    if SHARED_REGISTRY.exists():
        return SHARED_REGISTRY
    return LOCAL_REGISTRY


def load_owners(path: Path | None = None) -> dict[str, dict]:
    """4X- registration -> owner/address/country, from the shared owners file (fetch_owners.py)."""
    try:
        data = json.loads((path or SHARED_OWNERS).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    owners = data.get("owners", {})
    return {k.upper(): v for k, v in owners.items() if v.get("owner")}


def load_registry(path: Path | None = None) -> dict[str, dict]:
    """Israeli registrations keyed by ICAO hex. Empty if the file hasn't been built yet.

    Owners from the shared owners file (airport-data.com) fill in registration entries
    where the ADS-B Exchange database has no owner."""
    try:
        data = json.loads((path or registry_path()).read_text(encoding="utf-8"))
    except FileNotFoundError:
        return {}
    except (OSError, ValueError):
        return {}
    owners = load_owners()
    out = {}
    for a in data.get("aircraft", []):
        if not a.get("hex"):
            continue
        entry = dict(a)
        if not entry.get("owner"):
            found = owners.get((entry.get("reg") or "").upper()) or {}
            if found.get("owner"):
                entry["owner"] = found["owner"]
                entry["owner_country"] = found.get("country")
                entry["owner_source"] = "airport-data.com"
        out[entry["hex"]] = entry
    return out


# Entity classification for fleets: what kind of owner an aircraft belongs to.
_AIRLINE_PATTERNS = (
    "el al",
    "arkia",
    "israir",
    "sun d'or",
    "sundor",
    "air haifa",
    "airhaifa",
    "ayit",
    "challenge",
    "cal cargo",
)
_CARGO_PATTERNS = ("cargo", "atlas air", "fedex", "ups ", "dhl")
_GOV_PATTERNS = (
    "ministry of defen",
    "ministry of defence",
    "idf",
    "israel defense",
    "israel defence",
    "state of israel",
    "police",
    "air force",
    "government",
)


def classify_owner(owner: str | None) -> str:
    """'airline', 'cargo', 'government', 'private', 'company' or 'unknown'."""
    text = (owner or "").strip().lower()
    if not text:
        return "unknown"
    if "private" in text or "individual" in text:
        return "private"
    if any(p in text for p in _GOV_PATTERNS):
        return "government"
    if any(p in text for p in _AIRLINE_PATTERNS) and not "cargo" in text:
        return "airline"
    if any(p in text for p in _CARGO_PATTERNS):
        return "cargo"
    return "company"


def entity_key(owner: str | None) -> str:
    """A grouping key for an owner string: lower-case, punctuation and 'ltd'/'llc' noise dropped."""
    text = re.sub(r"[^\w\u0590-\u05ff ]+", " ", (owner or "").lower())
    words = [w for w in text.split() if w not in ("ltd", "ltda", "llc", "inc", "co", "the")]
    key = " ".join(words)
    return _ENTITY_ALIASES.get(key, key)


# Owner strings that name the same entity; keys are the output of the normalisation above.
_ENTITY_ALIASES = {
    "el al israel airlines": "el al",
    "el al israel airlines ltd": "el al",
    "el al israel": "el al",
    "arkia israel airlines": "arkia",
    "arkia israel airlines ltd": "arkia",
    "arkia israel": "arkia",
    "israir airlines": "israir",
    "israir airlines ltd": "israir",
    "sun d or": "sun d'or",
    "sundor": "sun d'or",
    "airhaifa": "air haifa",
    "air haifa ltd": "air haifa",
    "ayit aviation and tourism": "ayit aviation",
}


def fleets(registry: dict[str, dict]) -> list[dict]:
    """Registry aircraft grouped by owner entity, biggest fleet first.

    Each fleet: label, kind (classify_owner), count, types (most common first), hexes."""
    groups: dict[str, list[dict]] = {}
    for entry in registry.values():
        name = (entry.get("owner") or "").strip()
        key = entity_key(name)
        groups.setdefault(key, []).append(entry)
    result = []
    for key, entries in groups.items():
        label = (entries[0].get("owner") or "").strip() or "Unknown owner"
        types = Counter(a.get("type") or a.get("model") or "?" for a in entries)
        result.append(
            {
                "key": key or "unknown",
                "label": label if key else "Unknown owner",
                "kind": classify_owner(label) if key else "unknown",
                "count": len(entries),
                "types": [t for t, _ in types.most_common()],
                "hexes": sorted(a["hex"] for a in entries),
            }
        )
    result.sort(key=lambda f: (-f["count"], f["label"].lower()))
    return result


def hex_is_israeli(hex_: str) -> bool:
    try:
        return ISRAELI_HEX_RANGE[0] <= int(hex_, 16) <= ISRAELI_HEX_RANGE[1]
    except (TypeError, ValueError):
        return False


def israeli_reason(hex_: str, reg: str, prefix: str, in_registry: bool) -> str | None:
    """Why an aircraft counts as Israeli, or None. Any one rule is enough."""
    if reg.upper().startswith("4X-"):
        return "4X- tail number"
    if in_registry:
        return "Israeli registry"
    if hex_is_israeli(hex_):
        return "Israeli ICAO address block"
    if prefix in ISRAELI_AIRLINES:
        return f"{ISRAELI_AIRLINES[prefix]} flight code"
    return None


def haversine_nm(a: tuple[float, float], b: tuple[float, float]) -> float:
    r = 3440.065
    la1, lo1, la2, lo2 = map(math.radians, (a[0], a[1], b[0], b[1]))
    h = (
        math.sin((la2 - la1) / 2) ** 2
        + math.cos(la1) * math.cos(la2) * math.sin((lo2 - lo1) / 2) ** 2
    )
    return 2 * r * math.asin(math.sqrt(h))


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


def altitude_band(alt_ft: float, on_ground: bool = False) -> str:
    """Which altitude band an aircraft is in, as on the planes dashboard."""
    if on_ground:
        return "Ground"
    if alt_ft < 5000:
        return "Under 5k ft"
    if alt_ft < 15000:
        return "5–15k ft"
    if alt_ft < 25000:
        return "15–25k ft"
    if alt_ft < 35000:
        return "25–35k ft"
    return "35k ft+"


def phase(dist_nm: float, alt_ft: float, baro_rate: float, on_ground: bool) -> str:
    """'Inbound TLV', 'Leaving TLV', 'Enroute' or 'On ground', the planes dashboard's rule."""
    if on_ground:
        return "On ground"
    if dist_nm <= 40 and alt_ft <= 10000 and baro_rate < 0:
        return "Inbound TLV"
    if dist_nm <= 40 and alt_ft <= 10000 and baro_rate > 0:
        return "Leaving TLV"
    return "Enroute"


def eta_minutes(dist_nm: float, ground_speed_kt: float) -> int | None:
    """Rounded minutes to cover the distance at that speed, or None without a speed."""
    if ground_speed_kt <= 0:
        return None
    return round(dist_nm / ground_speed_kt * 60)


def summarize(planes: list[dict]) -> dict:
    """The dashboard summary: totals, groups, altitude bands and Israeli operators.

    Expects normalized plane dicts with the keys produced by planes/feeds.normalize:
    group, israeli, operator, phase, emergency, on_ground, alt."""
    groups = Counter(p["group"] for p in planes)
    bands = Counter(
        altitude_band(p["alt"], p["on_ground"])
        for p in planes
        if "alt" in p and "on_ground" in p
    )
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
