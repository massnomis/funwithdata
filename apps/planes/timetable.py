"""Israel Airports Authority flight table (data.gov.il), for on-time status. Standard library only.

Resource e83f763b-b7d7-479e-b172-ae981ddc6de5 ("מאגר טיסות"), read through the official datastore
API; licence as published on data.gov.il ("Other (Open)"). It covers a rolling window of a few days.

A plane is matched to a scheduled leg by airline and flight number, to the leg nearest now, within
12 hours. Callsigns with no known airline code are not matched rather than guessed.
"""

from __future__ import annotations

import json
import re
import urllib.parse
import urllib.request
from datetime import datetime, timedelta

RESOURCE_ID = "e83f763b-b7d7-479e-b172-ae981ddc6de5"
DATASTORE = "https://data.gov.il/api/3/action/datastore_search"
UA = "sky-over-israel/1.0 (personal dashboard)"
TIMEOUT_S = 30
MATCH_WINDOW = timedelta(hours=12)

# ICAO airline code (start of a callsign) -> IATA code (start of a flight number).
ICAO_TO_IATA = {
    "ELY": "LY",
    "AIZ": "IZ",
    "ISR": "6H",
    "AMX": "AM",
    "DAL": "DL",
    "UAL": "UA",
    "AAL": "AA",
    "BAW": "BA",
    "DLH": "LH",
    "AFR": "AF",
    "KLM": "KL",
    "SAS": "SK",
    "THY": "TK",
    "UAE": "EK",
    "ETD": "EY",
    "QTR": "QR",
    "RYR": "FR",
    "EZY": "U2",
    "WZZ": "W6",
    "PGT": "PC",
    "SWR": "LX",
    "AUA": "OS",
    "ACA": "AC",
    "MSR": "MS",
    "ETH": "ET",
    "HFA": "E2",  # Air Haifa
    "ERO": "2U",  # Sun d'Or; the table often files these as LY instead, so a match can be absent
    "BBG": "BZ",  # Bluebird Airways (Greece). A TLV operator, not an Israeli carrier.
}
# IAA CHRMINE values. FINAL means the published time is confirmed, not that the aircraft is on approach.
STATUS_TEXT = {
    "ON TIME": "On time",
    "NOT FINAL": "Time not confirmed",
    "DEPARTED": "Departed",
    "LANDED": "Landed",
    "FINAL": "Time confirmed",
    "CANCELED": "Cancelled",
    "CANCELLED": "Cancelled",
    "DELAYED": "Delayed",
    "LANDING": "Landing",
}


def status_text(raw: str | None) -> str:
    key = str(raw or "").strip().upper()
    if not key or key == "NONE":
        return ""
    return STATUS_TEXT.get(key, str(raw).strip().title())


_IATA = set(ICAO_TO_IATA.values())
_ICAO_CS = re.compile(r"^([A-Z]{3})(\d{1,4})[A-Z]?$")
_IATA_CS = re.compile(r"^([A-Z0-9]{2})(\d{1,4})$")


def fetch(timeout: float = TIMEOUT_S) -> list[dict]:
    """The legs in the table, parsed. Raises on network errors or an unsuccessful answer."""
    url = DATASTORE + "?" + urllib.parse.urlencode({"resource_id": RESOURCE_ID, "limit": 5000})
    req = urllib.request.Request(url, headers={"User-Agent": UA})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        doc = json.load(resp)
    if not doc.get("success"):
        raise RuntimeError("data.gov.il returned success=false")
    records = doc["result"]["records"]
    total = doc["result"].get("total")
    if isinstance(total, int) and total > len(records):
        raise RuntimeError(f"flight table truncated: {len(records)} of {total} rows")
    return parse(records)


def _time(value: str | None) -> datetime | None:
    try:
        return datetime.fromisoformat(value) if value else None
    except (TypeError, ValueError):
        return None


def parse(records: list[dict]) -> list[dict]:
    legs = []
    for r in records:
        sched = _time(r.get("CHSTOL"))
        if sched is None:
            continue
        legs.append(
            {
                "airline": str(r.get("CHOPER", "")).strip().upper(),
                "number": str(r.get("CHFLTN", "")).strip().lstrip("0"),
                "direction": str(r.get("CHAORD", "")).strip().upper(),  # D departure, A arrival
                "scheduled": sched,
                "expected": _time(r.get("CHPTOL")),
                "other_iata": str(r.get("CHLOC1", "")).strip(),
                "other_city": str(r.get("CHLOC1T", "")).strip().title(),
                "other_name": str(r.get("CHLOC1D", "")).strip(),
                "terminal": str(r.get("CHTERM", "")).strip(),
                "status": status_text(r.get("CHRMINE")),
                "operator": str(r.get("CHOPERD", "")).strip().title(),
            }
        )
    if records and not legs:
        raise ValueError("flight table rows carried no readable scheduled times")
    return legs


def split_callsign(callsign: str) -> tuple[str, str] | None:
    """('LY', '1234') for ELY1234 or LY1234, or None if it does not look like a scheduled flight."""
    cs = str(callsign or "").strip().upper()
    m = _ICAO_CS.match(cs)
    if m and m.group(1) in ICAO_TO_IATA:
        return ICAO_TO_IATA[m.group(1)], m.group(2).lstrip("0")
    m = _IATA_CS.match(cs)
    if m and m.group(1) in _IATA:
        return m.group(1), m.group(2).lstrip("0")
    return None


def match(callsign: str, legs: list[dict], now: datetime) -> dict | None:
    """The leg for this callsign nearest to ``now``, if one is within the window."""
    key = split_callsign(callsign)
    if key is None:
        return None
    naive = now.replace(tzinfo=None)
    best, best_gap = None, None
    for leg in legs:
        if leg["airline"] != key[0] or leg["number"] != key[1]:
            continue
        gap = abs(leg["scheduled"] - naive)
        if gap <= MATCH_WINDOW and (best_gap is None or gap < best_gap):
            best, best_gap = leg, gap
    return best


def delay_minutes(leg: dict) -> int | None:
    if not leg.get("expected") or not leg.get("scheduled"):
        return None
    return round((leg["expected"] - leg["scheduled"]).total_seconds() / 60)


def board(legs: list[dict], now: datetime, back_h: int = 2, ahead_h: int = 6) -> list[dict]:
    naive = now.replace(tzinfo=None)
    lo, hi = naive - timedelta(hours=back_h), naive + timedelta(hours=ahead_h)
    return sorted(
        (leg for leg in legs if lo <= leg["scheduled"] <= hi), key=lambda leg: leg["scheduled"]
    )


def _row(leg: dict, flight: str | None = None) -> dict:
    delay = delay_minutes(leg)
    return {
        "flight": flight or f"{leg['airline']} {leg['number']}",
        "direction": "Arrival" if leg["direction"] == "A" else "Departure",
        "scheduled": leg["scheduled"].strftime("%H:%M"),
        "expected": leg["expected"].strftime("%H:%M") if leg.get("expected") else "",
        "delay_min": delay,
        "status": leg["status"],
        "other": f"{leg['other_city']} ({leg['other_iata']})"
        if leg["other_city"]
        else leg["other_iata"],
        "terminal": leg["terminal"],
    }


def summary(planes: list[dict], legs: list[dict] | None, now: datetime, error: str | None) -> dict:
    """What the dashboard shows: matched Israeli flights in the air, and the board around now."""
    if legs is None:
        return {
            "connected": False,
            "error": error,
            "matched": [],
            "board": [],
            "message": "The Airports Authority table is not reachable right now.",
        }
    matched = []
    for p in planes:
        if not p.get("israeli"):
            continue
        callsign = (p.get("flight") or "").strip()
        leg = match(callsign, legs, now)
        if leg is None:
            continue
        row = _row(leg, flight=callsign)
        row["phase"] = p.get("phase", "")
        matched.append(row)
    window = board(legs, now)
    # Centre the 60 shown rows on now (from 30 min ago), not on the start
    # of the -2h window, so busy times do not fill the board with the past.
    cutoff = now.replace(tzinfo=None) - timedelta(minutes=30)
    centred = [leg for leg in window if leg["scheduled"] >= cutoff][:60]
    rows = [_row(leg) for leg in (centred or window[-60:])]
    naive = now.replace(tzinfo=None)
    next_hour = {
        "departures": sum(1 for leg in window if leg["direction"] != "A" and naive <= leg["scheduled"] <= naive + timedelta(hours=1)),
        "arrivals": sum(1 for leg in window if leg["direction"] == "A" and naive <= leg["scheduled"] <= naive + timedelta(hours=1)),
    }
    return {
        "connected": True,
        "error": error,
        "matched": matched,
        "board": rows,
        "next_hour": next_hour,
        "message": "Scheduled and expected times from the Israel Airports Authority, matched by airline and "
        "flight number. Times are Israel local time.",
    }
