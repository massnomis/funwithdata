"""Israel Airports Authority flight table (Ben Gurion and the other Israeli airports), from data.gov.il.

Resource e83f763b-b7d7-479e-b172-ae981ddc6de5, "מאגר טיסות", read through the official datastore API.
Licence as published on data.gov.il ("Other (Open)"). The table covers a rolling window of a few days.

Matching a live aircraft to a scheduled flight uses the airline and the flight number, and the
flight's scheduled time has to be close to now. A callsign like ELY1234 becomes LY 1234. Callsigns
with no known airline code, and flights with no close scheduled time, are left unmatched rather than
guessed. No Streamlit here.
"""

from __future__ import annotations

import re
from datetime import datetime, timedelta

import pandas as pd
import requests

RESOURCE_ID = "e83f763b-b7d7-479e-b172-ae981ddc6de5"
DATASTORE = "https://data.gov.il/api/3/action/datastore_search"
USER_AGENT = "funwithdata-flight-radar/1.0"
TIMEOUT_S = 30
MATCH_WINDOW = timedelta(hours=12)

# ICAO airline code (the start of a callsign) -> IATA code (the start of a flight number).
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


def status_text(raw) -> str:
    key = str(raw or "").strip().upper()
    if not key or key in {"NONE", "NAN"}:
        return ""
    return STATUS_TEXT.get(key, str(raw).strip().title())


def fetch(limit: int = 5000, timeout: float = TIMEOUT_S) -> pd.DataFrame:
    r = requests.get(
        DATASTORE,
        params={"resource_id": RESOURCE_ID, "limit": limit},
        headers={"User-Agent": USER_AGENT},
        timeout=timeout,
    )
    r.raise_for_status()
    doc = r.json()
    if not doc.get("success"):
        raise RuntimeError("data.gov.il returned success=false")
    records = doc["result"]["records"]
    total = doc["result"].get("total")
    if isinstance(total, int) and total > len(records):
        raise RuntimeError(f"flight table truncated: {len(records)} of {total} rows")
    return parse(records)


def parse(records: list[dict]) -> pd.DataFrame:
    """Tidy table: one row per flight leg, times as naive Israel local time."""
    df = pd.DataFrame(records)
    if df.empty:
        return pd.DataFrame(
            columns=[
                "airline",
                "number",
                "direction",
                "scheduled",
                "expected",
                "other_iata",
                "other_name",
                "other_city",
                "other_country",
                "terminal",
                "status",
                "operator",
            ]
        )
    out = pd.DataFrame(
        {
            "airline": df["CHOPER"].astype(str).str.strip().str.upper(),
            "number": df["CHFLTN"].astype(str).str.strip().str.lstrip("0"),
            "direction": df["CHAORD"]
            .astype(str)
            .str.strip()
            .str.upper(),  # D = departure, A = arrival
            "scheduled": pd.to_datetime(df["CHSTOL"], errors="coerce"),
            "expected": pd.to_datetime(df["CHPTOL"], errors="coerce"),
            "other_iata": df["CHLOC1"].astype(str).str.strip(),
            "other_name": df["CHLOC1D"].astype(str).str.strip(),
            "other_city": df["CHLOC1T"].astype(str).str.strip(),
            "other_country": df["CHLOCCT"].astype(str).str.strip(),
            "terminal": df["CHTERM"].astype(str).str.strip(),
            "status": df["CHRMINE"].map(status_text),
            "operator": df["CHOPERD"].astype(str).str.strip(),
        }
    )
    out = out.dropna(subset=["scheduled"]).reset_index(drop=True)
    if out.empty:
        raise ValueError("flight table rows carried no readable scheduled times")
    return out


_CALLSIGN = re.compile(r"^([A-Z]{3})(\d{1,4})[A-Z]?$")
_IATA_CALLSIGN = re.compile(r"^([A-Z0-9]{2})(\d{1,4})$")


def split_callsign(callsign: str) -> tuple[str, str] | None:
    """('LY', '1234') for ELY1234 or LY1234, or None if it does not look like a flight."""
    cs = str(callsign or "").strip().upper()
    m = _CALLSIGN.match(cs)
    if m and m.group(1) in ICAO_TO_IATA:
        return ICAO_TO_IATA[m.group(1)], m.group(2).lstrip("0")
    m = _IATA_CALLSIGN.match(cs)
    if m and m.group(1) in set(ICAO_TO_IATA.values()):
        return m.group(1), m.group(2).lstrip("0")
    return None


def match(callsign: str, table: pd.DataFrame, now: datetime) -> dict | None:
    """The scheduled leg for this callsign nearest to ``now``, if one is within the window."""
    key = split_callsign(callsign)
    if key is None or table.empty:
        return None
    airline, number = key
    rows = table[(table["airline"] == airline) & (table["number"] == number)]
    if rows.empty:
        return None
    gap = (rows["scheduled"] - pd.Timestamp(now.replace(tzinfo=None))).abs()
    best = rows.loc[gap.idxmin()]
    if gap.min() > MATCH_WINDOW:
        return None
    return best.to_dict()


def delay_minutes(leg: dict) -> float | None:
    """Expected minus scheduled, in minutes. None when either time is missing."""
    s, e = leg.get("scheduled"), leg.get("expected")
    if s is None or e is None or pd.isna(s) or pd.isna(e):
        return None
    return round((e - s).total_seconds() / 60)


def board(
    table: pd.DataFrame, now: datetime, hours_back: int = 2, hours_ahead: int = 6
) -> pd.DataFrame:
    """Flights in a window around now, arrivals and departures together, soonest first."""
    if table.empty:
        return table
    t = pd.Timestamp(now.replace(tzinfo=None))
    sel = table[
        (table["scheduled"] >= t - timedelta(hours=hours_back))
        & (table["scheduled"] <= t + timedelta(hours=hours_ahead))
    ]
    return sel.sort_values("scheduled").reset_index(drop=True)
