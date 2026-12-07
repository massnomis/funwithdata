"""
Suspicious Activity: flag unusual behaviour in live bus operations.

Checks run on the live vehicle feed (siri_vehicle_locations), the same data the
live map uses:
    * Delayed        – a ride first seen well after its scheduled start
    * Terminal wait  – a vehicle that stays at the same stop visit for too long
    * Off-route      – a bus well away from its line's official GTFS shape,
                       on more than one recent ping (one noisy fix is ignored)

Missed trips are not checked yet: the live feed cannot be matched to the timetable.
"""

from __future__ import annotations

import datetime as dt
from typing import NamedTuple

import pandas as pd
import streamlit as st
from api_client import StrideAPIError
from config import DEFAULT_LOOKBACK_MIN, ISRAEL_TIMEZONE, PLACES
from ui_components import (
    fetch_live_pings,
    page_intro,
    report_api_error,
    section,
    stat_tiles,
    street_shapes,
)

OFF_ROUTE_M = 150.0  # GPS noise and map differences are well under this (99% of pings are within 50 m)
OFF_ROUTE_CRITICAL_M = 400.0
OFF_ROUTE_MIN_PINGS = 2  # off the route on at least this many recent pings
OFF_ROUTE_RECENT_MIN = 10  # "recent" window for the off-route check

DELAY_WARNING_SEC = 300  # first seen more than 5 min after scheduled start
DELAY_CRITICAL_SEC = 900  # ... and more than 15 min
MAX_PLAUSIBLE_LATE_SEC = 2 * 3600  # later than this is a schedule/feed mismatch, not a delay
WAIT_LIMIT_MIN = 10  # same stop visit for longer than this
START_DISTANCE_M = 1000  # first ping this close to the journey start = we saw the start


class AnomalyType(NamedTuple):
    """An anomaly detected in live bus operations."""

    type_name: str
    severity: str  # critical, warning, info
    description: str
    location: str | None
    bus_id: str | None
    line_ref: int | None
    lat: float | None
    lon: float | None
    timestamp: dt.datetime | None
    details: dict


def render() -> None:
    page_intro(
        "Suspicious Activity",
        "Live anomalies: delayed buses and long terminal waits.",
    )

    with st.form("suspicious", border=False):
        c_place, c_lookback, c_go = st.columns([2, 2, 0.8], vertical_alignment="bottom")
        place_name = c_place.selectbox(
            "Area",
            list(PLACES.keys()),
            key="susp_area",
            format_func=lambda x: "All of Israel" if PLACES[x].is_country else x,
        )
        lookback_min = c_lookback.slider(
            "Look back",
            5,
            120,
            DEFAULT_LOOKBACK_MIN,
            step=5,
            format="%d min",
            key="susp_lookback",
        )
        c_go.form_submit_button("Scan", type="primary", width="stretch")

    shapes = street_shapes()
    try:
        anomalies = _detect_anomalies(place_name, lookback_min, shapes)
    except StrideAPIError as e:
        report_api_error(e, where="the live data")
        return
    if anomalies is None:
        return  # the warning was already shown

    if not anomalies:
        st.info("No delayed, off-route or long-waiting buses detected in this area.", icon="✅")
        return

    by_type: dict[str, int] = {}
    by_severity: dict[str, int] = {}
    for a in anomalies:
        by_type[a.type_name] = by_type.get(a.type_name, 0) + 1
        by_severity[a.severity] = by_severity.get(a.severity, 0) + 1

    stat_tiles(
        [
            ("Total anomalies", f"{len(anomalies)}", None),
            ("Critical", f"{by_severity.get('critical', 0)}", None),
            ("Warnings", f"{by_severity.get('warning', 0)}", None),
            ("Info", f"{by_severity.get('info', 0)}", None),
        ]
    )

    delayed, _missed, offroute, waiting = st.tabs(
        [
            f"⏱️ Delayed ({by_type.get('delayed', 0)})",
            "❌ Missed (not checked)",
            f"🛣️ Off-route ({by_type.get('off_route', 0)})",
            f"🛑 Waiting ({by_type.get('terminal_wait', 0)})",
        ]
    )

    with delayed:
        delayed_anomalies = [a for a in anomalies if a.type_name == "delayed"]
        if delayed_anomalies:
            _show_anomalies_table("Delayed buses", delayed_anomalies)
        else:
            st.info("No delayed buses detected.", icon="✅")

    with _missed:
        st.info(
            "Missed trips are not checked yet: live rides cannot be matched to the timetable.",
            icon="ℹ️",
        )

    with offroute:
        if shapes is None:
            st.info(
                "Route shapes are still being built, so off-route checks start after the first build.",
                icon="ℹ️",
            )
        else:
            off_route = [a for a in anomalies if a.type_name == "off_route"]
            if off_route:
                st.caption(
                    f"Buses at least {OFF_ROUTE_M:.0f} m from their line's official route on "
                    f"{OFF_ROUTE_MIN_PINGS} or more recent pings. A detour or a road closure can trigger this too."
                )
                _show_anomalies_table("Off-route buses", off_route)
            else:
                st.info("No buses off their route.", icon="✅")

    with waiting:
        waiting_anomalies = [a for a in anomalies if a.type_name == "terminal_wait"]
        if waiting_anomalies:
            _show_anomalies_table("Terminal waiting", waiting_anomalies)
        else:
            st.info("No buses waiting excessively.", icon="✅")


def _detect_anomalies(place_name: str, lookback_min: int, shapes) -> list[AnomalyType] | None:
    """Run every check on the live pings. Returns None if the data could not be analysed."""
    live, _ = fetch_live_pings(place_name, lookback_min)
    if live.empty:
        return []

    window_start = pd.Timestamp.now(tz="UTC") - pd.Timedelta(minutes=lookback_min)
    try:
        return (
            _detect_delayed_buses(live, window_start)
            + _detect_terminal_waiting(live)
            + _detect_off_route(live, shapes)
        )
    except (KeyError, TypeError, ValueError) as e:
        st.warning(f"Could not analyze data: {e}")
        return None


def _detect_off_route(live: pd.DataFrame, shapes) -> list[AnomalyType]:
    """Buses away from their line's official GTFS shape on several recent pings.

    The live ping's siri_route__line_ref is the GTFS route_id, so the shape for
    that route is the reference. One far-off fix is GPS noise; a bus that stays
    off the line for more than one ping is reported.
    """
    anomalies: list[AnomalyType] = []
    if shapes is None:
        return anomalies
    vehicle_col = "vehicle" if "vehicle" in live.columns else "siri_ride__vehicle_ref"
    needed = {"siri_route__line_ref", "lat", "lon", "recorded_at_time", vehicle_col}
    if not needed.issubset(live.columns):
        return anomalies

    def off_metres(frame: pd.DataFrame) -> pd.Series:
        return pd.Series(
            [
                shapes.distance_km(line, lat, lon) * 1000
                for line, lat, lon in zip(frame["siri_route__line_ref"], frame["lat"], frame["lon"], strict=True)
            ],
            index=frame.index,
            dtype="float64",
        )

    recent_from = pd.Timestamp.now(tz="UTC") - pd.Timedelta(minutes=OFF_ROUTE_RECENT_MIN)
    recent = live.dropna(subset=["siri_route__line_ref", "lat", "lon", vehicle_col])
    recent = recent[recent["recorded_at_time"] >= recent_from]
    recent = recent[recent["siri_route__line_ref"].map(shapes.has).astype(bool)].copy()
    if recent.empty:
        return anomalies
    recent["off_m"] = off_metres(recent)
    recent = recent[recent["off_m"].notna()]

    for vehicle, group in recent.sort_values("recorded_at_time").groupby(vehicle_col):
        last = group.iloc[-1]
        if last["off_m"] <= OFF_ROUTE_M:
            continue  # back on the line: not off route now
        off = group[group["off_m"] > OFF_ROUTE_M]
        if len(off) < OFF_ROUTE_MIN_PINGS:
            continue  # a single noisy fix
        left_at = off["recorded_at_time"].min()
        # Only a bus that was on its line and then left it. A bus that never matched
        # its shape (a route-variant mismatch) is not a deviation, so it is skipped.
        earlier = live[
            (live[vehicle_col] == vehicle)
            & (live["recorded_at_time"] < left_at)
            & (live["siri_route__line_ref"] == last["siri_route__line_ref"])
        ].dropna(subset=["lat", "lon"])
        if earlier.empty or not (off_metres(earlier) <= OFF_ROUTE_M).any():
            continue
        minutes = (last["recorded_at_time"] - left_at).total_seconds() / 60
        anomalies.append(
            AnomalyType(
                type_name="off_route",
                severity="critical" if last["off_m"] > OFF_ROUTE_CRITICAL_M else "warning",
                description=f"{last['off_m']:.0f} m from its route, off it for {minutes:.0f} min",
                location=None,
                bus_id=_text(vehicle),
                line_ref=_whole(last["siri_route__line_ref"]),
                lat=float(last["lat"]),
                lon=float(last["lon"]),
                timestamp=last["recorded_at_time"].astimezone(ISRAEL_TIMEZONE),
                details={"off_m": float(last["off_m"]), "pings_off": int(len(off))},
            )
        )
    return anomalies


def _text(value) -> str | None:
    return None if pd.isna(value) else str(value)


def _whole(value) -> int | None:
    return None if pd.isna(value) else int(value)


def _detect_delayed_buses(live: pd.DataFrame, window_start: pd.Timestamp) -> list[AnomalyType]:
    """Rides first seen well after their scheduled start.

    Only rides whose start we saw are judged. A ride already running when the
    window opened may have started earlier, so its lateness is unknown.
    """
    anomalies: list[AnomalyType] = []
    needed = {"siri_ride__id", "siri_ride__scheduled_start_time", "distance_from_journey_start"}
    if not needed.issubset(live.columns):
        return anomalies

    rides = live.dropna(subset=["siri_ride__id", "siri_ride__scheduled_start_time"]).copy()
    rides["scheduled"] = pd.to_datetime(
        rides["siri_ride__scheduled_start_time"], utc=True, errors="coerce"
    )
    first_seen = rides.sort_values("recorded_at_time").groupby("siri_ride__id").head(1)

    for _, row in first_seen.iterrows():
        seen_at = row["recorded_at_time"]
        scheduled = row["scheduled"]
        distance = row["distance_from_journey_start"]
        if pd.isna(scheduled) or pd.isna(distance):
            continue
        if seen_at <= window_start + pd.Timedelta(minutes=2):
            continue  # already running before the window opened
        if distance > START_DISTANCE_M:
            continue  # we did not see the start of this ride

        late_sec = (seen_at - scheduled).total_seconds()
        if not DELAY_WARNING_SEC < late_sec <= MAX_PLAUSIBLE_LATE_SEC:
            continue

        anomalies.append(
            AnomalyType(
                type_name="delayed",
                severity="critical" if late_sec > DELAY_CRITICAL_SEC else "warning",
                description=f"First seen {late_sec // 60:.0f} min after scheduled start",
                location=None,
                bus_id=_text(row.get("siri_ride__vehicle_ref")),
                line_ref=_whole(row.get("siri_route__line_ref")),
                lat=float(row["lat"]),
                lon=float(row["lon"]),
                timestamp=seen_at.astimezone(ISRAEL_TIMEZONE),
                details={"late_sec": late_sec},
            )
        )
    return anomalies


def _detect_terminal_waiting(live: pd.DataFrame) -> list[AnomalyType]:
    """Vehicles that stay at the same stop visit for longer than WAIT_LIMIT_MIN."""
    anomalies: list[AnomalyType] = []
    if not {"vehicle", "siri_ride_stop_id"}.issubset(live.columns):
        return anomalies

    ordered = live.sort_values("recorded_at_time")
    for (vehicle, _stop_visit), group in ordered.groupby(["vehicle", "siri_ride_stop_id"]):
        if len(group) < 2:
            continue

        first_time = group["recorded_at_time"].iloc[0]
        last = group.iloc[-1]
        minutes = (last["recorded_at_time"] - first_time).total_seconds() / 60
        if minutes <= WAIT_LIMIT_MIN:
            continue

        anomalies.append(
            AnomalyType(
                type_name="terminal_wait",
                severity="info",
                description=f"Waiting {minutes:.0f} min at one stop",
                location=None,
                bus_id=_text(vehicle),
                line_ref=_whole(last.get("siri_route__line_ref")),
                lat=float(last["lat"]),
                lon=float(last["lon"]),
                timestamp=last["recorded_at_time"].astimezone(ISRAEL_TIMEZONE),
                details={"wait_min": minutes},
            )
        )
    return anomalies


def _show_anomalies_table(title: str, anomalies: list[AnomalyType]) -> None:
    """Display anomalies in a sortable table."""
    section(title, f"{len(anomalies)} anomalies detected.")

    data = [
        {
            "Severity": a.severity.upper(),
            "Type": a.type_name.replace("_", " ").title(),
            "Description": a.description,
            "Location": a.location or "—",
            "Bus ID": a.bus_id or "—",
            "Line": a.line_ref or "—",
            "Time": a.timestamp.strftime("%H:%M") if a.timestamp else "—",
        }
        for a in anomalies
    ]
    df = pd.DataFrame(data)

    def color_severity(val: str) -> str:
        if val == "CRITICAL":
            return "background-color: #ff4444"
        if val == "WARNING":
            return "background-color: #ffaa44"
        return ""

    st.dataframe(
        df.style.map(color_severity, subset=["Severity"]),
        width="stretch",
        hide_index=True,
    )
