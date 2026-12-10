"""
Unusual delays (formerly "Suspicious Activity", still reachable at /suspicious):
flag unusual behaviour in live bus operations.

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
import pydeck as pdk
import streamlit as st
from api_client import StrideAPIError
from config import DEFAULT_LOOKBACK_MIN, ISRAEL_TIMEZONE, PLACES, SURFACE, hex_to_rgb
from data_processor import bilingual_text, iso
from ui_components import (
    fetch_live_pings,
    get_routes,
    legend,
    map_deck,
    page_intro,
    report_api_error,
    section,
    stat_tiles,
    street_shapes,
    tooltip_html,
)

OFF_ROUTE_M = (
    150.0  # GPS noise and map differences are well under this (99% of pings are within 50 m)
)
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


SEVERITY_LABEL = {"critical": "Large", "warning": "Moderate", "info": "Minor"}
SEVERITY_MARK = {"critical": "🟠", "warning": "🟡", "info": "⚪"}
TYPE_LABEL = {"delayed": "Late start", "off_route": "Off its route", "terminal_wait": "Long wait"}
TYPE_COLOR = {"delayed": "#d28e05", "off_route": "#9887ef", "terminal_wait": "#00a888"}
SCANNED_KEY = "delays_scanned"

EXPLAINER = (
    "This page compares live bus positions with the timetable and picks out buses that look "
    f"unusual: a bus first seen more than {DELAY_WARNING_SEC // 60} minutes after its scheduled "
    f"start (only trips whose start we saw are judged), a bus that stays at one stop for over "
    f"{WAIT_LIMIT_MIN} minutes, and a bus that is more than {OFF_ROUTE_M:.0f} m from its line's "
    f"published route on at least {OFF_ROUTE_MIN_PINGS} recent reports. These are signals from "
    "public GPS data, which can be noisy: a diversion, roadworks or a driver break can look like "
    "a problem when it is not. Missed trips are not checked, because live rides cannot yet be "
    "matched to the timetable."
)


def render() -> None:
    page_intro(
        "Unusual delays",
        "Buses running late, waiting long at a stop or off their usual route, right now. "
        "Choose an area and press Scan.",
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
        if c_go.form_submit_button("Scan", type="primary", width="stretch"):
            st.session_state[SCANNED_KEY] = True

    with st.expander("How a bus gets flagged"):
        st.markdown(EXPLAINER)

    if not st.session_state.get(SCANNED_KEY):
        st.info(
            "Nothing has been scanned yet. Choose an area and how far back to look, then press "
            "**Scan**. Results appear here as a map and a list of the buses concerned.",
            icon=":material/manage_search:",
        )
        return

    shapes = street_shapes()
    try:
        anomalies = _detect_anomalies(place_name, lookback_min, shapes)
    except StrideAPIError as e:
        report_api_error(e, where="the live data")
        return
    if anomalies is None:
        return  # the warning was already shown

    if not anomalies:
        st.info(
            "No late starts, long waits or buses off their route were found in this area "
            f"in the last {lookback_min} minutes.",
            icon="✅",
        )
        return

    info = _line_info()
    by_type: dict[str, int] = {}
    by_severity: dict[str, int] = {}
    for a in anomalies:
        by_type[a.type_name] = by_type.get(a.type_name, 0) + 1
        by_severity[a.severity] = by_severity.get(a.severity, 0) + 1

    stat_tiles(
        [
            ("Buses flagged", f"{len(anomalies):,}", None),
            (
                "Large",
                f"{by_severity.get('critical', 0):,}",
                "Over 15 minutes late, or over 400 m off the route.",
            ),
            (
                "Moderate",
                f"{by_severity.get('warning', 0):,}",
                "5 to 15 minutes late, or 150 to 400 m off the route.",
            ),
            ("Minor", f"{by_severity.get('info', 0):,}", "Long waits at a stop."),
        ]
    )

    legend("", [(TYPE_LABEL[t], c, "dot") for t, c in TYPE_COLOR.items()])
    _anomaly_map(anomalies, info, place_name)

    delayed, offroute, waiting = st.tabs(
        [
            f"⏱️ Late starts ({by_type.get('delayed', 0):,})",
            f"🛣️ Off route ({by_type.get('off_route', 0):,})",
            f"🛑 Long waits ({by_type.get('terminal_wait', 0):,})",
        ]
    )

    with delayed:
        delayed_anomalies = [a for a in anomalies if a.type_name == "delayed"]
        if delayed_anomalies:
            _show_anomalies_table("Late starts", delayed_anomalies, info)
        else:
            st.info("No late starts found.", icon="✅")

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
                    f"{OFF_ROUTE_MIN_PINGS} or more recent reports. A detour or a road closure can cause this too."
                )
                _show_anomalies_table("Off route", off_route, info)
            else:
                st.info("No buses found off their route.", icon="✅")

    with waiting:
        waiting_anomalies = [a for a in anomalies if a.type_name == "terminal_wait"]
        if waiting_anomalies:
            _show_anomalies_table("Long waits", waiting_anomalies, info)
        else:
            st.info("No long waits found.", icon="✅")


def _line_info() -> dict[int, dict]:
    """line_ref → line name, operator and destination (English and Hebrew)."""
    routes = get_routes()
    if routes.empty:
        return {}
    r = routes.dropna(subset=["line_ref"]).drop_duplicates("line_ref", keep="last")
    return {
        int(ref): {"line": ln, "operator": op, "to": to, "to_he": he}
        for ref, ln, op, to, he in zip(
            r["line_ref"],
            r["line_name"],
            r["operator"],
            r["to_label"],
            r["to_label_he"],
            strict=False,
        )
    }


def _anomaly_map(anomalies: list[AnomalyType], info: dict, place_name: str) -> None:
    place = PLACES[place_name]
    rows = []
    for a in anomalies:
        if a.lat is None or a.lon is None:
            continue
        line = info.get(a.line_ref or -1, {})
        rows.append(
            {
                "lon": a.lon,
                "lat": a.lat,
                "color": hex_to_rgb(TYPE_COLOR[a.type_name], 230),
                "title_html": f"{line.get('line', 'Line ?')} · {bilingual_text(line.get('operator', ''))}",
                "to_html": "To " + (bilingual_text(line.get("to"), line.get("to_he")) or "unknown"),
                "info": "\n".join(
                    [
                        f"{TYPE_LABEL[a.type_name]} ({SEVERITY_LABEL[a.severity].lower()}): {a.description}",
                        f"Last report {a.timestamp:%H:%M}"
                        + (f" · vehicle {a.bus_id}" if a.bus_id else "")
                        if a.timestamp
                        else (f"Vehicle {a.bus_id}" if a.bus_id else ""),
                    ]
                ),
            }
        )
    layer = pdk.Layer(
        "ScatterplotLayer",
        id="unusual",
        data=rows,
        get_position="[lon, lat]",
        get_fill_color="color",
        get_line_color=hex_to_rgb(SURFACE),
        stroked=True,
        get_radius=90,
        radius_min_pixels=6,
        radius_max_pixels=11,
        line_width_min_pixels=2,
        pickable=True,
        auto_highlight=True,
        highlight_color=[255, 255, 255, 90],
    )
    map_deck(
        [layer],
        lat=place.lat,
        lon=place.lon,
        zoom=place.zoom,
        height=460,
        tooltip=tooltip_html([("", "{to_html}"), ("", "{info}")], title="{title_html}"),
    )


def _detect_anomalies(place_name: str, lookback_min: int, shapes) -> list[AnomalyType] | None:
    """Run every check on the live pings. Returns None if the data could not be analysed."""
    live, _, truncated = fetch_live_pings(place_name, lookback_min)
    if truncated:
        st.warning(
            "The live feed hit its row cap, so the oldest reports in this window are missing. "
            "A bus that only reported in that missing stretch will not appear.",
            icon="⚠️",
        )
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
                for line, lat, lon in zip(
                    frame["siri_route__line_ref"], frame["lat"], frame["lon"], strict=True
                )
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


def _show_anomalies_table(title: str, anomalies: list[AnomalyType], info: dict) -> None:
    """Display what was found in a sortable table."""
    section(title, f"{len(anomalies):,} found.")
    data = []
    for a in anomalies:
        line = info.get(a.line_ref or -1, {})
        data.append(
            {
                "Size": f"{SEVERITY_MARK.get(a.severity, '⚪')} {SEVERITY_LABEL.get(a.severity, '')}",
                "What we saw": a.description,
                "Line": line.get("line", "Line ?").removeprefix("Line "),
                "Operator": iso(line.get("operator", "")) or "—",
                "Heading to": bilingual_text(line.get("to"), line.get("to_he")) or "—",
                "Vehicle": a.bus_id or "—",
                "Last report": a.timestamp.strftime("%H:%M") if a.timestamp else "—",
            }
        )
    st.dataframe(pd.DataFrame(data), width="stretch", hide_index=True)
