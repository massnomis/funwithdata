"""
Suspicious Activity: detect anomalies in live bus operations.

Shows delayed buses, missed trips, off-route buses, and long terminal waits
by comparing planned timetables against live vehicle positions and passages.
"""

from __future__ import annotations

import datetime as dt
from typing import NamedTuple

import altair as alt
import pandas as pd
import pydeck as pdk
import streamlit as st

from api_client import StrideAPIError
from config import (
    DEFAULT_LOOKBACK_MIN,
    HIGHLIGHT,
    INK,
    ISRAEL_TIMEZONE,
    MUTED,
    PLACES,
    Place,
    SURFACE,
    hex_to_rgb,
)
from data_processor import (
    distance_km,
    distance_to_segment_km,
    format_distance,
    haversine_bbox,
    humanize_age,
    iso,
)
from ui_components import (
    get_client,
    get_routes,
    israel_now,
    israel_today,
    page_intro,
    report_api_error,
    section,
    stat_tiles,
    map_deck,
    tooltip_html,
)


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
        "Live anomalies: delayed buses, missed trips, off-route buses, and terminal waits.",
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

    place = PLACES[place_name]
    try:
        anomalies = _detect_anomalies(place, lookback_min)
    except StrideAPIError as e:
        report_api_error(e, where="the live data")
        return

    if not anomalies:
        st.info("No suspicious activity detected in this area.", icon="✅")
        return

    # Summary tiles
    by_type = {}
    by_severity = {}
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

    # Tabs for each anomaly type
    delayed, missed, offroute, waiting = st.tabs(
        [
            f"⏱️ Delayed ({by_type.get('delayed', 0)})",
            f"❌ Missed ({by_type.get('missed', 0)})",
            f"🛣️ Off-route ({by_type.get('off_route', 0)})",
            f"🛑 Waiting ({by_type.get('terminal_wait', 0)})",
        ]
    )

    delayed_anomalies = [a for a in anomalies if a.type_name == "delayed"]
    missed_anomalies = [a for a in anomalies if a.type_name == "missed"]
    offroute_anomalies = [a for a in anomalies if a.type_name == "off_route"]
    waiting_anomalies = [a for a in anomalies if a.type_name == "terminal_wait"]

    with delayed:
        if delayed_anomalies:
            _show_anomalies_table("Delayed buses", delayed_anomalies)
        else:
            st.info("No delayed buses detected.", icon="✅")

    with missed:
        if missed_anomalies:
            _show_anomalies_table("Missed trips", missed_anomalies)
        else:
            st.info("No missed trips detected.", icon="✅")

    with offroute:
        if offroute_anomalies:
            _show_anomalies_table("Off-route buses", offroute_anomalies)
            if any(a.lat and a.lon for a in offroute_anomalies):
                _show_anomalies_map("Off-route locations", offroute_anomalies)
        else:
            st.info("No off-route buses detected.", icon="✅")

    with waiting:
        if waiting_anomalies:
            _show_anomalies_table("Terminal waiting", waiting_anomalies)
        else:
            st.info("No buses waiting excessively.", icon="✅")


def _detect_anomalies(place: Place, lookback_min: int) -> list[AnomalyType]:
    """Detect all types of anomalies in the given area."""
    anomalies: list[AnomalyType] = []

    # Build bounding box for area
    if place.is_country:
        bbox = None
    else:
        bbox = haversine_bbox(place.lat, place.lon, place.radius_km)

    # Fetch data
    client = get_client()
    routes_df = get_routes()
    now = israel_now()

    try:
        # Get live vehicle locations
        window_start = (now - dt.timedelta(minutes=lookback_min)).isoformat()
        params = {
            "recorded_at__gte": window_start,
        }
        if bbox:
            params.update(
                {
                    "lat__gte": bbox.min_lat,
                    "lat__lte": bbox.max_lat,
                    "lon__gte": bbox.min_lon,
                    "lon__lte": bbox.max_lon,
                }
            )

        live_data = client.list_all(
            "siri_vehicle_locations/list", params, page_size=1000
        )
        if not live_data:
            return []

        # Get scheduled trips for today
        today = israel_today()
        trips = client.list_all(
            "gtfs_rides/list",
            {
                "scheduled_start_date": today,
                "limit": 5000,
            },
            page_size=1000,
        )

        if not trips:
            return []

        # Convert to DataFrames for easier analysis
        live_df = pd.DataFrame(live_data)
        trips_df = pd.DataFrame(trips)

        # Detect anomalies
        anomalies.extend(_detect_delayed_buses(live_df, routes_df, now))
        anomalies.extend(_detect_missed_trips(live_df, trips_df, routes_df, now))
        anomalies.extend(_detect_off_route_buses(live_df, routes_df))
        anomalies.extend(_detect_terminal_waiting(live_df, routes_df))

    except (KeyError, ValueError) as e:
        st.warning(f"Could not analyze data: {e}")
        return []

    return anomalies


def _detect_delayed_buses(
    live_df: pd.DataFrame, routes_df: pd.DataFrame, now: dt.datetime
) -> list[AnomalyType]:
    """Detect buses that are significantly behind schedule."""
    anomalies: list[AnomalyType] = []

    # Look for SIRI passages that show schedule deviation
    if live_df.empty or "siri_ride__id" not in live_df.columns:
        return anomalies

    # Group by ride to find latest position
    latest = live_df.sort_values("recorded_at").groupby("siri_ride__id").tail(1)

    for _, row in latest.iterrows():
        try:
            delay_sec = row.get("siri_ride__schedule_deviation")
            if delay_sec and abs(delay_sec) > 300:  # > 5 minutes
                severity = "critical" if abs(delay_sec) > 900 else "warning"
                bus_id = str(row.get("siri_ride__vehicle_ref", ""))
                line_ref = row.get("siri_route__line_ref")

                anomalies.append(
                    AnomalyType(
                        type_name="delayed",
                        severity=severity,
                        description=f"Bus is {abs(delay_sec) // 60} min {'late' if delay_sec > 0 else 'early'}",
                        location=row.get("gtfs_stop__name"),
                        bus_id=bus_id,
                        line_ref=int(line_ref) if line_ref else None,
                        lat=row.get("gtfs_stop__lat"),
                        lon=row.get("gtfs_stop__lon"),
                        timestamp=pd.to_datetime(
                            row.get("recorded_at"), utc=True
                        ).astimezone(ISRAEL_TIMEZONE),
                        details={"delay_sec": delay_sec},
                    )
                )
        except (KeyError, TypeError, ValueError):
            continue

    return anomalies


def _detect_missed_trips(
    live_df: pd.DataFrame,
    trips_df: pd.DataFrame,
    routes_df: pd.DataFrame,
    now: dt.datetime,
) -> list[AnomalyType]:
    """Detect scheduled trips that didn't run."""
    anomalies: list[AnomalyType] = []

    # Find trips scheduled to have started but no live data
    cutoff = now - dt.timedelta(minutes=30)

    try:
        # Group live data by ride to find which trips are running
        running_rides = (
            set(live_df["siri_ride__id"].dropna().unique())
            if "siri_ride__id" in live_df.columns
            else set()
        )

        for _, trip in trips_df.iterrows():
            if trip.get("siri_ride__id") not in running_rides:
                # Check if this trip should have started by now
                start_time = pd.to_datetime(
                    trip.get("scheduled_start_time"), unit="s", utc=True
                )
                if start_time < cutoff:
                    line_ref = trip.get("siri_route__line_ref") or trip.get(
                        "gtfs_ride__gtfs_route_id"
                    )
                    anomalies.append(
                        AnomalyType(
                            type_name="missed",
                            severity="warning",
                            description="Scheduled trip did not run",
                            location=None,
                            bus_id=None,
                            line_ref=int(line_ref) if line_ref else None,
                            lat=None,
                            lon=None,
                            timestamp=start_time.astimezone(ISRAEL_TIMEZONE),
                            details={"trip_id": str(trip.get("siri_ride__id"))},
                        )
                    )
    except (KeyError, TypeError, ValueError):
        pass

    return anomalies


def _detect_off_route_buses(
    live_df: pd.DataFrame, routes_df: pd.DataFrame
) -> list[AnomalyType]:
    """Detect buses whose GPS positions are far from their planned route."""
    anomalies: list[AnomalyType] = []

    if live_df.empty:
        return anomalies

    try:
        # Latest position per vehicle
        latest = (
            live_df.sort_values("recorded_at").groupby("siri_ride__vehicle_ref").tail(1)
        )

        # Check distance from planned stop
        MAX_DIST_KM = 2.0  # 2km threshold

        for _, row in latest.iterrows():
            lat = row.get("siri_vehicle_location__lat")
            lon = row.get("siri_vehicle_location__lon")
            stop_lat = row.get("gtfs_stop__lat")
            stop_lon = row.get("gtfs_stop__lon")

            if all([lat, lon, stop_lat, stop_lon]):
                lat, lon = float(lat), float(lon)
                stop_lat, stop_lon = float(stop_lat), float(stop_lon)

                dist_km = distance_km(lat, lon, stop_lat, stop_lon)
                if dist_km > MAX_DIST_KM:
                    bus_id = str(row.get("siri_ride__vehicle_ref", ""))
                    line_ref = row.get("siri_route__line_ref")

                    anomalies.append(
                        AnomalyType(
                            type_name="off_route",
                            severity="info" if dist_km < 5 else "warning",
                            description=f"Bus is {dist_km:.1f} km from stop",
                            location=row.get("gtfs_stop__name"),
                            bus_id=bus_id,
                            line_ref=int(line_ref) if line_ref else None,
                            lat=lat,
                            lon=lon,
                            timestamp=pd.to_datetime(
                                row.get("recorded_at"), utc=True
                            ).astimezone(ISRAEL_TIMEZONE),
                            details={"distance_km": dist_km},
                        )
                    )
    except (KeyError, TypeError, ValueError):
        pass

    return anomalies


def _detect_terminal_waiting(
    live_df: pd.DataFrame, routes_df: pd.DataFrame
) -> list[AnomalyType]:
    """Detect buses waiting at stops for too long (> 10 minutes)."""
    anomalies: list[AnomalyType] = []

    if live_df.empty:
        return anomalies

    try:
        # Group by vehicle and stop, find duration at stop
        grouped = live_df.sort_values("recorded_at").groupby(
            ["siri_ride__vehicle_ref", "gtfs_stop_id"]
        )

        for (vehicle_ref, stop_id), group in grouped:
            if len(group) < 2:
                continue

            first_time = pd.to_datetime(group.iloc[0]["recorded_at"], utc=True)
            last_time = pd.to_datetime(group.iloc[-1]["recorded_at"], utc=True)
            duration_min = (last_time - first_time).total_seconds() / 60

            if duration_min > 10:
                latest_row = group.iloc[-1]
                bus_id = str(vehicle_ref or "")
                line_ref = latest_row.get("siri_route__line_ref")

                anomalies.append(
                    AnomalyType(
                        type_name="terminal_wait",
                        severity="info",
                        description=f"Bus waiting {duration_min:.0f} minutes",
                        location=latest_row.get("gtfs_stop__name"),
                        bus_id=bus_id,
                        line_ref=int(line_ref) if line_ref else None,
                        lat=latest_row.get("gtfs_stop__lat"),
                        lon=latest_row.get("gtfs_stop__lon"),
                        timestamp=last_time.astimezone(ISRAEL_TIMEZONE),
                        details={"wait_minutes": duration_min},
                    )
                )
    except (KeyError, TypeError, ValueError):
        pass

    return anomalies


def _show_anomalies_table(title: str, anomalies: list[AnomalyType]) -> None:
    """Display anomalies in a sortable table."""
    section(title, f"{len(anomalies)} anomalies detected.")

    data = []
    for a in anomalies:
        data.append(
            {
                "Severity": a.severity.upper(),
                "Type": a.type_name.replace("_", " ").title(),
                "Description": a.description,
                "Location": a.location or "—",
                "Bus ID": a.bus_id or "—",
                "Line": a.line_ref or "—",
                "Time": a.timestamp.strftime("%H:%M") if a.timestamp else "—",
            }
        )

    df = pd.DataFrame(data)

    # Color by severity
    def color_severity(val):
        if val == "CRITICAL":
            return "background-color: #ff4444"
        elif val == "WARNING":
            return "background-color: #ffaa44"
        return ""

    st.dataframe(
        df.style.applymap(color_severity, subset=["Severity"]),
        use_container_width=True,
        hide_index=True,
    )


def _show_anomalies_map(title: str, anomalies: list[AnomalyType]) -> None:
    """Display anomalies on a map."""
    section(title, "Red pins show off-route bus locations.")

    points = []
    for a in anomalies:
        if a.lat and a.lon:
            points.append(
                {
                    "lat": float(a.lat),
                    "lon": float(a.lon),
                    "bus": a.bus_id or "?",
                    "line": str(a.line_ref or "?"),
                    "distance_km": a.details.get("distance_km", 0),
                }
            )

    if points:
        points_df = pd.DataFrame(points)

        layer = pdk.Layer(
            "ScatterplotLayer",
            points_df,
            get_position=["lon", "lat"],
            get_radius=200,
            get_fill_color=[255, 68, 68, 200],
            pickable=True,
        )

        view = pdk.ViewState(
            latitude=points_df["lat"].mean(),
            longitude=points_df["lon"].mean(),
            zoom=11,
            pitch=0,
        )

        tooltip = {
            "html": "Bus {bus} (Line {line})<br/>Off-route: {distance_km:.1f} km",
            "style": {"backgroundColor": "rgba(0, 0, 0, 0.8)", "color": "white"},
        }

        st.pydeck_chart(
            pdk.Deck(
                layers=[layer],
                initial_view_state=view,
                tooltip=tooltip,
                map_style="mapbox://styles/mapbox/light-v9",
            )
        )
