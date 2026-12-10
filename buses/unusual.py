"""
Spotting unusual buses in the live feed (pure pandas, no Streamlit).

Used by the Unusual delays page. Three checks on the live vehicle pings
(siri_vehicle_locations) of one area and time window:

    * Late start  – a ride that left its first stop well after its scheduled
                    start, or is still sitting there well after it
    * Long stop   – a bus standing in one place mid-route for a long time
    * Off route   – a bus well away from its line's official GTFS shape on
                    more than one recent ping (one noisy fix is ignored)

Each check needs pings spread over the window. The page fetches the whole
window (see `ui_components.fetch_live_window`): a single capped request only
covered the newest few minutes country-wide, too little for any of them.
"""

from __future__ import annotations

import datetime as dt
import math
from typing import NamedTuple

import numpy as np
import pandas as pd
from config import ISRAEL_TIMEZONE

OFF_ROUTE_M = 150.0  # GPS noise and map differences are well under this
OFF_ROUTE_CRITICAL_M = 400.0
OFF_ROUTE_MIN_PINGS = 2  # off the route on at least this many recent pings
OFF_ROUTE_RECENT_MIN = 10  # "recent" window for the off-route check

DELAY_WARNING_SEC = 300  # left more than 5 min after the scheduled start
DELAY_CRITICAL_SEC = 900  # ... and more than 15 min
MAX_PLAUSIBLE_LATE_SEC = 2 * 3600  # later than this is a schedule/feed mismatch, not a delay
AT_START_M = 300  # this close to the journey start counts as still at the first stop
START_DISTANCE_M = 1000  # first ping this close to the start: we (almost) saw the start
STILL_REPORTING_MIN = 3  # a bus whose last ping is older than this has gone quiet

WAIT_LIMIT_MIN = 10  # standing in one place for longer than this
STOP_RADIUS_M = 75  # pings this close together count as one place
END_MARGIN_M = 300  # this close to the end of the route is the last stop, not mid-route


class AnomalyType(NamedTuple):
    """An anomaly detected in live bus operations."""

    type_name: str  # delayed, terminal_wait, off_route
    severity: str  # critical, warning, info
    description: str
    location: str | None
    bus_id: str | None
    line_ref: int | None
    lat: float | None
    lon: float | None
    timestamp: dt.datetime | None
    details: dict


def detect_all(
    live: pd.DataFrame,
    window_start: pd.Timestamp,
    shapes=None,
    now: pd.Timestamp | None = None,
) -> list[AnomalyType]:
    """Every check on the pings of one scan."""
    if live.empty:
        return []
    return (
        detect_late_starts(live, window_start)
        + detect_long_stops(live, shapes)
        + detect_off_route(live, shapes, now)
    )


# ---------------------------------------------------------------------------
# Late starts
# ---------------------------------------------------------------------------


def detect_late_starts(live: pd.DataFrame, window_start: pd.Timestamp) -> list[AnomalyType]:
    """Rides that left their first stop well after the scheduled start.

    A bus usually reports its next ride while it still waits at the first stop,
    so the first ping of a ride says nothing about when it left. What counts is
    the first ping away from the start (`distance_from_journey_start` over
    AT_START_M) after pings at the start. A ride still at the start well after
    its scheduled time is late too. A ride first seen already on its way is
    judged by that first ping only when it was near the start and inside the
    window, as before."""
    anomalies: list[AnomalyType] = []
    needed = {"siri_ride__id", "siri_ride__scheduled_start_time", "distance_from_journey_start"}
    if live.empty or not needed.issubset(live.columns):
        return anomalies

    rides = live.dropna(subset=["siri_ride__id", "siri_ride__scheduled_start_time"]).copy()
    rides["scheduled"] = pd.to_datetime(
        rides["siri_ride__scheduled_start_time"], utc=True, errors="coerce"
    )
    rides["dist"] = pd.to_numeric(rides["distance_from_journey_start"], errors="coerce")
    rides = rides.dropna(subset=["scheduled", "dist"]).sort_values("recorded_at_time")
    if rides.empty:
        return anomalies
    data_end = live["recorded_at_time"].max()

    for _, g in rides.groupby("siri_ride__id", sort=False):
        scheduled = g["scheduled"].iloc[0]
        if scheduled > data_end:
            continue
        at_start = (g["dist"] <= AT_START_M).to_numpy()
        if at_start.any():
            first_at = int(np.argmax(at_start))
            rest = g.iloc[first_at:]
            away = (rest["dist"] > AT_START_M).to_numpy()
            waiting = rest.iloc[: int(np.argmax(away))] if away.any() else rest
            if _spread_m(waiting) > AT_START_M:
                continue  # it moved while the feed said it hadn't: the distance is unreliable
            if away.any():
                # Left between the last ping at the start and the first one away: take the
                # earlier, so the delay is never overstated.
                row = rest.iloc[int(np.argmax(away))]
                late = (waiting["recorded_at_time"].iloc[-1] - scheduled).total_seconds()
                what = f"Left its first stop {late // 60:.0f} min late"
            else:
                row = g.iloc[-1]
                if data_end - row["recorded_at_time"] > pd.Timedelta(minutes=STILL_REPORTING_MIN):
                    continue  # stopped reporting: we can't tell when (or if) it left
                late = (row["recorded_at_time"] - scheduled).total_seconds()
                what = f"Still at its first stop {late // 60:.0f} min after its scheduled start"
        else:
            row = g.iloc[0]
            if row["recorded_at_time"] <= window_start + pd.Timedelta(minutes=2):
                continue  # already running before the window opened
            if row["dist"] > START_DISTANCE_M:
                continue  # we did not see the start of this ride
            late = (row["recorded_at_time"] - scheduled).total_seconds()
            what = f"First seen {late // 60:.0f} min after its scheduled start"

        if not DELAY_WARNING_SEC < late <= MAX_PLAUSIBLE_LATE_SEC:
            continue
        anomalies.append(
            AnomalyType(
                type_name="delayed",
                severity="critical" if late > DELAY_CRITICAL_SEC else "warning",
                description=what,
                location=None,
                bus_id=_text(row.get("siri_ride__vehicle_ref")),
                line_ref=_whole(row.get("siri_route__line_ref")),
                lat=float(row["lat"]),
                lon=float(row["lon"]),
                timestamp=_local(row["recorded_at_time"]),
                details={"late_sec": late},
            )
        )
    return anomalies


# ---------------------------------------------------------------------------
# Long stops
# ---------------------------------------------------------------------------


def detect_long_stops(live: pd.DataFrame, shapes=None) -> list[AnomalyType]:
    """Buses standing in one place mid-route for longer than WAIT_LIMIT_MIN.

    Judged by position: the feed's `siri_ride_stop_id` stays the same while a
    bus drives between stops, so it can't tell a stop from a drive. Waiting at
    the first stop is a layover (or a late start, checked above), and at the
    last stop the ride is over, so both are left out when we can tell."""
    anomalies: list[AnomalyType] = []
    vehicle_col = "vehicle" if "vehicle" in live.columns else "siri_ride__vehicle_ref"
    if live.empty or not {vehicle_col, "lat", "lon", "recorded_at_time"}.issubset(live.columns):
        return anomalies
    data_end = live["recorded_at_time"].max()
    pings = live.dropna(subset=[vehicle_col, "lat", "lon"]).sort_values("recorded_at_time")
    has_dist = "distance_from_journey_start" in pings.columns

    for vehicle, g in pings.groupby(vehicle_col, sort=False):
        if len(g) < 3:
            continue
        stop = _longest_stop(g)
        if stop is None:
            continue
        first, last = stop
        minutes = (last["recorded_at_time"] - first["recorded_at_time"]).total_seconds() / 60
        if minutes <= WAIT_LIMIT_MIN:
            continue
        dist = pd.to_numeric(last.get("distance_from_journey_start"), errors="coerce")
        if has_dist and pd.notna(dist):
            if dist <= AT_START_M:
                continue  # at the first stop
            length = shapes.length_m(last.get("siri_route__line_ref")) if shapes else math.nan
            if math.isfinite(length) and dist >= length - END_MARGIN_M:
                continue  # at the last stop
        still = data_end - last["recorded_at_time"] <= pd.Timedelta(minutes=STILL_REPORTING_MIN)
        anomalies.append(
            AnomalyType(
                type_name="terminal_wait",
                severity="info",
                description=f"Stood {minutes:.0f} min in one place mid-route"
                + (", still there" if still else ""),
                location=None,
                bus_id=_text(vehicle),
                line_ref=_whole(last.get("siri_route__line_ref")),
                lat=float(last["lat"]),
                lon=float(last["lon"]),
                timestamp=_local(last["recorded_at_time"]),
                details={"wait_min": minutes},
            )
        )
    return anomalies


def _longest_stop(g: pd.DataFrame) -> tuple[pd.Series, pd.Series] | None:
    """(first, last) ping of the longest run of pings within STOP_RADIUS_M of the run's start."""
    lat = g["lat"].to_numpy(dtype=float)
    lon = g["lon"].to_numpy(dtype=float)
    t = g["recorded_at_time"].to_numpy()
    best, best_len = None, pd.Timedelta(0)
    i = 0
    while i < len(g):
        j = i
        while j + 1 < len(g) and _metres(lat[i], lon[i], lat[j + 1], lon[j + 1]) <= STOP_RADIUS_M:
            j += 1
        span = pd.Timestamp(t[j]) - pd.Timestamp(t[i])
        if j > i and span > best_len:
            best, best_len = (i, j), span
        i = j + 1
    if best is None:
        return None
    return g.iloc[best[0]], g.iloc[best[1]]


# ---------------------------------------------------------------------------
# Off route
# ---------------------------------------------------------------------------


def detect_off_route(
    live: pd.DataFrame, shapes, now: pd.Timestamp | None = None
) -> list[AnomalyType]:
    """Buses away from their line's official GTFS shape on several recent pings.

    The live ping's siri_route__line_ref is the GTFS route_id, so the shape for
    that route is the reference. One far-off fix is GPS noise; a bus that stays
    off the line for more than one ping is reported. Only a bus that was on its
    line earlier and then left it counts: one that never matched its shape is a
    route-variant mismatch, not a deviation."""
    anomalies: list[AnomalyType] = []
    if shapes is None or live.empty:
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

    now = now if now is not None else live["recorded_at_time"].max()
    recent_from = now - pd.Timedelta(minutes=OFF_ROUTE_RECENT_MIN)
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
                timestamp=_local(last["recorded_at_time"]),
                details={"off_m": float(last["off_m"]), "pings_off": int(len(off))},
            )
        )
    return anomalies


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _metres(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    kx = 111_320.0 * math.cos(math.radians(lat1))
    return math.hypot((lon2 - lon1) * kx, (lat2 - lat1) * 110_574.0)


def _spread_m(g: pd.DataFrame) -> float:
    """How far apart the pings are (metres, the diagonal of their bounding box)."""
    if len(g) < 2:
        return 0.0
    return _metres(g["lat"].min(), g["lon"].min(), g["lat"].max(), g["lon"].max())


def _local(ts: pd.Timestamp) -> dt.datetime:
    return ts.tz_convert(ISRAEL_TIMEZONE)


def _text(value) -> str | None:
    return None if value is None or pd.isna(value) else str(value)


def _whole(value) -> int | None:
    return None if value is None or pd.isna(value) else int(value)
