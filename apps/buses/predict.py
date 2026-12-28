"""Where a bus is now, and when it will reach a stop further along, from its latest report.

The live feed gives a bus's distance along its route and when that was reported, usually a
minute or two ago. The timetable gives each stop's distance and time. Buses tend to take
longer between two stops than the timetable allows, and more so on a trip that is already
slow, so "timetable plus how late it is now" promises arrivals too early. Here the
timetabled time for the stretch still to go is stretched by a factor learned from real trips:

    seconds to go = BASE + STRETCH * timetabled + SLOW_TRIP * timetabled * (pace - 1)

`pace` is this trip's time so far divided by the timetabled time to the same point.

The constants were fitted to 45,000 arrivals of 36 lines (18 and 22-23 December 2026). Tested
on lines left out of the fit, the median miss was 2.3 minutes, against 3.7 for timetable
plus lateness. Trains and light rail were not tested, so callers use this for buses only.

Pure functions, no Streamlit, no network."""

from __future__ import annotations

from collections.abc import Iterable
from typing import NamedTuple

import numpy as np
import pandas as pd

BASE_S = 28.6
STRETCH = 1.298
SLOW_TRIP = 0.165
PACE_RANGE = (0.6, 2.5)
TYPICAL_PACE = 1.3  # used until the trip is far enough along to measure its own
MIN_TIMETABLED_S = 120
MIN_DONE_M = 200  # a bus this close to the start may not have left yet
MAX_AHEAD_S = 3600  # not tested further out
MOVE_STRETCH = 1.4  # for moving a bus forward over the seconds since its report
STOPPED_END_M = 30


class Schedule(NamedTuple):
    """One trip's stops: metres along the route, and timetabled time (unix seconds)."""

    dist: np.ndarray
    time: np.ndarray


class Prediction(NamedTuple):
    arrival: pd.Timestamp  # at the target stop (UTC)
    position_m: float  # where the bus probably is at `now`, metres along the route


def build_schedules(rows: Iterable[dict]) -> dict[int, Schedule]:
    """`gtfs_ride_stops/list` rows → the timetable of each ride, by ride id.

    Rides with fewer than three usable stops are left out."""
    by_ride: dict[int, list[tuple[float, float]]] = {}
    for r in rows:
        dist = r.get("shape_dist_traveled")
        if dist is None and r.get("stop_sequence") == 1:
            dist = 0.0
        at = pd.to_datetime(r.get("arrival_time"), errors="coerce", utc=True)
        ride = r.get("gtfs_ride_id")
        if dist is None or ride is None or pd.isna(at):
            continue
        by_ride.setdefault(int(ride), []).append((float(dist), at.timestamp()))
    out = {}
    for ride, stops in by_ride.items():
        if len(stops) < 3:
            continue
        dist, time = np.array(sorted(stops)).T
        out[ride] = Schedule(dist, np.maximum.accumulate(time))
    return out


def predict(
    schedule: Schedule,
    done_m: float,
    seen: pd.Timestamp,
    stop_m: float,
    now: pd.Timestamp,
) -> Prediction | None:
    """When a bus last seen `done_m` along its route at `seen` reaches `stop_m`.

    None when there is nothing sound to say: the bus may not have left, the stop is
    behind it, or it is more than an hour away."""
    if not (np.isfinite(done_m) and np.isfinite(stop_m)):
        return None
    dist, time = schedule
    if done_m < MIN_DONE_M or stop_m <= done_m or stop_m > dist[-1] + STOPPED_END_M:
        return None

    seen_s = seen.timestamp()
    here = float(np.interp(done_m, dist, time))
    timetabled = max(float(np.interp(stop_m, dist, time)) - here, 0.0)

    planned = here - time[0]
    if planned >= MIN_TIMETABLED_S:
        pace = float(np.clip((seen_s - time[0]) / planned, *PACE_RANGE))
    else:
        pace = TYPICAL_PACE

    to_go = BASE_S + STRETCH * timetabled + SLOW_TRIP * timetabled * (pace - 1)
    if to_go > MAX_AHEAD_S:
        return None

    # Move it on for the age of the report, at a little under timetable speed.
    age = max(now.timestamp() - seen_s, 0.0)
    then = here + age / MOVE_STRETCH
    # Several stops can share a timetabled minute, so read distance from the first of each.
    times, first = np.unique(time, return_index=True)
    position = float(np.clip(np.interp(then, times, dist[first]), done_m, dist[-1]))

    return Prediction(seen + pd.Timedelta(seconds=to_go), position)

# How close the projection has come, measured on lines left out of the fit (see the
# docstring above): the median miss was 2.3 minutes, against 3.7 for timetable plus
# lateness. The range beside an estimate is that miss either side - typical, not a promise.
MEDIAN_MISS_MIN = 2.3
BASELINE_MEDIAN_MISS_MIN = 3.7
METHOD_NOTE = (
    "Estimated, not reported: the timetabled time still to go is stretched by a factor "
    "fitted to real trips, plus an allowance for how slow this trip has been so far."
)


def eta_range_min(expected_min: float) -> tuple[float, float]:
    """The estimate +/- the median miss on held-out lines, never before now."""
    return (max(0.0, expected_min - MEDIAN_MISS_MIN), expected_min + MEDIAN_MISS_MIN)
