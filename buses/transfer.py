"""
Transfers between lines: where two routes meet, and which buses connect.

Pure functions (no Streamlit, no API) so they can be tested on their own. The
Transfer page (modes/transfer_planner.py) feeds them route stops from
`RouteGeometry.stops` and scheduled stop visits from `gtfs_ride_stops/list`.
"""

from __future__ import annotations

import math
from collections.abc import Sequence

import pandas as pd
from data_processor import distance_km

# Walking between the two stops of a change: 5 km/h along streets that are about a
# third longer than the straight line, and never less than a couple of minutes.
WALK_KM_PER_MIN: float = 5.0 / 60
STREET_FACTOR: float = 1.3
MIN_CHANGE_MIN: int = 2
MAX_WALK_KM: float = 0.35  # two stops further apart than this don't count as a change


def walk_minutes(km: float) -> int:
    """Minutes to allow for a change on foot between stops `km` apart (crow flies)."""
    if km is None or not math.isfinite(km):
        return MIN_CHANGE_MIN
    return max(MIN_CHANGE_MIN, math.ceil(km * STREET_FACTOR / WALK_KM_PER_MIN))


def _same_stop(a: dict, b: dict) -> bool:
    if a.get("stop_id") is not None and a.get("stop_id") == b.get("stop_id"):
        return True
    return bool(a.get("code")) and a.get("code") == b.get("code")


def meeting_points(
    stops_a: Sequence[dict],
    stops_b: Sequence[dict],
    *,
    after_a: int = 0,
    max_km: float = MAX_WALK_KM,
    limit: int = 3,
) -> list[dict]:
    """Where you can change from route A to route B.

    `stops_a` / `stops_b` are route stops in order, each with `coordinates`
    ([lon, lat]) and optionally `stop_id` and `code`. You get off A at a stop after
    index `after_a` (where you boarded) and get on B at any stop but its last.

    Stretches where the two routes run side by side give one change point each:
    the stop pair with the shortest walk. Returns up to `limit` of them (the
    shortest walks), in route order along A, each as
    {a_index, b_index, a_stop, b_stop, km, same_stop}."""
    if len(stops_a) < 2 or len(stops_b) < 2:
        return []
    b_lat = [s["coordinates"][1] for s in stops_b[:-1]]
    b_lon = [s["coordinates"][0] for s in stops_b[:-1]]

    candidates: list[dict] = []
    for i in range(max(after_a + 1, 1), len(stops_a)):
        a = stops_a[i]
        same = [j for j, b in enumerate(stops_b[:-1]) if _same_stop(a, b)]
        if same:
            j, km = same[0], 0.0
        else:
            d = distance_km(a["coordinates"][1], a["coordinates"][0], b_lat, b_lon)
            j = int(d.argmin())
            km = float(d[j])
        if km <= max_km:
            candidates.append(
                {
                    "a_index": i,
                    "b_index": j,
                    "a_stop": a,
                    "b_stop": stops_b[j],
                    "km": km,
                    "same_stop": bool(same) or km < 0.01,
                }
            )

    # One point per run of consecutive A stops (the routes sharing a street).
    best: list[dict] = []
    for c in candidates:
        if best and c["a_index"] == best[-1]["_last"] + 1:
            run = best[-1]
            run["_last"] = c["a_index"]
            if c["km"] < run["km"]:
                run.update(c)
                run["_last"] = c["a_index"]
        else:
            best.append({**c, "_last": c["a_index"]})
    for b in best:
        b.pop("_last", None)
    best.sort(key=lambda c: (round(c["km"], 3), c["a_index"]))
    return sorted(best[:limit], key=lambda c: c["a_index"])


def _visits(rows: pd.DataFrame, route_id: int, stop_id: int) -> pd.DataFrame:
    hit = rows[(rows["route_id"] == int(route_id)) & (rows["stop_id"] == int(stop_id))]
    return hit.sort_values("arrival")


def visits_frame(ride_stops: list[dict] | pd.DataFrame) -> pd.DataFrame:
    """`gtfs_ride_stops/list` rows → ride, route, stop and arrival (UTC) columns."""
    df = ride_stops.copy() if isinstance(ride_stops, pd.DataFrame) else pd.DataFrame(ride_stops)
    cols = ["ride", "route_id", "stop_id", "arrival"]
    if df.empty or "arrival_time" not in df:
        return pd.DataFrame(columns=cols)
    out = pd.DataFrame(
        {
            "ride": pd.to_numeric(df.get("gtfs_ride_id"), errors="coerce"),
            "route_id": pd.to_numeric(df.get("gtfs_ride__gtfs_route_id"), errors="coerce"),
            "stop_id": pd.to_numeric(df.get("gtfs_stop_id"), errors="coerce"),
            "arrival": pd.to_datetime(
                df.get("departure_time").fillna(df["arrival_time"])
                if "departure_time" in df
                else df["arrival_time"],
                errors="coerce",
                utc=True,
            ),
        }
    ).dropna()
    return out.astype({"ride": "int64", "route_id": "int64", "stop_id": "int64"})


def chain_connection(
    visits: pd.DataFrame, legs: Sequence[dict], start: pd.Timestamp
) -> list[dict]:
    """The next trip through every leg, by the timetable.

    `legs` in riding order, each {route_id, board_stop_id, alight_stop_id, walk_min};
    the last leg's `alight_stop_id` may be None (you ride on). `walk_min` is the
    time to change after getting off. The first bus is the first one at the
    boarding stop from `start`; each later one is the first that reaches its
    boarding stop once you've got off the one before and walked over.

    Returns one dict per leg that could be planned: {board, alight (or None),
    change_min (minutes from getting off the bus before to this one leaving,
    walk included; None on the first leg)}.
    Stops early when a leg has no connection in the visits given."""
    out: list[dict] = []
    ready = start
    for n, leg in enumerate(legs):
        at_board = _visits(visits, leg["route_id"], leg["board_stop_id"])
        at_board = at_board[at_board["arrival"] >= ready]
        alight_stop = leg.get("alight_stop_id")
        at_alight = (
            _visits(visits, leg["route_id"], alight_stop) if alight_stop is not None else None
        )
        found = None
        for row in at_board.itertuples():
            if at_alight is None:
                found = (row.arrival, None)
                break
            off = at_alight[(at_alight["ride"] == row.ride) & (at_alight["arrival"] > row.arrival)]
            if not off.empty:
                found = (row.arrival, off["arrival"].iloc[0])
                break
        if found is None:
            break
        board, alight = found
        out.append(
            {
                "board": board,
                "alight": alight,
                "change_min": None
                if n == 0
                else round((board - out[-1]["alight"]).total_seconds() / 60),
            }
        )
        if alight is None:
            break
        ready = alight + pd.Timedelta(minutes=int(leg.get("walk_min") or 0))
    return out
