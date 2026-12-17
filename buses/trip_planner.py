"""
Trip planning from the day's timetable store: from A to B, direct or with one change.

Pure functions (no Streamlit, no API) so they can be tested on their own. The
Route planner page (modes/route_planner.py) feeds them the `DayTimetable` that
`gtfs_timetable` builds once a day, and the stops with English names.

The store has one row per scheduled stop visit, in trip order (see
gtfs_timetable.py), so "which trips go from here to there" is a join on the trip
number, kept to the rows after the boarding row. Times are minutes of the day.

Live part: `trip_delay` turns one live bus position into "this trip is N minutes
behind its timetable", and `live_arrival` applies delays to an option.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from data_processor import distance_km
from gtfs_timetable import DayTimetable
from transfer import STREET_FACTOR, WALK_KM_PER_MIN

MAX_WALK_KM = 0.7  # from A to the first stop and from the last stop to B
MAX_CHANGE_WALK_KM = 0.3  # between two stops of a change
NEAR_STOPS = 60  # stops tried around each end (a big station has dozens, one per bay)
WAIT_MAX_MIN = 90  # the first bus leaves at most this long after you are ready
CHANGE_WAIT_MAX_MIN = 45  # the second bus leaves at most this long after you arrive
MIN_CHANGE_SLACK_MIN = 2  # a change needs the walk plus this long to spare
MAX_OPTIONS = 6
_CELL = 0.004  # degrees (~440 m): grid for finding stops to change between


def walk_min_exact(km: float) -> int:
    """Minutes on foot over `km` (crow flies) at 5 km/h on streets a third longer; 0 for 0."""
    if km is None or not math.isfinite(km) or km <= 0:
        return 0
    return math.ceil(km * STREET_FACTOR / WALK_KM_PER_MIN)


def clock(minute: float) -> str:
    """Minutes of the day as HH:MM (past 24:00 wraps, 1440 → 00:00)."""
    m = int(round(minute)) % 1440
    return f"{m // 60:02d}:{m % 60:02d}"


# ---------------------------------------------------------------------------
# Finding places and stops
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Place:
    """A point on the map the trip starts or ends at."""

    label: str
    lat: float
    lon: float


def search_places(stops: pd.DataFrame, text: str, limit: int = 8) -> list[Place]:
    """Stops and towns matching `text`, best first (starts-with before contains).

    `stops` has name_en, city_en, name, city, code, lat, lon (the planner's stop
    list). Stops sharing a name and town are one place (at their centre); a town
    name also gives the town itself (at the centre of its stops). A stop code
    matches exactly. Hebrew and English both work. Empty text gives nothing."""
    q = (text or "").strip().casefold()
    if len(q) < 2 or stops.empty:
        return []
    out: list[tuple[int, Place]] = []

    if q.isdigit():
        hit = stops[stops["code"].astype(str) == q]
        for r in hit.head(3).itertuples():
            out.append((0, Place(f"Stop {r.code}: {r.name_en}, {r.city_en}", r.lat, r.lon)))

    def rank(series: pd.Series) -> pd.Series:
        s = series.fillna("").astype(str).str.casefold()
        return s.str.startswith(q).map({True: 1, False: 2}).where(s.str.contains(q, regex=False))

    cities = stops.assign(
        _r=pd.concat([rank(stops["city_en"]), rank(stops["city"])], axis=1).min(axis=1)
    )
    cities = cities[cities["_r"].notna() & (cities["city_en"].fillna("") != "")]
    if not cities.empty:
        grouped = (
            cities.groupby("city_en")
            .agg(lat=("lat", "median"), lon=("lon", "median"), r=("_r", "min"), n=("lat", "size"))
            .reset_index()
        )
        for r in grouped.sort_values(["r", "n"], ascending=[True, False]).head(3).itertuples():
            out.append((int(r.r) * 10, Place(f"{r.city_en} (town centre)", r.lat, r.lon)))

    named = stops.assign(
        _r=pd.concat([rank(stops["name_en"]), rank(stops["name"])], axis=1).min(axis=1)
    )
    named = named[named["_r"].notna()]
    if not named.empty:
        grouped = (
            named.groupby(["name_en", "city_en"])
            .agg(lat=("lat", "mean"), lon=("lon", "mean"), r=("_r", "min"))
            .reset_index()
        )
        for r in grouped.sort_values(["r", "name_en"]).head(limit).itertuples():
            city = f", {r.city_en}" if r.city_en else ""
            out.append((int(r.r) * 10 + 5, Place(f"{r.name_en}{city}", r.lat, r.lon)))

    out.sort(key=lambda t: t[0])
    seen: set[str] = set()
    places: list[Place] = []
    for _, p in out:
        if p.label not in seen:
            seen.add(p.label)
            places.append(p)
    return places[:limit]


def stops_near(
    stops: pd.DataFrame,
    lat: float,
    lon: float,
    max_km: float = MAX_WALK_KM,
    limit: int = NEAR_STOPS,
    served: np.ndarray | None = None,
) -> pd.DataFrame:
    """The nearest stops to a point within `max_km`: stop index (the store's), dist_km.

    `served` is a per-stop mask of stops with a bus today; the others are skipped."""
    box = max_km / 111.0
    box_lon = box / math.cos(math.radians(lat))
    near = stops[
        stops["lat"].between(lat - box, lat + box) & stops["lon"].between(lon - box_lon, lon + box_lon)
    ]
    if served is not None:
        near = near[served[near.index.to_numpy()]]
    if near.empty:
        return pd.DataFrame(columns=["stop", "dist_km"])
    d = distance_km(lat, lon, near["lat"].to_numpy(), near["lon"].to_numpy())
    out = pd.DataFrame({"stop": near.index.to_numpy(), "dist_km": d})
    return out[out["dist_km"] <= max_km].nsmallest(limit, "dist_km").reset_index(drop=True)


# ---------------------------------------------------------------------------
# The index over a day's rows
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class StopIndex:
    """Row numbers of the store grouped by stop and by trip, so lookups need no scan."""

    order: np.ndarray  # row numbers sorted by stop
    offsets: np.ndarray  # stop s has rows order[offsets[s]:offsets[s+1]]
    bounds: np.ndarray  # trip i has rows bounds[i]:bounds[i+1]

    def rows_at(self, stop: int) -> np.ndarray:
        return self.order[self.offsets[stop] : self.offsets[stop + 1]]


def build_index(table: DayTimetable) -> StopIndex:
    """Group the day's rows by stop and by trip (about a second for the whole country)."""
    stop = np.asarray(table.stop)
    inst = np.asarray(table.inst)
    order = np.argsort(stop, kind="stable")
    offsets = np.r_[0, np.cumsum(np.bincount(stop, minlength=len(table.stops)))]
    bounds = np.r_[0, np.flatnonzero(inst[1:] != inst[:-1]) + 1, len(inst)]
    return StopIndex(order=order, offsets=offsets, bounds=bounds)


# ---------------------------------------------------------------------------
# Options
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Leg:
    """One bus ride: on at `board_row`, off at `alight_row` (rows of the store)."""

    route: int  # row of table.routes
    trip: int  # trip number in the store
    board_row: int
    alight_row: int
    board_stop: int  # stop indexes (rows of table.stops)
    alight_stop: int
    board_min: int  # scheduled, minutes of the day
    alight_min: int


@dataclass(frozen=True)
class Option:
    """A way from A to B: one or two rides, with the walks around them."""

    legs: tuple[Leg, ...]
    leave_min: int  # when you set off from A to catch the first bus
    arrive_min: int  # at B, after the last walk
    walk_start_km: float
    walk_end_km: float
    walk_change_km: float = 0.0
    key: str = field(default="")

    @property
    def transfers(self) -> int:
        return len(self.legs) - 1

    @property
    def walk_km(self) -> float:
        return self.walk_start_km + self.walk_change_km + self.walk_end_km

    @property
    def travel_min(self) -> int:
        return self.arrive_min - self.leave_min

    @property
    def board_min(self) -> int:
        return self.legs[0].board_min


def _first_rows_after(
    table: DayTimetable,
    index: StopIndex,
    stop: int,
    ready_min: float,
    until_min: float,
) -> pd.DataFrame:
    """Scheduled visits at `stop` between two times: row, trip, route, minute (earliest first)."""
    rows = index.rows_at(stop)
    mins = np.asarray(table.minute)[rows]
    keep = (mins >= ready_min) & (mins <= until_min)
    rows, mins = rows[keep], mins[keep]
    trip = np.asarray(table.inst)[rows]
    return pd.DataFrame(
        {
            "row": rows,
            "trip": trip,
            "route": np.asarray(table.inst_route)[trip],
            "minute": mins.astype(np.int64),
            "stop": stop,
        }
    )


def _board_candidates(
    table: DayTimetable,
    index: StopIndex,
    near: pd.DataFrame,
    depart_min: int,
) -> pd.DataFrame:
    """The first bus of each route from each stop near A that you can catch after the walk."""
    parts = []
    for r in near.itertuples():
        ready = depart_min + walk_min_exact(r.dist_km)
        v = _first_rows_after(table, index, int(r.stop), ready, ready + WAIT_MAX_MIN)
        if v.empty:
            continue
        v = v.sort_values("minute").drop_duplicates("route", keep="first")
        v["walk_km"] = r.dist_km
        parts.append(v)
    if not parts:
        return pd.DataFrame(columns=["row", "trip", "route", "minute", "stop", "walk_km"])
    return pd.concat(parts, ignore_index=True)


def _later_rows(table: DayTimetable, index: StopIndex, boards: pd.DataFrame) -> pd.DataFrame:
    """Every stop each boarded trip visits after the boarding row: board index, row, stop, minute."""
    if boards.empty:
        return pd.DataFrame(columns=["b", "row", "stop", "minute"])
    ends = index.bounds[boards["trip"].to_numpy() + 1]
    starts = boards["row"].to_numpy() + 1
    lens = np.maximum(ends - starts, 0)
    b = np.repeat(np.arange(len(boards)), lens)
    base = np.repeat(starts, lens)
    within = np.arange(lens.sum()) - np.repeat(np.cumsum(lens) - lens, lens)
    rows = base + within
    return pd.DataFrame(
        {
            "b": b,
            "row": rows,
            "stop": np.asarray(table.stop)[rows],
            "minute": np.asarray(table.minute)[rows].astype(np.int64),
        }
    )


def _earlier_rows(table: DayTimetable, index: StopIndex, dest_hits: pd.DataFrame) -> pd.DataFrame:
    """Every stop each trip visits before its arrival row at B: hit index, row, stop, minute."""
    starts = index.bounds[dest_hits["trip"].to_numpy()]
    ends = dest_hits["row"].to_numpy()
    lens = np.maximum(ends - starts, 0)
    h = np.repeat(np.arange(len(dest_hits)), lens)
    base = np.repeat(starts, lens)
    within = np.arange(lens.sum()) - np.repeat(np.cumsum(lens) - lens, lens)
    rows = base + within
    return pd.DataFrame(
        {
            "h": h,
            "row": rows,
            "stop": np.asarray(table.stop)[rows],
            "minute": np.asarray(table.minute)[rows].astype(np.int64),
        }
    )


def _dest_hits(
    table: DayTimetable,
    index: StopIndex,
    near_b: pd.DataFrame,
    from_min: float,
    until_min: float,
) -> pd.DataFrame:
    """Scheduled visits at the stops near B in a time window, with the walk on to B."""
    parts = []
    for r in near_b.itertuples():
        v = _first_rows_after(table, index, int(r.stop), from_min, until_min)
        if not v.empty:
            v["walk_km"] = r.dist_km
            parts.append(v)
    if not parts:
        return pd.DataFrame(columns=["row", "trip", "route", "minute", "stop", "walk_km"])
    return pd.concat(parts, ignore_index=True)


def _direct(
    table: DayTimetable,
    index: StopIndex,
    boards: pd.DataFrame,
    near_b: pd.DataFrame,
    depart_min: int,
) -> list[Option]:
    """Rides that reach a stop near B without a change."""
    if boards.empty or near_b.empty:
        return []
    hits = _dest_hits(table, index, near_b, depart_min, depart_min + 24 * 60)
    if hits.empty:
        return []
    j = boards.merge(hits, on="trip", suffixes=("", "_b"))
    j = j[j["row_b"] > j["row"]]
    if j.empty:
        return []
    j = j.assign(arrive=j["minute_b"] + [walk_min_exact(k) for k in j["walk_km_b"]])
    j = j.sort_values("arrive").drop_duplicates("route", keep="first")
    out = []
    for r in j.itertuples():
        leg = Leg(
            route=int(r.route),
            trip=int(r.trip),
            board_row=int(r.row),
            alight_row=int(r.row_b),
            board_stop=int(r.stop),
            alight_stop=int(r.stop_b),
            board_min=int(r.minute),
            alight_min=int(r.minute_b),
        )
        out.append(
            Option(
                legs=(leg,),
                leave_min=int(r.minute) - walk_min_exact(r.walk_km),
                arrive_min=int(r.arrive),
                walk_start_km=float(r.walk_km),
                walk_end_km=float(r.walk_km_b),
                key=f"d{r.route}-{r.trip}",
            )
        )
    return out


def _change_pairs(stops: pd.DataFrame, a: np.ndarray, b: np.ndarray) -> pd.DataFrame:
    """Pairs (stop in `a`, stop in `b`) within MAX_CHANGE_WALK_KM, same stop included."""
    lat, lon = stops["lat"].to_numpy(), stops["lon"].to_numpy()

    def cells(ids: np.ndarray) -> pd.DataFrame:
        return pd.DataFrame(
            {
                "s": ids,
                "ci": np.floor(lat[ids] / _CELL).astype(np.int64),
                "cj": np.floor(lon[ids] / _CELL).astype(np.int64),
            }
        )

    ca, cb = cells(a), cells(b)
    parts = []
    for di in (-1, 0, 1):
        for dj in (-1, 0, 1):
            m = ca.assign(ci=ca["ci"] + di, cj=ca["cj"] + dj).merge(
                cb, on=["ci", "cj"], suffixes=("_a", "_b")
            )
            parts.append(m[["s_a", "s_b"]])
    pairs = pd.concat(parts, ignore_index=True).drop_duplicates()
    pairs["km"] = distance_km(
        lat[pairs["s_a"].to_numpy()],
        lon[pairs["s_a"].to_numpy()],
        lat[pairs["s_b"].to_numpy()],
        lon[pairs["s_b"].to_numpy()],
    )
    same = pairs["s_a"] == pairs["s_b"]
    pairs.loc[same, "km"] = 0.0
    return pairs[pairs["km"] <= MAX_CHANGE_WALK_KM].reset_index(drop=True)


def _with_change(
    table: DayTimetable,
    stops: pd.DataFrame,
    index: StopIndex,
    boards: pd.DataFrame,
    near_b: pd.DataFrame,
    depart_min: int,
) -> list[Option]:
    """Two rides: off the first at a stop, walk a little, on to a second that reaches B."""
    if boards.empty or near_b.empty:
        return []
    horizon = depart_min + WAIT_MAX_MIN + 4 * 60
    hits = _dest_hits(table, index, near_b, depart_min, horizon)
    if hits.empty:
        return []
    second = _earlier_rows(table, index, hits)
    second = second.join(
        hits[["trip", "route", "row", "minute", "stop", "walk_km"]].add_suffix("_b"), on="h"
    )
    first = _later_rows(table, index, boards)
    if second.empty or first.empty:
        return []
    pairs = _change_pairs(stops, first["stop"].unique(), second["stop"].unique())
    if pairs.empty:
        return []

    board_cols = boards[["trip", "route", "row", "minute", "stop", "walk_km"]]
    first = first.join(board_cols.add_suffix("_a"), on="b")
    j = first.merge(pairs, left_on="stop", right_on="s_a").merge(
        second, left_on="s_b", right_on="stop", suffixes=("_1", "_2")
    )
    if j.empty:
        return []
    need = j["minute_1"] + [walk_min_exact(k) for k in j["km"]] + MIN_CHANGE_SLACK_MIN
    j = j[
        (j["minute_2"] >= need)
        & (j["minute_2"] <= j["minute_1"] + CHANGE_WAIT_MAX_MIN)
        & (j["route_a"] != j["route_b"])
        & (j["trip_a"] != j["trip_b"])
    ]
    if j.empty:
        return []
    j = j.assign(arrive=j["minute_b"] + [walk_min_exact(k) for k in j["walk_km_b"]])
    j = j.sort_values(["arrive", "km"]).drop_duplicates(["route_a", "route_b"], keep="first")
    out = []
    for r in j.itertuples():
        first_leg = Leg(
            route=int(r.route_a),
            trip=int(r.trip_a),
            board_row=int(r.row_a),
            alight_row=int(r.row_1),
            board_stop=int(r.stop_a),
            alight_stop=int(r.stop_1),
            board_min=int(r.minute_a),
            alight_min=int(r.minute_1),
        )
        second_leg = Leg(
            route=int(r.route_b),
            trip=int(r.trip_b),
            board_row=int(r.row_2),
            alight_row=int(r.row_b),
            board_stop=int(r.stop_2),
            alight_stop=int(r.stop_b),
            board_min=int(r.minute_2),
            alight_min=int(r.minute_b),
        )
        out.append(
            Option(
                legs=(first_leg, second_leg),
                leave_min=int(r.minute_a) - walk_min_exact(r.walk_km_a),
                arrive_min=int(r.arrive),
                walk_start_km=float(r.walk_km_a),
                walk_end_km=float(r.walk_km_b),
                walk_change_km=float(r.km),
                key=f"t{r.route_a}-{r.trip_a}-{r.route_b}-{r.trip_b}",
            )
        )
    return out


def _dominated(x: Option, others: list[Option]) -> bool:
    """True when another option is no worse on setting off late, arriving, changes and walking."""
    for y in others:
        if y is x:
            continue
        no_worse = (
            y.leave_min >= x.leave_min
            and y.arrive_min <= x.arrive_min
            and y.transfers <= x.transfers
            and y.walk_km <= x.walk_km + 1e-9
        )
        better = (
            y.leave_min > x.leave_min
            or y.arrive_min < x.arrive_min
            or y.transfers < x.transfers
            or y.walk_km < x.walk_km - 1e-9
        )
        if no_worse and better:
            return True
    return False


def plan_trips(
    table: DayTimetable,
    stops: pd.DataFrame,
    index: StopIndex,
    origin: Place,
    destination: Place,
    depart_min: int,
    *,
    limit: int = MAX_OPTIONS,
) -> list[Option]:
    """Ways from `origin` to `destination` leaving after `depart_min`, best first.

    Direct rides and rides with one change, each on its first catchable bus. An
    option another beats on every count (leaving later, arriving earlier, fewer
    changes, less walking) is dropped. Sorted by arrival, then fewer changes."""
    served = np.diff(index.offsets) > 0
    near_a = stops_near(stops, origin.lat, origin.lon, served=served)
    near_b = stops_near(stops, destination.lat, destination.lon, served=served)
    if near_a.empty or near_b.empty:
        return []
    boards = _board_candidates(table, index, near_a, depart_min)
    options = _direct(table, index, boards, near_b, depart_min)
    options += _with_change(table, stops, index, boards, near_b, depart_min)
    seen: set[tuple] = set()
    unique = []
    for o in sorted(options, key=lambda o: (o.arrive_min, o.transfers, o.leave_min)):
        sig = tuple((leg.route, leg.board_stop, leg.alight_stop) for leg in o.legs)
        if sig not in seen:
            seen.add(sig)
            unique.append(o)
    direct_routes = {o.legs[0].route for o in unique if not o.transfers}
    # Riding a line that goes to B anyway, then changing, is never what you want.
    unique = [o for o in unique if not o.transfers or o.legs[0].route not in direct_routes]
    kept = [o for o in unique if not _dominated(o, unique)]
    return kept[:limit]


# ---------------------------------------------------------------------------
# Drawing a ride along the streets
# ---------------------------------------------------------------------------


def leg_stops(table: DayTimetable, leg: Leg) -> np.ndarray:
    """Store rows of the stops from boarding to getting off, inclusive."""
    return np.arange(leg.board_row, leg.alight_row + 1)


def leg_path(table: DayTimetable, stops: pd.DataFrame, leg: Leg) -> list[list[float]]:
    """[lon, lat] points of the ride along the street shapes, stop to stop.

    Each stretch's path is cut from the street shape of the busiest line there; where
    the store has none the path is the straight line between its stops."""
    lat, lon = stops["lat"].to_numpy(), stops["lon"].to_numpy()
    pair = np.asarray(table.pair)
    stop = np.asarray(table.stop)
    path: list[list[float]] = []
    for r in range(leg.board_row, leg.alight_row):
        s_from, s_to = int(stop[r]), int(stop[r + 1])
        p = int(pair[r])
        seg = table.pair_path(p) if p >= 0 else [[lon[s_from], lat[s_from]], [lon[s_to], lat[s_to]]]
        if len(seg) >= 2:
            # Stored in the direction of the line it was cut from: flip it when we ride the other way.
            first = (seg[0][0] - lon[s_from]) ** 2 + (seg[0][1] - lat[s_from]) ** 2
            last = (seg[-1][0] - lon[s_from]) ** 2 + (seg[-1][1] - lat[s_from]) ** 2
            if last < first:
                seg = seg[::-1]
        path.extend(seg if not path else seg[1:])
    return path


# ---------------------------------------------------------------------------
# Live: delays from buses on the road
# ---------------------------------------------------------------------------


def trip_delay(
    stop_lat: np.ndarray,
    stop_lon: np.ndarray,
    stop_min: np.ndarray,
    bus_lat: float,
    bus_lon: float,
    bus_min: float,
    max_off_km: float = 0.6,
) -> float | None:
    """Minutes a bus is behind the timetable of its trip, from where it is now.

    `stop_*` are the trip's stops in order with their scheduled minutes. The bus is placed on
    the stretch between two consecutive stops it is closest to; its scheduled time there is
    read by how far along the stretch it is. The delay is the time of its last report minus
    that (negative is early). None when the bus is further than `max_off_km` from every
    stretch (off its route, or a road that bends far from the straight line between stops)."""
    if len(stop_min) < 2:
        return None
    # Metres east/north of the bus, flat-earth: fine over a few kilometres.
    kx = 111.32 * float(np.cos(np.radians(bus_lat)))
    x = (np.asarray(stop_lon, dtype=float) - bus_lon) * kx
    y = (np.asarray(stop_lat, dtype=float) - bus_lat) * 110.57
    dx, dy = np.diff(x), np.diff(y)
    seg2 = dx * dx + dy * dy
    with np.errstate(divide="ignore", invalid="ignore"):
        t = np.where(seg2 > 0, -(x[:-1] * dx + y[:-1] * dy) / seg2, 0.0)
    t = np.clip(t, 0.0, 1.0)
    dist = np.hypot(x[:-1] + t * dx, y[:-1] + t * dy)
    k = int(np.argmin(dist))
    if dist[k] > max_off_km:
        return None
    stop_min = np.asarray(stop_min, dtype=float)
    scheduled = stop_min[k] + t[k] * (stop_min[k + 1] - stop_min[k])
    return float(bus_min - scheduled)


def bus_delays(
    table: DayTimetable, index: StopIndex, route: int, pings: pd.DataFrame, tz: str
) -> pd.DataFrame:
    """How late each live bus on a route is: one row per bus that can be matched to a trip.

    `pings` is the latest ping of each vehicle on this route (lat, lon, recorded_at_time in
    UTC, siri_ride__scheduled_start_time). A bus is matched to the route's trip that
    starts at the time the ride was scheduled to; its delay comes from `trip_delay`.
    Columns: vehicle, trip, delay_min, lat, lon, recorded_at_time. Delays beyond two hours
    late or half an hour early are left out as bad data."""
    cols = ["vehicle", "trip", "delay_min", "lat", "lon", "recorded_at_time"]
    need = {"lat", "lon", "recorded_at_time", "siri_ride__scheduled_start_time"}
    if pings.empty or not need.issubset(pings.columns):
        return pd.DataFrame(columns=cols)
    trips = np.flatnonzero(np.asarray(table.inst_route) == route)
    starts = np.asarray(table.minute)[index.bounds[trips]]
    by_start: dict[int, int] = {}
    for t, m in zip(trips, starts, strict=False):
        by_start.setdefault(int(m), int(t))
    stop_lat, stop_lon = table.stops["lat"].to_numpy(), table.stops["lon"].to_numpy()
    out = []
    for r in pings.itertuples():
        sched = pd.to_datetime(r.siri_ride__scheduled_start_time, utc=True, errors="coerce")
        if pd.isna(sched):
            continue
        sched = sched.tz_convert(tz)
        trip = by_start.get(sched.hour * 60 + sched.minute)
        if trip is None:
            continue
        lo, hi = int(index.bounds[trip]), int(index.bounds[trip + 1])
        ids = np.asarray(table.stop)[lo:hi]
        seen = r.recorded_at_time.tz_convert(tz)
        delay = trip_delay(
            stop_lat[ids],
            stop_lon[ids],
            np.asarray(table.minute)[lo:hi].astype(float),
            float(r.lat),
            float(r.lon),
            seen.hour * 60 + seen.minute + seen.second / 60,
        )
        if delay is not None and -30 <= delay <= 120:
            out.append(
                {
                    "vehicle": getattr(r, "vehicle", ""),
                    "trip": trip,
                    "delay_min": delay,
                    "lat": float(r.lat),
                    "lon": float(r.lon),
                    "recorded_at_time": r.recorded_at_time,
                }
            )
    return pd.DataFrame(out, columns=cols)


def leg_delay(leg: Leg, buses: pd.DataFrame) -> tuple[float, str]:
    """(minutes late, basis) to apply to a ride, from the live buses on its line.

    The bus on this very trip when it is on the road; else the median of the line's other
    buses (the line is running late or on time); else nothing is known."""
    if not buses.empty:
        mine = buses[buses["trip"] == leg.trip]
        if not mine.empty:
            return float(mine["delay_min"].iloc[0]), "this bus"
        return float(buses["delay_min"].median()), "buses on this line"
    return 0.0, "timetable only"


@dataclass(frozen=True)
class LegLive:
    """One ride's live-adjusted times and what they rest on."""

    board_min: float
    alight_min: float
    delay_min: float  # applied (never below zero)
    basis: str  # 'this bus' | 'buses on this line' | 'timetable only'
    missed: bool = False  # the change was missed on the live times: this is the next bus


@dataclass(frozen=True)
class LiveArrival:
    """The option with live delays applied."""

    legs: tuple[LegLive, ...]
    arrive_min: float
    scheduled_arrive_min: int

    @property
    def delta_min(self) -> float:
        return self.arrive_min - self.scheduled_arrive_min


def next_ride(
    table: DayTimetable,
    index: StopIndex,
    route: int,
    board_stop: int,
    alight_stop: int,
    after_min: float,
) -> Leg | None:
    """The first trip of `route` from `board_stop` to `alight_stop` leaving at or after `after_min`."""
    rows = index.rows_at(board_stop)
    trips = np.asarray(table.inst)[rows]
    mins = np.asarray(table.minute)[rows]
    ok = (np.asarray(table.inst_route)[trips] == route) & (mins >= after_min)
    for r, t, m in sorted(zip(rows[ok], trips[ok], mins[ok], strict=False), key=lambda x: x[2]):
        hi = int(index.bounds[t + 1])
        later = np.flatnonzero(np.asarray(table.stop)[r + 1 : hi] == alight_stop)
        if len(later):
            off = int(r) + 1 + int(later[0])
            return Leg(
                route=route,
                trip=int(t),
                board_row=int(r),
                alight_row=off,
                board_stop=board_stop,
                alight_stop=alight_stop,
                board_min=int(m),
                alight_min=int(np.asarray(table.minute)[off]),
            )
    return None


def live_arrival(
    table: DayTimetable,
    index: StopIndex,
    option: Option,
    delays: list[tuple[float, str]],
    stops: pd.DataFrame,
) -> LiveArrival:
    """Apply a delay to each ride of `option` and work out when you get to B.

    `delays` has one (minutes late, basis) per ride; early buses count as on time
    (you can't board a bus that already left). A ride's delay carries to the stop where
    you get off. On a change, if the first bus gets in too late to walk to the second,
    the second ride becomes the next trip of that line (by timetable plus its delay)."""
    live: list[LegLive] = []
    ready: float | None = None  # when you are at the stop of the next ride
    last_alight = float(option.legs[0].board_min)
    leg_out: list[Leg] = []
    for n, (leg, (delay, basis)) in enumerate(zip(option.legs, delays, strict=False)):
        delay = max(0.0, float(delay))
        used, missed = leg, False
        if n > 0 and ready is not None and leg.board_min + delay < ready:
            nxt = next_ride(table, index, leg.route, leg.board_stop, leg.alight_stop, ready - delay)
            if nxt is not None:
                used, missed = nxt, True
        board = used.board_min + delay
        alight = used.alight_min + delay
        live.append(LegLive(board, alight, delay, basis, missed))
        leg_out.append(used)
        last_alight = alight
        if n + 1 < len(option.legs):
            nxt_leg = option.legs[n + 1]
            km = float(
                distance_km(
                    stops["lat"].iat[used.alight_stop],
                    stops["lon"].iat[used.alight_stop],
                    stops["lat"].iat[nxt_leg.board_stop],
                    stops["lon"].iat[nxt_leg.board_stop],
                )
            )
            ready = alight + walk_min_exact(km) + MIN_CHANGE_SLACK_MIN
    arrive = last_alight + walk_min_exact(option.walk_end_km)
    return LiveArrival(
        legs=tuple(live), arrive_min=arrive, scheduled_arrive_min=option.arrive_min
    )
