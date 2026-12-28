"""
Today's timetable, boiled down for the Busiest corridors page.

The Stride API answers timetable questions stop by stop. That is fine for one
city, but far too slow for the whole country: a single five-minute slice of
the national timetable is over 10,000 rows. The Ministry's GTFS feed has the
whole timetable in one file, so once a day (in the same subprocess that
builds the street shapes) we reduce it to what the page needs, for today and
tomorrow:

    data/gtfs_days/<day>/
        inst.npy, stop.npy,      one row per scheduled stop visit, ordered by
        minute.npy, pair.npy     trip: which trip, which stop, the minute of
                                 the day it leaves, and which stop-to-stop
                                 stretch starts there (-1 at the last stop)
        inst_route.npy           the route of each trip
        routes.parquet           route_id, line number, operator, licence number
        stops.parquet            stop_id, code, Hebrew name and city, lat, lon
        pair_a.npy, pair_b.npy   the two stops of each stretch
        pair_offsets.npy,        each stretch's path along the street
        pair_coords.npy
        pair_shaped.npy          1 where that path was cut from a GTFS street
                                 shape, 0 where geometry is missing and the
                                 stored coords are only the two stop ends
                                 (a schematic straight, never a street)
        meta.json

Any area and any time window is then a few numpy passes over ~4M rows,
well under a second for the whole country. Trains are left out: the page is
about streets, and the feed has no track shapes for them.

Nothing here imports Streamlit.
"""

from __future__ import annotations

import datetime as dt
import json
import math
import os
import re
import shutil
import tempfile
import time
from dataclasses import dataclass
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.csv as pcsv
from config import DISK_CACHE_DIR, ISRAEL_TIMEZONE

DAYS_DIR = os.path.join(DISK_CACHE_DIR, "gtfs_days")
SOURCE_FILES = ("calendar.txt", "routes.txt", "trips.txt", "stops.txt", "stop_times.txt")
# Bump when the stored rows change (2: trains included; 3: wheelchair flag per trip; 4: GTFS trip id
# per trip; 5: blank stop cities filled from clear nearest neighbour; 6: pair_shaped flag, so a
# missing-geometry straight fallback can never pass as a GTFS street shape). A day store with
# another number is rebuilt by itself; schema-5 stores still load meanwhile (see pair_shaped).
STORE_SCHEMA = 6
MAX_OFF_ROUTE_M = 60.0
_DAY = 86_400
_WEEKDAYS = ("monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday")
_CITY_RE = re.compile(r"עיר:\s*(.*?)\s*(?:רציף:|קומה:|$)")
_ROW_ARRAYS = ("inst", "stop", "minute", "pair")
_FILES = (
    *(f"{n}.npy" for n in _ROW_ARRAYS),
    "inst_route.npy",
    "inst_wheelchair.npy",
    "inst_trip_id.npy",
    "routes.parquet",
    "stops.parquet",
    "pair_a.npy",
    "pair_b.npy",
    "pair_offsets.npy",
    "pair_coords.npy",
    "meta.json",
)


# ---------------------------------------------------------------------------
# Which days, and whether they are built
# ---------------------------------------------------------------------------


def israel_day(offset_days: int = 0) -> str:
    today = dt.datetime.now(ZoneInfo(ISRAEL_TIMEZONE)).date()
    return (today + dt.timedelta(days=offset_days)).isoformat()


def wanted_days() -> list[str]:
    """Today and the next four days, so the planner can avoid Shabbat and holidays."""
    return [israel_day(i) for i in range(5)]


def day_dir(day: str, root: str = DAYS_DIR) -> str:
    return os.path.join(root, day)


def read_day_meta(day: str, root: str = DAYS_DIR) -> dict:
    try:
        with open(os.path.join(day_dir(day, root), "meta.json"), encoding="utf-8") as f:
            return json.load(f)
    except (OSError, ValueError):
        return {}


def is_built(day: str, root: str = DAYS_DIR) -> bool:
    return all(os.path.exists(os.path.join(day_dir(day, root), f)) for f in _FILES)


def days_to_build(version: str, root: str = DAYS_DIR) -> list[str]:
    """Wanted days that are missing or were built from an older feed."""
    return [
        d
        for d in wanted_days()
        if not is_built(d, root)
        or read_day_meta(d, root).get("version") != version
        or read_day_meta(d, root).get("schema") != STORE_SCHEMA
    ]


def prune_old_days(root: str = DAYS_DIR, keep_from: str | None = None) -> None:
    """Drop stores for days before yesterday."""
    keep_from = keep_from or israel_day(-1)
    if not os.path.isdir(root):
        return
    for name in os.listdir(root):
        if re.fullmatch(r"\d{4}-\d{2}-\d{2}", name) and name < keep_from:
            shutil.rmtree(os.path.join(root, name), ignore_errors=True)


# ---------------------------------------------------------------------------
# Building
# ---------------------------------------------------------------------------


def _active_services(cal: pd.DataFrame, day: dt.date) -> np.ndarray:
    ds = day.strftime("%Y%m%d")
    m = (cal[_WEEKDAYS[day.weekday()]] == 1) & (cal["start_date"] <= ds) & (cal["end_date"] >= ds)
    return cal.loc[m, "service_id"].to_numpy()


def _fill_blank_cities(city: pd.Series, lat: np.ndarray, lon: np.ndarray) -> pd.Series:
    """City for stops whose stop_desc has none (all 70 railway stations in the
    Dec 2025 feed): the clear nearest city within 400 m, else blank.

    A neighbour can sit across a municipal border, so a fill needs a clear
    winner: the nearest city-bearing stop must be at most 400 m away and no
    other city may have a stop within 1.5x that distance. Ambiguous border
    stations stay blank rather than risk a wrong city."""
    out = city.to_numpy(dtype=object).copy()
    finite = np.isfinite(lat) & np.isfinite(lon)
    blank = np.flatnonzero((out == "") & finite)
    known = np.flatnonzero((out != "") & finite)
    if not len(blank) or not len(known):
        return pd.Series(out, index=city.index)
    kx = 111_320.0 * math.cos(math.radians(float(np.mean(lat[known]))))
    kx_pts, ky_pts = lon[known] * kx, lat[known] * 110_574.0
    # Grid known stops into 600 m cells: 3x3 neighbourhood covers the 400 m fill
    # radius and the 1.5x rival radius (up to 600 m) in every direction.
    cell = 600.0
    grid: dict[tuple[int, int], list[int]] = {}
    for j, (x, y) in enumerate(zip(kx_pts, ky_pts, strict=True)):
        grid.setdefault((int(x // cell), int(y // cell)), []).append(j)
    for i in blank:
        x, y = lon[i] * kx, lat[i] * 110_574.0
        cx, cy = int(x // cell), int(y // cell)
        cand = [
            j
            for dx in (-1, 0, 1)
            for dy in (-1, 0, 1)
            for j in grid.get((cx + dx, cy + dy), [])
        ]
        if not cand:
            continue
        cand = np.asarray(cand)
        dist = np.hypot(kx_pts[cand] - x, ky_pts[cand] - y)
        order = np.argsort(dist)
        best = order[0]
        if dist[best] > 400.0:
            continue
        best_city = out[known[cand[best]]]
        rival = dist[(out[known[cand]] != best_city)]
        if len(rival) and rival.min() <= 1.5 * dist[best]:
            continue
        out[i] = best_city
    return pd.Series(out, index=city.index)


def _read_stops(path: str) -> pd.DataFrame:
    s = pd.read_csv(
        path,
        encoding="utf-8-sig",
        keep_default_na=False,
        usecols=["stop_id", "stop_code", "stop_name", "stop_desc", "stop_lat", "stop_lon"],
        dtype={
            "stop_id": "int64",
            "stop_code": str,
            "stop_name": str,
            "stop_desc": str,
            "stop_lat": "float64",
            "stop_lon": "float64",
        },
    )
    city = s["stop_desc"].str.extract(_CITY_RE, expand=False).fillna("").str.strip()
    city = _fill_blank_cities(city, s["stop_lat"].to_numpy(), s["stop_lon"].to_numpy())
    return pd.DataFrame(
        {
            "stop_id": s["stop_id"].to_numpy(np.int64),
            "code": s["stop_code"].str.strip(),
            "name": s["stop_name"].str.strip(),
            "city": city,
            "lat": s["stop_lat"].to_numpy(np.float64),
            "lon": s["stop_lon"].to_numpy(np.float64),
        }
    )


def _check_stops(stops: pd.DataFrame) -> None:
    """Refuse a stops file whose names or cities mostly vanished.

    Blank stop_desc on the 70 rail stations was survivable; the same damage
    across the file (a renamed city marker, a blanked column) would silently
    blank every city on the site while the store still reads as fresh."""
    if len(stops) < 1000:
        raise ValueError(f"GTFS stops file has only {len(stops)} stops; keeping the old store")
    blank_city = float((stops["city"] == "").mean())
    blank_name = float((stops["name"] == "").mean())
    if blank_city > 0.2 or blank_name > 0.05:
        raise ValueError(
            f"GTFS stops look gutted: {blank_city:.0%} blank cities, "
            f"{blank_name:.0%} blank names; keeping the old store"
        )
    if not stops["lat"].between(29.0, 33.6).mean() > 0.99 or not stops["lon"].between(
        34.0, 36.1
    ).mean() > 0.99:
        raise ValueError("GTFS stop coordinates are mostly outside Israel; keeping the old store")


def _read_stop_times(path: str, trip_ids: pd.Index, stop_ids: pd.Index) -> dict[str, np.ndarray]:
    """Rows of the wanted trips: trip index, seconds after the service day's midnight,
    stop index and sequence, ordered by (trip, sequence)."""
    opts = pcsv.ConvertOptions(
        include_columns=["trip_id", "departure_time", "stop_id", "stop_sequence"],
        column_types={
            "trip_id": pa.string(),
            "departure_time": pa.string(),
            "stop_id": pa.int64(),
            "stop_sequence": pa.int32(),
        },
    )
    reader = pcsv.open_csv(
        path, read_options=pcsv.ReadOptions(block_size=64 << 20), convert_options=opts
    )
    parts: dict[str, list[np.ndarray]] = {"trip": [], "sec": [], "stop": [], "seq": []}
    for batch in reader:
        trip = trip_ids.get_indexer(batch.column("trip_id").to_pandas())
        keep = trip >= 0
        if not keep.any():
            continue
        hms = pc.split_pattern(batch.column("departure_time"), ":")
        sec = sum(
            pc.cast(pc.list_element(hms, i), pa.int32()).to_numpy(zero_copy_only=False) * k
            for i, k in ((0, 3600), (1, 60), (2, 1))
        )
        stop = stop_ids.get_indexer(batch.column("stop_id").to_numpy())
        keep &= stop >= 0
        parts["trip"].append(trip[keep].astype(np.int32))
        parts["sec"].append(np.asarray(sec)[keep].astype(np.int32))
        parts["stop"].append(stop[keep].astype(np.int32))
        parts["seq"].append(batch.column("stop_sequence").to_numpy()[keep].astype(np.int32))
    out = {k: (np.concatenate(v) if v else np.zeros(0, np.int32)) for k, v in parts.items()}
    order = np.lexsort((out["seq"], out["trip"]))
    return {k: v[order] for k, v in out.items()}


def _project_stops(pts: np.ndarray, d: np.ndarray, lat: np.ndarray, lon: np.ndarray) -> np.ndarray:
    """Metres along the route for each stop in trip order (NaN when off the route).

    Each stop is matched no earlier than the one before it, so a loop line that
    passes the same corner twice still cuts its stretches in the right place."""
    kx = 111_320.0 * math.cos(math.radians(float(np.mean(lat))))
    x, y = pts[:, 0] * kx, pts[:, 1] * 110_574.0
    ax, ay, dx, dy = x[:-1], y[:-1], np.diff(x), np.diff(y)
    seg2 = dx * dx + dy * dy
    px, py = (lon * kx)[:, None], (lat * 110_574.0)[:, None]
    with np.errstate(invalid="ignore", divide="ignore"):
        t = np.clip(np.where(seg2 > 0, ((px - ax) * dx + (py - ay) * dy) / seg2, 0.0), 0, 1)
    off = np.hypot(ax + t * dx - px, ay + t * dy - py)
    along = d[:-1] + t * (d[1:] - d[:-1])
    out = np.full(len(lat), np.nan)
    floor = -np.inf
    for k in range(len(lat)):
        row = np.where(along[k] >= floor - 5, off[k], np.inf)
        j = int(row.argmin())
        if row[j] <= MAX_OFF_ROUTE_M:
            out[k] = along[k, j]
            floor = out[k]
    return out


def _cut(pts: np.ndarray, d: np.ndarray, m0: float, m1: float) -> np.ndarray:
    lo, hi = (m0, m1) if m0 <= m1 else (m1, m0)
    hi = min(hi, float(d[-1]))
    inner = pts[(d > lo) & (d < hi)]
    start = [np.interp(lo, d, pts[:, 0]), np.interp(lo, d, pts[:, 1])]
    end = [np.interp(hi, d, pts[:, 0]), np.interp(hi, d, pts[:, 1])]
    return np.vstack([start, inner, end])


def _straight_m(a_lat: float, a_lon: float, b_lat: float, b_lon: float) -> float:
    return math.hypot(
        (b_lon - a_lon) * 111_320.0 * math.cos(math.radians(a_lat)), (b_lat - a_lat) * 110_574.0
    )


def _pair_paths(
    rows: dict[str, np.ndarray],
    pair: np.ndarray,
    n_pairs: int,
    inst_route_id: np.ndarray,
    stops: pd.DataFrame,
    shapes,
) -> tuple[np.ndarray, np.ndarray]:
    """A street path for every stretch, cut out of the busiest line that drives it.

    Returns (offsets, coords, shaped). Where no GTFS shape could be cut the
    coords are just the two stop ends and shaped is False: geometry missing,
    a schematic straight for direction only, never to be drawn as a street.
    """
    lat, lon = stops["lat"].to_numpy(), stops["lon"].to_numpy()
    inst, stop = rows["inst"], rows["stop"]
    starts = np.flatnonzero(pair >= 0)
    df = pd.DataFrame({"pair": pair[starts], "route": inst_route_id[inst[starts]], "row": starts})
    rep = (
        df.groupby(["pair", "route"], sort=False)
        .agg(n=("row", "size"), row=("row", "min"))
        .reset_index()
        .sort_values(["pair", "n"], ascending=[True, False])
        .drop_duplicates("pair")
        .set_index("pair")["row"]
    )
    rep_row = rep.reindex(range(n_pairs)).to_numpy()

    # Trips are numbered 0..n-1 in row order, so trip i's rows are bounds[i]:bounds[i+1].
    bounds = np.r_[0, np.flatnonzero(inst[1:] != inst[:-1]) + 1, len(inst)]
    paths: list[np.ndarray | None] = [None] * n_pairs
    by_inst: dict[int, list[int]] = {}
    for p, r in enumerate(rep_row):
        by_inst.setdefault(int(inst[int(r)]), []).append(p)
    for i, plist in by_inst.items():
        s, e = int(bounds[i]), int(bounds[i + 1])
        span = shapes._span(inst_route_id[i]) if shapes is not None else None
        if span is None:
            continue
        pts = np.asarray(shapes.coords[span[0] : span[1]], dtype=np.float64)
        d = np.asarray(shapes.dist[span[0] : span[1]], dtype=np.float64)
        if len(pts) < 2:
            continue
        st = stop[s:e]
        along = _project_stops(pts, d, lat[st], lon[st])
        for p in plist:
            k = int(rep_row[p]) - s
            m0, m1 = along[k], along[k + 1]
            if not (np.isfinite(m0) and np.isfinite(m1)) or abs(m1 - m0) < 1:
                continue
            a, b = st[k], st[k + 1]
            if abs(m1 - m0) > 5 * _straight_m(lat[a], lon[a], lat[b], lon[b]) + 1000:
                continue
            paths[p] = _cut(pts, d, m0, m1)

    offsets, coords = [0], []
    shaped = np.zeros(n_pairs, dtype=np.int8)
    a_stop = stop[rep_row.astype(np.int64)]
    b_stop = stop[rep_row.astype(np.int64) + 1]
    for p in range(n_pairs):
        path = paths[p]
        if path is None:
            path = np.array([[lon[a_stop[p]], lat[a_stop[p]]], [lon[b_stop[p]], lat[b_stop[p]]]])
        else:
            shaped[p] = 1
        coords.append(path.astype(np.float32))
        offsets.append(offsets[-1] + len(path))
    return np.asarray(offsets, dtype=np.int64), np.concatenate(coords), shaped


def _build_day(
    day: str,
    base: dict[str, np.ndarray],
    trip_service: np.ndarray,
    trip_route: np.ndarray,
    trip_wheelchair: np.ndarray,
    trip_ids: np.ndarray,
    cal: pd.DataFrame,
    routes: pd.DataFrame,
    stops: pd.DataFrame,
    shapes,
    version: str,
    root: str,
) -> dict:
    d = dt.date.fromisoformat(day)
    today = np.isin(trip_service, _active_services(cal, d))
    yesterday = np.isin(trip_service, _active_services(cal, d - dt.timedelta(days=1)))
    trip, sec = base["trip"], base["sec"]
    a = today[trip] & (sec < _DAY)  # today's trips, before midnight
    b = yesterday[trip] & (sec >= _DAY)  # last night's trips, after midnight
    n_trips = len(trip_service)
    inst_raw = np.concatenate([trip[a], trip[b] + n_trips])  # already in (trip, seq) order
    rows = {
        "stop": np.concatenate([base["stop"][a], base["stop"][b]]),
        "minute": np.concatenate([sec[a] // 60, (sec[b] - _DAY) // 60]).astype(np.int16),
    }
    seq = np.concatenate([base["seq"][a], base["seq"][b]])
    uniq, inst = np.unique(inst_raw, return_inverse=True)
    rows["inst"] = inst.astype(np.int32)
    inst_route = trip_route[uniq % n_trips].astype(np.int32)

    stop = rows["stop"]
    nxt = (inst[1:] == inst[:-1]) & (seq[1:] == seq[:-1] + 1) & (stop[1:] != stop[:-1])
    lo = np.minimum(stop[:-1], stop[1:]).astype(np.int64)
    hi = np.maximum(stop[:-1], stop[1:]).astype(np.int64)
    keys = lo * len(stops) + hi
    pair_keys, pair_idx = np.unique(keys[nxt], return_inverse=True)
    pair = np.full(len(stop), -1, dtype=np.int32)
    pair[:-1][nxt] = pair_idx
    route_ids = pd.to_numeric(routes["route_id"], errors="coerce").fillna(-1).to_numpy(np.int64)
    offsets, coords, shaped = _pair_paths(
        rows, pair, len(pair_keys), route_ids[inst_route], stops, shapes
    )

    work = tempfile.mkdtemp(prefix=f"{day}-", dir=root)
    try:
        for name in _ROW_ARRAYS:
            np.save(os.path.join(work, f"{name}.npy"), rows[name] if name != "pair" else pair)
        np.save(os.path.join(work, "inst_route.npy"), inst_route)
        np.save(os.path.join(work, "inst_wheelchair.npy"), trip_wheelchair[uniq % n_trips])
        np.save(os.path.join(work, "inst_trip_id.npy"), trip_ids[uniq % n_trips].astype(str))
        np.save(os.path.join(work, "pair_a.npy"), (pair_keys // len(stops)).astype(np.int32))
        np.save(os.path.join(work, "pair_b.npy"), (pair_keys % len(stops)).astype(np.int32))
        np.save(os.path.join(work, "pair_offsets.npy"), offsets)
        np.save(os.path.join(work, "pair_coords.npy"), coords)
        np.save(os.path.join(work, "pair_shaped.npy"), shaped)
        routes.to_parquet(os.path.join(work, "routes.parquet"), index=False)
        stops.to_parquet(os.path.join(work, "stops.parquet"), index=False)
        meta = {
            "day": day,
            "version": version,
            "schema": STORE_SCHEMA,
            "built_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
            "rows": int(len(stop)),
            "trips": int(len(uniq)),
            "pairs": int(len(pair_keys)),
            "path_points": int(len(coords)),
            "shaped_pairs": int(shaped.sum()),
        }
        with open(os.path.join(work, "meta.json"), "w", encoding="utf-8") as f:
            json.dump(meta, f)
        target = day_dir(day, root)
        old = None
        if os.path.exists(target):
            old = target + ".old"
            shutil.rmtree(old, ignore_errors=True)
            os.replace(target, old)
        os.replace(work, target)
        if old:
            shutil.rmtree(old, ignore_errors=True)
        return meta
    finally:
        if os.path.exists(work):
            shutil.rmtree(work, ignore_errors=True)


def build_days(raw: str, days: list[str], shapes, version: str, root: str = DAYS_DIR) -> list[dict]:
    """Build the stores for `days` from extracted GTFS files in `raw`."""
    os.makedirs(root, exist_ok=True)
    cal = pd.read_csv(
        os.path.join(raw, "calendar.txt"),
        encoding="utf-8-sig",
        dtype={"service_id": "int64", "start_date": str, "end_date": str},
    )
    routes = pd.read_csv(
        os.path.join(raw, "routes.txt"),
        encoding="utf-8-sig",
        keep_default_na=False,
        usecols=["route_id", "agency_id", "route_short_name", "route_desc", "route_type"],
        dtype=str,
    )
    # Trains and light rail are kept: the planner and the busiest pages cover all scheduled
    # public transport in the feed, not just buses.
    routes = routes.reset_index(drop=True)
    # route_desc is "<licence number>-<direction>-<variant>": one licence number per line,
    # so it tells line 1 in Haifa apart from line 1 in Ashdod.
    routes["line_key"] = routes["route_desc"].str.split("-").str[0].str.strip()
    blank = routes["line_key"] == ""
    routes.loc[blank, "line_key"] = (
        routes.loc[blank, "agency_id"] + "/" + routes.loc[blank, "route_short_name"]
    )
    # wheelchair_accessible: 1 = the bus can take a wheelchair, 2 = it cannot, blank or 0 = not known.
    trip_cols = ["route_id", "service_id", "trip_id"]  # trip_id: the feed's id, for live matching
    has_wheelchair = (
        "wheelchair_accessible"
        in pd.read_csv(os.path.join(raw, "trips.txt"), encoding="utf-8-sig", nrows=0).columns
    )
    if has_wheelchair:
        trip_cols.append("wheelchair_accessible")
    trips = pd.read_csv(
        os.path.join(raw, "trips.txt"),
        encoding="utf-8-sig",
        usecols=trip_cols,
        dtype={
            "route_id": str,
            "service_id": "int64",
            "trip_id": str,
            "wheelchair_accessible": str,
        },
        keep_default_na=False,
    )
    if not has_wheelchair:
        trips["wheelchair_accessible"] = ""
    wanted = set()
    for day in days:
        d = dt.date.fromisoformat(day)
        wanted.update(_active_services(cal, d))
        wanted.update(_active_services(cal, d - dt.timedelta(days=1)))
    route_index = pd.Index(routes["route_id"])
    trips = trips[trips["service_id"].isin(wanted)].drop_duplicates("trip_id")
    trips = trips.assign(route=route_index.get_indexer(trips["route_id"]))
    trips = trips[trips["route"] >= 0].reset_index(drop=True)
    stops = _read_stops(os.path.join(raw, "stops.txt"))
    _check_stops(stops)

    base = _read_stop_times(
        os.path.join(raw, "stop_times.txt"), pd.Index(trips["trip_id"]), pd.Index(stops["stop_id"])
    )
    trip_service = trips["service_id"].to_numpy(np.int64)
    trip_route = trips["route"].to_numpy(np.int32)
    trip_ids = trips["trip_id"].to_numpy(str)
    trip_wheelchair = np.where(trips["wheelchair_accessible"].str.strip() == "1", 1, 0).astype(
        np.int8
    )
    trip_wheelchair = np.where(
        trips["wheelchair_accessible"].str.strip() == "2", 2, trip_wheelchair
    ).astype(np.int8)
    out = [
        _build_day(
            day,
            base,
            trip_service,
            trip_route,
            trip_wheelchair,
            trip_ids,
            cal,
            routes,
            stops,
            shapes,
            version,
            root,
        )
        for day in days
    ]
    prune_old_days(root)
    return out


# ---------------------------------------------------------------------------
# Using a day's store
# ---------------------------------------------------------------------------


@dataclass
class Window:
    """What runs in an area during a time window."""

    trips: int
    lines: int
    stops: pd.DataFrame  # stop index, visits
    pairs: pd.DataFrame  # pair index, trips (both directions)
    cities: pd.DataFrame  # Hebrew city, trips that stop there


@dataclass(frozen=True)
class DayTimetable:
    day: str
    version: str
    inst: np.ndarray
    stop: np.ndarray
    minute: np.ndarray
    pair: np.ndarray
    inst_route: np.ndarray
    routes: pd.DataFrame
    stops: pd.DataFrame
    pair_a: np.ndarray
    pair_b: np.ndarray
    pair_offsets: np.ndarray
    pair_coords: np.ndarray
    inst_wheelchair: np.ndarray | None = None  # per trip: 1 accessible, 2 not, 0 not known
    inst_trip_id: np.ndarray | None = None  # per trip: the GTFS trip_id, to match the live feed
    # Per stretch: True only where pair_coords was cut from a GTFS street
    # shape. False = geometry missing; the coords are the straight stop ends.
    pair_shaped: np.ndarray | None = None

    def __post_init__(self) -> None:
        # Tables built without these: nothing is known to be accessible, and no trip has an id.
        if self.inst_wheelchair is None:
            object.__setattr__(
                self, "inst_wheelchair", np.zeros(len(self.inst_route), dtype=np.int8)
            )
        if self.inst_trip_id is None:
            object.__setattr__(self, "inst_trip_id", np.array([""] * len(self.inst_route)))
        if self.pair_shaped is None:
            object.__setattr__(self, "pair_shaped", self._infer_pair_shaped())

    def _infer_pair_shaped(self) -> np.ndarray:
        """Conservative shaped flags for a pre-schema-6 store (no flag file).

        A stored path counts as a GTFS street shape only when it cannot be
        the straight fallback: more than two points, or an end that is not
        exactly a stop end (a shape cut starts/ends on the shape, projected
        from the stops). A two-point stop-to-stop path is geometry missing,
        even if a straight street might have produced it — never claim a
        street we cannot prove.
        """
        n = len(self.pair_a)
        shaped = np.zeros(n, dtype=bool)
        if n == 0 or len(self.pair_offsets) != n + 1 or len(self.stops) == 0:
            return shaped
        lat = self.stops["lat"].to_numpy(dtype=np.float64)
        lon = self.stops["lon"].to_numpy(dtype=np.float64)
        offsets = np.asarray(self.pair_offsets)
        coords = np.asarray(self.pair_coords, dtype=np.float64)
        for p in range(n):
            s, e = int(offsets[p]), int(offsets[p + 1])
            if e - s > 2:
                shaped[p] = True
            elif e - s == 2:
                a, b = int(self.pair_a[p]), int(self.pair_b[p])
                if not (0 <= a < len(lat) and 0 <= b < len(lat)):
                    continue
                ends = {(round(float(coords[s][0]), 5), round(float(coords[s][1]), 5)),
                        (round(float(coords[s + 1][0]), 5), round(float(coords[s + 1][1]), 5))}
                stops = {(round(float(lon[a]), 5), round(float(lat[a]), 5)),
                         (round(float(lon[b]), 5), round(float(lat[b]), 5))}
                shaped[p] = ends != stops
        return shaped

    @classmethod
    def load(cls, day: str, root: str = DAYS_DIR) -> DayTimetable | None:
        if not is_built(day, root):
            return None
        base = day_dir(day, root)
        arr = {
            n: np.load(os.path.join(base, f"{n}.npy"), mmap_mode="r")
            for n in (
                *_ROW_ARRAYS,
                "inst_route",
                "inst_wheelchair",
                "inst_trip_id",
                "pair_a",
                "pair_b",
                "pair_offsets",
                "pair_coords",
            )
        }
        shaped_file = os.path.join(base, "pair_shaped.npy")
        if os.path.exists(shaped_file):  # absent in a pre-schema-6 store: inferred
            arr["pair_shaped"] = np.load(shaped_file, mmap_mode="r").astype(bool)
        return cls(
            day=day,
            version=read_day_meta(day, root).get("version", ""),
            routes=pd.read_parquet(os.path.join(base, "routes.parquet")),
            stops=pd.read_parquet(os.path.join(base, "stops.parquet")),
            **arr,
        )

    def in_box(self, lat_range: tuple[float, float], lon_range: tuple[float, float]) -> np.ndarray:
        lat, lon = self.stops["lat"].to_numpy(), self.stops["lon"].to_numpy()
        return (
            (lat >= lat_range[0])
            & (lat <= lat_range[1])
            & (lon >= lon_range[0])
            & (lon <= lon_range[1])
        )

    def window(self, hour_from: int, hour_to: int, area: np.ndarray | None = None) -> Window:
        """Trips, stop visits and stretch traversals leaving a stop in [from, to) hours.

        `area` is a per-stop mask (see in_box); stretches count only when both
        of their stops are inside it."""
        minute = np.asarray(self.minute)
        mask = (minute >= hour_from * 60) & (minute < hour_to * 60)
        stop = np.asarray(self.stop)
        if area is not None:
            mask &= area[stop]
        idx = np.flatnonzero(mask)
        inst = np.asarray(self.inst)[idx]
        st = stop[idx]

        n_inst = len(self.inst_route)
        seen = np.bincount(inst, minlength=n_inst) > 0
        active = np.flatnonzero(seen)
        lines = self.routes["line_key"].to_numpy()[np.asarray(self.inst_route)[active]]

        visits = np.bincount(st, minlength=len(self.stops))
        hit = np.flatnonzero(visits)
        stops = pd.DataFrame({"stop": hit, "visits": visits[hit]})

        pr = np.asarray(self.pair)[idx]
        pr = pr[pr >= 0]
        if area is not None and len(pr):
            pr = pr[area[np.asarray(self.pair_b)[pr]] & area[np.asarray(self.pair_a)[pr]]]
        counts = np.bincount(pr, minlength=len(self.pair_a)) if len(pr) else np.zeros(0, int)
        used = np.flatnonzero(counts)
        pairs = pd.DataFrame({"pair": used, "trips": counts[used]})

        city_codes, city_names = pd.factorize(self.stops["city"])
        key = np.unique(inst.astype(np.int64) * (len(city_names) + 1) + city_codes[st])
        per_city = np.bincount(key % (len(city_names) + 1), minlength=len(city_names) + 1)
        nz = np.flatnonzero(per_city[: len(city_names)])
        cities = pd.DataFrame({"city": np.asarray(city_names)[nz], "trips": per_city[nz]})

        return Window(
            trips=int(len(active)),
            lines=int(len(set(lines))),
            stops=stops,
            pairs=pairs,
            cities=cities,
        )

    def pair_path(self, p: int, decimals: int = 5) -> list[list[float]]:
        """Stored [lon, lat] coords for a stretch. Check pair_geometry first:
        a 'missing' stretch returns only its two stop ends (schematic)."""
        s, e = int(self.pair_offsets[p]), int(self.pair_offsets[p + 1])
        return np.round(np.asarray(self.pair_coords[s:e], dtype=np.float64), decimals).tolist()

    def pair_geometry(self, p: int) -> str:
        """'gtfs_shape' where the stretch follows a GTFS street shape, else
        'missing' (no street geometry; do not draw it as a normal route)."""
        shaped = self.pair_shaped
        return "gtfs_shape" if shaped is not None and 0 <= p < len(shaped) and shaped[p] else "missing"
