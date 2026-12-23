"""
Shared building blocks.

* The Streamlit caching boundary: every Stride API call goes through a cached
  function here, so all visitors share one upstream request per cache window.
* Reusable widgets: page header, stat tiles, map, legend, bar chart, footer.
"""

from __future__ import annotations

import json
import logging
import os
import re
import shutil
import subprocess
import sys
import threading
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor

import altair as alt
import gtfs_feed
import gtfs_timetable
import numpy as np
import pandas as pd
import pydeck as pdk
import streamlit as st
from api_client import StrideAPIError, StrideClient, StrideValidationError
from config import (
    AXIS,
    CACHE_TTL_LIVE_SEC,
    CACHE_TTL_REFERENCE_SEC,
    CACHE_TTL_ROUTES_SEC,
    CACHE_TTL_SHAPE_SEC,
    DISK_CACHE_DIR,
    DISK_CACHE_KEEP_DAYS,
    GRID,
    HIGHLIGHT,
    INK,
    INK_2,
    ISRAEL_TIMEZONE,
    LINE_KINDS,
    NEAR_ME_RADIUS_KM,
    NEARBY_STOPS_MAX,
    NEARBY_STOPS_RADIUS_M,
    NEARBY_WINDOW_MIN,
    NIGHT_END_MIN,
    NIGHT_SHARE,
    NIGHT_START_MIN,
    PLACES,
    SERIES_1,
    SERVICE_TYPES,
    SURFACE,
    hex_to_rgb,
)
from data_processor import (
    AREA_PAGE_LIMIT,
    LIVE_PAGE_LIMIT,
    ROUTE_FIELDS,
    STOP_FIELDS,
    RouteGeometry,
    attach_route_info,
    build_line_catalog,
    build_route_geometry,
    build_routes_table,
    busiest_stops,
    collect_pages,
    corridor_segments,
    distance_km,
    filter_catalog,
    haversine_bbox,
    iso,
    missing_fields,
    place_lookup,
    sanitize_siri,
    translate,
)
from freshness import publish

log = logging.getLogger(__name__)

FONT_STACK = "system-ui, -apple-system, 'Segoe UI', sans-serif"


# ===========================================================================
#  Time helpers
# ===========================================================================


def israel_now() -> pd.Timestamp:
    return pd.Timestamp.now(tz=ISRAEL_TIMEZONE)


def israel_today() -> str:
    return israel_now().strftime("%Y-%m-%d")


# ===========================================================================
#  API client
# ===========================================================================


@st.cache_resource(show_spinner=False)
def get_client() -> StrideClient:
    """One pooled HTTP client for the whole server process."""
    return StrideClient()


def report_api_error(err: StrideAPIError, *, where: str) -> None:
    """Surface an API failure consistently. Caller decides whether to stop()."""
    if isinstance(err, StrideValidationError):
        st.warning(f"The transit data service rejected the request for {where}.", icon="⚠️")
        with st.expander("Details", expanded=False):
            st.json(err.details if err.details is not None else str(err))
    else:
        st.warning(
            f"The transit data service didn't answer in time ({where}). "
            "It has slow spells; try again in a minute.",
            icon="⏳",
        )


# ===========================================================================
#  Reference data on disk: data/<Israel date>/routes.json, stops.json
# ===========================================================================

_DAY_DIR = re.compile(r"\d{4}-\d{2}-\d{2}")


def _day_file(day: str, name: str) -> str:
    return os.path.join(DISK_CACHE_DIR, day, name)


def _write_json_atomic(path: str, data: list[dict]) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = f"{path}.tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False)
    os.replace(tmp, path)


def _read_json(path: str) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def _cached_days(name: str) -> list[str]:
    if not os.path.isdir(DISK_CACHE_DIR):
        return []
    return sorted(
        d
        for d in os.listdir(DISK_CACHE_DIR)
        if _DAY_DIR.fullmatch(d) and os.path.exists(_day_file(d, name))
    )


def _prune_old_days() -> None:
    days = sorted(d for d in os.listdir(DISK_CACHE_DIR) if _DAY_DIR.fullmatch(d))
    for old in days[:-DISK_CACHE_KEEP_DAYS]:
        shutil.rmtree(os.path.join(DISK_CACHE_DIR, old), ignore_errors=True)


def _ensure_routes_file(client: StrideClient, day: str) -> bool:
    """Download today's route list if it isn't on disk yet. True if present."""
    path = _day_file(day, "routes.json")
    if os.path.exists(path):
        return True
    data = client.list_all("gtfs_routes/list", {"date_from": day, "date_to": day})
    if not data:  # the day's schedule isn't published yet
        return False
    if lacking := missing_fields(data, ROUTE_FIELDS):
        log.error("routes payload for %s lacks %s; not saved.", day, ", ".join(lacking))
        return False
    _write_json_atomic(path, data)
    _prune_old_days()
    return True


def _ensure_stops_file(client: StrideClient, day: str) -> bool:
    """Download today's stop list if it isn't on disk yet. True if present."""
    path = _day_file(day, "stops.json")
    if os.path.exists(path):
        return True
    data = client.list_all("gtfs_stops/list", {"date_from": day, "date_to": day})
    if not data:
        return False
    if lacking := missing_fields(data, STOP_FIELDS):
        log.error("stops payload for %s lacks %s; not saved.", day, ", ".join(lacking))
        return False
    _write_json_atomic(path, data)
    return True


_APP_DIR = os.path.dirname(os.path.abspath(__file__))


_DAYS_ROOT = os.path.join(_APP_DIR, gtfs_timetable.DAYS_DIR)


def _refresh_gtfs(check_feed: bool) -> None:
    """Rebuild data/gtfs/ (shapes, names) and data/gtfs_days/ (today's and
    tomorrow's timetable) when they are stale.

    A missing day is noticed locally on every pass; a new feed version only
    when `check_feed` (a HEAD request, every few hours). The build reads
    ~1 GB of CSV, so it runs in its own process and the web server's memory
    stays small. Pages pick the new copies up by version."""
    missing = [
        d
        for d in gtfs_timetable.wanted_days()
        if not gtfs_timetable.is_built(d, _DAYS_ROOT)
        or gtfs_timetable.read_day_meta(d, _DAYS_ROOT).get("schema") != gtfs_timetable.STORE_SCHEMA
    ]
    if not missing:
        if not check_feed:
            return
        current = gtfs_feed.read_meta(os.path.join(_APP_DIR, gtfs_feed.OUT_DIR)).get("version")
        if current and current == gtfs_feed.remote_version():
            return
    subprocess.run(
        [sys.executable, "gtfs_feed.py"],
        cwd=_APP_DIR,
        timeout=30 * 60,
        check=True,
        capture_output=True,
    )


def street_shapes() -> gtfs_feed.StreetShapes | None:
    """Street geometry per line (None until the first build finishes)."""
    return _load_street_shapes(gtfs_feed.read_meta().get("version", ""))


@st.cache_resource(show_spinner=False, max_entries=2)
def _load_street_shapes(version: str) -> gtfs_feed.StreetShapes | None:
    return gtfs_feed.StreetShapes.load() if version else None


def english_names() -> dict[str, str]:
    """Hebrew → English stop, city and operator names from the official feed."""
    return _load_english_names(gtfs_feed.read_meta().get("version", ""))


@st.cache_resource(show_spinner=False, max_entries=2)
def _load_english_names(version: str) -> dict[str, str]:
    return gtfs_feed.load_names() if version else {}


@st.cache_resource(show_spinner=False)
def start_reference_warmer() -> threading.Thread:
    """Background thread that keeps today's route and stop lists on disk.

    Pages read the newest file available, so a visitor never waits for the
    daily download: right after midnight they get yesterday's list (line
    numbers barely change) until today's lands a few minutes later.
    """

    def loop() -> None:
        client = StrideClient()
        last_feed_check = 0.0
        while True:
            day = israel_today()
            try:
                if _ensure_routes_file(client, day):
                    _ensure_stops_file(client, day)
            except Exception:  # noqa: BLE001 - keep the thread alive
                log.exception("reference data refresh failed")
            check_feed = time.time() - last_feed_check > 3 * 3600
            if check_feed:
                last_feed_check = time.time()
            try:
                _refresh_gtfs(check_feed)
            except Exception:  # noqa: BLE001
                log.exception("GTFS refresh failed")
            time.sleep(15 * 60)

    thread = threading.Thread(target=loop, name="routes-warmer", daemon=True)
    thread.start()
    return thread


@st.cache_data(ttl=CACHE_TTL_ROUTES_SEC, max_entries=128, show_spinner=False)
def get_routes() -> pd.DataFrame:
    """Every route variant in the newest schedule on disk, with parsed endpoints."""
    days = _cached_days("routes.json")
    if not days:
        _ensure_routes_file(get_client(), israel_today())
        days = _cached_days("routes.json")
        if not days:
            return pd.DataFrame()
    return build_routes_table(_read_json(_day_file(days[-1], "routes.json")), english_names())


def _timetable_day() -> str | None:
    """Today's timetable store if built, else the newest built day."""
    for day in (*gtfs_timetable.wanted_days(), gtfs_timetable.israel_day(-1)):
        if gtfs_timetable.is_built(day, _DAYS_ROOT):
            return day
    return None


@st.cache_data(ttl=CACHE_TTL_REFERENCE_SEC, max_entries=128, show_spinner=False)
def _night_line_keys(day: str, built_at: str) -> frozenset[str]:
    """Lines (route_mkt) whose trips mostly leave their first stop between 23:00 and 05:00."""
    loaded = day_timetable(day)
    if loaded is None:
        return frozenset()
    table, _ = loaded
    inst = np.asarray(table.inst)
    first = np.flatnonzero(np.r_[True, inst[1:] != inst[:-1]])
    start = np.asarray(table.minute)[first].astype(np.int32)
    night = (start >= NIGHT_START_MIN) | (start < NIGHT_END_MIN)
    keys = table.routes["line_key"].to_numpy()[np.asarray(table.inst_route)]
    df = pd.DataFrame({"key": keys, "night": night})
    share = df.groupby("key")["night"].mean()
    return frozenset(share.index[share >= NIGHT_SHARE])


@st.cache_data(ttl=CACHE_TTL_ROUTES_SEC, max_entries=128, show_spinner=False)
def _line_catalog(version: str, day: str | None, built_at: str) -> pd.DataFrame:
    keys = _night_line_keys(day, built_at) if day else frozenset()
    return build_line_catalog(get_routes(), street_shapes(), keys)


def line_catalog() -> pd.DataFrame:
    """Every line in today's schedule with its operator, service type and kind."""
    day = _timetable_day()
    built_at = gtfs_timetable.read_day_meta(day, _DAYS_ROOT).get("built_at", "") if day else ""
    return _line_catalog(gtfs_feed.read_meta().get("version", ""), day, built_at)


NATURAL_SPLIT = re.compile(r"(\d+)")


def natural_key(text: str) -> list:
    return [int(t) if t.isdigit() else t for t in NATURAL_SPLIT.split(str(text))]


def join_lines(names: list[str], limit: int = 14) -> str:
    """'1, 5, 18, 25 +9 more' for a tooltip."""
    uniq = sorted({n for n in names if n}, key=natural_key)
    shown = ", ".join(uniq[:limit])
    return shown + (f" +{len(uniq) - limit} more" if len(uniq) > limit else "")


@st.cache_data(ttl=CACHE_TTL_SHAPE_SEC, max_entries=64, show_spinner=False)
def lines_at_stops(codes: tuple[str, ...]) -> dict[str, str]:
    """Stop code → the lines serving it today ('1, 5, 18 +3 more'), from the timetable store."""
    day = _timetable_day()
    loaded = day_timetable(day) if day else None
    if loaded is None or not codes:
        return {}
    table, stops = loaded
    idx = np.flatnonzero(stops["code"].isin(set(codes)).to_numpy())
    if not len(idx):
        return {}
    want = np.zeros(len(stops), dtype=bool)
    want[idx] = True
    rows = np.flatnonzero(want[np.asarray(table.stop)])
    pairs = pd.DataFrame(
        {
            "stop": np.asarray(table.stop)[rows],
            "route": np.asarray(table.inst_route)[np.asarray(table.inst)[rows]],
        }
    ).drop_duplicates()
    short = table.routes["route_short_name"].to_numpy()
    pairs["line"] = short[pairs["route"].to_numpy()]
    pairs["code"] = stops["code"].to_numpy()[pairs["stop"].to_numpy()]
    return {c: join_lines(g["line"].tolist()) for c, g in pairs.groupby("code")}


@st.cache_data(ttl=CACHE_TTL_REFERENCE_SEC, max_entries=128, show_spinner=False)
def get_stops(day: str) -> pd.DataFrame:
    """All stops in the schedule for `day` (≈30k rows, cached to disk)."""
    path = _day_file(day, "stops.json")
    if os.path.exists(path):
        data = _read_json(path)
    else:
        data = get_client().list_all("gtfs_stops/list", {"date_from": day, "date_to": day})
        if data:
            _write_json_atomic(path, data)
    df = pd.DataFrame(data)
    if not df.empty:
        df["lat"] = pd.to_numeric(df["lat"], errors="coerce")
        df["lon"] = pd.to_numeric(df["lon"], errors="coerce")
    return df


def newest_stops_day() -> str:
    """Today if its stop list is on disk, else the newest day that is."""
    days = _cached_days("stops.json")
    today = israel_today()
    return today if (today in days or not days) else days[-1]


@st.cache_data(ttl=CACHE_TTL_REFERENCE_SEC, max_entries=128, show_spinner=False)
def get_place_lookup(day: str) -> tuple[dict, dict]:
    """(stop name, city) → (lat, lon) and city → (lat, lon) for placing lines on a map."""
    return place_lookup(get_stops(day))


def nearby_stops(
    lat: float,
    lon: float,
    day: str,
    radius_m: int = NEARBY_STOPS_RADIUS_M,
    limit: int = NEARBY_STOPS_MAX,
) -> pd.DataFrame:
    """The stops closest to a point (today's stop ids), nearest first."""
    stops = get_stops(day)
    if stops.empty:
        return stops
    box = haversine_bbox(lat, lon, radius_m / 1000)
    near = stops[box.contains(stops["lat"], stops["lon"])].copy()
    near["dist_km"] = distance_km(lat, lon, near["lat"], near["lon"])
    return near[near["dist_km"] <= radius_m / 1000].nsmallest(limit, "dist_km")


def invalidate_reference_caches() -> None:
    """Drop in-memory caches and today's files (admin tool)."""
    get_routes.clear()
    get_stops.clear()
    for name in ("routes.json", "stops.json"):
        path = _day_file(israel_today(), name)
        if os.path.exists(path):
            os.remove(path)


# ===========================================================================
#  Live positions
# ===========================================================================


def _siri_window(lookback_min: int) -> dict:
    now = israel_now()
    # An explicit upper bound keeps the query fast and excludes the feed's
    # handful of pings stamped years in the future.
    return {
        "recorded_at_time_from": (now - pd.Timedelta(minutes=lookback_min)).isoformat(),
        "recorded_at_time_to": now.isoformat(),
        "order_by": "recorded_at_time desc",
    }


def _fetch_live(box, lookback_min: int) -> tuple[pd.DataFrame, pd.Timestamp, bool]:
    """Pings, when they were fetched, and whether the row cap still cut the window off.

    Stride allows at most 15,000 rows per request. A full page is followed by the next
    offset. If every page we are willing to take comes back full, the oldest reports
    in the window are missing and the caller says so.
    """
    page_size = LIVE_PAGE_LIMIT if box is None else AREA_PAGE_LIMIT
    client = get_client()

    def fetch_page(offset: int, limit: int) -> list:
        params = _siri_window(lookback_min)
        params["limit"] = limit
        if offset:
            params["offset"] = offset
        if box is not None:
            params.update(box.as_api_params())
        data = client.get("siri_vehicle_locations/list", params)
        return data if isinstance(data, list) else []

    records, truncated = collect_pages(fetch_page, page_size)
    pings = sanitize_siri(records)
    newest = pings["recorded_at_time"].max() if not pings.empty else None
    note = "newest SIRI ping in the fetched window"
    if newest is None or pd.isna(newest):
        note = "no SIRI pings in the window"
        newest = None
    if truncated:
        note += "; row cap still cut off the oldest reports"
    publish(None if newest is None else newest.to_pydatetime(), note, 10 * 60)
    return attach_route_info(pings, get_routes()), israel_now(), truncated


@st.cache_data(ttl=CACHE_TTL_LIVE_SEC, max_entries=128, show_spinner=False)
def fetch_live_pings(place_name: str, lookback_min: int) -> tuple[pd.DataFrame, pd.Timestamp, bool]:
    """Every GPS ping in the area over the last `lookback_min` minutes.

    The third value is true when the Stride row cap still truncated the window.
    """
    place = PLACES[place_name]
    box = None if place.is_country else haversine_bbox(place.lat, place.lon, place.radius_km)
    return _fetch_live(box, lookback_min)


LIVE_LIMIT_MAX = 15000  # Stride's largest page
WINDOW_SLICE_MIN_COUNTRY = 2  # country-wide: about 4,000 pings a minute, so 2-minute requests
WINDOW_SLICE_MIN_AREA = 10  # one city: a few hundred pings a minute


@st.cache_data(ttl=CACHE_TTL_LIVE_SEC, max_entries=128, show_spinner=False)
def fetch_live_window(place_name: str, lookback_min: int) -> tuple[pd.DataFrame, bool]:
    """Every GPS ping in the area over the whole of the last `lookback_min` minutes.

    One capped request (as `fetch_live_pings` makes) returns only the newest
    pings: country-wide its 15,000 rows cover about the last 4 minutes. Checks
    that compare a bus with itself over time need the full window, so it is
    fetched in time slices, in parallel, and each slice is paged if it fills
    the cap. Returns (pings, complete), where complete is False if a slice
    is still cut off after those pages."""
    place = PLACES[place_name]
    box = None if place.is_country else haversine_bbox(place.lat, place.lon, place.radius_km)
    step = WINDOW_SLICE_MIN_COUNTRY if box is None else WINDOW_SLICE_MIN_AREA
    end = israel_now()
    start = end - pd.Timedelta(minutes=lookback_min)
    edges = list(pd.date_range(start, end, freq=f"{step}min"))
    if edges[-1] < end:
        edges.append(end)
    client = get_client()

    def one(window: tuple[pd.Timestamp, pd.Timestamp]) -> tuple[list[dict], bool]:
        def fetch_page(offset: int, limit: int) -> list:
            params = {
                "recorded_at_time_from": window[0].isoformat(),
                "recorded_at_time_to": window[1].isoformat(),
                "order_by": "recorded_at_time desc",
                "limit": limit,
            }
            if offset:
                params["offset"] = offset
            if box is not None:
                params.update(box.as_api_params())
            data = client.get("siri_vehicle_locations/list", params)
            return data if isinstance(data, list) else []

        return collect_pages(fetch_page, LIVE_LIMIT_MAX)

    windows = list(zip(edges[:-1], edges[1:], strict=False))
    with ThreadPoolExecutor(max_workers=min(6, len(windows))) as pool:
        chunks = list(pool.map(one, windows))
    complete = not any(truncated for _, truncated in chunks)
    pings = sanitize_siri([row for rows, _truncated in chunks for row in rows])
    if not pings.empty and "id" in pings.columns:
        pings = pings.drop_duplicates("id")  # a ping on a slice edge comes back twice
    return attach_route_info(pings, get_routes()), complete


@st.cache_data(ttl=CACHE_TTL_LIVE_SEC, max_entries=128, show_spinner=False)
def fetch_live_pings_near(
    lat: float, lon: float, lookback_min: int
) -> tuple[pd.DataFrame, pd.Timestamp, bool]:
    """Every GPS ping around a point. Round lat/lon (≈100 m) so neighbours share the cache."""
    return _fetch_live(haversine_bbox(lat, lon, NEAR_ME_RADIUS_KM), lookback_min)


@st.cache_data(ttl=CACHE_TTL_LIVE_SEC, max_entries=128, show_spinner=False)
def fetch_line_pings(line_refs: tuple[int, ...], lookback_min: int = 10) -> pd.DataFrame:
    """Pings for specific line variants, anywhere in the country."""
    client = get_client()

    def one(line_ref: int) -> list[dict]:
        params = {
            **_siri_window(lookback_min),
            "siri_routes__line_ref": int(line_ref),
            "limit": 2000,
        }
        data = client.get("siri_vehicle_locations/list", params)
        return data if isinstance(data, list) else []

    with ThreadPoolExecutor(max_workers=min(6, max(1, len(line_refs)))) as pool:
        records = [row for chunk in pool.map(one, line_refs) for row in chunk]
    return attach_route_info(sanitize_siri(records), get_routes())


# ===========================================================================
#  Schedules: route shapes, departures, stop visits
# ===========================================================================


def _route_shape(
    client: StrideClient, gtfs_route_id: int, names: dict | None = None
) -> RouteGeometry | None:
    rides = client.get(
        "gtfs_rides/list",
        {
            "gtfs_route_id": int(gtfs_route_id),
            "order_by": "start_time asc",
            "limit": 1,
        },
    )
    if not rides:
        return None
    ride_id = int(rides[0]["id"])
    ride_stops = client.get(
        "gtfs_ride_stops/list",
        {
            "gtfs_ride_ids": ride_id,
            "order_by": "stop_sequence asc",
            "limit": 1000,
        },
    )
    return build_route_geometry(ride_id, ride_stops or [], names)


@st.cache_data(ttl=CACHE_TTL_SHAPE_SEC, max_entries=128, show_spinner=False)
def fetch_route_shape(gtfs_route_id: int) -> RouteGeometry | None:
    """Stops (in order) of the first scheduled trip of a route variant."""
    return _route_shape(get_client(), gtfs_route_id, english_names())


@st.cache_data(ttl=CACHE_TTL_SHAPE_SEC, max_entries=128, show_spinner=False)
def fetch_route_shapes(gtfs_route_ids: tuple[int, ...]) -> dict[int, RouteGeometry | None]:
    """Several route shapes at once, in parallel (a failed one is None)."""
    client = get_client()
    names = english_names()

    def one(rid: int) -> RouteGeometry | None:
        try:
            return _route_shape(client, rid, names)
        except StrideAPIError:
            return None

    if not gtfs_route_ids:
        return {}
    with ThreadPoolExecutor(max_workers=min(8, len(gtfs_route_ids))) as pool:
        return dict(zip(gtfs_route_ids, pool.map(one, gtfs_route_ids), strict=False))


@st.cache_data(ttl=CACHE_TTL_SHAPE_SEC, max_entries=128, show_spinner=False)
def fetch_departures(
    gtfs_route_id: int, first_stop_id: int | None = None, day: str | None = None
) -> pd.Series:
    """Scheduled departure times (Israel time) of a route variant's trips.

    Read from the timetable at the first stop when it is known: early in the
    day the API has today's trips but hasn't filled in their start times yet."""
    client = get_client()
    times = pd.Series(dtype="datetime64[ns, UTC]")
    if first_stop_id is not None and day:
        start = pd.Timestamp(f"{day} 00:00", tz=ISRAEL_TIMEZONE)
        rows = client.list_all(
            "gtfs_ride_stops/list",
            {
                "gtfs_stop_ids": int(first_stop_id),
                "gtfs_ride__gtfs_route_id": int(gtfs_route_id),
                "arrival_time_from": start.isoformat(),
                "arrival_time_to": (start + pd.Timedelta(hours=30)).isoformat(),
                "gtfs_stop__date_from": day,
                "gtfs_stop__date_to": day,
            },
        )
        times = pd.to_datetime(
            pd.Series(
                [r.get("departure_time") or r.get("arrival_time") for r in rows], dtype=object
            ),
            errors="coerce",
            utc=True,
        )
    if times.dropna().empty:
        rides = client.list_all(
            "gtfs_rides/list",
            {
                "gtfs_route_id": int(gtfs_route_id),
                "order_by": "start_time asc",
            },
        )
        times = pd.to_datetime(
            pd.Series([r.get("start_time") for r in rides], dtype=object), errors="coerce", utc=True
        )
    return times.dropna().dt.tz_convert(ISRAEL_TIMEZONE).sort_values().reset_index(drop=True)


@st.cache_data(ttl=60, max_entries=128, show_spinner=False)
def fetch_nearby_arrivals(
    stop_ids: tuple[int, ...],
    day: str,
    from_minute: pd.Timestamp,
    window_min: int = NEARBY_WINDOW_MIN,
) -> list[dict]:
    """Scheduled arrivals at these stops from `from_minute` for `window_min` minutes."""
    if not stop_ids:
        return []
    # The stop-date filter turns a ~10 s query into a ~0.2 s one.
    return get_client().list_all(
        "gtfs_ride_stops/list",
        {
            "gtfs_stop_ids": ",".join(map(str, stop_ids)),
            "arrival_time_from": from_minute.isoformat(),
            "arrival_time_to": (from_minute + pd.Timedelta(minutes=window_min)).isoformat(),
            "gtfs_stop__date_from": day,
            "gtfs_stop__date_to": day,
        },
    )


@st.cache_data(ttl=CACHE_TTL_SHAPE_SEC, max_entries=128, show_spinner=False)
def fetch_stop_visits(
    place_name: str, day: str, hour_from: int, hour_to: int, radius_km: float = 3.0
) -> pd.DataFrame:
    """Every scheduled bus arrival at stops in the area during the window."""
    place = PLACES[place_name]
    bbox = haversine_bbox(place.lat, place.lon, min(radius_km, place.radius_km or radius_km))
    stops = get_stops(day)
    if stops.empty:
        return pd.DataFrame()
    stop_ids = stops.loc[bbox.contains(stops["lat"], stops["lon"]), "id"].astype(int).tolist()
    if not stop_ids:
        return pd.DataFrame()

    start = pd.Timestamp(f"{day} 00:00", tz=ISRAEL_TIMEZONE) + pd.Timedelta(hours=hour_from)
    end = pd.Timestamp(f"{day} 00:00", tz=ISRAEL_TIMEZONE) + pd.Timedelta(hours=hour_to)
    client = get_client()

    def batch(ids: list[int]) -> list[dict]:
        return client.list_all(
            "gtfs_ride_stops/list",
            {
                "gtfs_stop_ids": ",".join(map(str, ids)),
                "arrival_time_from": start.isoformat(),
                "arrival_time_to": end.isoformat(),
                "gtfs_stop__date_from": day,
                "gtfs_stop__date_to": day,
            },
        )

    chunks = [stop_ids[i : i + 50] for i in range(0, len(stop_ids), 50)]
    with ThreadPoolExecutor(max_workers=6) as pool:
        rows = [row for chunk in pool.map(batch, chunks) for row in chunk]

    df = pd.DataFrame(rows)
    if df.empty:
        return df
    df = df.rename(
        columns={
            "gtfs_stop__lat": "lat",
            "gtfs_stop__lon": "lon",
            "gtfs_stop__name": "name",
            "gtfs_stop__city": "city",
            "gtfs_route__route_short_name": "line",
        }
    )
    df["lat"] = pd.to_numeric(df["lat"], errors="coerce")
    df["lon"] = pd.to_numeric(df["lon"], errors="coerce")
    names = english_names()
    for col in ("name", "city"):
        if col in df.columns:
            df[col] = df[col].map(lambda x: translate(x, names))
    return df.dropna(subset=["lat", "lon"])


# ---------------------------------------------------------------------------
# Busiest corridors from the precomputed national timetable
# ---------------------------------------------------------------------------

CORRIDOR_RADIUS_KM = 3.0


def day_timetable(day: str) -> tuple[gtfs_timetable.DayTimetable, pd.DataFrame] | None:
    """The day's timetable store and its stops with English names (None until built)."""
    meta = gtfs_timetable.read_day_meta(day, _DAYS_ROOT)
    if not meta:
        return None
    return _load_day_timetable(
        day, meta.get("built_at", ""), gtfs_feed.read_meta().get("version", "")
    )


@st.cache_resource(show_spinner=False, max_entries=3)
def _load_day_timetable(day: str, built_at: str, names_version: str):
    table = gtfs_timetable.DayTimetable.load(day, _DAYS_ROOT)
    if table is None:
        return None
    names = english_names()
    stops = table.stops.assign(
        name_en=table.stops["name"].map(lambda x: translate(x, names) or "Unnamed stop"),
        city_en=table.stops["city"].map(lambda x: translate(x, names)),
    )
    return table, stops


def corridor_view(
    place_name: str, day: str, hour_from: int, hour_to: int, max_paths: int
) -> dict | None:
    """Trips, busiest stops, cities and stop-to-stop stretches for an area and
    time window (None until the day's timetable is built). Stretches come
    busiest first; the first `max_paths` carry their street path for the map."""
    built_at = gtfs_timetable.read_day_meta(day, _DAYS_ROOT).get("built_at")
    if not built_at:
        return None
    return _corridor_view(place_name, day, hour_from, hour_to, max_paths, built_at)


@st.cache_data(ttl=CACHE_TTL_SHAPE_SEC, max_entries=48, show_spinner=False)
def _corridor_view(
    place_name: str, day: str, hour_from: int, hour_to: int, max_paths: int, built_at: str
) -> dict | None:
    loaded = day_timetable(day)
    if loaded is None:
        return None
    table, stops = loaded
    place = PLACES[place_name]
    area = None
    if not place.is_country:
        box = haversine_bbox(
            place.lat, place.lon, min(CORRIDOR_RADIUS_KM, place.radius_km or CORRIDOR_RADIUS_KM)
        )
        area = box.contains(stops["lat"], stops["lon"]).to_numpy()
    w = table.window(hour_from, hour_to, area)
    hours = max(hour_to - hour_from, 1)

    visited = stops.iloc[w.stops["stop"].to_numpy()]
    by_stop = (
        pd.DataFrame(
            {
                "name": visited["name_en"].to_numpy(),
                "name_he": visited["name"].to_numpy(),
                "code": visited["code"].to_numpy(),
                "city": visited["city_en"].to_numpy(),
                "lat": visited["lat"].to_numpy(),
                "lon": visited["lon"].to_numpy(),
                "trips": w.stops["visits"].to_numpy(),
            }
        )
        .groupby(["name", "city"], as_index=False)
        .agg(
            name_he=("name_he", "first"),
            code=("code", lambda c: ", ".join(sorted({x for x in c if x})[:4])),
            trips=("trips", "sum"),
            lat=("lat", "mean"),
            lon=("lon", "mean"),
            platforms=("lat", "size"),
        )
        .sort_values("trips", ascending=False, ignore_index=True)
    )
    by_stop["per_hour"] = (by_stop["trips"] / hours).round(1)

    # Which lines stop where, and run on each stretch, in this window.
    minute, stop_arr = np.asarray(table.minute), np.asarray(table.stop)
    row_mask = (minute >= hour_from * 60) & (minute < hour_to * 60)
    if area is not None:
        row_mask &= area[stop_arr]
    rows = np.flatnonzero(row_mask)
    n_routes = len(table.routes)
    route_of_row = np.asarray(table.inst_route)[np.asarray(table.inst)[rows]].astype(np.int64)
    short = table.routes["route_short_name"].to_numpy()
    uniq = np.unique(stop_arr[rows].astype(np.int64) * n_routes + route_of_row)
    lines_df = pd.DataFrame(
        {
            "name": stops["name_en"].to_numpy()[uniq // n_routes],
            "city": stops["city_en"].to_numpy()[uniq // n_routes],
            "line": short[uniq % n_routes],
        }
    )
    stop_lines = lines_df.groupby(["name", "city"])["line"].agg(lambda x: join_lines(list(x)))
    by_stop = by_stop.merge(stop_lines.rename("lines"), on=["name", "city"], how="left")
    by_stop["lines"] = by_stop["lines"].fillna("")

    names = english_names()
    cities = w.cities.assign(city=w.cities["city"].map(lambda x: translate(x, names)))
    cities = (
        cities[cities["city"] != ""]
        .groupby("city", as_index=False)["trips"]
        .sum()
        .sort_values("trips", ascending=False, ignore_index=True)
    )
    cities["per_hour"] = (cities["trips"] / hours).round(1)

    pairs = w.pairs.sort_values("trips", ascending=False, ignore_index=True)
    a = np.asarray(table.pair_a)[pairs["pair"].to_numpy()]
    b = np.asarray(table.pair_b)[pairs["pair"].to_numpy()]
    city_a = stops["city_en"].to_numpy()[a]
    city_b = stops["city_en"].to_numpy()[b]
    segments = pd.DataFrame(
        {
            "from_name": stops["name_en"].to_numpy()[a],
            "to_name": stops["name_en"].to_numpy()[b],
            "city": np.where(
                (city_a == city_b) | (city_b == ""),
                city_a,
                np.where(city_a == "", city_b, city_a + " / " + city_b),
            ),
            "trips": pairs["trips"].to_numpy(),
        }
    )
    segments["per_hour"] = (segments["trips"] / hours).round(1)
    segments["from_he"] = stops["name"].to_numpy()[a]
    segments["to_he"] = stops["name"].to_numpy()[b]
    day_w = w if (hour_from, hour_to) == (0, 24) else table.window(0, 24, area)
    per_day = np.zeros(len(table.pair_a), dtype=np.int64)
    per_day[day_w.pairs["pair"].to_numpy()] = day_w.pairs["trips"].to_numpy()
    segments["per_day"] = per_day[pairs["pair"].to_numpy()]
    drawn_pairs = pairs["pair"].to_numpy()[:max_paths]
    in_draw = np.zeros(len(table.pair_a), dtype=bool)
    in_draw[drawn_pairs] = True
    pr_rows = np.asarray(table.pair)[rows]
    keep = pr_rows >= 0
    keep[keep] = in_draw[pr_rows[keep]]
    pk = np.unique(pr_rows[keep].astype(np.int64) * n_routes + route_of_row[keep])
    seg_lines = (
        pd.DataFrame({"pair": pk // n_routes, "line": short[pk % n_routes]})
        .groupby("pair")["line"]
        .agg(lambda x: join_lines(list(x)))
    )
    segments["lines"] = [seg_lines.get(int(p), "") for p in pairs["pair"].to_numpy()]
    segments["path"] = [table.pair_path(int(p)) for p in pairs["pair"].to_numpy()[:max_paths]] + [
        None
    ] * max(0, len(pairs) - max_paths)
    return {
        "trips": w.trips,
        "lines": w.lines,
        "stops": by_stop,
        "cities": cities,
        "segments": segments,
    }


def corridor_view_from_api(place_name: str, day: str, hour_from: int, hour_to: int) -> dict | None:
    """The same, from the Stride API stop by stop (cities only; used until the
    timetable store is built)."""
    visits = fetch_stop_visits(place_name, day, hour_from, hour_to, CORRIDOR_RADIUS_KM)
    if visits.empty:
        return None
    hours = hour_to - hour_from
    segments = corridor_segments(visits, hours, street_shapes())
    segments["city"] = ""
    return {
        "trips": int(visits["gtfs_ride_id"].nunique()),
        "lines": int(visits["line"].nunique()) if "line" in visits else 0,
        "stops": busiest_stops(visits, hours),
        "cities": None,
        "segments": segments,
    }


# ===========================================================================
#  Widgets
# ===========================================================================

_CSS = f"""
<style>
.block-container {{ padding-top: 3.6rem; padding-bottom: 2.5rem; max-width: 1360px; }}
h1, h2, h3 {{ letter-spacing: -0.01em; }}
.page-title {{ font-size: 1.75rem; font-weight: 650; margin: 0 0 .1rem 0; color: {INK}; }}
.page-sub {{ color: {INK_2}; font-size: .98rem; margin: 0 0 .8rem 0; max-width: 60rem; }}
.hero {{ display: flex; align-items: baseline; flex-wrap: wrap; gap: .2rem .8rem; margin: .2rem 0 .1rem 0; }}
.hero-number {{ font-size: 54px; font-weight: 650; line-height: 1; color: {INK}; }}
.hero-label {{ font-size: 1.3rem; color: {INK}; }}
.hero-sub {{ color: {INK_2}; font-size: .92rem; margin-bottom: .9rem; }}
.legend {{ display: flex; flex-wrap: wrap; gap: .35rem 1.2rem; color: {INK_2}; font-size: .86rem;
           margin: .35rem 0 .25rem 0; align-items: center; }}
.legend .title {{ color: {INK}; font-weight: 600; }}
.legend .dot {{ display: inline-block; width: 10px; height: 10px; border-radius: 50%;
                margin-right: .4rem; vertical-align: -1px; box-shadow: 0 0 0 2px {SURFACE}; }}
.legend .ring {{ display: inline-block; width: 8px; height: 8px; border-radius: 50%; margin-right: .4rem;
                 vertical-align: -1px; border: 2.5px solid {INK}; background: {SURFACE} !important; }}
.legend .bus {{ display: inline-block; width: 11px; height: 11px; border-radius: 50%; margin-right: .45rem;
                vertical-align: -2px; border: 2px solid {INK}; }}
.legend .stop {{ display: inline-block; width: 6px; height: 6px; border-radius: 50%; margin-right: .4rem;
                 vertical-align: 0; border: 2px solid {HIGHLIGHT}; background: {SURFACE} !important; }}
.legend .line {{ display: inline-block; width: 18px; height: 3px; border-radius: 2px;
                 margin-right: .4rem; vertical-align: 3px; }}
.legend .ramp {{ display: inline-block; width: 120px; height: 8px; border-radius: 4px;
                 margin: 0 .4rem; vertical-align: 0; }}
.section-title {{ font-size: 1.15rem; font-weight: 600; margin: 1.4rem 0 .2rem 0; color: {INK}; }}
.section-sub {{ color: {INK_2}; font-size: .88rem; margin: 0 0 .5rem 0; }}
.footer {{ color: {INK_2}; font-size: .82rem; border-top: 1px solid {GRID};
           padding-top: .9rem; margin-top: 2.5rem; line-height: 1.6; }}
.footer a {{ color: {INK_2}; }}
div[data-testid="stMetric"] {{ background: {SURFACE}; }}
div[data-testid="stMetricValue"] {{ font-size: 1.7rem; }}
.rtl {{ direction: rtl; unicode-bidi: isolate; }}
.deck-widget-container {{ position: absolute !important; inset: 0; width: 100%; height: 100%; pointer-events: none; }}
[data-testid='stDeckGlJsonChart'] div {{ overflow: visible !important; }}
.brand {{ color: {INK_2}; font-size: .85rem; letter-spacing: .02em; margin: 0 0 .5rem 0; }}
.brand b {{ color: {SERIES_1}; font-weight: 650; letter-spacing: .01em; }}
/* The page switcher for phones: the top navigation collapses to an unlabelled icon there. */
.st-key-mobile_nav {{ display: none; }}
@media (max-width: 640px) {{
  .st-key-mobile_nav {{ display: block; margin: 0 0 .6rem 0; }}
}}
/* Phones: stat tiles two per row instead of one tall stack. */
@media (max-width: 640px) {{
  .block-container {{ padding-top: 3.2rem; padding-left: 1rem; padding-right: 1rem; }}
  .page-sub {{ display: none; }}
  .hero-number {{ font-size: 46px; }}
  div[data-testid="stHorizontalBlock"]:has(div[data-testid="stMetric"]) {{
    flex-direction: row !important; flex-wrap: wrap !important; gap: .6rem !important; }}
  div[data-testid="stHorizontalBlock"]:has(div[data-testid="stMetric"]) > div[data-testid="stColumn"] {{
    flex: 1 1 calc(50% - .3rem) !important; width: calc(50% - .3rem) !important;
    min-width: calc(50% - .3rem) !important; }}
  div[data-testid="stMetricValue"] {{ font-size: 1.35rem; }}
}}
</style>
"""


def inject_css() -> None:
    st.markdown(_CSS, unsafe_allow_html=True)


def _esc(text: object) -> str:
    return str(text).replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def brand_bar() -> None:
    """The app's name, at the top of every page (the hub calls it Stride Explorer)."""
    st.markdown(
        "<div class='brand'><b>Stride Explorer</b> · Israel's buses, live</div>",
        unsafe_allow_html=True,
    )


def mobile_menu(pages: list, current) -> None:
    """A labelled page switcher that shows only on phones (CSS above hides it on
    wider screens), because Streamlit's top navigation folds into a bare icon there."""
    titles = [p.title for p in pages]

    def go() -> None:
        picked = st.session_state.get("mobile_menu")
        if picked in titles and picked != current.title:
            st.switch_page(pages[titles.index(picked)])

    # Back to the page we are on at every run, so it never goes stale after navigating
    # with the top bar. (The callback above runs before this, when the visitor picks.)
    st.session_state["mobile_menu"] = current.title if current.title in titles else titles[0]
    with st.container(key="mobile_nav"):
        st.selectbox(
            "Menu: go to page",
            titles,
            key="mobile_menu",
            on_change=go,
            help="The page menu at the top folds into an icon on small screens; this is the same list.",
        )


LIVE_NOTE = (
    "Live positions exist for buses, on-demand buses, trains and light rail. Cable cars, "
    "funiculars and shared taxis are shown from the timetable only."
)


def line_filters(lines: pd.DataFrame, prefix: str) -> tuple[pd.DataFrame, bool]:
    """Three multiselects (operator, type of service, line kind) that narrow `lines`
    (one row per line, columns operator / service / kind / night).

    Nothing selected means "all". Each list shows how many lines each choice would
    leave given the other two filters. Returns (filtered lines, any filter active)."""
    keys = {"op": f"{prefix}_op", "svc": f"{prefix}_svc", "kind": f"{prefix}_kind"}
    sel = {k: list(st.session_state.get(key) or []) for k, key in keys.items()}

    def others(skip: str) -> pd.DataFrame:
        return filter_catalog(
            lines,
            operators=[] if skip == "op" else sel["op"],
            services=[] if skip == "svc" else sel["svc"],
            kinds=[] if skip == "kind" else sel["kind"],
        )

    ops = others("op")["operator"].value_counts()
    svc = others("svc")["service"].value_counts()
    base = others("kind")
    kind = {k: int((base["kind"] == k).sum()) for k in LINE_KINDS if k != "Night line"}
    kind["Night line"] = int(base["night"].sum())

    all_ops = lines["operator"].value_counts()
    op_opts = sorted(
        {o for o in ops.index} | set(sel["op"]), key=lambda o: (-int(all_ops.get(o, 0)), str(o))
    )
    svc_opts = [o for o in SERVICE_TYPES if svc.get(o, 0) > 0 or o in sel["svc"]]
    kind_opts = [o for o in LINE_KINDS if kind.get(o, 0) > 0 or o in sel["kind"]]
    for k, opts in (("op", op_opts), ("svc", svc_opts), ("kind", kind_opts)):
        st.session_state[keys[k]] = [v for v in sel[k] if v in opts]
        sel[k] = st.session_state[keys[k]]

    c1, c2, c3 = st.columns(3)
    c1.multiselect(
        "Operator",
        op_opts,
        key=keys["op"],
        format_func=lambda o: f"{iso(o)} ({int(ops.get(o, 0)):,})",
        placeholder="All operators",
    )
    c2.multiselect(
        "Type of service",
        svc_opts,
        key=keys["svc"],
        format_func=lambda o: f"{o} ({int(svc.get(o, 0)):,})",
        placeholder="All types",
        help=LIVE_NOTE,
    )
    c3.multiselect(
        "Line kind",
        kind_opts,
        key=keys["kind"],
        format_func=lambda o: f"{o} ({kind.get(o, 0):,})",
        placeholder="All kinds",
        help="City, regional and intercity are from where a bus line starts and ends. "
        "Night lines are those whose trips mostly leave between 23:00 and 05:00.",
    )
    active = any(sel.values())
    return (
        filter_catalog(lines, operators=sel["op"], services=sel["svc"], kinds=sel["kind"]),
        active,
    )


def page_intro(title: str, subtitle: str) -> None:
    st.markdown(
        f"<div class='page-title'>{_esc(title)}</div><div class='page-sub'>{_esc(subtitle)}</div>",
        unsafe_allow_html=True,
    )


def section(title: str, subtitle: str | None = None) -> None:
    html = f"<div class='section-title'>{_esc(title)}</div>"
    if subtitle:
        html += f"<div class='section-sub'>{_esc(subtitle)}</div>"
    st.markdown(html, unsafe_allow_html=True)


def hero(number: str, label: str, sub: str) -> None:
    """The page's single headline figure."""
    st.markdown(
        f"<div class='hero'><span class='hero-number'>{_esc(number)}</span>"
        f"<span class='hero-label'>{_esc(label)}</span></div>"
        f"<div class='hero-sub'>{_esc(sub)}</div>",
        unsafe_allow_html=True,
    )


def stat_tiles(tiles: list[tuple[str, str, str | None]]) -> None:
    """Row of bordered stat tiles: (label, value, help)."""
    cols = st.columns(len(tiles))
    for col, (label, value, help_text) in zip(cols, tiles, strict=False):
        col.metric(label, value, help=help_text, border=True)


def legend(title: str, items: list[tuple[str, str, str]]) -> None:
    """items: (label, hex colour, 'dot' | 'line' | 'ring')."""
    parts = [f"<span class='title'>{_esc(title)}</span>"] if title else []
    for label, color, kind in items:
        # The swatch is decoration: the text next to it carries the meaning.
        parts.append(
            f"<span><span class='{kind}' style='background:{color}' aria-hidden='true'></span>"
            f"{_esc(label)}</span>"
        )
    label_attr = f" role='group' aria-label='{_esc(title)}'" if title else ""
    st.markdown(f"<div class='legend'{label_attr}>{''.join(parts)}</div>", unsafe_allow_html=True)


def ramp_legend(title: str, low: str, high: str, colors: tuple[str, ...]) -> None:
    gradient = ", ".join(colors)
    st.markdown(
        f"<div class='legend'><span class='title'>{_esc(title)}</span>"
        f"<span>{_esc(low)}<span class='ramp' style='background:linear-gradient(90deg,{gradient})'></span>"
        f"{_esc(high)}</span></div>",
        unsafe_allow_html=True,
    )


def map_deck(
    layers: list[pdk.Layer | None],
    *,
    lat: float,
    lon: float,
    zoom: float,
    tooltip: dict | None = None,
    height: int = 580,
    key: str | None = None,
    on_select: str = "ignore",
):
    """Dark basemap + layers. Keeping the view constant across reruns lets the
    map keep the visitor's pan/zoom when the data refreshes."""
    deck = pdk.Deck(
        map_provider="carto",
        map_style=pdk.map_styles.CARTO_DARK,
        initial_view_state=pdk.ViewState(
            latitude=lat, longitude=lon, zoom=zoom, pitch=0, bearing=0
        ),
        layers=[layer for layer in layers if layer is not None],
        tooltip=tooltip or False,
    )
    kwargs = {"height": height}
    if key is not None:
        kwargs["key"] = key
    if on_select != "ignore":
        kwargs.update(on_select=on_select, selection_mode="single-object")
    return st.pydeck_chart(deck, **kwargs)


def tooltip_html(rows: list[tuple[str, str]], title: str | None = None) -> dict:
    """Build a deck.gl tooltip from (label, {field}) pairs. A row with no label is just
    its value, so a field can carry its own wording and an empty one takes no room.
    deck.gl escapes the field values, so they are plain text: a "\\n" in a value is a line
    break, and Hebrew should be wrapped in isolates (data_processor.bilingual_text)."""
    body = "".join(
        (f"<div><span style='color:{INK_2}'>{label}</span>&nbsp; <bdi>{value}</bdi></div>")
        if label
        else f"<div><bdi>{value}</bdi></div>"
        for label, value in rows
    )
    head = (
        f"<div style='font-weight:650;font-size:14px;margin-bottom:4px'><bdi>{title}</bdi></div>"
        if title
        else ""
    )
    return {
        "html": f"<div style='font-family:{FONT_STACK};font-size:13px;line-height:1.5'>{head}{body}</div>",
        "style": {
            "backgroundColor": SURFACE,
            "color": INK,
            "border": f"1px solid {GRID}",
            "borderRadius": "8px",
            "padding": "8px 10px",
            "maxWidth": "320px",
            "whiteSpace": "pre-line",
        },
    }


def hbar_chart(
    df: pd.DataFrame,
    *,
    label: str,
    value: str,
    value_title: str,
    tooltip: list[alt.Tooltip],
    keep_order: bool = False,
    colors: dict[str, str] | None = None,
) -> None:
    """Ranked horizontal bars in the one-series colour, or in `colors` (label -> hex)
    when given, so each bar can carry its own colour.

    keep_order=True keeps the rows as given (e.g. a trailing "Other" row)."""
    if df.empty:
        st.caption("Nothing to chart yet.")
        return
    height = 28 * len(df) + 40
    chart = (
        alt.Chart(df)
        .mark_bar(cornerRadiusEnd=4, size=14)
        .encode(
            color=(
                alt.Color(
                    f"{label}:N",
                    scale=alt.Scale(domain=list(colors), range=list(colors.values())),
                    legend=None,
                )
                if colors
                else alt.value(SERIES_1)
            ),
            y=alt.Y(
                f"{label}:N",
                sort=df[label].tolist() if keep_order else "-x",
                title=None,
                axis=alt.Axis(
                    labelColor=INK,
                    labelLimit=420,
                    ticks=False,
                    domain=False,
                    labelPadding=8,
                    labelFontSize=12,
                ),
            ),
            x=alt.X(
                f"{value}:Q",
                title=value_title,
                axis=alt.Axis(
                    labelColor=INK_2,
                    titleColor=INK_2,
                    titleFontWeight="normal",
                    gridColor=GRID,
                    domainColor=AXIS,
                    tickColor=AXIS,
                    tickMinStep=1,
                    format=",.0f",
                ),
            ),
            tooltip=tooltip,
        )
        .properties(height=height)
        .configure(background="transparent", font=FONT_STACK)
        .configure_view(strokeWidth=0)
    )
    st.altair_chart(chart, theme=None, width="stretch")


def column_chart(
    df: pd.DataFrame,
    *,
    x: str,
    y: str,
    x_title: str,
    y_title: str,
    tooltip: list[alt.Tooltip],
    height: int = 220,
) -> None:
    """Vertical bars (e.g. departures per hour) in the one-series colour."""
    chart = (
        alt.Chart(df)
        .mark_bar(color=SERIES_1, cornerRadiusEnd=4, size=14)
        .encode(
            x=alt.X(
                f"{x}:O",
                title=x_title,
                axis=alt.Axis(
                    labelColor=INK_2,
                    titleColor=INK_2,
                    titleFontWeight="normal",
                    labelAngle=0,
                    domainColor=AXIS,
                    tickColor=AXIS,
                ),
            ),
            y=alt.Y(
                f"{y}:Q",
                title=y_title,
                axis=alt.Axis(
                    labelColor=INK_2,
                    titleColor=INK_2,
                    titleFontWeight="normal",
                    gridColor=GRID,
                    domain=False,
                    ticks=False,
                    tickMinStep=1,
                    format=",d",
                ),
            ),
            tooltip=tooltip,
        )
        .properties(height=height)
        .configure(background="transparent", font=FONT_STACK)
        .configure_view(strokeWidth=0)
    )
    st.altair_chart(chart, theme=None, width="stretch")


def footer() -> None:
    st.markdown(
        "<div class='footer'>"
        "Live positions run a minute or two behind. Data: "
        "<a href='https://open-bus-stride-api.hasadna.org.il/docs' target='_blank'>Open Bus Stride API</a> "
        "by <a href='https://www.hasadna.org.il/' target='_blank'>Hasadna</a>, "
        "<a href='https://gtfs.mot.gov.il/gtfsfiles/' target='_blank'>Ministry of Transport GTFS</a>. "
        "<a href='https://ziondata.link/' target='_blank'>All projects</a>"
        "</div>",
        unsafe_allow_html=True,
    )


# ===========================================================================
#  The visitor's location (browser geolocation)
# ===========================================================================
# A small custom component: a "Use my location" button that asks the browser
# for the position, keeps watching it while the page is open, and reports it
# back only when it has meaningfully changed (so a phone on a moving bus
# doesn't rerun the page every second). The last position is kept in session
# state under MY_LOCATION, so every page can use it.

MY_LOCATION = "my_location"

_GEO_HTML = """
<div class="geo" data-state="off">
  <button type="button" class="go">
    <svg viewBox="0 0 24 24" aria-hidden="true"><circle cx="12" cy="12" r="3.2"/>
      <path d="M12 2.5v3M12 18.5v3M2.5 12h3M18.5 12h3"/><circle cx="12" cy="12" r="7" class="ring"/></svg>
    <span class="label">Use my location</span>
  </button>
  <button type="button" class="stop" title="Stop using my location" aria-label="Stop using my location">✕</button>
</div>
<div class="msg" role="status"></div>
"""

_GEO_CSS = f"""
:host {{ display: block; }}
.geo {{ display: flex; gap: 6px; align-items: stretch; }}
button {{ font: inherit; font-family: {FONT_STACK}; font-size: 14px; cursor: pointer; border-radius: 10px;
          border: 1px solid #474747; background: {SURFACE}; color: {INK}; min-height: 40px; }}
button:hover {{ border-color: {SERIES_1}; }}
button:focus-visible {{ outline: 2px solid {SERIES_1}; outline-offset: 2px; }}
.go {{ flex: 1; display: inline-flex; align-items: center; justify-content: center; gap: 8px; padding: 0 14px;
       white-space: nowrap; }}
.go svg {{ width: 18px; height: 18px; fill: none; stroke: currentColor; stroke-width: 2; }}
.go svg circle:first-child {{ fill: currentColor; stroke: none; }}
.stop {{ width: 40px; display: none; color: {INK_2}; }}
.geo[data-state="on"] .stop {{ display: block; }}
.geo[data-state="on"] .go {{ border-color: {SERIES_1}; color: {INK}; }}
.geo[data-state="on"] .go svg {{ color: {SERIES_1}; }}
.geo[data-state="wait"] .go {{ color: {INK_2}; }}
.geo[data-state="wait"] .go svg {{ animation: spin 1.2s linear infinite; }}
@keyframes spin {{ to {{ transform: rotate(360deg); }} }}
.msg {{ color: {INK_2}; font-family: {FONT_STACK}; font-size: 12.5px; line-height: 1.35; margin-top: 4px; }}
.msg:empty {{ display: none; }}
"""

_GEO_JS = """
export default function (component) {
  const { data, setStateValue, parentElement } = component;
  const root = parentElement;
  const box = root.querySelector('.geo');
  const label = root.querySelector('.label');
  const msg = root.querySelector('.msg');
  const geo = navigator.geolocation;

  // Streamlit calls this function again on every rerun; keep the watcher on
  // the element so it survives and is started only once.
  const st = root.__geo || (root.__geo = { watchId: null, last: null });

  const fmtAcc = (m) => m >= 1000 ? (m / 1000).toFixed(1) + ' km' : Math.round(m) + ' m';
  const show = (state, text) => { box.dataset.state = state; label.textContent = text; };
  const meters = (a, b) => {
    const r = Math.PI / 180, x = (b.lon - a.lon) * r * Math.cos((a.lat + b.lat) / 2 * r), y = (b.lat - a.lat) * r;
    return Math.hypot(x, y) * 6371000;
  };

  function send(cur) {
    st.last = cur;
    setStateValue('location', { lat: +cur.lat.toFixed(5), lon: +cur.lon.toFixed(5),
                                accuracy: Math.round(cur.acc), ts: cur.t });
  }

  function onPos(p) {
    const cur = { lat: p.coords.latitude, lon: p.coords.longitude, acc: p.coords.accuracy, t: Date.now() };
    show('on', 'Using your location · ±' + fmtAcc(cur.acc));
    msg.textContent = '';
    const last = st.last;
    if (!last) return send(cur);
    const moved = meters(last, cur), age = cur.t - last.t;
    const sharper = last.acc > 80 && cur.acc < last.acc / 2;
    if ((moved > 150 && age > 20000) || (moved > 40 && age > 120000) || sharper) send(cur);
  }

  function onErr(e) {
    stopWatch();
    show('off', 'Use my location');
    msg.textContent = e.code === 1
      ? 'Location is blocked for this site. Allow it in your browser settings, then try again.'
      : e.code === 3 ? "Couldn't get a fix in time. Try again." : "Your device couldn't work out where you are.";
    if (st.last || data.active) { st.last = null; setStateValue('location', null); }
  }

  function stopWatch() {
    if (st.watchId !== null && geo) geo.clearWatch(st.watchId);
    st.watchId = null;
  }

  function start() {
    if (!geo) { msg.textContent = "This browser can't share its location."; return; }
    if (!window.isSecureContext) { msg.textContent = 'Location needs a secure (https) page.'; return; }
    if (st.watchId !== null) return;
    msg.textContent = '';
    if (box.dataset.state !== 'on') show('wait', 'Finding you…');
    st.watchId = geo.watchPosition(onPos, onErr, { enableHighAccuracy: true, maximumAge: 15000, timeout: 25000 });
  }

  root.querySelector('.go').onclick = start;
  root.querySelector('.stop').onclick = () => {
    stopWatch();
    st.last = null;
    show('off', 'Use my location');
    setStateValue('location', null);
  };

  if (data && data.active) {
    // Already on in this session (e.g. on another page): resume without
    // re-sending the same position.
    if (!st.last && data.last) st.last = { lat: data.last.lat, lon: data.last.lon,
                                           acc: data.last.accuracy || 50, t: Date.now() };
    if (box.dataset.state === 'off') show('on', 'Using your location · ±' + fmtAcc(st.last ? st.last.acc : 50));
    start();
  } else if (st.watchId === null) {
    show('off', 'Use my location');
  }

  return () => stopWatch();
}
"""

_geolocation = st.components.v2.component(
    "stride_geolocation", html=_GEO_HTML, css=_GEO_CSS, js=_GEO_JS
)


def my_location() -> dict | None:
    """{'lat', 'lon', 'accuracy', 'ts'} once the visitor has shared it, else None."""
    loc = st.session_state.get(MY_LOCATION)
    if isinstance(loc, dict) and loc.get("lat") is not None and loc.get("lon") is not None:
        return loc
    return None


def location_control(key: str, *, on_first_fix: Callable[[], None] | None = None) -> dict | None:
    """Render the 'Use my location' button; return the current location (or None).

    `key` must be unique per page. `on_first_fix` runs (as a callback) the
    first time a location arrives, e.g. to switch the page to 'Near me'."""
    current = my_location()

    def changed() -> None:
        state = st.session_state.get(key) or {}
        try:
            loc = state.get("location") if hasattr(state, "get") else state["location"]
        except (KeyError, TypeError):
            loc = None
        had = my_location() is not None
        st.session_state[MY_LOCATION] = loc if isinstance(loc, dict) else None
        if loc and not had and on_first_fix is not None:
            on_first_fix()

    _geolocation(
        key=key,
        data={"active": current is not None, "last": current},
        on_location_change=changed,
        width="stretch",
    )
    return my_location()


def rounded(loc: dict, places: int = 3) -> tuple[float, float]:
    """Location rounded to ≈100 m: stable cache keys and map centre while walking."""
    return round(float(loc["lat"]), places), round(float(loc["lon"]), places)


def you_are_here_layers(loc: dict | None) -> list[pdk.Layer]:
    """Accuracy circle + a ringed dot, distinct from the solid bus dots."""
    if not loc:
        return []
    point = [
        {
            "position": [float(loc["lon"]), float(loc["lat"])],
            "accuracy": float(min(max(loc.get("accuracy") or 30, 10), 3000)),
        }
    ]
    return [
        pdk.Layer(
            "ScatterplotLayer",
            id="me_accuracy",
            data=point,
            get_position="position",
            get_radius="accuracy",
            get_fill_color=hex_to_rgb(INK, 22),
            stroked=True,
            get_line_color=hex_to_rgb(INK, 90),
            line_width_min_pixels=1,
        ),
        pdk.Layer(
            "ScatterplotLayer",
            id="me",
            data=point,
            get_position="position",
            get_radius=1,
            radius_min_pixels=8,
            radius_max_pixels=8,
            get_fill_color=hex_to_rgb(SURFACE),
            stroked=True,
            get_line_color=hex_to_rgb(INK),
            line_width_min_pixels=3,
        ),
        pdk.Layer(
            "ScatterplotLayer",
            id="me_core",
            data=point,
            get_position="position",
            get_radius=1,
            radius_min_pixels=3,
            radius_max_pixels=3,
            get_fill_color=hex_to_rgb(INK),
        ),
    ]
