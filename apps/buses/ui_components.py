"""
Shared building blocks.

* The Streamlit caching boundary: every Stride API call goes through a cached
  function here, so all visitors share one upstream request per cache window.
* Reusable widgets: page header, stat tiles, map, legend, bar chart, footer.
"""

from __future__ import annotations

import json
import logging
import math
import os
import re
import shutil
import subprocess
import sys
import threading
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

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
    MUTED,
    NEAR_ME_RADIUS_KM,
    NEARBY_STOPS_MAX,
    NEARBY_STOPS_RADIUS_M,
    NEARBY_WINDOW_MIN,
    NIGHT_END_MIN,
    NIGHT_SHARE,
    NIGHT_START_MIN,
    PLACE_NAMES_HE,
    PLACES,
    SERIES_1,
    SERVICE_TYPES,
    SURFACE,
    hex_to_rgb,
)
from data_processor import (
    LIVE_PAGE_LIMIT,
    ROUTE_FIELDS,
    STOP_FIELDS,
    RouteGeometry,
    attach_route_info,
    build_line_catalog,
    build_route_geometry,
    build_routes_table,
    bilingual_text,
    busiest_stops,
    collect_pages,
    corridor_segments,
    distance_km,
    filter_catalog,
    haversine_bbox,
    iso,
    live_ride_ids,
    missing_fields,
    newest_ping_age_s,
    next_lookback_min,
    place_lookup,
    sanitize_siri,
    translate,
)
from freshness import publish
from i18n import SESSION_KEY as _LANG_KEY
from i18n import dir_for, html_lang, normalize_lang, page_title, section_title
from i18n import t as _t
from predict import Schedule, build_schedules

log = logging.getLogger(__name__)

# Live positions may come from ziondata-core instead of Stride
# (ZIONDATA_BUSES_SOURCE=stride|shadow|core, default stride; see
# shared/buses.py). Guarded like the other apps' shared imports: a
# container with only this folder keeps serving Stride.
_REPO = Path(__file__).resolve().parents[2]
if str(_REPO) not in sys.path:
    sys.path.append(str(_REPO))  # appended, so this folder's own modules win
try:
    from shared import buses as buses_core
except ImportError:  # no shared package: positions stay on Stride
    buses_core = None
    if os.environ.get("ZIONDATA_BUSES_SOURCE", "stride").strip().lower() not in (
        "",
        "stride",
    ):
        log.warning(
            "ZIONDATA_BUSES_SOURCE is set but shared/buses.py is not importable; serving Stride"
        )


def area_option_label(name: str) -> str:
    """An area-box suggestion: English · Hebrew, so typing either language
    filters the list. The value stays the English key."""
    if name == "Near me":
        return bilingual_text(name, "קרוב אליי")
    return bilingual_text(name, PLACE_NAMES_HE.get(name, ""))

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


@st.cache_data(ttl=CACHE_TTL_REFERENCE_SEC, max_entries=8, show_spinner=False)
def example_lines(limit: int = 5) -> list[tuple[str, str]]:
    """Line-number chips built from lines that actually run today.

    Never hard-coded: a line needs at least one trip in today's timetable and an
    entry in the line catalog, so clicking a chip always opens a real line.
    """
    loaded = day_timetable(israel_today())
    if loaded is None:
        return []
    table, _ = loaded
    active = np.unique(np.asarray(table.inst_route))
    if not len(active):
        return []
    numbers = table.routes["route_short_name"].astype(str).to_numpy()[active]
    counts = pd.Series(numbers).value_counts()
    counts = counts.drop(labels=["", "nan", "None"], errors="ignore")
    catalog = line_catalog()
    if catalog.empty:
        return []
    known = set(catalog["line"].astype(str))
    picks: list[tuple[str, str]] = []
    used: set[str] = set()

    def _row(number: str, kind: str | None = None) -> tuple[str, str] | None:
        if number in used or number not in known:
            return None
        rows = catalog[catalog["line"].astype(str) == number]
        if kind is not None:
            rows = rows[rows["kind"].astype(str) == kind]
        if rows.empty:
            return None
        kind_text = str(rows["kind"].iloc[0])
        areas = [a for a in rows["area"].dropna().astype(str).unique() if a.strip()]
        where = iso(areas[0]) if len(areas) == 1 else "several towns"
        return number, f"{kind_text} · {where}"

    ordered = [str(n) for n in counts.index]
    # One from each kind first, so the chips show a real mix of services.
    for kind in ("City bus", "Regional bus", "Intercity bus", "Train", "Light rail"):
        for number in ordered:
            picked = _row(number, kind)
            if picked:
                used.add(number)
                picks.append(picked)
                break
        if len(picks) >= limit:
            break
    for number in ordered:
        if len(picks) >= limit:
            break
        picked = _row(number)
        if picked:
            used.add(number)
            picks.append(picked)
    return picks


def example_line_number() -> str:
    """One line that runs today, for input placeholders."""
    examples = example_lines(1)
    return examples[0][0] if examples else ""


@st.cache_data(ttl=CACHE_TTL_REFERENCE_SEC, max_entries=4, show_spinner=False)
def example_transfer_pair() -> tuple[str, str, str] | None:
    """Two line numbers that both run today and call at the same busy stop.

    Built from the timetable, never hard-coded, so a shared-link example always
    opens two lines that exist.
    """
    loaded = day_timetable(israel_today())
    if loaded is None:
        return None
    table, stops = loaded
    stop_arr = np.asarray(table.stop)
    visits = np.bincount(stop_arr, minlength=len(stops))
    short = table.routes["route_short_name"].astype(str).to_numpy()
    for top in np.argsort(visits)[::-1][:400]:
        rows = np.flatnonzero(stop_arr == top)
        if not len(rows):
            continue
        inst = np.asarray(table.inst)[rows]
        routes = np.unique(np.asarray(table.inst_route)[inst])
        nums: list[str] = []
        for num in short[routes]:
            if num and num not in nums and num.lower() != "nan":
                nums.append(num)
        if len(nums) >= 2:
            name = str(stops["name_en"].iat[top] or stops["name"].iat[top])
            return nums[0], nums[1], name
    return None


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


def _siri_window(lookback_min: int, now: pd.Timestamp | None = None) -> dict:
    now = israel_now() if now is None else now
    # An explicit upper bound keeps the query fast and excludes the feed's
    # handful of pings stamped years in the future. Callers compute the
    # window once and reuse it for every request in a fetch, so per-line
    # requests cannot drift into different windows. Newest first, so a
    # capped page keeps the freshest reports, not the oldest.
    return {
        "recorded_at_time_from": (now - pd.Timedelta(minutes=lookback_min)).isoformat(),
        "recorded_at_time_to": now.isoformat(),
        "order_by": "recorded_at_time desc",
    }


def _buses_source() -> str:
    """stride|shadow|core for live positions (shared/buses.py, B5)."""
    return buses_core.source_mode() if buses_core is not None else "stride"


def _core_bbox(box) -> tuple[float, float, float, float] | None:
    return None if box is None else (box.min_lat, box.max_lat, box.min_lon, box.max_lon)


def _median_latest_age_s(pings: pd.DataFrame, now: pd.Timestamp) -> float | None:
    """Median age of each vehicle's latest report, for shadow compare."""
    if pings.empty or "recorded_at_time" not in pings.columns:
        return None
    latest = (
        pings.groupby("vehicle")["recorded_at_time"].max()
        if "vehicle" in pings.columns
        else pings["recorded_at_time"]
    )
    ages = (now - latest).dt.total_seconds().clip(lower=0)
    return None if ages.empty else float(ages.median())


def _shadow_compare_live(box, lookback_min, line_refs, pings, fetched_at) -> None:
    """Log core-vs-Stride counts/ages; Stride is what was served."""
    if buses_core is None:
        return
    try:
        buses_core.shadow_compare(
            lookback_min,
            _core_bbox(box),
            tuple(line_refs),
            stride_count=len(pings),
            stride_vehicles=(
                int(pings["vehicle"].nunique())
                if "vehicle" in pings.columns and not pings.empty
                else 0
            ),
            stride_median_age_s=_median_latest_age_s(pings, fetched_at),
            now=fetched_at.to_pydatetime(),
        )
    except Exception:  # shadow must never break the page
        log.exception("buses shadow compare failed")


def _publish_live(pings: pd.DataFrame, truncated: bool, *, core: bool = False) -> None:
    """Hub freshness from the newest ping's own recorded_at, either source."""
    newest = pings["recorded_at_time"].max() if not pings.empty else None
    note = "newest SIRI ping in the fetched window"
    if core:
        note += " (ziondata-core)"
    if newest is None or pd.isna(newest):
        note = "no SIRI pings in the window"
        newest = None
    if truncated:
        note += "; row cap still cut off the oldest reports"
    publish(None if newest is None else newest.to_pydatetime(), note, 10 * 60)


def _fetch_live(box, lookback_min: int) -> tuple[pd.DataFrame, pd.Timestamp, bool]:
    """Pings, when the query started, and whether the row cap cut the window off.

    One newest-first page of LIVE_PAGE_LIMIT rows, area and country alike:
    measured 2026-12-24, sequential 5,000-row area pages took 6-10 s where a
    single 15,000-row page took about 3.6 s. Country markers only need each
    vehicle's latest report (no trails are drawn country-wide), so the newest
    page is the right page there too. A full page means the oldest reports
    in the window are missing and the caller says so.

    `fetched_at` is stamped when the query starts, not when it returns, so
    position ages are never understated by the fetch's own duration.

    With ZIONDATA_BUSES_SOURCE=core the same window comes from
    ziondata-core (shared/buses.py) and any core failure, stale meta
    or empty answer falls back to the Stride fetch below; shadow
    serves Stride and logs the core comparison. Either way ages come
    from each ping's recorded_at_time, never from the fetch time.
    """
    fetched_at = israel_now()
    mode = _buses_source()
    if mode == "core" and buses_core is not None:
        try:
            core = buses_core.fetch_positions(
                lookback_min,
                _core_bbox(box),
                now=fetched_at.to_pydatetime(),
            )
        except Exception as exc:  # error, stale meta or empty: Stride serves
            log.warning("buses core unavailable (%s); falling back to Stride", exc)
        else:
            pings = sanitize_siri(core.records)
            if not pings.empty:
                _publish_live(pings, core.truncated, core=True)
                return attach_route_info(pings, get_routes()), fetched_at, core.truncated
            log.warning("buses core rows did not survive sanitising; Stride serves")
    params = _siri_window(lookback_min, fetched_at)
    params["limit"] = LIVE_PAGE_LIMIT
    if box is not None:
        params.update(box.as_api_params())
    data = get_client().get("siri_vehicle_locations/list", params)
    records = data if isinstance(data, list) else []
    truncated = len(records) >= LIVE_PAGE_LIMIT
    pings = sanitize_siri(records)
    _publish_live(pings, truncated)
    served = attach_route_info(pings, get_routes())
    if mode == "shadow":
        _shadow_compare_live(box, lookback_min, (), served, fetched_at)
    return served, fetched_at, truncated


@st.cache_data(ttl=CACHE_TTL_LIVE_SEC, max_entries=128, show_spinner=False)
def fetch_live_pings(place_name: str, lookback_min: int) -> tuple[pd.DataFrame, pd.Timestamp, bool]:
    """The newest GPS pings in the area over the last `lookback_min` minutes.

    One page of at most 15,000 rows; the third value is true when that cap
    truncated the window (the oldest reports are missing).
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
    is still cut off after those pages. This full-window history stays on
    Stride in every ZIONDATA_BUSES_SOURCE mode: the core contract is a
    positions snapshot, not every ping in the window."""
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
    """The newest GPS pings around a point, one capped page as in fetch_live_pings.

    Round lat/lon (≈100 m) so neighbours share the cache."""
    return _fetch_live(haversine_bbox(lat, lon, NEAR_ME_RADIUS_KM), lookback_min)


@st.cache_data(ttl=CACHE_TTL_LIVE_SEC, max_entries=128, show_spinner=False)
def fetch_line_pings(line_refs: tuple[int, ...], lookback_min: int = 10) -> pd.DataFrame:
    """Pings for specific line variants, anywhere in the country.

    Same source switch as _fetch_live: core serves when
    ZIONDATA_BUSES_SOURCE=core (Stride on any core failure), shadow
    serves Stride and logs the comparison. The adaptive widening in
    fetch_line_pings_adaptive is unchanged either way: it ages the
    newest ping by its recorded_at_time.
    """
    fetched_at = israel_now()
    mode = _buses_source()
    if mode == "core" and buses_core is not None and line_refs:
        try:
            core = buses_core.fetch_positions(
                lookback_min,
                None,
                tuple(int(ref) for ref in line_refs),
                now=fetched_at.to_pydatetime(),
            )
        except Exception as exc:  # error, stale meta or empty: Stride serves
            log.warning("buses core unavailable (%s); falling back to Stride", exc)
        else:
            pings = sanitize_siri(core.records)
            if not pings.empty:
                if core.truncated:
                    log.info("buses core line answer was truncated by its row cap")
                return attach_route_info(pings, get_routes())
            log.warning("buses core rows did not survive sanitising; Stride serves")
    client = get_client()
    window = _siri_window(lookback_min, fetched_at)  # one fixed window for every line

    def one(line_ref: int) -> list[dict]:
        params = {
            **window,
            "siri_routes__line_ref": int(line_ref),
            "limit": 2000,
        }
        data = client.get("siri_vehicle_locations/list", params)
        return data if isinstance(data, list) else []

    with ThreadPoolExecutor(max_workers=min(6, max(1, len(line_refs)))) as pool:
        records = [row for chunk in pool.map(one, line_refs) for row in chunk]
    served = attach_route_info(sanitize_siri(records), get_routes())
    if mode == "shadow" and line_refs:
        _shadow_compare_live(
            None, lookback_min, tuple(int(ref) for ref in line_refs), served, fetched_at
        )
    return served


def fetch_line_pings_adaptive(
    line_refs: tuple[int, ...], lookback_min: int = 10
) -> tuple[pd.DataFrame, int, float | None]:
    """Line pings, widening the look-back only when it must.

    Starts at `lookback_min`; while the window is empty or the newest
    report on these lines is stale, widen to the next step (20, then 30
    minutes) so the page can show the last known positions instead of
    nothing. Returns (pings, lookback actually used, newest ping age in
    seconds at the last check, None when still empty).
    """
    used = lookback_min
    while True:
        pings = fetch_line_pings(line_refs, used)
        age_s = newest_ping_age_s(pings, israel_now())
        wider = next_lookback_min(used, age_s)
        if wider is None:
            return pings, used, age_s
        used = wider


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


@st.cache_resource
def _trip_schedules() -> dict[int, Schedule]:
    """Trip timetables already fetched, shared by every visitor (they don't change)."""
    return {}


def fetch_trip_schedules(rows: list[dict], pings: pd.DataFrame) -> dict[int, Schedule]:
    """Timetables of the trips in `rows` that have a live bus in `pings`, by ride id.

    One request for the ones not seen before. Empty on failure: the board then shows
    timetable times only."""
    known = _trip_schedules()
    wanted = live_ride_ids(rows, pings)
    missing = [r for r in wanted if r not in known]
    if missing:
        due = pd.to_datetime([r.get("arrival_time") for r in rows], errors="coerce", utc=True)
        try:
            stops = get_client().list_all(
                "gtfs_ride_stops/list",
                {
                    "gtfs_ride_ids": ",".join(map(str, missing)),
                    # Required by the API with several rides; wide enough for any trip.
                    "arrival_time_from": (due.min() - pd.Timedelta(hours=6)).isoformat(),
                    "arrival_time_to": (due.max() + pd.Timedelta(hours=6)).isoformat(),
                },
            )
        except StrideAPIError:
            log.warning("No timetables for %d live trips", len(missing), exc_info=True)
        else:
            if len(known) > 2000:
                known.clear()
            known.update(build_schedules(stops))
    return {r: known[r] for r in wanted if r in known}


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
    busiest first; the first `max_paths` carry their GTFS street-shape path
    for the map where the store has one. `geometry` is 'gtfs_shape' or
    'missing' for every stretch; a missing stretch has path=None, never a
    straight stop-to-stop line dressed as a street."""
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
    pair_ids = pairs["pair"].to_numpy()
    segments["geometry"] = [table.pair_geometry(int(p)) for p in pair_ids]
    segments["path"] = [
        table.pair_path(int(p)) if table.pair_geometry(int(p)) == "gtfs_shape" else None
        for p in pair_ids[:max_paths]
    ] + [None] * max(0, len(pairs) - max_paths)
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
[data-testid="stHtml"]:empty {{ display: none !important; }}
h1, h2, h3 {{ letter-spacing: -0.01em; }}
.page-title {{ font-size: 1.75rem; font-weight: 650; line-height: 1.2; margin: 0 0 .1rem 0; color: {INK}; }}
.page-sub {{ color: {INK_2}; font-size: .98rem; margin: 0 0 .8rem 0; max-width: 60rem; }}
.hero {{ display: flex; align-items: baseline; flex-wrap: wrap; gap: .2rem .8rem; margin: .2rem 0 .1rem 0; }}
.hero-number {{ font-size: 54px; font-weight: 650; line-height: 1; color: {INK}; }}
.hero-label {{ font-size: 1.3rem; color: {INK}; }}
.hero-sub {{ color: {INK_2}; font-size: .92rem; margin-bottom: .9rem; }}
.legend {{ display: flex; flex-wrap: wrap; gap: .35rem 1.2rem; color: #b3b3b3; font-size: .9rem;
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
.section-title {{ font-size: 1.15rem; font-weight: 600; line-height: 1.3; margin: 1.4rem 0 .2rem 0; color: {INK}; }}
.section-sub {{ color: #b3b3b3; font-size: .93rem; margin: 0 0 .5rem 0; }}
.footer {{ color: #b3b3b3; font-size: .88rem; border-top: 1px solid {GRID};
           padding-top: .9rem; margin-top: 2.5rem; line-height: 1.6; }}
.footer a {{ color: #b3b3b3; }}
[data-testid="stCaptionContainer"] {{ font-size: .9rem; color: #b3b3b3 !important;
    line-height: 1.45; opacity: 1 !important; }}
[data-testid="stCaptionContainer"] p, [data-testid="stCaptionContainer"] span {{
    color: #b3b3b3 !important; }}
div[data-testid="stMetric"] {{ background: {SURFACE}; }}
div[data-testid="stMetricValue"] {{ font-size: 1.7rem; }}
.rtl {{ direction: rtl; unicode-bidi: isolate; }}
.deck-widget-container {{ position: absolute !important; inset: 0; width: 100%; height: 100%; pointer-events: none; }}
[data-testid='stDeckGlJsonChart'] div {{ overflow: visible !important; }}
.brand {{ color: #b3b3b3; font-size: .88rem; letter-spacing: .02em; margin: 0 0 .5rem 0; }}
.brand b {{ color: {SERIES_1}; font-weight: 650; letter-spacing: .01em; }}
/* Primary buttons use the bright green fill: dark text clears 4.5:1 (white is only 2.1:1). */
button[kind="primary"], button[kind="primaryFormSubmit"],
[data-testid="stBaseButton-primary"], [data-testid="stBaseButton-primaryFormSubmit"] {{
    color: #0b0b0b !important;
}}
button[kind="primary"] *, button[kind="primaryFormSubmit"] *,
[data-testid="stBaseButton-primary"] *, [data-testid="stBaseButton-primaryFormSubmit"] * {{
    color: #0b0b0b !important; font-weight: 650;
}}
button[kind="primary"] svg, button[kind="primaryFormSubmit"] svg,
[data-testid="stBaseButton-primary"] svg, [data-testid="stBaseButton-primaryFormSubmit"] svg {{
    fill: #0b0b0b !important; color: #0b0b0b !important;
}}
/* Icon-only controls get at least a 32x32 hit area, while the glyph stays small. */
[data-testid="stTooltipIcon"], [data-testid="stTooltipIcon"] [data-testid="stTooltipHoverTarget"],
[data-testid="stTooltipHoverTarget"]:has(> button[aria-label^="Help for"]) {{
    min-width: 32px; min-height: 32px; box-sizing: border-box;
}}
[data-testid="stTooltipHoverTarget"] > button[aria-label^="Help for"] {{
    min-width: 32px; min-height: 32px; padding: 6px; box-sizing: border-box;
    display: inline-flex; align-items: center; justify-content: center;
}}
[data-testid="stElementToolbar"] button, button[aria-label="Fullscreen"] {{
    min-width: 32px; min-height: 32px; box-sizing: border-box;
}}
[data-testid="stTopNavLink"], nav[data-testid="stTopNav"] a, header nav a {{
    min-height: 36px; box-sizing: border-box; align-items: center;
}}
[data-testid="stHeaderActionElements"] a {{
    min-width: 32px; min-height: 32px; display: inline-flex; align-items: center;
    justify-content: center;
}}
[data-testid="stMainMenuButton"] {{ min-width: 36px; min-height: 36px; }}
[data-testid="stSidebar"][inert] {{ visibility: hidden; }}
/* Loading state drawn over a map until its canvas and first tiles are ready. */
.map-loading-overlay {{
    position: absolute; inset: 0; z-index: 40; display: grid; place-content: center;
    min-height: 240px;
    justify-items: center; gap: .55rem; border-radius: 10px; background: #0e0e0e;
    color: {INK_2}; pointer-events: none; transition: opacity .25s ease;
}}
.map-loading-overlay.is-hidden {{ opacity: 0; }}
.map-loading-overlay.is-error {{ pointer-events: auto; }}
.map-loading-overlay button {{
    margin-top: .35rem; padding: .4rem .8rem; border-radius: 8px;
    border: 1px solid {SERIES_1}; background: transparent; color: {INK}; cursor: pointer; }}
.map-loading-overlay b {{ color: {INK}; font-size: 1rem; font-weight: 600; }}
.map-loading-overlay .spinner {{
    width: 26px; height: 26px; border-radius: 50%; border: 3px solid {GRID};
    border-top-color: {SERIES_1}; animation: mapspin .9s linear infinite;
}}
@keyframes mapspin {{ to {{ transform: rotate(360deg); }} }}
@media (prefers-reduced-motion: reduce) {{ .map-loading-overlay .spinner {{ animation: none; }} }}
/* A labelled skeleton behind maps while their data/layers arrive. */
.map-skeleton {{ min-height: 240px; display: grid; place-content: center; text-align: center;
    gap: .35rem; padding: 1rem; border: 1px solid {GRID}; border-radius: 10px;
    background: {SURFACE}; color: {INK_2}; }}
.map-skeleton b {{ color: {INK}; font-size: 1.05rem; }}
.map-skeleton .bar {{ width: 180px; height: 6px; margin: .3rem auto 0; border-radius: 2px;
    background: linear-gradient(90deg, {MUTED} 0 25%, {SERIES_1} 45% 55%, {MUTED} 75% 100%) 0 0 / 300% 100%;
    animation: mapwait 1.6s linear infinite; }}
@keyframes mapwait {{ from {{ background-position: 100% 0; }} to {{ background-position: 0 0; }} }}
@media (prefers-reduced-motion: reduce) {{ .map-skeleton .bar {{ animation: none; }} }}
/* Clearance for a dataframe's floating toolbar so it cannot cover the caption above it. */
[data-testid="stElementContainer"]:has(> [data-testid="stDataFrame"]) {{ padding-top: 1.25rem; }}
/* Accessible station table with a scroll hint on narrow screens. */
.station-table-wrap {{ overflow-x: auto; overflow-y: auto; max-height: 70vh;
    -webkit-overflow-scrolling: touch; border: 1px solid {GRID};
    border-radius: 10px; background: {SURFACE}; padding-bottom: 2px; }}
.station-table-wrap::-webkit-scrollbar {{ height: 9px; }}
.station-table-wrap::-webkit-scrollbar-thumb {{ background: {AXIS}; border-radius: 5px; }}
.station-table {{ width: 100%; border-collapse: collapse; font-size: .92rem; }}
.station-table th {{ text-align: left; color: {INK_2}; font-weight: 600; padding: .65rem .7rem;
    border-bottom: 1px solid {GRID}; white-space: nowrap; }}
.station-table thead th {{ position: sticky; top: 0; z-index: 2; background: {SURFACE};
    box-shadow: 0 1px 0 {GRID}; }}
.station-table td {{ padding: .58rem .7rem; border-bottom: 1px solid {GRID}; vertical-align: top; }}
.station-table td.station-town {{ color: {INK_2}; font-size: .82em; white-space: nowrap; width: 1%; }}
.station-table tr:last-child td {{ border-bottom: 0; }}
.station-table a {{ color: #7ddba0; font-weight: 650; }}
.station-code {{ color: {INK_2}; font-size: .82em; white-space: nowrap; }}
.scroll-hint {{ display: none; color: {INK_2}; font-size: .82rem; margin: .35rem 0 0 0; }}
/* Phone presentation of the station table: compact cards instead of a wide table. */
.station-cards {{ display: none; }}
.station-card {{ border: 1px solid {GRID}; border-radius: 10px; background: {SURFACE};
    padding: .65rem .8rem; }}
.station-card-head {{ display: flex; align-items: baseline; gap: .55rem; }}
.station-rank {{ display: inline-flex; flex: 0 0 auto; align-items: center; justify-content: center;
    min-width: 1.55rem; height: 1.55rem; border-radius: 50%; background: {SERIES_1};
    color: #08110d; font-size: .82rem; font-weight: 700; }}
.station-card-name {{ color: {INK}; font-weight: 650; font-size: 1rem; line-height: 1.3; }}
.station-card-meta {{ color: {INK_2}; font-size: .86rem; margin: .25rem 0 .4rem 2.1rem; }}
.station-card-metrics {{ display: flex; flex-wrap: wrap; gap: .25rem .9rem; margin-left: 2.1rem;
    color: {INK_2}; font-size: .86rem; }}
.station-card-metrics b {{ color: {INK}; font-weight: 650; }}
.station-card-metrics a {{ color: #7ddba0; font-weight: 650; }}
.top-stations-wrap {{ border: 1px solid {GRID}; border-radius: 10px; background: {SURFACE};
    padding: .7rem .9rem; margin: .5rem 0 .35rem 0; }}
.top-stations-wrap > b {{ color: {INK}; }}
.top-stations {{ margin: .35rem 0 0 0; padding-left: 1.35rem; columns: 2; column-gap: 2rem;
    color: #b3b3b3; font-size: .9rem; line-height: 1.55;
    list-style: decimal outside; }}
.top-stations li {{ break-inside: avoid; margin-bottom: .15rem; }}
.top-stations b {{ color: {INK}; font-weight: 600; }}
.top-stations a {{ color: {INK}; text-decoration: none; border-bottom: 1px dotted {MUTED}; }}
.top-stations a:hover, .top-stations a:focus-visible {{ border-bottom-color: {SERIES_1}; }}
.top-station-figure {{ color: #b3b3b3; white-space: nowrap; }}
@media (max-width: 640px) {{ .top-stations {{ columns: 1; }} }}
.scroll-anchor {{ scroll-margin-top: 4.5rem; }}
/* Location typeahead: the suggestion list never wider than the phone,
   long bilingual names wrap instead of pushing the page sideways. */
.react-aria-ComboBox {{ max-width: 100%; }}
[role="listbox"] {{ max-width: calc(100vw - 2rem); }}
[role="option"] {{ white-space: normal; overflow-wrap: anywhere; }}
@media (max-width: 640px) {{
  [data-testid="stSelectbox"] .react-aria-ComboBox > [role="group"] {{ min-height: 44px; }}
}}
.sr-only {{ position: absolute; width: 1px; height: 1px; padding: 0; margin: -1px;
    overflow: hidden; clip: rect(0, 0, 0, 0); white-space: nowrap; border: 0; }}
.inline-status {{ color: {SERIES_1}; font-size: .85rem; font-weight: 600; }}
.legend .dot.sev-major {{ width: 15px; height: 15px; }}
.legend .dot.sev-mod {{ width: 11px; height: 11px; }}
.legend .dot.sev-minor {{ width: 7px; height: 7px; }}
/* A selected-line / trip summary stays at the top while the details scroll. */
.st-key-line_summary, .st-key-rp_summary, .st-key-delay_summary {{
    position: sticky; top: 3.25rem; z-index: 30; background: #0b0b0b;
    border-bottom: 1px solid {GRID}; padding: .35rem 0 .45rem; margin-bottom: .35rem;
}}
[data-testid="stLayoutWrapper"]:has(> .st-key-line_summary),
[data-testid="stLayoutWrapper"]:has(> .st-key-rp_summary),
[data-testid="stLayoutWrapper"]:has(> .st-key-delay_summary) {{ display: contents; }}
.st-key-line_summary [data-testid="stMarkdownContainer"] p,
.st-key-rp_summary [data-testid="stMarkdownContainer"] p,
.st-key-delay_summary [data-testid="stMarkdownContainer"] p {{ margin: 0; }}
.st-key-line_summary [data-testid="stHorizontalBlock"],
.st-key-rp_summary [data-testid="stHorizontalBlock"],
.st-key-delay_summary [data-testid="stHorizontalBlock"] {{
    flex-wrap: nowrap !important; align-items: center;
}}
.st-key-line_summary [data-testid="stColumn"],
.st-key-rp_summary [data-testid="stColumn"],
.st-key-delay_summary [data-testid="stColumn"] {{ min-width: 0; }}
.st-key-line_summary [data-testid="stColumn"]:first-child,
.st-key-rp_summary [data-testid="stColumn"]:first-child,
.st-key-delay_summary [data-testid="stColumn"]:first-child {{ flex: 1 1 auto; width: auto; }}
.st-key-line_summary [data-testid="stColumn"]:last-child,
.st-key-rp_summary [data-testid="stColumn"]:last-child,
.st-key-delay_summary [data-testid="stColumn"]:last-child {{ flex: 0 0 auto; width: auto; }}
.st-key-line_summary [data-testid="stColumn"]:first-child p,
.st-key-rp_summary [data-testid="stColumn"]:first-child p,
.st-key-delay_summary [data-testid="stColumn"]:first-child p {{
    white-space: nowrap; overflow: hidden; text-overflow: ellipsis;
}}
/* Compact map key drawn over the map. */
.inmap-legend {{ display: inline-flex; flex-wrap: wrap; gap: .2rem .7rem; align-items: center;
    padding: .3rem .5rem; border: 1px solid {GRID}; border-radius: 8px;
    background: rgba(11,11,11,.88); color: {INK}; font-size: .78rem; line-height: 1.35; }}
.inmap-legend .speed-dots {{ display: inline-flex; align-items: center; gap: .22rem; }}
.inmap-legend .speed-dots i {{ display: inline-block; border-radius: 50%; background: {INK_2};
    vertical-align: middle; }}
/* Icons keep their ligature visually but leave the DOM text, so screen readers and
   tab-walk text audits see only the control's real name. */
[data-testid="stIconMaterial"][data-glyph]::before,
[data-testid="stAlertDynamicIcon"][data-glyph]::before {{ content: attr(data-glyph); }}
/* Paint the map well dark from the first frame, before CARTO's dark tiles arrive.
   The minimum height keeps the card from collapsing while the canvas loads. */
[data-testid="stDeckGlJsonChart"] {{ background-color: #0e0e0e !important; min-height: 240px; }}
[data-testid="stDeckGlJsonChart"] canvas.mapboxgl-canvas {{ background-color: #0e0e0e; }}
@media (max-width: 640px) {{
  /* The wide station table becomes compact stacked cards on phones. */
  .scroll-hint {{ display: none; }}
  .station-table-wrap {{ display: none; }}
  .station-cards {{ display: grid; gap: .6rem; margin: .5rem 0 .35rem 0; }}
  /* One page menu: drop the header's sidebar chevron when the labelled mobile menu is shown. */
  [data-testid="stExpandSidebarButton"] {{ display: none !important; }}
  .station-table th, .station-table td {{ padding: .5rem .55rem; }}
  .inmap-legend {{ font-size: .8rem; max-width: calc(100% - 1rem); }}
  /* Slider handles: a thumb and hit area that a finger can actually grab. */
  [data-testid="stSlider"] div[style*="translate(-50%, -50%)"] {{
    width: 24px !important; height: 24px !important; }}
  [data-testid="stSlider"] input[type="range"] {{ min-height: 24px !important; }}
  /* Keep a field and its "Use my location" button side by side instead of orphaning it. */
  .st-key-line_search_row [data-testid="stHorizontalBlock"],
  .st-key-tx_boarding [data-testid="stHorizontalBlock"] {{ flex-wrap: nowrap !important; gap: .5rem; }}
  .st-key-line_search_row [data-testid="stColumn"]:first-child,
  .st-key-tx_boarding [data-testid="stColumn"]:first-child {{
      flex: 1 1 0 !important; min-width: 0 !important; width: 0 !important; }}
  .st-key-line_search_row [data-testid="stColumn"]:last-child,
  .st-key-tx_boarding [data-testid="stColumn"]:last-child {{
      flex: 0 0 auto !important; min-width: 0 !important; width: auto !important; }}
}}
@media (max-width: 480px) {{
  [data-testid="stMetricLabel"], [data-testid="stMetricLabel"] * {{
      white-space: normal !important; overflow: visible !important;
      text-overflow: clip !important; overflow-wrap: anywhere; line-height: 1.25; }}
  div[data-testid="stMetricValue"] {{ font-size: 1.15rem !important; white-space: normal !important;
      overflow: visible !important; text-overflow: clip !important; line-height: 1.2; }}
  div[data-testid="stMetricValue"] * {{ white-space: normal !important; overflow: visible !important;
      text-overflow: clip !important; overflow-wrap: anywhere; }}
}}
/* The page switcher for phones: the top navigation collapses to an unlabelled icon there. */
.st-key-mobile_nav {{ display: none; }}
@media (max-width: 640px) {{
  .st-key-mobile_nav {{ display: block; margin: 0 0 .6rem 0; }}
  .st-key-mobile_nav label {{ font-size: .82rem; color: {INK_2}; }}
  .st-key-mobile_nav .stPopover {{ width: 100%; }}
  .st-key-mobile_nav .stPopover > button {{ width: 100%; justify-content: flex-start; }}
  .st-key-mobile_nav [data-testid="stPopoverBody"] button {{
      width: 100%; justify-content: flex-start; }}
}}
/* Phones: stat tiles two per row instead of one tall stack. */
@media (max-width: 640px) {{
  .block-container {{ padding-top: 3.2rem; padding-left: 1rem; padding-right: 1rem; }}
  .page-sub {{ display: none; }}
  .brand {{ display: none; }}
  .hero-number {{ font-size: 46px; }}
  div[data-testid="stHorizontalBlock"]:has(div[data-testid="stMetric"]) {{
    flex-direction: row !important; flex-wrap: wrap !important; gap: .6rem !important; }}
  div[data-testid="stHorizontalBlock"]:has(div[data-testid="stMetric"]) > div[data-testid="stColumn"] {{
    flex: 1 1 calc(50% - .3rem) !important; width: calc(50% - .3rem) !important;
    min-width: calc(50% - .3rem) !important; }}
  div[data-testid="stMetricValue"] {{ font-size: 1.35rem; }}
}}
/* Short pages: keep the footer at the bottom instead of leaving a void below it. */
[data-testid="stMainBlockContainer"]:has(.footer) {{
  min-height: calc(100vh - 3rem); display: flex; flex-direction: column;
}}
[data-testid="stMainBlockContainer"]:has(.footer) > [data-testid="stVerticalBlock"] {{
  flex: 1 1 auto; display: flex; flex-direction: column;
}}
[data-testid="stMainBlockContainer"] .stElementContainer:has(.footer) {{ margin-top: auto; }}
</style>
"""


def inject_css() -> None:
    st.markdown(_CSS, unsafe_allow_html=True)


def page_fixes() -> None:
    """Install the small DOM repairs (sidebar ARIA, icon names, map loader) on every page."""
    st.html(_PAGE_JS, unsafe_allow_javascript=True)


# Map loader wording, from the i18n table. The script reads the document language
# each time it draws an overlay, so a toggle applies to the next one.
_MAP_TEXT = {
    code: {k: _t(k, code) for k in ("map_loading", "map_slow", "map_slow_hint", "map_retry")}
    for code in ("en", "he")
}

_PAGE_JS = r"""<script>
(() => {
  const MAP_TEXT = __MAP_TEXT__;
  const mapText = () => MAP_TEXT[document.documentElement.lang] || MAP_TEXT.en;
  const fix = () => {
    // mapbox-gl labels its attribution box as a list while its children are links;
    // axe reports aria-required-children. The links stay, the wrong role goes.
    document.querySelectorAll(
      '.mapboxgl-ctrl-attrib-inner[role="list"], .maplibregl-ctrl-attrib-inner[role="list"]'
    ).forEach((el) => {
      el.removeAttribute('role');
      el.setAttribute('aria-label', 'Map data sources');
    });
    // Streamlit puts aria-expanded on the sidebar section element, where ARIA does not allow it.
    // The collapse/expand buttons already carry the interaction, so the attribute goes.
    document.querySelectorAll('[data-testid="stSidebar"][aria-expanded]').forEach((el) => {
      el.removeAttribute('aria-expanded');
    });
    // Material icon glyphs are decorative; the adjacent label names the control.
    // Move the ligature text into data-glyph and draw it with CSS, so neither the
    // accessibility tree nor innerText carries "mapLive map"-style garbled names.
    document.querySelectorAll(
      '[data-testid="stIconMaterial"], span.material-symbols-rounded, ' +
      'span.material-symbols-outlined, span.material-icons, ' +
      '[data-testid="stAlertDynamicIcon"]'
    ).forEach((el) => {
      const glyph = (el.textContent || '').trim();
      if (glyph) {
        el.dataset.glyph = glyph;
        el.textContent = '';
      } else if (!el.dataset.glyph) {
        el.dataset.glyph = '';
      }
      el.setAttribute('aria-hidden', 'true');
    });
    // The streamlit logo has the generic alt "Logo"; name it as the site and, where it is
    // wrapped in a link, name the link by where it goes (home).
    document.querySelectorAll(
      'img[data-testid="stHeaderLogo"], img[data-testid="stSidebarLogo"]'
    ).forEach((img) => {
      img.setAttribute('alt', 'Zion Transport');
      const link = img.closest('a, button, [role="link"]');
      if (link) link.setAttribute('aria-label', 'Zion Transport — home');
      else img.setAttribute('aria-label', 'Zion Transport — home');
    });
    // Streamlit's heading links are all named "Link to heading"; name each by its heading.
    document.querySelectorAll('h1, h2, h3, h4, h5, h6').forEach((heading) => {
      const text = (heading.querySelector('[data-heading-text]')?.textContent || '')
        .trim().replace(/\s+/g, ' ');
      heading.querySelectorAll('a[href^="#"]').forEach((link) => {
        if (text) link.setAttribute('aria-label', `Link to ${text}`);
        else link.setAttribute('aria-hidden', 'true');
      });
    });
    // Give the icon-only sidebar chevrons real names (their icon text otherwise becomes
    // the accessible name, e.g. "keyboard_double_arrow_left").
    const collapse = document.querySelector('[data-testid="stSidebarCollapseButton"] button');
    if (collapse && !collapse.getAttribute('aria-label')) {
      collapse.setAttribute('aria-label', 'Collapse sidebar');
    }
    const expand = document.querySelector('[data-testid="stExpandSidebarButton"]');
    if (expand && !expand.getAttribute('aria-label')) {
      expand.setAttribute('aria-label', 'Expand sidebar');
    }
    // One landmark wraps every page's content, so screen-reader users can jump to it.
    const main = document.querySelector('[data-testid="stMain"]');
    if (main) {
      if (main.tagName !== 'MAIN') main.setAttribute('role', 'main');
      if (!main.getAttribute('aria-label')) main.setAttribute('aria-label', 'Main content');
    }
    // A closed sidebar still sits in the DOM off-screen, where its collapse button and
    // nav links stay in the Tab order. inert takes it out until it is shown again.
    const sidebar = document.querySelector('[data-testid="stSidebar"]');
    if (sidebar) {
      const box = sidebar.getBoundingClientRect();
      const closed = box.width <= 1 || box.right <= 1;
      if (closed) {
        if (!sidebar.hasAttribute('inert')) sidebar.setAttribute('inert', '');
      } else if (sidebar.hasAttribute('inert')) {
        sidebar.removeAttribute('inert');
      }
    }
    // A visible loading state over each map until its canvases have drawn.
    document.querySelectorAll('[data-testid="stDeckGlJsonChart"]').forEach((chart) => {
      if (chart.querySelector('.map-loading-overlay')) return;
      if (chart.dataset.mapLoader) return;
      chart.dataset.mapLoader = '1';
      chart.style.position = 'relative';
      const overlay = document.createElement('div');
      overlay.className = 'map-loading-overlay';
      overlay.setAttribute('role', 'status');
      overlay.setAttribute('aria-live', 'polite');
      const spinner = document.createElement('span');
      spinner.className = 'spinner';
      spinner.setAttribute('aria-hidden', 'true');
      const label = document.createElement('b');
      label.textContent = mapText().map_loading;
      overlay.append(spinner, label);
      chart.appendChild(overlay);
      const started = Date.now();
      let visibleSince = 0;
      let errorShown = false;
      const hadCanvas = !!chart.querySelector('.mapboxgl-canvas');
      const showError = () => {
        errorShown = true;
        overlay.classList.add('is-error');
        overlay.setAttribute('role', 'alert');
        overlay.textContent = '';
        const title = document.createElement('b');
        title.textContent = mapText().map_slow;
        const hint = document.createElement('span');
        hint.textContent = mapText().map_slow_hint;
        const button = document.createElement('button');
        button.type = 'button';
        button.textContent = mapText().map_retry;
        button.addEventListener('click', () => window.location.reload());
        overlay.append(title, hint, button);
      };
      const hide = () => {
        const mapCanvas = chart.querySelector('.mapboxgl-canvas');
        const deckCanvas = chart.querySelector('#deckgl-overlay, canvas');
        const chartBox = chart.getBoundingClientRect();
        const onScreen = chartBox.width > 40 && chartBox.height > 40;
        if (!onScreen) {
          visibleSince = 0;
        } else if (!visibleSince) {
          visibleSince = Date.now();
        }
        const shownFor = visibleSince ? Date.now() - visibleSince : 0;
        if (mapCanvas && deckCanvas && shownFor > (hadCanvas ? 4500 : 6000)) {
          overlay.classList.add('is-hidden');
          setTimeout(() => overlay.remove(), 300);
          return;
        }
        if (!errorShown && Date.now() - started > 20000) {
          showError();
        }
        requestAnimationFrame(hide);
      };
      requestAnimationFrame(hide);
    });
  };
  window.__stridePageFixes = fix;
  if (!window.__stridePageFixesObserver) {
    window.__stridePageFixesObserver = true;
    new MutationObserver(fix).observe(document.documentElement, {
      childList: true,
      subtree: true,
      attributes: true,
      attributeFilter: ['aria-expanded', 'style', 'class', 'inert'],
    });
  }
  fix();
})();
</script>""".replace("__MAP_TEXT__", json.dumps(_MAP_TEXT, ensure_ascii=False))


def _esc(text: object) -> str:
    return str(text).replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def current_lang() -> str:
    """The visitor's chosen chrome language; English until they tap עברית."""
    return normalize_lang(st.session_state.get(_LANG_KEY))


def apply_language(lang: str) -> None:
    """Set the document lang/dir for `lang`, so screen readers and the browser
    know the chrome's language and reading direction. Text containers follow
    the direction; maps and charts stay left-to-right (their geometry and
    attribution do not mirror)."""
    lang = normalize_lang(lang)
    st.html(
        "<script>"
        f"document.documentElement.lang = '{html_lang(lang)}';"
        f"document.documentElement.dir = '{dir_for(lang)}';"
        "</script>"
        "<style>"
        f".stApp [data-testid='stMarkdownContainer'], .stApp [data-testid='stCaptionContainer'],"
        f".stApp h1, .stApp h2, .stApp h3 {{ direction: {dir_for(lang)}; text-align: start; }}"
        ".stApp [data-testid='stDeckGlJsonChart'], .stApp [data-testid='stVegaLiteChart'] "
        "{ direction: ltr; }"
        "</style>",
        unsafe_allow_javascript=True,
    )


def language_toggle() -> str:
    """The visible EN / עברית switch. English is the default, so existing
    visitors see no change until they choose Hebrew; the choice rides in
    session state and every page's chrome reads it via current_lang()."""
    _, c_toggle = st.columns([3, 1])
    lang = c_toggle.segmented_control(
        f"{_t('language', 'en')} / {_t('language', 'he')}",
        ["en", "he"],
        default="en",
        format_func=lambda code: "EN" if code == "en" else "עברית",
        key=_LANG_KEY,
        label_visibility="collapsed",
    )
    lang = normalize_lang(lang)
    apply_language(lang)
    return lang


# ---------------------------------------------------------------------------
# Vehicle details / filters (shared by the pages that show individual buses)
# ---------------------------------------------------------------------------
# (session key, query param, default). Details default on; the two
# filters default off and combine with AND. Persistence is session
# state plus the URL: a shared link (?accessible=1&electric=1, or
# ?veh=0 to hide details) opens with the same choices, and changing a
# toggle rewrites the address bar. Honest limits: Streamlit has no
# localStorage here, so a fresh session without the params starts from
# the defaults again, and editing the params mid-session does not
# override choices already made in that session.
VEHICLE_PREFS = (
    ("vehicle_details", "veh", True),
    ("vehicle_accessible_only", "accessible", False),
    ("vehicle_electric_only", "electric", False),
)


def _query_bool(raw: object) -> bool | None:
    text = str(raw).strip().lower()
    if text in ("1", "true", "yes", "on"):
        return True
    if text in ("0", "false", "no", "off"):
        return False
    return None


def vehicle_prefs() -> dict[str, bool]:
    """Current vehicle choices, seeding session state from the URL once."""
    prefs: dict[str, bool] = {}
    for key, param, default in VEHICLE_PREFS:
        if key not in st.session_state:
            from_url = _query_bool(st.query_params.get(param))
            st.session_state[key] = default if from_url is None else from_url
        prefs[key] = bool(st.session_state[key])
    return {
        "details": prefs["vehicle_details"],
        "accessible_only": prefs["vehicle_accessible_only"],
        "electric_only": prefs["vehicle_electric_only"],
    }


def _sync_vehicle_query_params() -> None:
    """Write non-default choices to the URL; defaults leave no param."""
    for key, param, default in VEHICLE_PREFS:
        value = bool(st.session_state.get(key, default))
        if value == default:
            st.query_params.pop(param, None)
        else:
            st.query_params[param] = "1" if value else "0"


def vehicle_toggles(container, lang: str = "en") -> dict[str, bool]:
    """The three vehicle toggles in an existing settings container.

    Render once per page run (the widget keys are shared); other code
    on the page reads vehicle_prefs().
    """
    vehicle_prefs()  # seed from the URL before the widgets exist
    container.toggle(
        _t("vehicle_details", lang),
        key="vehicle_details",
        help=_t("vehicle_details_help", lang),
        on_change=_sync_vehicle_query_params,
    )
    container.toggle(
        _t("accessible_only", lang),
        key="vehicle_accessible_only",
        help=_t("accessible_only_help", lang),
        on_change=_sync_vehicle_query_params,
    )
    container.toggle(
        _t("electric_only", lang),
        key="vehicle_electric_only",
        help=_t("electric_only_help", lang),
        on_change=_sync_vehicle_query_params,
    )
    return vehicle_prefs()


def brand_bar(lang: str = "en") -> None:
    """The app's name, at the top of every page (the hub calls it Zion Transport)."""
    st.markdown(
        f"<div class='brand'><b>Zion Transport</b> · {_t('brand_tagline', lang)}</div>",
        unsafe_allow_html=True,
    )


def mobile_menu(sections: dict, current, lang: str = "en") -> None:
    """A compact page menu that shows only on phones (CSS above hides it on wider
    screens), grouped under the same plain-language categories as the top bar.
    The current page is named in the button and marked "you are here"."""
    with st.container(key="mobile_nav"):
        with st.popover(
            f"{_t('menu', lang)} · {page_title(current.title, lang)}",
            icon=":material/menu:",
            width="stretch",
        ):
            for title, pages in sections.items():
                if not pages:
                    continue
                if title:
                    st.markdown(f"**{section_title(title, lang)}**")
                for page in pages:
                    here = page.url_path == current.url_path
                    label = page_title(page.title, lang)
                    st.button(
                        f"{label} — {_t('you_are_here', lang)}" if here else label,
                        key=f"mobile_go_{page.url_path or page.title}",
                        icon=page.icon,
                        disabled=here,
                        on_click=st.switch_page,
                        args=(page,),
                        width="stretch",
                    )


LIVE_NOTE = (
    "Live positions exist for buses, on-demand buses, trains and light rail. Cable cars, "
    "funiculars and shared taxis are shown from the timetable only."
)


def line_filters(lines: pd.DataFrame, prefix: str) -> tuple[pd.DataFrame, bool]:
    """Three multiselects (operator, mode, bus kind) that narrow `lines`
    (one row per line, columns operator / service / kind / night).

    Nothing selected means "all". Each list shows how many lines each choice would
    leave given the other two filters. Returns (filtered lines, any filter active)."""
    keys = {"op": f"{prefix}_op", "svc": f"{prefix}_svc", "kind": f"{prefix}_kind"}
    sel = {k: list(st.session_state.get(key) or []) for k, key in keys.items()}
    bus_mode = not sel["svc"] or any(s in ("Bus", "On-demand bus") for s in sel["svc"])
    if not bus_mode:
        sel["kind"] = []
        st.session_state[keys["kind"]] = []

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
        "Mode",
        svc_opts,
        key=keys["svc"],
        format_func=lambda o: f"{o} ({int(svc.get(o, 0)):,})",
        placeholder="All modes",
        help=LIVE_NOTE,
    )
    c3.multiselect(
        "Bus kind",
        kind_opts,
        key=keys["kind"],
        format_func=lambda o: f"{o} ({kind.get(o, 0):,})",
        placeholder="All bus kinds",
        help="City, regional and intercity are from where a bus line starts and ends. "
        "Night lines are those whose trips mostly leave between 23:00 and 05:00.",
        disabled=not bus_mode,
    )
    active = any(sel.values())
    return (
        filter_catalog(lines, operators=sel["op"], services=sel["svc"], kinds=sel["kind"]),
        active,
    )


def page_intro(title: str, subtitle: str) -> None:
    st.markdown(
        f"<h1 class='page-title'>{_esc(title)}</h1><div class='page-sub'>{_esc(subtitle)}</div>",
        unsafe_allow_html=True,
    )


def scroll_marker(anchor_id: str) -> None:
    """An invisible marker next to a results heading, for `scroll_to_anchor`."""
    st.markdown(
        f"<span id='{_esc(anchor_id)}' class='scroll-anchor' aria-hidden='true'></span>",
        unsafe_allow_html=True,
    )


def scroll_to_anchor(anchor_id: str, delay_ms: int = 250) -> None:
    """Scroll a marker into view, once the results below it have painted.

    Call `scroll_marker` where the results start and this after the results are
    built; the results are not left below the fold after Plan/Scan/line-select."""
    st.html(
        "<script>"
        "setTimeout(() => {"
        f"  const el = document.getElementById('{_esc(anchor_id)}');"
        "  if (el) el.scrollIntoView({behavior: 'smooth', block: 'start'});"
        f"}}, {int(delay_ms)});"
        "</script>",
        unsafe_allow_javascript=True,
    )


def section(title: str, subtitle: str | None = None) -> None:
    html = f"<h2 class='section-title'>{_esc(title)}</h2>"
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
    st.html(_PAGE_JS, unsafe_allow_javascript=True)
    return st.pydeck_chart(deck, **kwargs)


def map_skeleton(label: str = "Loading map…", detail: str = "") -> None:
    """A labelled, accessible placeholder shown while a map's layers are prepared."""
    extra = f"<span>{_esc(detail)}</span>" if detail else ""
    st.markdown(
        f"<div class='map-skeleton' role='status' aria-live='polite'>"
        f"<b>{_esc(label)}</b>{extra}<span class='bar' aria-hidden='true'></span></div>",
        unsafe_allow_html=True,
    )


def map_timeout_guard(container_key: str, label: str = "The map is taking too long.") -> None:
    """Browser-side watchdog: if the map canvas has not appeared after 20 s, say so and retry."""
    st.html(
        f"""<script>
        (() => {{
          const root = document.querySelector('.st-key-{container_key}');
          if (!root) return;
          setTimeout(() => {{
            if (root.querySelector('[data-testid="stDeckGlJsonChart"] canvas')) return;
            if (root.querySelector('.map-skeleton')) return;
            const box = document.createElement('div');
            box.className = 'map-skeleton';
            box.setAttribute('role', 'alert');
            box.innerHTML = '<b>{label}</b><span>Check your connection and try again.</span>' +
              '<button type="button" onclick="window.location.reload()" ' +
              'style="margin:.4rem auto 0;padding:.35rem .7rem;border-radius:8px;' +
              'border:1px solid #4ccb7a;background:transparent;color:#efefef;cursor:pointer">' +
              'Retry map</button>';
            root.appendChild(box);
          }}, 20000);
        }})();
        </script>""",
        unsafe_allow_javascript=True,
    )


def require_wheel_modifier() -> None:
    """Make map zooming with a mouse wheel require Ctrl/Cmd, so the page can scroll.

    deck.gl listens for wheel events on its canvas; a capture listener on the document stops
    the event before it reaches the canvas unless Ctrl or Cmd is held. The page then scrolls
    normally over the map. The guard is installed once per browser tab.
    """
    st.html(
        """<script>
        (() => {
          if (window.__strideWheelGuard) return;
          window.__strideWheelGuard = true;
          document.addEventListener('wheel', (event) => {
            const target = event.target;
            if (!(target instanceof Element)) return;
            if (!target.closest('[data-testid="stDeckGlJsonChart"]')) return;
            if (event.ctrlKey || event.metaKey) return;
            event.stopImmediatePropagation();
          }, { capture: true, passive: true });
          const nameStatusStop = () => {
            document.querySelectorAll('[data-testid="stStatusWidget"] button').forEach((b) => {
              b.setAttribute('aria-label', 'Pause live updates');
            });
          };
          nameStatusStop();
          new MutationObserver(nameStatusStop).observe(document.body, { childList: true, subtree: true });
        })();
        </script>""",
        unsafe_allow_javascript=True,
    )


def tooltip_html(rows: list[tuple[str, str]], title: str | None = None) -> dict:
    """Build a deck.gl tooltip from (label, {field}) pairs. A row with no label is just
    its value, so a field can carry its own wording and an empty one takes no room.
    deck.gl escapes the field values, so they are plain text: a "\\n" in a value is a line
    break, and Hebrew should be wrapped in isolates (data_processor.bilingual_text)."""
    body = "".join(
        (
            f"<div><span style='color:{INK_2}'>{label}</span>&nbsp; "
            f'<bdi dir="auto">{value}</bdi></div>'
        )
        if label
        else f'<div><bdi dir="auto">{value}</bdi></div>'
        for label, value in rows
    )
    head = (
        f"<div style='font-weight:650;font-size:14px;margin-bottom:4px'>"
        f'<bdi dir="auto">{title}</bdi></div>'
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


def _hbar_ticks(max_value: float, target: int = 6) -> list[float] | None:
    """Round x-axis ticks that leave room for each label at the chart's width."""
    if not math.isfinite(max_value) or max_value <= 0:
        return None
    # Aim for at most target + 1 labels (including zero) so each label has room.
    raw = max_value / max(1, target)
    power = 10 ** math.floor(math.log10(raw))
    step = power
    for multiple in (1, 2, 5, 10):
        step = multiple * power
        if step >= raw:
            break
    top = math.floor(max_value / step) * step
    count = int(round(top / step))
    if count <= 0:
        return [0.0]
    return [step * i for i in range(count + 1)]


def hbar_chart(
    df: pd.DataFrame,
    *,
    label: str,
    value: str,
    value_title: str,
    tooltip: list[alt.Tooltip],
    keep_order: bool = False,
    colors: dict[str, str] | None = None,
    label_limit: int = 420,
    tick_count: int | None = None,
    value_labels: bool = False,
) -> None:
    """Ranked horizontal bars in the one-series colour, or in `colors` (label -> hex)
    when given, so each bar can carry its own colour.

    keep_order=True keeps the rows as given (e.g. a trailing "Other" row).
    value_labels adds the count at the end of each bar, readable without hover."""
    if df.empty:
        st.caption("Nothing to chart yet.")
        return
    height = 28 * len(df) + 40
    ticks = _hbar_ticks(float(pd.to_numeric(df[value], errors="coerce").max()), tick_count or 6)
    y_sort = df[label].tolist() if keep_order else "-x"
    base = alt.Chart(df)
    bars = (
        base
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
                sort=y_sort,
                title=None,
                axis=alt.Axis(
                    labelColor=INK,
                    labelLimit=label_limit,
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
                    labelOverlap="greedy",
                    **({"values": ticks} if ticks else {}),
                ),
            ),
            tooltip=tooltip,
        )
    )
    layers: list[alt.LayerChart | alt.Chart] = [bars]
    if value_labels:
        layers.append(
            base.mark_text(
                align="left",
                baseline="middle",
                dx=6,
                color=INK,
                fontSize=11,
                fontWeight=600,
            ).encode(
                x=alt.X(f"{value}:Q"),
                y=alt.Y(f"{label}:N", sort=y_sort),
                text=alt.Text(f"{value}:Q", format=",.0f"),
            )
        )
    chart = (
        alt.layer(*layers)
        .properties(
            height=height,
            padding={"left": 5, "top": 5, "right": 44 if value_labels else 18, "bottom": 5},
        )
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


def footer_html(lang: str = "en") -> str:
    """The attribution line in the selected language (English by default)."""
    return f"<div class='footer'>{_t('footer', normalize_lang(lang))}</div>"


def footer(lang: str = "en") -> None:
    # Stable container key: the footer updates in place when the language
    # toggle flips, instead of a stale element from the previous language
    # surviving a fragment-refresh race.
    with st.container(key="site_footer"):
        st.markdown(footer_html(lang), unsafe_allow_html=True)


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
  const st = root.__geo || (root.__geo = { watchId: null, last: null, status: data?.status || '' });

  const fmtAcc = (m) => m >= 1000 ? (m / 1000).toFixed(1) + ' km' : Math.round(m) + ' m';
  const show = (state, text) => { box.dataset.state = state; label.textContent = text; };
  const setStatus = (value) => {
    if (st.status === value) return;
    st.status = value;
    setStateValue('status', value);
  };
  const meters = (a, b) => {
    const r = Math.PI / 180, x = (b.lon - a.lon) * r * Math.cos((a.lat + b.lat) / 2 * r), y = (b.lat - a.lat) * r;
    return Math.hypot(x, y) * 6371000;
  };

  function send(cur) {
    st.last = cur;
    // Rounded to about 100 m before it leaves the browser: nearby stops do not
    // need a metre-level fix, and a precise one must not reach the server,
    // share links or caches.
    setStateValue('location', { lat: +cur.lat.toFixed(3), lon: +cur.lon.toFixed(3),
                                accuracy: Math.round(cur.acc), ts: cur.t });
  }

  function onPos(p) {
    const cur = { lat: p.coords.latitude, lon: p.coords.longitude, acc: p.coords.accuracy, t: Date.now() };
    show('on', 'Using your location · ±' + fmtAcc(cur.acc));
    msg.textContent = '';
    setStatus('ok');
    const last = st.last;
    if (!last) return send(cur);
    const moved = meters(last, cur), age = cur.t - last.t;
    const sharper = last.acc > 80 && cur.acc < last.acc / 2;
    if ((moved > 150 && age > 20000) || (moved > 40 && age > 120000) || sharper) send(cur);
  }

  function onErr(e) {
    stopWatch();
    show('off', 'Use my location');
    if (e.code === 1) {
      msg.textContent = '';
      setStatus('denied');
    } else {
      msg.textContent = e.code === 3 ? "Couldn't get a fix in time. Try again."
        : "Your device couldn't work out where you are.";
      setStatus('');
    }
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
    msg.textContent = '';
    setStatus('');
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


def coarse_location(loc: object) -> dict | None:
    """A location dict with coordinates rounded to ≈100 m, or None if unusable.

    The component already rounds in the browser; this is the server-side belt to
    that brace, so no precise fix is ever kept in session state."""
    if not isinstance(loc, dict):
        return None
    try:
        lat, lon = float(loc["lat"]), float(loc["lon"])
    except (KeyError, TypeError, ValueError):
        return None
    if not (-90 <= lat <= 90 and -180 <= lon <= 180):
        return None
    # Whitelist, not a copy: only the rounded fix, its accuracy and its time
    # are kept, so no extra field a client sends can ride into session state.
    out = {"lat": round(lat, 3), "lon": round(lon, 3)}
    for key in ("accuracy", "ts"):
        if isinstance(loc.get(key), (int, float)):
            out[key] = loc[key]
    return out


def my_location() -> dict | None:
    """{'lat', 'lon', 'accuracy', 'ts'} (coarse, ≈100 m) once shared, else None."""
    loc = st.session_state.get(MY_LOCATION)
    if isinstance(loc, dict) and loc.get("lat") is not None and loc.get("lon") is not None:
        return loc
    return None


def location_control(
    key: str, *, on_first_fix: Callable[[], None] | None = None, show_caption: bool = True
) -> dict | None:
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
        st.session_state[MY_LOCATION] = coarse_location(loc)
        if loc and not had and on_first_fix is not None:
            on_first_fix()

    def status_changed() -> None:
        state = st.session_state.get(key) or {}
        status = state.get("status") if hasattr(state, "get") else None
        st.session_state[f"{key}_status"] = status or ""

    status = st.session_state.get(f"{key}_status", "")
    _geolocation(
        key=key,
        data={"active": current is not None, "last": current, "status": status},
        default={"location": None, "status": ""},
        on_location_change=changed,
        on_status_change=status_changed,
        width="stretch",
    )
    if show_caption:
        st.caption(
            "Your location is rounded to about 100 m before it leaves your browser, "
            "is used only to find nearby stops and routes, and is not saved."
        )
    if st.session_state.get(f"{key}_status") == "denied":
        st.markdown(
            "<div class='inline-status' role='status' aria-live='polite'>"
            "Location permission denied — showing the area instead.</div>",
            unsafe_allow_html=True,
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
