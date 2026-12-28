"""
Busy corridors: the morning stretches where scheduled service piles up.

A short, ranked list for planning a trip — not the whole-network density map
(that is Busiest corridors, `network_graph.py`, for any area and window).
For an area and a morning window this page lists the top stop-to-stop
corridors with the lines that run on each, how many scheduled departures
traverse it in the window, the resulting frequency, and a corridor score.

The basis is honest and narrow: the scheduled GTFS timetable only, both
directions combined. It is not live buses, not passenger numbers and not
road traffic, and the page says so. Because both directions are combined,
the "about every N min" figure is the gap between departures in either
direction; waiting for one direction is roughly twice that.

Source order: the bus2 ``/api/corridors`` endpoint when it answers with
usable scheduled rows; otherwise the same local timetable store the
Busiest corridors page uses (`ui_components.corridor_view`); otherwise,
for a city while that store is still building, the Stride stop-by-stop
fallback (`corridor_view_from_api`). When none of those can answer, the
page says so instead of inventing a list. Set ``BUS2_CORRIDORS_URL=off``
to skip the bus2 call, or to another https URL to point it elsewhere.

Geometry is strict: a corridor is drawn only when its path is declared
``gtfs_shape`` — cut from a GTFS street-shape polyline (locally that is
gtfs_feed's StreetShapes via the timetable store / Stride fallback; from
bus2 it is the payload's ``geometry`` field, per corridor or top level).
Anything else — stop-to-stop, schematic, undeclared, or just two end
coordinates — is geometry missing: listed, labelled, and not drawn as a
straight line pretending to be the street.
"""

from __future__ import annotations

import logging
import math
import os
import re
from urllib.parse import urlparse

import pandas as pd
import pydeck as pdk
import requests
import streamlit as st
from api_client import StrideAPIError
from config import (
    HIGHLIGHT,
    ISRAEL_LAT_RANGE,
    ISRAEL_LON_RANGE,
    PLACES,
    VOLUME_RAMP,
    hex_to_rgb,
)
from data_processor import bilingual_text, esc, volume_colors
from ui_components import (
    area_option_label,
    corridor_view,
    corridor_view_from_api,
    hero,
    israel_today,
    map_deck,
    page_intro,
    ramp_legend,
    report_api_error,
    section,
    tooltip_html,
)

from modes.route_explorer import _fit_view

_LOG = logging.getLogger(__name__)

AREAS = list(PLACES)
# Morning only, by design: this page answers "where is service densest when
# I am planning the morning trip?", not "what does the whole day look like?".
MORNING_HOURS = [f"{h:02d}:00" for h in range(5, 13)]
DEFAULT_WINDOW = ("07:00", "09:00")
TOP_CORRIDORS = 25
API_MAX_WINDOW_HOURS = 3  # only for the slow Stride fallback, as on Busiest corridors
BUS2_DEFAULT_URL = "https://bus2.ziondata.link/api/corridors"
BUS2_TIMEOUT_SEC = 4.0
_MAX_API_ROWS = 500

COLUMNS = [
    "rank",
    "name",
    "from_name",
    "to_name",
    "city",
    "lines",
    "lines_count",
    "departures",
    "per_hour",
    "headway_min",
    "score",
    "path",
    "geometry",
]

GEOMETRY_GTFS_SHAPE = "gtfs_shape"
GEOMETRY_MISSING = "missing"


def geometry_kind(value: object) -> str:
    """Normalise a declared geometry to 'gtfs_shape' or 'missing'.

    Only an explicit GTFS street-shape declaration counts. Stop-to-stop,
    schematic, straight, absent and unknown values are all missing: a
    path whose provenance is not stated is not drawn.
    """
    if isinstance(value, dict):
        value = next(
            (value.get(k) for k in ("kind", "type", "source", "geometry") if value.get(k)),
            None,
        )
    text = re.sub(r"[^a-z]+", "_", str(value or "").casefold()).strip("_")
    if text in ("gtfs_shape", "gtfs_shapes", "gtfs_street_shape", "street_shape",
                "shapes_txt", "gtfs_shapes_txt"):
        return GEOMETRY_GTFS_SHAPE
    return GEOMETRY_MISSING


# ---------------------------------------------------------------------------
# Scoring and ranking (pure)
# ---------------------------------------------------------------------------


def corridor_score(
    per_hour: float, lines_count: int, max_per_hour: float, max_lines: int
) -> int:
    """0–10, relative to the best corridor in the same list.

    70% morning frequency and 30% line choice, each square-root scaled so
    one trunk corridor does not flatten the rest. When the line count is
    not known (the Stride fallback does not carry it) the score is the
    frequency part alone, renormalised — never a guessed line count.
    """
    if per_hour <= 0 or max_per_hour <= 0:
        return 0
    frequency = math.sqrt(min(per_hour, max_per_hour) / max_per_hour)
    if lines_count > 0 and max_lines > 0:
        choice = math.sqrt(min(lines_count, max_lines) / max_lines)
        return round(10 * (0.7 * frequency + 0.3 * choice), 1)
    return round(10 * frequency, 1)


def rank_corridors(rows: list[dict], top: int = TOP_CORRIDORS) -> pd.DataFrame:
    """Normalised corridor dicts → the ranked table the page shows.

    Ranked by score, then departures, then name, so the order is stable.
    Rows without a name or without any scheduled departures are dropped:
    a corridor with no service in the window is not a busy corridor.
    """
    usable = [
        r
        for r in rows
        if str(r.get("name") or "").strip() and float(r.get("departures") or 0) > 0
    ]
    if not usable:
        return pd.DataFrame(columns=COLUMNS)
    max_per_hour = max(float(r.get("per_hour") or 0) for r in usable)
    max_lines = max(int(r.get("lines_count") or 0) for r in usable)
    for r in usable:
        per_hour = float(r.get("per_hour") or 0)
        r["score"] = corridor_score(
            per_hour, int(r.get("lines_count") or 0), max_per_hour, max_lines
        )
        r["headway_min"] = round(60.0 / per_hour, 1) if per_hour > 0 else None
    usable.sort(
        key=lambda r: (
            -r["score"],
            -float(r.get("departures") or 0),
            str(r.get("name") or "").casefold(),
        )
    )
    out = pd.DataFrame(usable[:top])
    for col in COLUMNS:
        if col not in out.columns:
            out[col] = None
    out["rank"] = range(1, len(out) + 1)
    out["departures"] = out["departures"].astype(float).round().astype(int)
    out["per_hour"] = out["per_hour"].astype(float).round(1)
    out["lines_count"] = out["lines_count"].fillna(0).astype(int)
    out["lines"] = out["lines"].fillna("").astype(str)
    out["city"] = out["city"].fillna("").astype(str)
    out["geometry"] = [geometry_kind(g) for g in out["geometry"]]
    # Defence in depth: only a declared GTFS street shape may carry a path.
    out["path"] = [
        path if geometry == GEOMETRY_GTFS_SHAPE else None
        for path, geometry in zip(out["path"], out["geometry"], strict=False)
    ]
    return out[COLUMNS].reset_index(drop=True)


# ---------------------------------------------------------------------------
# Local computation: the existing timetable helpers
# ---------------------------------------------------------------------------

_MORE_LINES_RE = re.compile(r"\+\s*(\d+)\s+more")


def line_count(lines_text: str, explicit: object = None) -> int:
    """How many lines a lines cell stands for ('1, 5 +9 more' → 11)."""
    if isinstance(explicit, (int, float)) and not isinstance(explicit, bool) and explicit > 0:
        return int(explicit)
    text = str(lines_text or "").strip()
    if not text:
        return 0
    more = _MORE_LINES_RE.search(text)
    shown = _MORE_LINES_RE.sub("", text).strip(" ,")
    count = len([p for p in shown.split(",") if p.strip()]) if shown else 0
    return count + (int(more.group(1)) if more else 0)


def rows_from_segments(segments: pd.DataFrame, hours: float) -> list[dict]:
    """`corridor_view` segments → normalised corridor dicts.

    Tolerates the Stride fallback's narrower frame (no city, no lines):
    those fields stay blank rather than being guessed.
    """
    if segments is None or segments.empty:
        return []
    hours = max(float(hours), 1e-9)
    rows = []
    for _, seg in segments.iterrows():
        from_name = str(seg.get("from_name") or "").strip()
        to_name = str(seg.get("to_name") or "").strip()
        departures = float(seg.get("trips") or 0)
        per_hour = seg.get("per_hour")
        per_hour = (
            float(per_hour)
            if per_hour is not None and not pd.isna(per_hour)
            else departures / hours
        )
        lines = str(seg.get("lines") or "").strip()
        rows.append(
            {
                "name": " – ".join(p for p in (from_name, to_name) if p),
                "from_name": from_name,
                "to_name": to_name,
                "city": str(seg.get("city") or "").strip(),
                "lines": lines,
                "lines_count": line_count(lines),
                "departures": departures,
                "per_hour": per_hour,
                # Local segments declare their geometry: corridor_view's
                # paths are cut from GTFS street shapes in the timetable
                # store, the Stride fallback's from gtfs_feed StreetShapes.
                # Undeclared/missing geometry keeps no path.
                "geometry": geometry_kind(seg.get("geometry")),
                "path": (
                    _valid_path(seg.get("path"))
                    if geometry_kind(seg.get("geometry")) == GEOMETRY_GTFS_SHAPE
                    else None
                ),
            }
        )
    return rows


def _valid_path(value: object) -> list[list[float]] | None:
    """A [lon, lat] polyline inside Israel, or None. Anything else is not drawn."""
    if not isinstance(value, (list, tuple)) or len(value) < 2:
        return None
    points: list[list[float]] = []
    for point in value:
        lon = lat = None
        if isinstance(point, dict):
            lon, lat = _num(point.get("lon", point.get("lng"))), _num(point.get("lat"))
        elif isinstance(point, (list, tuple)) and len(point) >= 2:
            lon, lat = _num(point[0]), _num(point[1])
        if lon is None or lat is None:
            return None
        if not (
            ISRAEL_LON_RANGE[0] <= lon <= ISRAEL_LON_RANGE[1]
            and ISRAEL_LAT_RANGE[0] <= lat <= ISRAEL_LAT_RANGE[1]
        ):
            return None
        points.append([lon, lat])
    return points if len(points) >= 2 else None


# ---------------------------------------------------------------------------
# bus2 /api/corridors (when it is available)
# ---------------------------------------------------------------------------


def _num(value: object) -> float | None:
    if isinstance(value, bool) or value is None:
        return None
    try:
        number = float(str(value).replace(",", "").strip())
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def _text(value: object) -> str:
    if isinstance(value, dict):
        for key in ("name", "label", "title", "short_name"):
            if value.get(key):
                return str(value[key]).strip()
        return ""
    return str(value or "").strip()


def _first(item: dict, keys: tuple[str, ...]) -> object:
    for key in keys:
        if item.get(key) not in (None, ""):
            return item[key]
    return None


def _api_lines(item: dict) -> tuple[str, int]:
    raw = _first(item, ("lines", "line_numbers", "routes", "route_short_names"))
    names: list[str] = []
    if isinstance(raw, (list, tuple)):
        for entry in raw:
            if isinstance(entry, dict):
                name = _text(
                    _first(
                        entry,
                        ("route_short_name", "short_name", "number", "line", "name"),
                    )
                )
            else:
                name = _text(entry)
            if name and name not in names:
                names.append(name)
    elif raw:
        names = [p.strip() for p in re.split(r"[,;]", str(raw)) if p.strip()]
    text = ", ".join(names)
    explicit = _num(_first(item, ("lines_count", "line_count", "n_lines")))
    return text, line_count(text, explicit)


def _declared_geometry(item: dict, payload_geometry: object = None) -> str:
    """A corridor's declared geometry; its own field beats the payload's."""
    for key in ("geometry", "geometry_kind", "geometry_type", "path_geometry",
                "shape_source", "geometry_source"):
        if item.get(key) not in (None, ""):
            return geometry_kind(item[key])
    return geometry_kind(payload_geometry)


def _api_path(item: dict, geometry: str) -> list[list[float]] | None:
    """The corridor's GTFS street-shape polyline, or None.

    Refused unless geometry is declared gtfs_shape: a stop-to-stop or
    undeclared path, and bare from/to end coordinates (a straight line),
    are geometry missing and are never drawn as a normal route.
    """
    if geometry != GEOMETRY_GTFS_SHAPE:
        return None
    for key in ("path", "coordinates", "polyline", "points"):
        path = _valid_path(item.get(key))
        if path:
            return path
    declared = item.get("geometry")
    if isinstance(declared, dict):
        return _valid_path(declared.get("coordinates"))
    return None


def parse_api_payload(payload: object, hours: float) -> list[dict]:
    """bus2 corridor rows, in whatever envelope they arrive, normalised.

    Only rows that name a corridor and carry a scheduled departure count
    or frequency survive. A payload that declares a live basis is refused
    outright: this page is scheduled-only and must not dress live counts
    up as timetable ones.
    """
    hours = max(float(hours), 1e-9)
    items: object = payload
    payload_geometry: object = None
    if isinstance(payload, dict):
        payload_geometry = _first(
            payload,
            ("geometry", "geometry_kind", "geometry_type", "path_geometry",
             "shape_source", "geometry_source"),
        )
        basis = " ".join(
            str(payload.get(k) or "") for k in ("basis", "source", "kind")
        ).casefold()
        if "live" in basis and "scheduled" not in basis:
            _LOG.info("bus2 corridors payload declares a live basis; ignoring it.")
            return []
        for key in ("corridors", "items", "results", "segments", "data"):
            if isinstance(payload.get(key), (list, dict)):
                items = payload[key]
                break
        if isinstance(items, dict):  # one more envelope level: {"data": {"corridors": [...]}}
            if payload_geometry in (None, ""):
                payload_geometry = _first(
                    items, ("geometry", "geometry_kind", "path_geometry", "shape_source")
                )
            for key in ("corridors", "items", "results", "segments"):
                if isinstance(items.get(key), list):
                    items = items[key]
                    break
    if not isinstance(items, list):
        return []
    rows = []
    for item in items[:_MAX_API_ROWS]:
        if not isinstance(item, dict):
            continue
        from_name = _text(
            _first(item, ("from_name", "from", "start_name", "start", "a_name"))
        )
        to_name = _text(_first(item, ("to_name", "to", "end_name", "end", "b_name")))
        name = _text(_first(item, ("name", "title", "corridor"))) or " – ".join(
            p for p in (from_name, to_name) if p
        )
        departures = _num(
            _first(
                item,
                (
                    "morning_departures",
                    "scheduled_departures",
                    "departures",
                    "trips",
                    "traversals",
                    "vehicles",
                    "count",
                ),
            )
        )
        per_hour = _num(
            _first(
                item,
                (
                    "per_hour",
                    "departures_per_hour",
                    "frequency_per_hour",
                    "vehicles_per_hour",
                    "buses_per_hour",
                    "frequency",
                ),
            )
        )
        if departures is None and per_hour is not None:
            departures = round(per_hour * hours)
        if per_hour is None and departures is not None:
            per_hour = departures / hours
        if not name or not departures or departures <= 0 or not per_hour:
            continue
        lines, count = _api_lines(item)
        geometry = _declared_geometry(item, payload_geometry)
        rows.append(
            {
                "name": name,
                "from_name": from_name,
                "to_name": to_name,
                "city": _text(_first(item, ("city", "town"))),
                "lines": lines,
                "lines_count": count,
                "departures": departures,
                "per_hour": per_hour,
                "geometry": geometry,
                "path": _api_path(item, geometry),
            }
        )
    return rows


def _bus2_url() -> str | None:
    url = os.environ.get("BUS2_CORRIDORS_URL", BUS2_DEFAULT_URL).strip()
    if url.casefold() in ("", "off", "none", "disabled"):
        return None
    parsed = urlparse(url)
    local = parsed.hostname in ("localhost", "127.0.0.1")
    if parsed.scheme != "https" and not (local and parsed.scheme == "http"):
        _LOG.warning("BUS2_CORRIDORS_URL is not https; ignoring it.")
        return None
    return url


def fetch_bus2_corridors(
    place_name: str,
    day: str,
    hour_from: int,
    hour_to: int,
    *,
    getter=None,
    url: str | None = None,
) -> pd.DataFrame | None:
    """Ranked corridors from bus2, or None when it cannot answer usefully.

    Any failure — unreachable, non-200, non-JSON, no usable scheduled
    rows — is a None, and the caller falls back to the local timetable.
    Nothing here raises into the page.
    """
    target = _bus2_url() if url is None else url
    if not target:
        return None
    get = requests.get if getter is None else getter
    params = {
        "area": place_name,
        "day": day,
        "hour_from": hour_from,
        "hour_to": hour_to,
    }
    payload = None
    for attempt_params in (params, None):  # a strict endpoint may refuse unknown params
        try:
            response = get(target, params=attempt_params, timeout=BUS2_TIMEOUT_SEC)
        except requests.RequestException:
            _LOG.info("bus2 corridors endpoint unreachable; using the local timetable.")
            return None
        if response.status_code == 200:
            try:
                payload = response.json()
            except ValueError:
                _LOG.info("bus2 corridors endpoint did not return JSON.")
                return None
            break
        if attempt_params is None or not (400 <= response.status_code < 500):
            _LOG.info(
                "bus2 corridors endpoint answered %s; using the local timetable.",
                response.status_code,
            )
            return None
    if isinstance(payload, dict):
        # If the endpoint declares what it answered for, it must be what was
        # asked for; otherwise the window/area labels on the page would lie.
        declared_area = _text(_first(payload, ("area", "place")))
        if declared_area and declared_area.casefold() != place_name.casefold():
            _LOG.info("bus2 corridors answered for another area; ignoring it.")
            return None
        for key, wanted in (("hour_from", hour_from), ("hour_to", hour_to)):
            declared = _num(payload.get(key))
            if declared is not None and int(declared) != wanted:
                _LOG.info("bus2 corridors answered for another window; ignoring it.")
                return None
    rows = parse_api_payload(payload, hour_to - hour_from)
    ranked = rank_corridors(rows)
    return ranked if not ranked.empty else None


@st.cache_data(ttl=900, max_entries=32, show_spinner=False)
def bus2_corridors(
    place_name: str, day: str, hour_from: int, hour_to: int
) -> pd.DataFrame | None:
    """Cached bus2 lookup, so a missing endpoint is not retried per visitor."""
    return fetch_bus2_corridors(place_name, day, hour_from, hour_to)


# ---------------------------------------------------------------------------
# Loading, in source order
# ---------------------------------------------------------------------------


def load_corridors(
    place_name: str, day: str, hour_from: int, hour_to: int
) -> tuple[pd.DataFrame | None, str | None]:
    """(ranked corridors, source) — source is 'bus2', 'local', 'stride' or None.

    None with no source means no source could answer yet (the timetable
    store is still building); an empty frame means a source answered and
    there is simply no scheduled service in the window.
    """
    hours = hour_to - hour_from
    from_bus2 = bus2_corridors(place_name, day, hour_from, hour_to)
    if from_bus2 is not None:
        return from_bus2, "bus2"
    data = corridor_view(place_name, day, hour_from, hour_to, TOP_CORRIDORS)
    if data is not None:
        return rank_corridors(rows_from_segments(data["segments"], hours)), "local"
    if PLACES[place_name].is_country:
        return None, None
    capped_to = min(hour_to, hour_from + API_MAX_WINDOW_HOURS)
    data = corridor_view_from_api(place_name, day, hour_from, capped_to)
    if data is None:
        return pd.DataFrame(columns=COLUMNS), "stride"
    return (
        rank_corridors(rows_from_segments(data["segments"], capped_to - hour_from)),
        "stride",
    )


_SOURCE_WORDS = {
    "bus2": "Source: bus2 /api/corridors, scheduled departures for this area and window.",
    "local": "Source: today's scheduled GTFS timetable, counted on this site.",
    "stride": (
        "Source: the scheduled timetable via the Stride API, counted stop by stop "
        "while today's national timetable store is still building. Line lists are "
        "not available on this fallback, so scores rest on frequency alone."
    ),
}


# ---------------------------------------------------------------------------
# The page
# ---------------------------------------------------------------------------


def _corridor_map(ranked: pd.DataFrame, highlight_rank: int) -> None:
    drawn = [
        r for _, r in ranked.iterrows()
        if r["path"] and geometry_kind(r.get("geometry")) == GEOMETRY_GTFS_SHAPE
    ]
    missing = len(ranked) - len(drawn)
    if not drawn:
        st.caption(
            "Geometry missing for every corridor in this list: the source did "
            "not provide GTFS street shapes, so no map is drawn — straight "
            "schematic lines would not be the street. The list above still stands."
        )
        return
    section(
        "Map",
        "Colour and width show scheduled departures per hour in the morning "
        "window; the corridor you picked is orange. Lines follow GTFS street "
        "shapes (geometry: gtfs_shape)."
        + (
            f" Geometry missing for {missing} of {len(ranked)} listed corridors: "
            "those are not drawn, rather than shown as straight schematic lines."
            if missing else ""
        ),
    )
    ramp_legend(
        "Scheduled departures per hour",
        f"few · {ranked['per_hour'].min():g}",
        f"many · {ranked['per_hour'].max():,.0f}",
        VOLUME_RAMP,
    )
    peak = max(float(ranked["per_hour"].max()), 1.0)
    colors = volume_colors(ranked["per_hour"])
    records = []
    for (_, row), color in zip(ranked.iterrows(), colors, strict=False):
        if not row["path"] or geometry_kind(row.get("geometry")) != GEOMETRY_GTFS_SHAPE:
            continue
        highlighted = int(row["rank"]) == highlight_rank
        records.append(
            {
                "path": row["path"],
                "color": hex_to_rgb(HIGHLIGHT, 255) if highlighted else color,
                "width": 9.0
                if highlighted
                else round(2.0 + 5.0 * math.sqrt(float(row["per_hour"]) / peak), 1),
                "title_html": bilingual_text(row["name"]),
                "detail": (
                    f"#{int(row['rank'])} · score {row['score']}/10 · "
                    f"{float(row['per_hour']):g} scheduled departures/hour · "
                    f"{int(row['departures']):,} in the window · "
                    "geometry: gtfs_shape (GTFS street shape)"
                ),
                "lines_html": f"Lines: {row['lines']}" if row["lines"] else "",
            }
        )
    points = [point for record in records for point in record["path"]]
    lat, lon, zoom = _fit_view(points, height=520)
    layer = pdk.Layer(
        "PathLayer",
        id="busy_corridors",
        data=records,
        get_path="path",
        get_color="color",
        get_width="width",
        width_units='"pixels"',
        cap_rounded=True,
        joint_rounded=True,
        pickable=True,
        auto_highlight=True,
        highlight_color=[255, 255, 255, 80],
    )
    map_deck(
        [layer],
        lat=lat,
        lon=lon,
        zoom=zoom,
        height=520,
        key="busy_corridors_map",
        tooltip=tooltip_html(
            [("", "{detail}"), ("", "{lines_html}")], title="{title_html}"
        ),
    )
    if len(records) < len(ranked):
        st.caption(
            f"The map draws {len(records)} of the {len(ranked)} listed corridors; "
            "the rest are geometry missing (no GTFS street shape from the "
            "source) and are not drawn as straight schematic lines."
        )


def render() -> None:
    page_intro(
        "Busy corridors",
        "Where morning service piles up: the stretches with the most scheduled "
        "departures, the lines on each, and how often a bus is due.",
    )
    st.badge("Scheduled timetable only", icon=":material/schedule:", color="gray")
    st.caption(
        "Counts are scheduled departures from the GTFS timetable, both directions "
        "combined — not live buses, passenger numbers or road traffic. "
        "“About every N min” is the gap in either direction; one direction is "
        "roughly twice that."
    )
    with st.form("busy_corridors", border=False):
        c_area, c_time, c_go = st.columns([2, 2.6, 0.8], vertical_alignment="bottom")
        place_name = c_area.selectbox(
            "Area",
            AREAS,
            key="busy_cor_area",
            format_func=area_option_label,
            filter_mode="fuzzy",
            help="Type to search, in English or Hebrew.",
        )
        t0, t1 = c_time.select_slider(
            "Morning window",
            options=MORNING_HOURS,
            value=DEFAULT_WINDOW,
            key="busy_cor_hours",
        )
        hour_from, hour_to = int(t0[:2]), int(t1[:2])
        c_go.form_submit_button("Show", type="primary", width="stretch")
    if hour_to <= hour_from:
        hour_to = min(hour_from + 1, 12)
        hour_from = hour_to - 1

    day = israel_today()
    try:
        with st.spinner("Counting scheduled morning departures…"):
            ranked, source = load_corridors(place_name, day, hour_from, hour_to)
    except StrideAPIError as e:
        report_api_error(e, where="the timetable")
        return
    if ranked is None:
        st.info(
            "Today's national timetable is still being prepared, and the bus2 "
            "corridors service did not answer. It is ready a minute or two after "
            "the site starts — try again shortly, or pick a city.",
            icon="⏳",
        )
        return
    window = f"{hour_from:02d}:00–{hour_to:02d}:00"
    if ranked.empty:
        st.info(
            f"No scheduled departures here in the {window} morning window.",
            icon="🌙",
        )
        st.caption(_SOURCE_WORDS.get(source or "", ""))
        return

    top = ranked.iloc[0]
    where = "across Israel" if PLACES[place_name].is_country else f"in {place_name}"
    hero(
        f"{top['score']}/10",
        f"corridor score for {top['name']}",
        f"The busiest morning corridor {where}, {window} today: "
        f"{float(top['per_hour']):g} scheduled departures an hour "
        f"({int(top['departures']):,} in the window, both directions)"
        + (f", on {int(top['lines_count'])} lines." if top["lines_count"] else "."),
    )
    st.caption(_SOURCE_WORDS.get(source or "", ""))

    if int(ranked["lines_count"].max()) > 0:
        score_words = (
            "Ranked by corridor score: 70% morning frequency and 30% line choice, "
            "each scaled against the best in this list, so 10 is the strongest "
            "here — not an absolute grade."
        )
    else:
        score_words = (
            "Ranked by corridor score: morning frequency scaled against the best "
            "in this list (this source does not list lines), so 10 is the "
            "strongest here — not an absolute grade."
        )
    section(f"Top {len(ranked)} morning corridors", score_words)
    shown = pd.DataFrame(
        {
            "#": ranked["rank"].astype(int),
            "Corridor": ranked["name"],
            "City": ranked["city"].replace("", "—"),
            "Lines": ranked["lines"].replace("", "—"),
            "Morning departures": ranked["departures"].astype(int),
            "Per hour": ranked["per_hour"].astype(float),
            "About every (min)": ranked["headway_min"],
            "Score": ranked["score"].astype(float),
        }
    )
    st.dataframe(
        shown,
        hide_index=True,
        width="stretch",
        column_config={
            "#": st.column_config.NumberColumn("#", width="small"),
            "Corridor": st.column_config.TextColumn("Corridor", width="large"),
            "Lines": st.column_config.TextColumn("Lines", width="medium"),
            "Morning departures": st.column_config.NumberColumn(
                "Morning departures", format="localized", width="small"
            ),
            "Per hour": st.column_config.NumberColumn(
                "Per hour", format="%.1f", width="small"
            ),
            "About every (min)": st.column_config.NumberColumn(
                "About every (min)", format="%.1f", width="small"
            ),
            "Score": st.column_config.NumberColumn("Score /10", width="small"),
        },
    )

    labels = [
        f"#{int(r['rank'])} {r['name']} — score {r['score']}/10"
        for _, r in ranked.iterrows()
    ]
    picked = st.selectbox(
        "Highlight a corridor on the map",
        labels,
        key="busy_cor_pick",
    )
    chosen = ranked.iloc[labels.index(picked)]
    st.markdown(
        f"**{esc(chosen['name'])}**"
        + (f", {esc(chosen['city'])}" if chosen["city"] else "")
        + f" — {int(chosen['departures']):,} scheduled departures {window} "
        f"({float(chosen['per_hour']):g}/hour, about every "
        f"{float(chosen['headway_min']):g} min in either direction), "
        f"score {chosen['score']}/10."
        + (
            f" Lines: {esc(chosen['lines'])}."
            if chosen["lines"]
            else " Lines are not listed by this source."
        )
        + (
            " Geometry: gtfs_shape — the map line follows the GTFS street shape."
            if geometry_kind(chosen.get("geometry")) == GEOMETRY_GTFS_SHAPE and chosen["path"]
            else " Geometry missing — no GTFS street shape for this corridor, "
            "so it is not drawn as a straight schematic line."
        )
    )
    _corridor_map(ranked, int(chosen["rank"]))

    st.caption(
        "Planning a trip along one of these? Open the "
        "[Route planner](/planner) for door-to-door options, or "
        "[Race](/race) to compare two trips. For the whole network at any "
        "hour, see [Busiest corridors](/corridors)."
    )
