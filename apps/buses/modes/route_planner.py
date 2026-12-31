"""
Route planner (prototype): from A to B, the ways to go, and when you'd get there.

Two tabs share one set of inputs (where from, where to, when). A and B come from a
search box, from "use my location", or from a click on a stop on the map:

    * Trip options    – direct lines and rides with one change, from today's timetable,
                        each with when to leave, door-to-door time (walking included),
                        changes, walking legs on real streets and a confidence badge; the
                        list can be re-ranked (best, fastest, fewest changes, most
                        confident). The route is drawn along the streets.
    * Live traffic ETA – for the option you picked, when you'd really arrive: the live
                        buses on its lines say how far behind the timetable they are, and
                        that delay is added to the scheduled times.

It is a prototype: the timetable is the Ministry's, the delay comes from the buses'
own GPS reports (Open Bus Stride), and there is no road-traffic feed behind it. See
the README, "Route planner (prototype)".
"""

from __future__ import annotations

import base64
import dataclasses
import datetime as dt
import json
import logging
import math
import time
from functools import partial

import pandas as pd
import pydeck as pdk
import realtime
import service_calendar
import streamlit as st
import traffic_speed
import trip_planner as tp
from api_client import StrideAPIError
from config import (
    INK,
    ISRAEL_LAT_RANGE,
    ISRAEL_LON_RANGE,
    LEG_COLORS,
    LIVE_REFRESH_EVERY,
    LIVE_STALE_NEWEST_MIN,
    SURFACE,
    hex_to_rgb,
)
from data_processor import (
    bilingual,
    bilingual_text,
    distance_km,
    esc,
    format_distance,
    humanize_age,
    iso,
    latest_per_vehicle,
    vehicle_info_lines,
)
from transfer import WALK_KM_PER_MIN
from ui_components import (
    current_lang,
    day_timetable,
    fetch_line_pings_adaptive,
    israel_now,
    israel_today,
    legend,
    location_control,
    map_deck,
    my_location,
    page_intro,
    report_api_error,
    scroll_marker,
    scroll_to_anchor,
    section,
    tooltip_html,
    vehicle_prefs,
)

from modes.route_explorer import _fit_view

MAP_HEIGHT = 520
PICK_KEY = "rp_pick"  # the signature of the itinerary shown on the map
ACTIVE_KEY = "rp_active_sig"  # signature of the started route, if any
ACTIVE_STEP_KEY = "rp_active_step"
SORT_KEY = "rp_sort"
STREETS_KEY = "rp_streets"
WHEELCHAIR_KEY = "rp_wheelchair"  # only buses and trains a wheelchair can take
DEFAULT_CENTRE = (
    32.0853,
    34.7818,
)  # Tel Aviv: where the pick-on-map view starts with nothing else to go on
SAMPLE = ("Dizengoff Center", "Jerusalem Central Bus")  # direct and one-change options both exist
PROTOTYPE_NOTE = (
    "Prototype estimate. The delay is read from live vehicles' GPS reports and added to the "
    "timetable; where vehicles on the line are moving slower than its timetable expects, a "
    "congestion adjustment from their observed speeds is added as well."
)

MAX_SAVED_TRIPS = 30
SAVED_TRIPS_KEY = "rp_saved_trips"  # this visitor's session only, never a shared file
COORD_PLACES = 3  # ~100 m: the finest a place coordinate gets in a payload, URL or cache


def _read_saved(session=None) -> list[dict]:
    """This visitor's saved trips, from their own session state."""
    state = st.session_state if session is None else session
    data = state.get(SAVED_TRIPS_KEY)
    if not isinstance(data, list):
        return []
    return [t for t in data if isinstance(t, dict)][:MAX_SAVED_TRIPS]


def _write_saved(trips: list[dict], session=None) -> None:
    state = st.session_state if session is None else session
    state[SAVED_TRIPS_KEY] = [t for t in trips if isinstance(t, dict)][:MAX_SAVED_TRIPS]


def _is_my_location(place: tp.Place | None) -> bool:
    return place is not None and place.label.startswith("My location")


def _auto_share_ok(origin: tp.Place | None, destination: tp.Place | None) -> bool:
    """A trip touching the visitor's own location is never auto-written to the URL:
    the address bar, browser history and server logs are not where a home or work
    location belongs. Sharing stays possible, but only by opening the share box."""
    return not (_is_my_location(origin) or _is_my_location(destination))


def _payload(
    origin: tp.Place | None,
    destination: tp.Place | None,
    day: str,
    when: str,
    minute: int,
    arrive_by: int | None,
    streets: bool,
    multi: bool,
    name: str = "",
) -> dict | None:
    if origin is None or destination is None:
        return None
    return {
        "name": name or f"{origin.label} → {destination.label}",
        # Coarse (~100 m) even for a searched stop: this payload is what lands in
        # share links, saved trips and cache keys, and a precise end point there
        # can be a home or workplace.
        "a": {
            "label": origin.label,
            "lat": round(origin.lat, COORD_PLACES),
            "lon": round(origin.lon, COORD_PLACES),
        },
        "b": {
            "label": destination.label,
            "lat": round(destination.lat, COORD_PLACES),
            "lon": round(destination.lon, COORD_PLACES),
        },
        "day": day,
        "when": when,
        "time": f"{minute // 60:02d}:{minute % 60:02d}",
        "arrive_by": None if arrive_by is None else f"{arrive_by // 60:02d}:{arrive_by % 60:02d}",
        "streets": bool(streets),
        "multi": bool(multi),
    }


def _encode_trip(trip: dict) -> str:
    raw = json.dumps(trip, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    return base64.urlsafe_b64encode(raw).decode("ascii")


_LABEL_MAX_CHARS = 120
_SHARE_HOSTS = {"bus.ziondata.link", "localhost:8720", "127.0.0.1:8720"}
_LOG = logging.getLogger(__name__)


def _valid_place(p: object) -> bool:
    """A place from a shared link: a label, and coordinates inside Israel if it has any."""
    if not isinstance(p, dict) or not isinstance(p.get("label", ""), str):
        return False
    if len(p.get("label", "")) > _LABEL_MAX_CHARS:
        return False
    if "lat" not in p and "lon" not in p:
        return True
    try:
        lat, lon = float(p["lat"]), float(p["lon"])
    except (KeyError, TypeError, ValueError):
        return False
    in_israel = (
        ISRAEL_LAT_RANGE[0] <= lat <= ISRAEL_LAT_RANGE[1]
        and ISRAEL_LON_RANGE[0] <= lon <= ISRAEL_LON_RANGE[1]
    )
    return math.isfinite(lat) and math.isfinite(lon) and in_israel


def _decode_trip(text: str) -> dict | None:
    """Read a ?trip= link. Anything malformed or out of range is refused, and logged."""
    try:
        raw = base64.urlsafe_b64decode(text.encode("ascii"))
        trip = json.loads(raw.decode("utf-8"))
    except (ValueError, UnicodeError):
        _LOG.info("Ignored a malformed trip link.")
        return None
    if isinstance(trip, dict) and _valid_place(trip.get("a")) and _valid_place(trip.get("b")):
        # Old links may carry a precise end point; coarsen on the way in so it
        # never reaches the planner, a router call or a cache.
        for key in ("a", "b"):
            place = trip[key]
            if "lat" in place and "lon" in place:
                place["lat"] = round(float(place["lat"]), COORD_PLACES)
                place["lon"] = round(float(place["lon"]), COORD_PLACES)
        return trip
    _LOG.info("Ignored a trip link with invalid places.")
    return None


def _apply_trip(trip: dict) -> None:
    """Put a saved or shared trip into the planner's input widgets."""
    today = israel_today()
    days = [(pd.Timestamp(today) + pd.Timedelta(days=i)).strftime("%Y-%m-%d") for i in range(5)]
    day = trip.get("day")
    st.session_state["rp_day5"] = day if day in days else today
    for side, key in (("a", "a"), ("b", "b")):
        p = trip.get(key) or {}
        if "lat" in p and "lon" in p:
            st.session_state[f"rp_map_{side}"] = tp.Place(
                str(p.get("label", "")), float(p["lat"]), float(p["lon"])
            )
        else:
            st.session_state.pop(f"rp_map_{side}", None)
        st.session_state[f"rp_use_here_{side}"] = False
    for qk in ("rp_from_q", "rp_from_pick", "rp_to_q", "rp_to_pick"):
        st.session_state.pop(qk, None)
    when = trip.get("when", "Now")
    st.session_state["rp_when"] = when if when in ("Now", "Leave at", "Arrive by") else "Now"

    def _t(value, fallback: str) -> dt.time:
        try:
            h, m = str(value).split(":")[:2]
            return dt.time(int(h), int(m))
        except (ValueError, TypeError):
            return dt.time.fromisoformat(fallback)

    st.session_state["rp_time"] = _t(trip.get("time"), "09:00")
    st.session_state["rp_arrive_time"] = _t(trip.get("arrive_by"), "10:00")
    st.session_state[STREETS_KEY] = bool(trip.get("streets", True))
    st.session_state["rp_multi"] = bool(trip.get("multi", False))


def render() -> None:
    pending = st.session_state.pop("rp_pending_load", None)
    shared = st.query_params.get("trip")
    if isinstance(shared, list):
        shared = shared[0] if shared else None
    if pending is not None:
        _apply_trip(pending)
    elif shared and shared != st.session_state.get("rp_qp_applied"):
        trip = _decode_trip(shared)
        if trip is not None:
            _apply_trip(trip)
            st.session_state["rp_qp_applied"] = shared
    page_intro(
        "Route planner",
        "Type where you're starting from and where you're going, then see how to get there and "
        "when you'd arrive once live vehicles are taken into account.",
    )
    st.badge("Prototype", icon=":material/science:", color="orange")
    st.caption(
        "Experimental — routes and times may be incomplete. The planner searches up to "
        f"{tp.WAIT_MAX_MIN} minutes ahead and looks for stops within "
        f"{tp.MAX_WALK_KM * 1000:.0f} m of your start and of your destination."
    )
    today = israel_today()
    days = [(pd.Timestamp(today) + pd.Timedelta(days=i)).strftime("%Y-%m-%d") for i in range(5)]

    def _day_label(d: str) -> str:
        ts = pd.Timestamp(d)
        if d == today:
            return f"Today · {ts.strftime('%a %d %b')}"
        if d == days[1]:
            return f"Tomorrow · {ts.strftime('%a %d %b')}"
        return ts.strftime("%A %d %b")

    c_day, c_sample = st.columns([3.2, 1], vertical_alignment="bottom")
    with c_day:
        day = st.selectbox(
            "Day",
            days,
            format_func=_day_label,
            key="rp_day5",
            label_visibility="collapsed",
        )
    with c_sample:
        st.button(
            "Try a sample trip",
            icon=":material/play_arrow:",
            on_click=_use_sample,
            width="stretch",
            help="Example trip: Dizengoff Center, Tel Aviv → Jerusalem Central Bus Station. "
            "It runs on most days, but whether it has service depends on the day and time "
            "you pick.",
        )
        planning_slot = c_sample.empty()
    loaded = day_timetable(day)
    if loaded is None:
        st.warning(
            f"The timetable for {_day_label(day)} is still being built (it takes a few minutes "
            "the first time that day is requested). Try again shortly.",
            icon="⏳",
        )
        return
    table, stops = loaded
    index = _index(day, table.version)

    with st.container(key="rp_inputs"):
        origin, destination, depart_min, arrive_by = _inputs(stops, day)
    streets_now = bool(st.session_state.get(STREETS_KEY, True))
    multi_now = bool(st.session_state.get("rp_multi", False))
    payload = _payload(
        origin,
        destination,
        day,
        st.session_state.get("rp_when", "Now"),
        depart_min,
        arrive_by,
        streets_now,
        multi_now,
    )
    if payload is not None and _auto_share_ok(origin, destination):
        enc = _encode_trip(payload)
        st.query_params["trip"] = enc
        st.session_state["rp_qp_applied"] = enc
        new_trip = enc != st.session_state.get("_rp_scroll_enc")
        if new_trip:
            st.session_state["_rp_scroll_enc"] = enc
    elif payload is not None:
        # One end is the visitor's own location: keep it out of the address bar
        # and history. The share box below still offers a link, on purpose.
        if "trip" in st.query_params:
            del st.query_params["trip"]
        st.session_state.pop("rp_qp_applied", None)
        enc = _encode_trip(payload)
        new_trip = enc != st.session_state.get("_rp_scroll_enc")
        if new_trip:
            st.session_state["_rp_scroll_enc"] = enc
    else:
        if "trip" in st.query_params:
            del st.query_params["trip"]
        st.session_state.pop("rp_qp_applied", None)
        new_trip = False
    inputs_open = bool(st.session_state.get("rp_inputs_open", False))
    if payload is not None:
        _trip_summary(
            origin, destination, day, depart_min, arrive_by, _day_label, inputs_open
        )
        if not inputs_open:
            # The inputs still run (so their values survive), but the results start at the top.
            st.html("<style>.st-key-rp_inputs{display:none;}</style>")
    scroll_marker("rp_results")
    tabs = st.tabs(["Trip options", "Live arrival estimate"])
    options: list[tp.Option] = []
    itineraries: list[tp.Itinerary] = []
    if origin is not None and destination is not None:
        planning_slot.markdown(
            "<div class='inline-status' role='status' aria-live='polite'>Planning…</div>",
            unsafe_allow_html=True,
        )
        streets = bool(st.session_state.get(STREETS_KEY, True))
        multi = bool(st.session_state.get("rp_multi", False))
        accessible = bool(st.session_state.get(WHEELCHAIR_KEY, False))
        if arrive_by is not None:
            options = _arrive_by_options(
                day, table.version, origin, destination, arrive_by, streets, multi, accessible
            )
        else:
            options = _options(
                day, table.version, origin, destination, depart_min, streets, multi, accessible
            )
        itineraries = _itineraries(
            table,
            stops,
            index,
            options,
            origin,
            destination,
            depart_min,
            streets=streets,
        )
        if arrive_by is not None:
            itineraries = [i for i in itineraries if i.arrive_min <= arrive_by]
            if not itineraries:
                st.info(
                    f"No option arrives by {tp.clock(arrive_by)} in the timetable window we "
                    "looked at. Try an earlier departure or a different day." + _sabbath_hint(day),
                    icon=":material/search_off:",
                )
        mode = st.session_state.get(SORT_KEY) or "best"
        itineraries = tp.sort_itineraries(itineraries, mode)
        planning_slot.empty()

    with tabs[0]:
        _options_tab(table, stops, origin, destination, itineraries, day, index)
    with tabs[1]:
        _eta_tab(table, stops, itineraries, origin, destination, day)
    # Saving and sharing sit below the results so "N ways to go" stays above the fold.
    _saved_trips_bar(origin, destination, day, depart_min, arrive_by, streets_now, multi_now)
    if payload is not None:
        host = "bus.ziondata.link"
        try:
            seen = st.context.headers.get("Host", "")
        except Exception:  # no request context (tests, some runtimes): use the public host
            _LOG.debug("No request headers for the share link.", exc_info=True)
            seen = ""
        if seen in _SHARE_HOSTS:  # the Host header is client-supplied: only known hosts
            host = seen
        with st.expander("Share this trip", expanded=False):
            if _auto_share_ok(origin, destination):
                st.caption("This link reopens the planner with the same from, to, day and options.")
            else:
                st.caption(
                    "This trip starts or ends at your location, so it is not put in the "
                    "address bar. This link contains that end rounded to about 100 m — "
                    "only share it with people you want to know roughly where you are."
                )
            st.code(
                f"https://{host}/planner?trip={_encode_trip(payload)}",
                language=None,
            )
    if new_trip:
        scroll_to_anchor("rp_results")


def _save_clicked(
    origin: tp.Place | None,
    destination: tp.Place | None,
    day: str,
    when: str,
    minute: int,
    arrive_by: int | None,
    streets: bool,
    multi: bool,
) -> None:
    trip = _payload(origin, destination, day, when, minute, arrive_by, streets, multi)
    if trip is None:
        return
    trips = _read_saved()
    trips = [
        t
        for t in trips
        if not (
            t.get("a") == trip["a"]
            and t.get("b") == trip["b"]
            and t.get("day") == trip["day"]
            and t.get("time") == trip["time"]
            and t.get("when") == trip["when"]
        )
    ]
    trips.insert(0, trip)
    _write_saved(trips)
    st.session_state["rp_saved_flash"] = f"Saved: {trip['name']}"


def _load_saved(index: int) -> None:
    trips = _read_saved()
    if 0 <= index < len(trips):
        st.session_state["rp_pending_load"] = trips[index]


def _delete_saved(index: int) -> None:
    trips = _read_saved()
    if 0 <= index < len(trips):
        removed = trips.pop(index)
        _write_saved(trips)
        st.session_state["rp_saved_flash"] = f"Deleted: {removed.get('name', 'trip')}"


def _saved_trips_bar(
    origin: tp.Place | None,
    destination: tp.Place | None,
    day: str,
    depart_min: int,
    arrive_by: int | None,
    streets: bool,
    multi: bool,
) -> None:
    trips = _read_saved()
    flash = st.session_state.pop("rp_saved_flash", None)
    if flash:
        st.toast(flash)
    can_save = origin is not None and destination is not None
    with st.expander("Saved trips", expanded=False):
        st.caption(
            "Saved trips stay in this browser session only — other visitors cannot "
            "see them, and they are gone when the session ends. Use Share this trip "
            "below for a link you can keep."
        )
        cols = st.columns([1, 1.4, 0.6, 0.6], gap="small")
        with cols[0]:
            st.button(
                "Save this trip",
                icon=":material/bookmark_add:",
                key="rp_save",
                disabled=not can_save,
                on_click=_save_clicked,
                args=(
                    origin,
                    destination,
                    day,
                    st.session_state.get("rp_when", "Now"),
                    depart_min,
                    arrive_by,
                    streets,
                    multi,
                ),
                width="stretch",
                help="Keeps from, to, day and time so you can load it again with one tap.",
            )
        with cols[1]:
            if trips:
                pick = st.selectbox(
                    "Saved trips",
                    list(range(len(trips))),
                    format_func=lambda i: iso(trips[i].get("name", f"Trip {i + 1}")),
                    key="rp_saved_pick",
                    label_visibility="collapsed",
                )
            else:
                pick = None
                st.caption("Saved trips appear here.")
        with cols[2]:
            st.button(
                "Load trip",
                key="rp_saved_load",
                disabled=pick is None,
                on_click=_load_saved,
                args=(pick if pick is not None else -1,),
                width="stretch",
            )
        with cols[3]:
            st.button(
                "Delete saved trip",
                key="rp_saved_del",
                disabled=pick is None,
                on_click=_delete_saved,
                args=(pick if pick is not None else -1,),
                width="stretch",
            )


# ---------------------------------------------------------------------------
# Cached work
# ---------------------------------------------------------------------------


@st.cache_resource(show_spinner=False, max_entries=2)
def _index_for(day: str, version: str) -> tp.StopIndex:
    loaded = day_timetable(day)
    assert loaded is not None
    return tp.build_index(loaded[0])


def _index(day: str, version: str) -> tp.StopIndex:
    """The day's rows grouped by stop and trip (built once per timetable)."""
    return _index_for(day, version)


@st.cache_data(ttl=3600, max_entries=64, show_spinner=False)
def _places(day: str, text: str) -> list[tp.Place]:
    loaded = day_timetable(day)
    return tp.search_places(loaded[1], text, limit=10) if loaded else []


@st.cache_data(ttl=60, max_entries=32, show_spinner=False)
def _plan(
    day: str,
    version: str,
    origin: tp.Place,
    destination: tp.Place,
    depart_min: int,
    streets: bool = True,
    multi: bool = False,
    accessible: bool = False,
) -> list[tp.Option]:
    loaded = day_timetable(day)
    if loaded is None:
        return []
    table, stops = loaded
    if accessible:
        table = tp.accessible_only(table)
    index = _index_for(day, version)
    walk = None
    if streets:
        # One distance-table request per end; full routes are fetched for the shown options only.
        found: dict[tuple, float] = {}
        for p, towards in ((origin, False), (destination, True)):
            near = tp.access_stops(stops, index, p.lat, p.lon)
            pts = [
                (float(stops["lat"].iat[s]), float(stops["lon"].iat[s]))
                for s in tp.walk_targets(near, index)
            ]
            kms = tp.street_distances((p.lat, p.lon), pts, towards=towards)
            found.update(
                {(p.lat, p.lon, *q): k for q, k in zip(pts, kms, strict=True) if k is not None}
            )

        def walk(lat1, lon1, lat2, lon2):
            km = found.get((lat1, lon1, lat2, lon2))
            if km is None:
                est = tp.estimate_walk(lat1, lon1, lat2, lon2)
                return est.km, est.minutes
            return km, max(1, math.ceil(km / WALK_KM_PER_MIN))

    return tp.plan_trips(
        table,
        stops,
        index,
        origin,
        destination,
        depart_min,
        walk=walk,
        max_changes=2 if multi else 1,
    )


def _options(
    day: str,
    version: str,
    origin: tp.Place,
    destination: tp.Place,
    depart_min: int,
    streets: bool = True,
    multi: bool = False,
    accessible: bool = False,
) -> list[tp.Option]:
    return _plan(
        day,
        version,
        _rounded(origin),
        _rounded(destination),
        depart_min,
        streets,
        multi,
        accessible,
    )


def _arrive_by_options(
    day: str,
    version: str,
    origin: tp.Place,
    destination: tp.Place,
    arrive_by: int,
    streets: bool = True,
    multi: bool = False,
    accessible: bool = False,
) -> list[tp.Option]:
    """Options arriving by `arrive_by`: try departures leading the target by 1–5 hours."""
    found: dict[str, tp.Option] = {}
    for lead in (60, 120, 180, 240, 300):
        depart = arrive_by - lead
        if depart < 0:
            continue
        for o in _options(day, version, origin, destination, depart, streets, multi, accessible):
            if o.arrive_min <= arrive_by:
                found.setdefault(o.key, o)
    # Latest departures first (arrive as close to the target as possible).
    return sorted(found.values(), key=lambda o: (-o.leave_min, o.arrive_min))[: tp.MAX_OPTIONS]


def _rounded(place: tp.Place) -> tp.Place:
    """Cache-key place: the visitor's own location at ≈100 m, a public stop or
    town at ≈10 m so planning from it stays accurate."""
    places = COORD_PLACES if _is_my_location(place) else 4
    return tp.Place(place.label, round(place.lat, places), round(place.lon, places),
                    place.label_he, place.code)


def _leg_bases(table, index: tp.StopIndex, options: list[tp.Option]) -> list[list[tp.LegBasis]]:
    """What live data backs each ride of each option: the very bus, the line's buses, or none.

    One call to the live API for all the lines of all the options (cached for the refresh
    interval). If it fails every ride is 'timetable only', which lowers the confidence."""
    unknown = [[tp.LegBasis() for _ in o.legs] for o in options]
    ids = sorted({int(table.routes["route_id"].iat[leg.route]) for o in options for leg in o.legs})
    if not ids:
        return unknown
    try:
        pings, _lookback, _newest_age_s = fetch_line_pings_adaptive(tuple(ids), 10)
    except StrideAPIError:
        return unknown
    now = pd.Timestamp.now(tz="UTC")
    by_route: dict[int, pd.DataFrame] = {}
    out = []
    for o in options:
        row = []
        for leg in o.legs:
            if leg.route not in by_route:
                rid = int(table.routes["route_id"].iat[leg.route])
                mine = pings[pings["line_ref"] == rid] if not pings.empty else pings
                by_route[leg.route] = tp.bus_delays(
                    table, index, leg.route, latest_per_vehicle(mine), "Asia/Jerusalem"
                )
            buses = by_route[leg.route]
            basis = tp.leg_delay(leg, buses)[1]
            seen = buses[buses["trip"] == leg.trip] if basis == "this bus" else buses
            age = (
                float((now - seen["recorded_at_time"].max()).total_seconds() / 60)
                if basis != "timetable only" and not seen.empty
                else None
            )
            row.append(tp.LegBasis(basis, age))
        out.append(row)
    return out


def _itineraries(
    table,
    stops: pd.DataFrame,
    index: tp.StopIndex,
    options: list[tp.Option],
    origin: tp.Place,
    destination: tp.Place,
    depart_min: int,
    *,
    streets: bool,
) -> list[tp.Itinerary]:
    """Each option with its walks (street routes when `streets`), door-to-door times and confidence."""
    if not options:
        return []
    walker = partial(tp.street_walk, use_streets=streets)
    if streets:
        lat, lon = stops["lat"].to_numpy(), stops["lon"].to_numpy()
        pairs = []
        for o in options:
            first, last = o.legs[0].board_stop, o.legs[-1].alight_stop
            pairs.append((origin.lat, origin.lon, float(lat[first]), float(lon[first])))
            pairs.append((float(lat[last]), float(lon[last]), destination.lat, destination.lon))
            for a, b in zip(o.legs, o.legs[1:], strict=False):
                pairs.append(
                    (
                        float(lat[a.alight_stop]),
                        float(lon[a.alight_stop]),
                        float(lat[b.board_stop]),
                        float(lon[b.board_stop]),
                    )
                )
        tp.prefetch_walks(pairs)
    bases = _leg_bases(table, index, options)
    return [
        tp.build_itinerary(stops, o, origin, destination, depart_min, walker, b)
        for o, b in zip(options, bases, strict=False)
    ]


# ---------------------------------------------------------------------------
# Inputs: from, to, when
# ---------------------------------------------------------------------------


def _use_sample() -> None:
    st.session_state["rp_from_q"], st.session_state["rp_to_q"] = SAMPLE
    st.session_state["rp_inputs_open"] = False
    for side in ("a", "b"):  # the sample overrides a map pick or 'my location'
        _clear_map_pick(side)
        st.session_state[f"rp_use_here_{side}"] = False


def _toggle_inputs() -> None:
    st.session_state["rp_inputs_open"] = not bool(
        st.session_state.get("rp_inputs_open", False)
    )


def _trip_summary(
    origin: tp.Place | None,
    destination: tp.Place | None,
    day: str,
    depart_min: int,
    arrive_by: int | None,
    day_label,
    inputs_open: bool,
) -> None:
    """One-line sticky summary of the chosen trip with a Change/Done control."""
    if origin is None or destination is None:
        return
    when = st.session_state.get("rp_when", "Now")
    if when == "Leave at":
        clock = tp.clock(depart_min)
    elif when == "Arrive by" and arrive_by is not None:
        clock = tp.clock(arrive_by)
    else:
        clock = ""
    text = f"{origin.label} → {destination.label} · {day_label(day)}"
    if clock:
        if when == "Leave at" and day == israel_today():
            text = f"{origin.label} → {destination.label} · Today at {clock}"
        else:
            text += f" · {when.lower()} {clock}"
    with st.container(key="rp_summary"):
        c_text, c_button = st.columns([5.5, 1], vertical_alignment="center")
        c_text.markdown(f"**{esc(text)}**")
        c_button.button(
            "Done" if inputs_open else "Change",
            key="rp_change",
            icon=":material/check:" if inputs_open else ":material/edit:",
            on_click=_toggle_inputs,
            width="stretch",
        )


def _clear_map_pick(side: str) -> None:
    st.session_state.pop(f"rp_map_{side}", None)


def _swap_ends(origin: tp.Place | None, destination: tp.Place | None) -> None:
    """Swap A and B, keeping whatever was chosen for each."""
    for side, place in (("a", destination), ("b", origin)):
        st.session_state[f"rp_use_here_{side}"] = False
        st.session_state.pop(f"rp_map_{side}", None)
        if place is not None:
            st.session_state[f"rp_map_{side}"] = place
    for key in ("rp_from_q", "rp_from_pick", "rp_to_q", "rp_to_pick"):
        st.session_state.pop(key, None)


def _set_use_here(side: str) -> None:
    """First fix from this side's location button: start (or end) there."""
    st.session_state[f"rp_use_here_{side}"] = True
    _clear_map_pick(side)


def _inputs(
    stops: pd.DataFrame, day: str
) -> tuple[tp.Place | None, tp.Place | None, int, int | None]:
    """The from/to pickers and the time; (A, B, minutes to leave after, arrive-by minute)."""
    c_from, c_to, c_when = st.columns([1.55, 1.55, 1], gap="medium")
    with c_from.container(border=True):
        origin = _end("a", "A · From", stops, day)
    with c_to.container(border=True):
        destination = _end("b", "B · To", stops, day)
    with c_when.container(border=True):
        leave_now = st.radio(
            "When", ["Now", "Leave at", "Arrive by"], horizontal=True, key="rp_when"
        )
        now = israel_now()
        arrive_by = None
        if leave_now == "Now":
            minute = now.hour * 60 + now.minute
        elif leave_now == "Leave at":
            picked = st.time_input("Time", value=now.floor("15min").time(), key="rp_time", step=900)
            minute = picked.hour * 60 + picked.minute
        else:
            picked = st.time_input(
                "Arrive by",
                value=(now + pd.Timedelta(hours=1)).floor("15min").time(),
                key="rp_arrive_time",
                step=900,
            )
            arrive_by = picked.hour * 60 + picked.minute
            minute = max(0, arrive_by - 600)  # a floor for the 'catchable' check
        with st.expander("More options", expanded=False):
            st.toggle(
                "Walk on real streets",
                value=True,
                key=STREETS_KEY,
                help="Use real streets for the walking parts of the trip.\n\n"
                "- On: walking follows real footpaths. The start and end points go to "
                "this site's own walking router; if that is down, they go to the public "
                "OpenStreetMap walking router instead. Your own location is rounded to "
                "about 100 m before either.\n"
                "- Off, or if the walking service can't be reached: walking time is estimated "
                "from the distance in a straight line, marked (est.).",
            )
            st.toggle(
                "Allow transfers",
                value=False,
                key="rp_multi",
                help="Also try trips with two changes (three rides), composed around the best "
                "first stops. Slower to search; up to two such options are shown alongside the "
                "direct and one-change ones.",
            )
            st.toggle(
                "Wheelchair accessible only",
                value=False,
                key=WHEELCHAIR_KEY,
                help="Only the vehicles the timetable marks as wheelchair accessible. "
                "Trips with no accessibility information are left out too.",
            )
        st.button(
            "⇄ Switch A and B",
            key="rp_swap",
            on_click=_swap_ends,
            args=(origin, destination),
            width="stretch",
            help="Swap the from and to points.",
        )
    _pick_on_map(stops, day, origin, destination)
    return origin, destination, minute, arrive_by


def _end(side: str, label: str, stops: pd.DataFrame, day: str) -> tp.Place | None:
    """One end of the trip: a place set on the map, my location, or a searched place.

    Order of precedence: a stop clicked on the map (until cleared or the box is used), then
    'use my location' when switched on, then the search box."""
    st.markdown(f"**{label}**")
    here = location_control(
        f"geo_planner_{side}", on_first_fix=partial(_set_use_here, side), show_caption=side == "a"
    )
    use_here_key = f"rp_use_here_{side}"
    st.session_state.setdefault(use_here_key, side == "a")
    use_here = bool(here) and st.toggle(
        f"{'Start' if side == 'a' else 'End'} at my location",
        key=use_here_key,
        on_change=_clear_map_pick,
        args=(side,),
    )
    picked = st.session_state.get(f"rp_map_{side}")
    if isinstance(picked, tp.Place):
        st.success(f"Set on the map: **{esc(picked.label)}**", icon=":material/touch_app:")
        st.button("Clear", key=f"rp_clear_{side}", on_click=_clear_map_pick, args=(side,))
        return picked
    if use_here:
        lat, lon = float(here["lat"]), float(here["lon"])
        near = tp.describe_place(stops, lat, lon)
        acc = here.get("accuracy")
        st.success(
            f"Using your location, {near}" + (f" · ±{int(acc)} m" if acc else ""),
            icon=":material/my_location:",
        )
        return tp.Place(f"My location ({near})", lat, lon)
    return _place_picker(label, "rp_from" if side == "a" else "rp_to", side, day, stops, here)


RECENT_KEY = "rp_recent_places"  # this visitor's session only, never the URL
RECENT_LIMIT = 6


def _recent_places() -> list[tp.Place]:
    recent = st.session_state.get(RECENT_KEY) or []
    return [p for p in recent if isinstance(p, tp.Place)]


def _remember_place(place: tp.Place) -> None:
    """Offer a chosen place first next time. The visitor's own location is
    never remembered: recent places are public stops and towns only."""
    if place.label.startswith("My location"):
        return
    recent = [p for p in _recent_places() if p.label != place.label]
    st.session_state[RECENT_KEY] = [place, *recent][:RECENT_LIMIT]


@st.cache_data(ttl=3600, max_entries=8, show_spinner=False)
def _base_place_options(day: str) -> list[tp.Place]:
    """Every town and landmark stop for the day: the list the browser
    filters on each keystroke in a location box."""
    loaded = day_timetable(day)
    return tp.place_options(loaded[1]) if loaded else []


def _picker_options(day: str, stops: pd.DataFrame, here: dict | None,
                    current_key: str) -> list[tp.Place]:
    """Recent places, stops near a known location, then towns and landmark
    stops. A place already chosen stays in the list even if it is none of
    those, so the box never loses its value."""
    out: list[tp.Place] = []
    seen: set[str] = set()

    def add(place: tp.Place) -> None:
        if place.label not in seen:
            seen.add(place.label)
            out.append(place)

    current = st.session_state.get(current_key)
    if isinstance(current, tp.Place):
        add(current)
    for place in _recent_places():
        add(place)
    if here:
        for place in tp.nearby_places(stops, float(here["lat"]), float(here["lon"])):
            add(place)
    for place in _base_place_options(day):
        add(place)
    return out


def _option_label(value: object, here: dict | None = None) -> str:
    """One suggestion as plain text: English · Hebrew (isolated so it reads
    right-to-left), plus the stop code when it is one stop, plus how far it
    is when it is near the visitor."""
    if not isinstance(value, tp.Place):
        return iso(value)
    text = bilingual_text(value.label, value.label_he)
    if value.code and not value.label.startswith("Stop "):
        text += f" · Stop {value.code}"
    if here:
        km = float(distance_km(float(here["lat"]), float(here["lon"]), value.lat, value.lon))
        if km <= 2.0:
            text += f" · {format_distance(km)}"
    return text


def _chosen_caption(end: str, place: tp.Place) -> None:
    st.markdown(
        f"{end}: **{bilingual(place.label, place.label_he)}**",
        unsafe_allow_html=True,
    )


def _typed_place(day: str, text: str, pick_key: str, end: str) -> tp.Place | None:
    """Resolve typed text that was not a listed suggestion: fuzzy-search
    every stop and town, then let the visitor confirm which one."""
    found = _places(day, text)
    if not found:
        st.caption(
            f"No stop or town matches “{esc(text)}” today. Check the spelling, "
            "try a shorter word, or pick a town from the suggestions."
        )
        return None
    if st.session_state.get(pick_key) not in found:
        st.session_state.pop(pick_key, None)
    chosen = st.selectbox(
        f"Which {end.lower()} place?",
        found,
        format_func=lambda p: _option_label(p),
        key=pick_key,
    )
    if chosen is not None:
        _remember_place(chosen)
        if chosen == found[0]:
            st.markdown(
                f"First match for {end.lower()}: "
                f"**{bilingual(chosen.label, chosen.label_he)}** — "
                "pick another above if that's not the place you meant.",
                unsafe_allow_html=True,
            )
        else:
            _chosen_caption(end, chosen)
    return chosen


def _place_picker(label: str, key: str, side: str, day: str,
                  stops: pd.DataFrame, here: dict | None,
                  end: str | None = None) -> tp.Place | None:
    """A typeahead location box: suggestions filter as the visitor types
    (recent places, nearby stops, every town, big stations, in English or
    Hebrew), and any other stop can be typed in full and confirmed.

    `end` names the box for pages with other ends than A and B (the Race page)."""
    end = end or ("Start" if side == "a" else "Destination")
    options = _picker_options(day, stops, here, f"{key}_q")
    raw = st.selectbox(
        f"{end}: type a place",
        options,
        index=None,
        placeholder="Start typing — a town or stop, English or Hebrew",
        accept_new_options=True,
        filter_mode="fuzzy",
        format_func=lambda v: _option_label(v, here),
        key=f"{key}_q",
        on_change=_clear_map_pick,
        args=(side,),
        help="Suggestions appear as you type. For a stop that is not listed, "
        "type its name and press Enter, then pick the match.",
    )
    if raw is None:
        return None
    if isinstance(raw, tp.Place):
        _remember_place(raw)
        _chosen_caption(end, raw)
        return raw
    text = str(raw).strip()
    if len(text) < 2:
        st.caption("Keep typing — two letters or more.")
        return None
    for place in options:  # typed in full instead of picked from the list
        if text.casefold() in (place.label.casefold(),
                               _option_label(place).casefold()):
            _remember_place(place)
            _chosen_caption(end, place)
            return place
    return _typed_place(day, text, f"{key}_pick", end)


def _pick_on_map(
    stops: pd.DataFrame, day: str, origin: tp.Place | None, destination: tp.Place | None
) -> None:
    """'Pick A / B on the map': click a bus stop on a map to set that end.

    The map component (pydeck) only reports clicks on objects, not on empty ground, so the
    click picks the nearest *stop* of those drawn (every stop within the radius of the
    centre), not an arbitrary point. A street address that is not a stop is reached by typing
    a place or using 'my location'."""
    if not st.toggle(
        "Pick A or B on the map",
        key="rp_map_mode",
        help="Tap a stop on the map to set A or B. The map only reports taps on stops, "
        "so you choose among the stops shown.",
    ):
        return
    with st.container(border=True):
        c1, c2, c3 = st.columns([1, 1.4, 1], gap="medium")
        side_label = c1.radio(
            "Set start or destination", ["A · From", "B · To"], horizontal=True, key="rp_pick_side"
        )
        side = "a" if side_label.startswith("A") else "b"
        here = my_location()
        options = _picker_options(day, stops, here, "rp_pick_q")
        with c2:
            q = st.selectbox(
                "Show stops around",
                options,
                index=None,
                placeholder="Type a town or stop (blank: around A, B or you)",
                accept_new_options=True,
                filter_mode="fuzzy",
                format_func=lambda v: _option_label(v, here),
                key="rp_pick_q",
                help="Suggestions appear as you type, in English or Hebrew. "
                "For a stop that is not listed, type its name and press Enter.",
            )
        radius = c3.slider("Radius (km)", 0.3, 3.0, 1.0, 0.1, key="rp_pick_radius")
        centre = None
        if isinstance(q, tp.Place):
            centre = q
            _remember_place(q)
        elif isinstance(q, str) and q.strip():
            centre = _typed_place(day, q.strip(), "rp_pick_centre", "Centre")
        if centre is None:
            centre = (
                (origin if side == "b" and origin else None)
                or (destination if side == "a" and destination else None)
                or origin
                or destination
                or (tp.Place("You", float(here["lat"]), float(here["lon"])) if here else None)
                or tp.Place("Tel Aviv", *DEFAULT_CENTRE)
            )
        near = tp.stops_near(stops, centre.lat, centre.lon, max_km=radius, limit=700)
        if near.empty:
            st.info(
                "No stops in that area. Try a larger radius or another place.",
                icon=":material/search_off:",
            )
            return
        rows = []
        for r in near.itertuples():
            s = stops.loc[int(r.stop)]
            rows.append(
                {
                    "stop": int(r.stop),
                    "coordinates": [float(s["lon"]), float(s["lat"])],
                    "title_html": bilingual_text(s["name_en"], s["name"]),
                    "to_html": f"Stop {s['code']} · {format_distance(r.dist_km)} from the centre",
                    "info": f"Tap to set {'A' if side == 'a' else 'B'}",
                    "label": _stop_name(stops, int(r.stop)),
                }
            )
        layers = [
            pdk.Layer(
                "ScatterplotLayer",
                id="pick_stops",
                data=rows,
                get_position="coordinates",
                get_fill_color=hex_to_rgb(LEG_COLORS[0]),
                get_line_color=hex_to_rgb(INK),
                stroked=True,
                get_radius=18,
                radius_min_pixels=5,
                radius_max_pixels=11,
                line_width_min_pixels=1.5,
                pickable=True,
                auto_highlight=True,
            )
        ]
        marks = [
            {
                "coordinates": [p.lon, p.lat],
                "label": tag,
                "title_html": bilingual_text(p.label),
                "to_html": "",
                "info": "",
            }
            for tag, p in (("A", origin), ("B", destination))
            if p is not None
        ]
        if marks:
            layers += [
                pdk.Layer(
                    "TextLayer",
                    id="pick_ends",
                    data=marks,
                    get_position="coordinates",
                    get_text="label",
                    get_color=hex_to_rgb(INK),
                    get_size=18,
                    outline_width=3,
                    outline_color=hex_to_rgb(SURFACE),
                    font_settings={"sdf": True},
                )
            ]
        zoom = max(11.0, min(16.0, 15.2 - 1.45 * (radius**0.5) * 1.0))
        map_key = f"rp_pickmap_{side}"
        map_deck(
            layers,
            lat=centre.lat,
            lon=centre.lon,
            zoom=zoom,
            height=380,
            key=map_key,
            on_select="rerun",
            tooltip=tooltip_html([("", "{to_html}"), ("", "{info}")], title="{title_html}"),
        )
        st.caption(
            f"{len(rows)} stops shown. Tap one to set {'A' if side == 'a' else 'B'}: the map "
            "can report a tap on a stop but not on empty ground."
        )
        state = st.session_state.get(map_key)
        try:
            clicked = (state["selection"]["objects"] or {}).get("pick_stops") or []
        except (KeyError, TypeError):
            clicked = []
        if clicked:
            sid = int(clicked[0]["stop"])
            if st.session_state.get(f"rp_seen_{map_key}") != sid:
                st.session_state[f"rp_seen_{map_key}"] = sid
                s = stops.loc[sid]
                st.session_state[f"rp_map_{side}"] = tp.Place(
                    _stop_name(stops, sid), float(s["lat"]), float(s["lon"])
                )
                st.rerun()


# ---------------------------------------------------------------------------
# Tab 1: the options
# ---------------------------------------------------------------------------


def _line(table, route: int) -> str:
    name = str(table.routes["route_short_name"].iat[route]).strip()
    return name or "Train"  # Israel Railways' routes carry no line number


def _ride(table, route: int) -> str:
    name = _line(table, route)
    return name if name == "Train" else f"Line {name}"


def _lines_text(table, option: tp.Option) -> str:
    return " → ".join(_line(table, leg.route) for leg in option.legs)


def _badge(c: tp.Confidence) -> str:
    return f"{c.icon} {c.level} · {c.score}"


def _walk_text(w: tp.WalkLeg) -> str:
    return f"{format_distance(w.km)} · {w.minutes} min" + (" (est.)" if w.is_estimate else "")


def _sabbath_hint(day: str | None = None) -> str:
    """Extra sentence for days when Shabbat or a holiday may explain a gap in service."""
    d = day or st.session_state.get("rp_day5") or israel_today()
    ts = pd.Timestamp(d)
    holiday = service_calendar.holiday_name(ts.date())
    note = (
        f" {holiday} is a public holiday. The timetable has no holiday schedule, so service "
        "may be lighter or different."
        if holiday
        else ""
    )
    if not holiday and not ts.weekday() >= 4 and ts == pd.Timestamp(israel_today()):
        return ""
    if ts.weekday() == 4:  # Friday afternoon
        return note + (
            " Public transport stops for Shabbat on Friday afternoon — try an earlier hour, "
            "or pick Saturday night or Sunday."
        )
    if ts.weekday() == 5:  # Saturday
        return note + (
            " Most services do not run on Shabbat; only some lines run on Saturday. Try "
            "Saturday night or Sunday."
        )
    return note + (
        " On Shabbat and holidays most lines do not run; check the day and time, or try "
        "another day."
    )


def _access_text(table, option: tp.Option) -> str:
    """Whether every ride of the option can take a wheelchair, by the timetable's flags."""
    codes = [tp.leg_wheelchair(table, leg) for leg in option.legs]
    if any(c == tp.WHEELCHAIR_NO for c in codes):
        return "No"
    if all(c == tp.WHEELCHAIR_YES for c in codes):
        return "Yes"
    return "Not known"



def _t(en: str, he: str) -> str:
    return he if current_lang() == "he" else en


def _start_route(sig: str) -> None:
    st.session_state[ACTIVE_KEY] = sig
    st.session_state[ACTIVE_STEP_KEY] = 0


def _end_route() -> None:
    st.session_state.pop(ACTIVE_KEY, None)
    st.session_state.pop(ACTIVE_STEP_KEY, None)


def _active_advance(delta: int, total: int) -> None:
    cur = int(st.session_state.get(ACTIVE_STEP_KEY, 0))
    st.session_state[ACTIVE_STEP_KEY] = max(0, min(total - 1, cur + delta))


@st.fragment(run_every=30)
def _active_panel(table, stops, index, it, origin, destination, day) -> None:
    """Follow-along view for a started route. Manual advance is the reliable
    mechanism in a browser tab; times/progress are scheduled estimates,
    labelled as such, with the live delay applied where vehicles report."""
    steps = tp.active_steps(
        it, origin.label, destination.label,
        lambda s: _stop_name(stops, s),
        lambda r: _ride(table, r),
        _walk_text,
    )
    total = len(steps)
    cur = max(0, min(total - 1, int(st.session_state.get(ACTIVE_STEP_KEY, 0))))
    step = steps[cur]
    now = israel_now()
    now_min = now.hour * 60 + now.minute + now.second / 60
    sched_idx = tp.scheduled_step_index(steps, now_min)

    with st.container(border=True):
        st.markdown(f"### {_t('Route started', 'המסלול התחיל')} · {cur + 1}/{total}")
        st.progress((cur + 1) / total)
        st.markdown(f"**{esc(step.title)}**")
        st.markdown(esc(step.detail))
        if step.kind == "walk" and cur == 0:
            left = it.leave_min - now_min
            if left > 0:
                st.caption(_t(f"Leave by {tp.clock(it.leave_min)} — {left:.0f} min to go.",
                              f"לצאת עד {tp.clock(it.leave_min)} — עוד {left:.0f} דקות."))
            elif left > -5:
                st.warning(_t("Time to leave now.", "הזמן לצאת עכשיו."),
                           icon=":material/directions_walk:")
        if step.kind in ("wait", "ride") and step.leg_index >= 0:
            leg = it.option.legs[step.leg_index]
            delay, basis = 0.0, "timetable only"
            if day == israel_today():
                try:
                    route_id = int(table.routes["route_id"].iat[leg.route])
                    pings, _used, _age = fetch_line_pings_adaptive((route_id,), 10)
                    mine = pings[pings["line_ref"] == route_id] if not pings.empty else pings
                    buses = tp.bus_delays(table, index, leg.route,
                                          latest_per_vehicle(mine), "Asia/Jerusalem")
                    delay, basis = tp.leg_delay(leg, buses)
                except Exception:
                    _LOG.debug("No live delay for active leg.", exc_info=True)
            if basis == "timetable only":
                st.caption(_t(
                    f"Scheduled {tp.clock(leg.board_min)} — no live vehicle reporting, "
                    "so this is the timetable, not a live ETA.",
                    f"מתוכנן {tp.clock(leg.board_min)} — אין דיווח חי, זה לוח הזמנים."))
            else:
                st.caption(_t(
                    f"Live-adjusted departure about {tp.clock(leg.board_min + delay)} "
                    f"({delay:.0f} min late, {basis}).",
                    f"יציאה מעודכנת בערך {tp.clock(leg.board_min + delay)} "
                    f"({delay:.0f} דקות איחור)."))
            if step.kind == "ride":
                rows = range(leg.board_row, leg.alight_row + 1)
                minutes = [int(table.minute[r]) for r in rows]
                stop_ids = [int(table.stop[r]) for r in rows]
                remaining, nxt = tp.ride_progress(minutes, now_min)
                if remaining > 0:
                    st.markdown(_t(
                        f"**{remaining} stop{'s' if remaining != 1 else ''} to go** "
                        f"(by the timetable, estimated) · next: "
                        f"**{esc(_stop_name(stops, stop_ids[nxt]))}** "
                        f"{tp.clock(minutes[nxt])}",
                        f"**עוד {remaining} תחנות** (לפי לוח הזמנים, משוער) · הבאה: "
                        f"**{esc(_stop_name(stops, stop_ids[nxt]))}** {tp.clock(minutes[nxt])}"))
                if remaining == 2:
                    st.warning(_t(
                        f"Get ready — you get off at the stop after next: "
                        f"{_stop_name(stops, leg.alight_stop)}.",
                        f"להתכונן — יורדים בתחנה שאחרי הבאה: "
                        f"{_stop_name(stops, leg.alight_stop)}."),
                        icon=":material/notifications_active:")
                elif remaining == 1:
                    st.error(_t(
                        f"Next stop is yours — get off at {_stop_name(stops, leg.alight_stop)}!",
                        f"התחנה הבאה שלך — לרדת ב{_stop_name(stops, leg.alight_stop)}!"),
                        icon=":material/notifications_active:")
                elif remaining == 0:
                    st.warning(_t("By the timetable you should be off now — tap "
                                  "\"I got off\" when you are.",
                                  "לפי לוח הזמנים כבר היית צריך לרדת."),
                               icon=":material/directions_bus:")
        if sched_idx != cur and step.kind != "arrive":
            st.caption(_t(
                "Progress here is by the timetable (estimated) — tap the button "
                "below as you actually move; that is what counts.",
                "ההתקדמות לפי לוח הזמנים (משוער) — ללחוץ על הכפתור כשזזים בפועל."))
        c_back, c_next, c_end = st.columns([1, 2, 1])
        with c_back:
            st.button(_t("Back", "חזרה"), key="rp_active_back", width="stretch",
                      disabled=cur == 0, on_click=_active_advance, args=(-1, total))
        with c_next:
            if step.kind == "arrive":
                st.button(_t("Done", "סיום"), key="rp_active_done", type="primary",
                          width="stretch", on_click=_end_route)
            else:
                st.button(step.advance_label, key="rp_active_next", type="primary",
                          width="stretch", on_click=_active_advance, args=(1, total))
        with c_end:
            st.button(_t("End trip", "סיום מסלול"), key="rp_active_end",
                      width="stretch", on_click=_end_route)
        with st.expander(_t("All steps", "כל השלבים")):
            for i, s in enumerate(steps):
                mark = "✅" if i < cur else "➡️" if i == cur else "▫️"
                st.markdown(f"{mark} {i + 1}. {esc(s.title)} — {esc(s.detail)}")
        st.caption(_t(
            "Keep this tab open: warnings show here only (a browser tab cannot "
            "buzz your pocket like the app).",
            "להשאיר את הלשונית פתוחה: האזהרות מופיעות כאן בלבד."))


def _options_tab(
    table,
    stops: pd.DataFrame,
    origin: tp.Place | None,
    destination: tp.Place | None,
    itineraries: list[tp.Itinerary],
    day: str | None = None,
    index=None,
) -> None:
    if origin is None or destination is None:
        st.info(
            "Set A and B above: type a place and pick it, press **Use my location**, or "
            "switch on **Pick A or B on the map**. Or press **Try a sample trip**.",
            icon=":material/route:",
        )
        return
    if not itineraries:
        changes = "two changes" if st.session_state.get("rp_multi") else "one change"
        st.info(
            f"No service from {origin.label} to {destination.label} that leaves in the "
            f"next {tp.WAIT_MAX_MIN} minutes, direct or with up to {changes}. Try another time, "
            "or places nearer a stop (the planner looks within "
            f"{format_distance(tp.MAX_WALK_KM)} of each).",
            icon=":material/search_off:",
        ) if not _sabbath_hint() else st.info(
            f"No service from {origin.label} to {destination.label} that leaves in the "
            f"next {tp.WAIT_MAX_MIN} minutes, direct or with up to {changes}." + _sabbath_hint(),
            icon=":material/search_off:",
        )
        return

    n = len(itineraries)
    section(
        f"{n} way{'s' if n != 1 else ''} to go",
        "Door to door by today's timetable, walking included. Confidence says how far to trust the times.",
    )
    st.segmented_control(
        "Sort by",
        list(tp.SORT_MODES),
        format_func=tp.SORT_MODES.get,
        key=SORT_KEY,
        default="best",
        help="Best overall = arrival + 8 min per change + 0.2 min per missing confidence point. "
        "Tap a column heading to sort the table by it as well.",
    )
    frame = pd.DataFrame(
        {
            "Option": range(1, n + 1),
            "Lines": [_lines_text(table, i.option) for i in itineraries],
            "Confidence": [_badge(i.confidence) for i in itineraries],
            "Wheelchair": [_access_text(table, i.option) for i in itineraries],
            "Leave": [tp.clock(i.leave_min) for i in itineraries],
            "Departs": [tp.clock(i.option.board_min) for i in itineraries],
            "Arrive": [tp.clock(i.arrive_min) for i in itineraries],
            "Travel (min)": [i.travel_min for i in itineraries],
            "Changes": [i.transfers for i in itineraries],
            "Walking": [
                f"{format_distance(i.walk_km)} · {i.walk_min} min"
                + (" (est.)" if i.walk_estimated else "")
                for i in itineraries
            ],
        }
    ).set_index("Option")
    st.dataframe(frame, width="stretch")
    if any(i.walk_estimated for i in itineraries):
        st.caption(
            "(est.) = walking time is a rough estimate at 5 km/h, because the street walking "
            "service was off or couldn't be reached."
        )

    by_sig = {i.signature: n for n, i in enumerate(itineraries)}
    if st.session_state.get(PICK_KEY) not in by_sig:  # first time, or the trip is gone: the top one
        st.session_state[PICK_KEY] = itineraries[0].signature
    st.segmented_control(
        "Show on the map",
        list(by_sig),
        format_func=lambda sig: (
            f"Option {by_sig[sig] + 1} · {_lines_text(table, itineraries[by_sig[sig]].option)} "
            f"· {itineraries[by_sig[sig]].confidence.icon}"
        ),
        key=PICK_KEY,
        selection_mode="single",
    )
    chosen = chosen_itinerary(itineraries)
    if st.session_state.get(ACTIVE_KEY) == chosen.signature:
        _active_panel(table, stops, index, chosen, origin, destination, day)
    else:
        st.button(
            _t("Start route", "התחל מסלול"),
            icon=":material/navigation:",
            type="primary",
            width="stretch",
            key="rp_start_route",
            on_click=_start_route,
            args=(chosen.signature,),
            help=_t("Follow this trip step by step: walk, wait, ride, get-off warning.",
                    "לעקוב אחרי המסלול שלב אחר שלב."),
        )
    _steps(table, stops, chosen, origin, destination)
    _leave_countdown(chosen.leave_min)
    _official_feed(table, stops, chosen)
    _map(table, stops, chosen, origin, destination, live=None)


@st.cache_data(ttl=30, show_spinner=False)
def _feed() -> realtime.Snapshot | None:
    """The Ministry's live feed, read at most every 30 s; None when no feed is configured."""
    config = realtime.Config.from_env()
    return realtime.snapshot(config) if config else None


@st.fragment(run_every=30)
def _leave_countdown(leave_min: int) -> None:
    """Minutes until the chosen trip's leave time, refreshed every 30 s while the page is open.

    It shows a toast once when the time comes. It runs only while this browser tab is open."""
    now = israel_now()
    left = leave_min - (now.hour * 60 + now.minute)
    if left > 0:
        st.caption(f"Leave by {tp.clock(leave_min)}: {left} min to go.")
        return
    if left > -5:
        st.warning(f"Time to leave: {tp.clock(leave_min)}.", icon=":material/directions_walk:")
        key = f"rp_left_{leave_min}"
        if not st.session_state.get(key):
            st.session_state[key] = True
            st.toast(f"Time to leave for your trip ({tp.clock(leave_min)}).")
        return
    st.caption(f"The leave time of {tp.clock(leave_min)} has passed. Check the time or plan again.")


def _official_feed(table, stops: pd.DataFrame, it: tp.Itinerary) -> None:
    """Where the official feed is, and what it says about the chosen itinerary's rides."""
    feed = _feed()
    if feed is None:
        st.caption("Official live feed: not configured. Times use vehicle positions and the timetable.")
        return
    if feed.error:
        st.caption(
            f"Official live feed: {esc(feed.error)}. Times use vehicle positions and the timetable."
        )
        return
    age = int(time.time() - feed.fetched_at)
    st.caption(f"Official live feed read {'just now' if age < 60 else f'{age // 60} min ago'}.")
    route_ids, stop_ids, trip_ids = set(), set(), set()
    for leg in it.option.legs:
        route_ids.add(str(int(table.routes["route_id"].iat[leg.route])))
        stop_ids.update(
            str(int(stops["stop_id"].iat[s])) for s in (leg.board_stop, leg.alight_stop)
        )
        trip_ids.add(str(table.inst_trip_id[leg.trip]))
    for leg in it.option.legs:
        trip = feed.delays.get(str(table.inst_trip_id[leg.trip]))
        line = _line(table, leg.route)
        if trip and trip.cancelled:
            st.error(
                f"Official feed: the {esc(line)} departure at {tp.clock(leg.board_min)} is cancelled."
            )
            continue
        late = trip.delay_s.get(str(int(stops["stop_id"].iat[leg.board_stop]))) if trip else None
        if late is not None and late >= 60:
            st.caption(
                f"Official feed: line {esc(line)} is {late // 60} min late at {esc(_stop_name(stops, leg.board_stop))}."
            )
    for alert in realtime.alerts_for(
        feed.alerts, route_ids=route_ids, stop_ids=stop_ids, trip_ids=trip_ids
    ):
        st.warning(
            f"**{esc(alert.header)}**"
            + (f"\n\n{esc(alert.description)}" if alert.description else "")
        )


def chosen_itinerary(itineraries: list[tp.Itinerary]) -> tp.Itinerary:
    """The itinerary picked in the segmented control (the first when none or a stale pick).

    The pick is the itinerary's signature, so it stays on the same trip when the sort changes."""
    pick = st.session_state.get(PICK_KEY)
    for i in itineraries:
        if i.signature == pick:
            return i
    return itineraries[0]


def _stop_name(stops: pd.DataFrame, s: int) -> str:
    row = stops.iloc[s]
    city = f", {row['city_en']}" if row["city_en"] else ""
    return f"{row['name_en']}{city}"


def _steps(
    table, stops: pd.DataFrame, it: tp.Itinerary, origin: tp.Place, destination: tp.Place
) -> None:
    """The chosen itinerary as numbered steps, each walk with its distance and time."""
    option = it.option
    first = option.legs[0]
    sw = it.start_walk
    lines = [
        f"Walk {_walk_text(sw)} from **{esc(origin.label)}** to "
        f"**{esc(_stop_name(stops, first.board_stop))}**, leaving at **{tp.clock(it.leave_min)}** "
        f"({sw.label})."
    ]
    for n, leg in enumerate(option.legs):
        n_stops = leg.alight_row - leg.board_row
        lines.append(
            f"**{esc(_ride(table, leg.route))}** at **{tp.clock(leg.board_min)}**, "
            f"{n_stops} stop{'s' if n_stops != 1 else ''}, off at "
            f"**{esc(_stop_name(stops, leg.alight_stop))}** at **{tp.clock(leg.alight_min)}**."
        )
        if n + 1 < len(option.legs):
            nxt = option.legs[n + 1]
            cw = it.change_walks[n]
            wait = nxt.board_min - leg.alight_min
            lines.append(
                f"Change: walk {_walk_text(cw)} to **{esc(_stop_name(stops, nxt.board_stop))}** "
                f"({cw.label}) and wait for the next departure ({wait} min between the two, "
                f"{wait - cw.minutes} min to spare)."
            )
    ew = it.end_walk
    lines.append(
        f"Walk {_walk_text(ew)} to **{esc(destination.label)}** ({ew.label}), arriving about "
        f"**{tp.clock(it.arrive_min)}**."
    )
    with st.container(border=True):
        st.markdown("\n".join(f"{i + 1}. {s}" for i, s in enumerate(lines)))
        st.markdown(
            f"**Door to door: {it.travel_min} min**, of which **{it.walk_min} min walking** "
            f"({format_distance(it.walk_km)}). Confidence: **{_badge(it.confidence)}**"
        )
        with st.expander("Why this confidence?"):
            st.markdown("\n".join(f"- {r}" for r in it.confidence.reasons))
            st.caption(
                "Score 0-100: High 75+, Medium 50-74, Low below 50. Timetable-only trips, "
                "tight changes, stale vehicle reports and estimated walks lower it."
            )


def _map(
    table,
    stops: pd.DataFrame,
    it: tp.Itinerary,
    origin: tp.Place,
    destination: tp.Place,
    *,
    live: pd.DataFrame | None,
) -> None:
    """The ride(s) along GTFS street shapes (dashed schematic where geometry
    is missing), the walks (dashed), A and B, and (on the live tab) the buses."""
    option = it.option
    leg_segments = [tp.leg_segments(table, stops, leg) for leg in option.legs]
    shaped = sum(1 for segs in leg_segments for _p, g in segs if g == "gtfs_shape")
    stretches = sum(len(segs) for segs in leg_segments)
    items = [
        (_ride(table, leg.route) + " (solid: GTFS street shape)",
         LEG_COLORS[i % len(LEG_COLORS)], "line")
        for i, leg in enumerate(option.legs)
    ]
    if shaped < stretches:
        items.append(("Geometry missing (dashed schematic straight, direction only)", INK, "line"))
    items += [
        ("Walk (dashed, with its time)", INK, "line"),
        ("Where you get on and off", INK, "ring"),
    ]
    if live is not None:
        items.append(("Vehicle now (its delay)", INK, "dot"))
    legend("", items)

    lat, lon = stops["lat"].to_numpy(), stops["lon"].to_numpy()
    layers: list[pdk.Layer] = []
    stop_dots, key_stops, fit = [], [], []
    for i, leg in enumerate(option.legs):
        rgb = hex_to_rgb(LEG_COLORS[i % len(LEG_COLORS)])
        solid, schematic = [], []
        for seg, geometry in leg_segments[i]:
            fit += seg
            if geometry == "gtfs_shape":
                solid.append({"path": seg})
            else:  # geometry missing: dashed schematic, never a normal line
                schematic += [{"path": d} for d in tp.dashed(seg, dash_m=70.0, gap_m=50.0)]
        layers.append(
            pdk.Layer(
                "PathLayer",
                id=f"leg_{i}",
                data=solid,
                get_path="path",
                get_color=rgb + [230],
                width_min_pixels=5,
                cap_rounded=True,
                joint_rounded=True,
            )
        )
        layers.append(
            pdk.Layer(
                "PathLayer",
                id=f"leg_{i}_schematic",
                data=schematic,
                get_path="path",
                get_color=rgb + [170],
                width_min_pixels=3,
                cap_rounded=True,
            )
        )
        rows = range(leg.board_row, leg.alight_row + 1)
        for r in rows:
            s = int(table.stop[r])
            where = {"coordinates": [float(lon[s]), float(lat[s])], "color": rgb}
            title = bilingual_text(stops["name_en"].iat[s], stops["name"].iat[s])
            row = {
                **where,
                "title_html": title,
                "to_html": f"{_ride(table, leg.route)} · {tp.clock(table.minute[r])}",
                "info": "",
            }
            if r == leg.board_row:
                key_stops.append({**row, "info": "Get on here"})
            elif r == leg.alight_row:
                key_stops.append({**row, "info": "Get off here"})
            else:
                stop_dots.append(row)

    a_xy = [origin.lon, origin.lat]
    b_xy = [destination.lon, destination.lat]
    dashes, walk_labels = [], []
    for w in it.walks:
        fit += [list(pt) for pt in w.path]
        dashes += [{"path": d} for d in tp.dashed(w.path)]
        mid = w.path[len(w.path) // 2]
        walk_labels.append(
            {
                "coordinates": [mid[0], mid[1]],
                "label": f"Walk {w.minutes} min · {format_distance(w.km)}"
                + (" est." if w.is_estimate else ""),
                "pixel_offset": [0, 18 if len(walk_labels) % 2 == 0 else -18],
            }
        )
    layers.append(
        pdk.Layer(
            "PathLayer",
            id="walks",
            data=dashes,
            get_path="path",
            get_color=hex_to_rgb(INK, 230),
            width_min_pixels=3,
            cap_rounded=True,
        )
    )
    fit += [a_xy, b_xy]
    # At a whole-country zoom the short walks of one city land on top of each other;
    # only name them when the map is close enough to tell them apart, or when a walk
    # is long enough to be worth its own label at any zoom.
    _, _, approx_zoom = _fit_view(fit, height=MAP_HEIGHT)
    if approx_zoom >= 10:
        shown_walks = walk_labels
    else:
        shown_walks = [lbl for lbl, w in zip(walk_labels, it.walks, strict=True) if w.km >= 1.5]
    layers.append(
        pdk.Layer(
            "TextLayer",
            id="walk_labels",
            data=shown_walks,
            get_position="coordinates",
            get_text="label",
            get_color=hex_to_rgb(INK),
            get_size=12,
            get_pixel_offset="pixel_offset",
            character_set='"auto"',
            outline_width=3,
            outline_color=hex_to_rgb(SURFACE),
            font_settings={"sdf": True},
        )
    )
    # Put A and B on opposite sides of the line between them, so the two letters
    # never sit on top of each other when the ends are close.
    dx = (b_xy[0] - a_xy[0]) * math.cos(math.radians((a_xy[1] + b_xy[1]) / 2))
    dy = b_xy[1] - a_xy[1]
    span = math.hypot(dx, dy)
    if span > 1e-7:
        off = [-dy / span * 22, dx / span * 20]
    else:
        off = [0, -22]
    ends = [
        {
            "coordinates": xy,
            "title_html": bilingual_text(p.label),
            "to_html": role,
            "info": "",
            "pixel_offset": offset,
        }
        for xy, p, role, offset in (
            (a_xy, origin, "A · From", off),
            (b_xy, destination, "B · To", [-off[0], -off[1]]),
        )
    ]

    buses = []
    prefs = vehicle_prefs()
    if live is not None and not live.empty:
        for r in live.itertuples():
            buses.append(
                {
                    "coordinates": [r.lon, r.lat],
                    "color": hex_to_rgb(LEG_COLORS[r.leg % len(LEG_COLORS)]),
                    "title_html": f"Line {r.line}",
                    "to_html": f"{r.delay_min:+.0f} min against its timetable",
                    "info": "\n".join(
                        [
                            "On the trip you'd take" if r.mine else "Another vehicle on the line",
                            *vehicle_info_lines(
                                r._asdict(),
                                show=prefs["details"],
                                accessible_only=prefs["accessible_only"],
                                electric_only=prefs["electric_only"],
                                lang=current_lang(),
                            ),
                        ]
                    ),
                    "label": f"{r.delay_min:+.0f}",
                }
            )
            fit.append([r.lon, r.lat])

    lat_c, lon_c, zoom = _fit_view(fit, height=MAP_HEIGHT)
    layers += [
        pdk.Layer(
            "ScatterplotLayer",
            id="stops",
            data=stop_dots,
            get_position="coordinates",
            get_fill_color=hex_to_rgb(SURFACE),
            get_line_color="color",
            stroked=True,
            get_radius=25,
            radius_min_pixels=2,
            radius_max_pixels=5,
            line_width_min_pixels=1.5,
            pickable=True,
        ),
        pdk.Layer(
            "ScatterplotLayer",
            id="key_stops",
            data=key_stops,
            get_position="coordinates",
            get_fill_color="color",
            get_line_color=hex_to_rgb(INK),
            stroked=True,
            get_radius=40,
            radius_min_pixels=7,
            radius_max_pixels=9,
            line_width_min_pixels=3,
            pickable=True,
        ),
        pdk.Layer(
            "ScatterplotLayer",
            id="ends",
            data=ends,
            get_position="coordinates",
            get_fill_color=hex_to_rgb(INK),
            get_line_color=hex_to_rgb(SURFACE),
            stroked=True,
            get_radius=50,
            radius_min_pixels=6,
            radius_max_pixels=8,
            line_width_min_pixels=2,
            pickable=True,
        ),
        pdk.Layer(
            "TextLayer",
            id="end_labels",
            data=[{**e, "label": "A" if i == 0 else "B"} for i, e in enumerate(ends)],
            get_position="coordinates",
            get_text="label",
            get_color=hex_to_rgb(INK),
            get_size=16,
            get_pixel_offset="pixel_offset",
            outline_width=3,
            outline_color=hex_to_rgb(SURFACE),
            font_settings={"sdf": True},
        ),
        pdk.Layer(
            "ScatterplotLayer",
            id="buses",
            data=buses,
            get_position="coordinates",
            get_fill_color="color",
            get_line_color=hex_to_rgb(SURFACE),
            stroked=True,
            get_radius=80,
            radius_min_pixels=8,
            radius_max_pixels=12,
            line_width_min_pixels=2,
            pickable=True,
        ),
        pdk.Layer(
            "TextLayer",
            id="bus_labels",
            data=buses,
            get_position="coordinates",
            get_text="label",
            get_color=hex_to_rgb(INK),
            get_size=12,
            get_pixel_offset=[0, -16],
            character_set='"auto"',  # a JS expression: the string "auto", as in live_traffic.py
            outline_width=3,
            outline_color=hex_to_rgb(SURFACE),
            font_settings={"sdf": True},
        ),
    ]
    map_deck(
        layers,
        lat=lat_c,
        lon=lon_c,
        zoom=zoom,
        height=MAP_HEIGHT,
        key="rp_map_live" if live is not None else "rp_map",
        tooltip=tooltip_html([("", "{to_html}"), ("", "{info}")], title="{title_html}"),
    )
    if stretches and shaped == stretches:
        st.caption("Route lines follow GTFS street shapes (geometry: gtfs_shape).")
    elif stretches:
        st.caption(
            f"Route lines follow GTFS street shapes on {shaped} of {stretches} "
            "stop-to-stop stretches. The rest are geometry missing, drawn as a "
            "dashed schematic straight for direction only — not the street."
        )


# ---------------------------------------------------------------------------
# Tab 2: live ETA
# ---------------------------------------------------------------------------


def _eta_tab(
    table,
    stops: pd.DataFrame,
    itineraries: list[tp.Itinerary],
    origin: tp.Place | None,
    destination: tp.Place | None,
    day: str | None = None,
) -> None:
    if not itineraries or origin is None or destination is None:
        st.info(
            "Pick A and B in the inputs above and choose an option in the first tab; its live "
            "arrival time shows here.",
            icon=":material/schedule:",
        )
        return
    today = israel_today()
    if day is not None and day != today:
        st.info(
            "Live vehicles are only shown for today's timetable. Switch the day to Today for the "
            "live-adjusted arrival; the Trip options tab works for tomorrow too.",
            icon=":material/schedule:",
        )
        return
    _live_eta(today, table.version, chosen_itinerary(itineraries), origin, destination)


@st.fragment(run_every=LIVE_REFRESH_EVERY)
def _live_eta(
    day: str, version: str, it: tp.Itinerary, origin: tp.Place, destination: tp.Place
) -> None:
    """The chosen itinerary with the live delays applied; refreshes on its own."""
    option = it.option
    loaded = day_timetable(day)
    if loaded is None:
        return
    table, stops = loaded
    index = _index_for(day, version)
    now = israel_now()
    st.badge("Prototype estimate", icon=":material/science:", color="orange")

    per_leg: list[pd.DataFrame] = []
    delays: list[tuple[float, str]] = []
    lookbacks: list[int] = []
    newest_ages: list[float] = []
    try:
        for leg in option.legs:
            route_id = int(table.routes["route_id"].iat[leg.route])
            pings, used, age_s = fetch_line_pings_adaptive((route_id,), 10)
            lookbacks.append(used)
            if age_s is not None:
                newest_ages.append(age_s)
            mine = pings[pings["line_ref"] == route_id] if not pings.empty else pings
            latest = latest_per_vehicle(mine)
            buses = tp.bus_delays(table, index, leg.route, latest, "Asia/Jerusalem")
            per_leg.append(buses)
            delay, basis = tp.leg_delay(leg, buses)
            # Congestion from the buses' own observed speeds against the timetable's pace.
            try:
                path = tp.leg_path(table, stops, leg)
                length_km = sum(
                    float(distance_km(a[1], a[0], b[1], b[0]))
                    for a, b in zip(path, path[1:], strict=False)
                )
                sched_min = max(1, leg.alight_min - leg.board_min)
                cong = traffic_speed.route_congestion(mine, length_km / (sched_min / 60))
            except Exception:
                _LOG.debug("No congestion estimate for this leg.", exc_info=True)
                cong = None
            if cong is not None and cong[0] > traffic_speed.MIN_CONGESTION_FACTOR:
                factor = cong[0]
                delay += (leg.alight_min - leg.board_min) * (factor - 1)
                basis = (
                    basis.replace("this bus", "this vehicle")
                    .replace("buses on this line", "vehicles on this line")
                    + f" + congestion (×{factor:.2f} at ~{cong[1]:.0f} km/h)"
                )
            delays.append((delay, basis))
    except StrideAPIError as e:
        report_api_error(e, where="the vehicles on these lines")
        return

    eta = tp.live_arrival(
        table,
        index,
        option,
        delays,
        stops,
        walk_end_min=it.end_walk.minutes,
        walk_change_min=[w.minutes for w in it.change_walks],
    )
    # The scheduled arrival includes the street walks, like the live one.
    eta = dataclasses.replace(eta, scheduled_arrive_min=it.arrive_min)
    _headline(eta, it)
    _leg_table(table, stops, option, eta)
    for leg_eta in eta.legs:
        if leg_eta.missed:
            st.warning(
                "On the live times you'd miss the change, so the second ride shown is the "
                "next vehicle on that line.",
                icon=":material/warning:",
            )
            break

    live_rows = []
    for i, (leg, buses) in enumerate(zip(option.legs, per_leg, strict=False)):
        for b in buses.itertuples():
            live_rows.append(
                {
                    "leg": i,
                    "line": _line(table, leg.route),
                    "lat": b.lat,
                    "lon": b.lon,
                    "delay_min": b.delay_min,
                    "mine": b.trip == leg.trip,
                    **{
                        c: getattr(b, c, None)
                        for c in (
                            "vehicle_plate", "vehicle_year", "vehicle_country",
                            "vehicle_flag", "vehicle_propulsion", "vehicle_seats",
                            "vehicle_accessible", "vehicle_urban",
                        )
                    },
                }
            )
    live = pd.DataFrame(
        live_rows,
        columns=[
            "leg", "line", "lat", "lon", "delay_min", "mine",
            "vehicle_plate", "vehicle_year", "vehicle_country", "vehicle_flag",
            "vehicle_propulsion", "vehicle_seats", "vehicle_accessible", "vehicle_urban",
        ],
    )
    _map(table, stops, it, origin, destination, live=live)
    freshness = f"Updated {now:%H:%M:%S}"
    if lookbacks:
        freshness += f" · last {max(lookbacks)} min"
        if max(lookbacks) > 10:
            freshness += " (widened automatically)"
    # Per-leg ages: the stalest leg (largest newest-report age) decides, so
    # one fresh leg cannot hide another leg resting on old positions.
    if newest_ages and max(newest_ages) > LIVE_STALE_NEWEST_MIN * 60:
        freshness += (
            f" · on the stalest leg the newest report is "
            f"{humanize_age(max(newest_ages))}, so delays there rest on the "
            "last known positions"
        )
    elif newest_ages:
        freshness += (
            f" · newest report per leg up to {humanize_age(max(newest_ages))}"
        )
    st.caption(
        f"{freshness}. {PROTOTYPE_NOTE} Vehicles report about once a minute, so a "
        "delay can be a minute or two old. Early vehicles are counted as on time."
    )


def _headline(eta: tp.LiveArrival, it: tp.Itinerary) -> None:
    """Scheduled and live-adjusted arrival at B, side by side."""
    delta = round(eta.delta_min)
    c1, c2, c3 = st.columns(3)
    c1.metric("Scheduled arrival at B", tp.clock(eta.scheduled_arrive_min), border=True)
    c2.metric(
        "Live-adjusted arrival at B",
        tp.clock(eta.arrive_min),
        delta=f"{delta:+d} min" if delta else "on time",
        delta_color="inverse" if delta else "off",
        border=True,
        help="Scheduled arrival plus the delay of the live vehicles on your lines. Prototype estimate.",
    )
    c3.metric(
        "Door to door (live)",
        f"{round(eta.arrive_min - it.leave_min)} min",
        border=True,
        help=f"From leaving A, walking ({it.walk_min} min) included. "
        f"Confidence in the plain timetable: {_badge(it.confidence)}.",
    )


def _leg_table(table, stops: pd.DataFrame, option: tp.Option, eta: tp.LiveArrival) -> None:
    section("What the estimate rests on", "One row per ride; the delay is added to the timetable.")
    rows = []
    for leg, live in zip(option.legs, eta.legs, strict=False):
        rows.append(
            {
                "Line": _line(table, leg.route),
                "Scheduled": f"{tp.clock(leg.board_min)} → {tp.clock(leg.alight_min)}",
                "Live-adjusted": f"{tp.clock(live.board_min)} → {tp.clock(live.alight_min)}",
                "Delay applied": f"{live.delay_min:.0f} min",
                "Based on": live.basis.replace("this bus", "this vehicle").replace(
                    "buses on this line", "vehicles on this line"
                )
                + (" · next vehicle, change missed" if live.missed else ""),
            }
        )
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
    if all(leg.basis == "timetable only" for leg in eta.legs):
        st.info(
            "No vehicle on these lines is reporting right now, so the live arrival equals the "
            "scheduled one. This is normal for trips well ahead, or for lines that run rarely.",
            icon=":material/sensors_off:",
        )
