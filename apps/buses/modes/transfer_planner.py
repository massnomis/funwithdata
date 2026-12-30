"""
Transfer: two or three lines on one map, with their vehicles right now and you.

Pick the lines in the order you ride them. The page draws each route in its
own colour, the live vehicles going your way (numbered with their line), your
location, and where each line meets the next. For every change it finds, by
the timetable, the next vehicle that gets you there and the one you'd catch after,
and says how far away the live vehicles are from your stops.

The line numbers are synced to the URL (?leg1=480&leg2=300), so a transfer has
a link. The map and the boards refresh every 15 seconds; the pickers don't.
"""

from __future__ import annotations

from urllib.parse import urlencode

import numpy as np
import pandas as pd
import pydeck as pdk
import streamlit as st
import trip_planner as tp
from api_client import StrideAPIError
from config import (
    INK,
    INK_2,
    LEG_COLORS,
    LIVE_REFRESH_EVERY,
    LIVE_STALE_NEWEST_MIN,
    SURFACE,
    hex_to_rgb,
)
from data_processor import (
    bilingual_text,
    distance_km,
    esc,
    format_distance,
    humanize_age,
    iso,
    latest_per_vehicle,
    line_directions,
    nearby_departures_board,
    vehicle_info_lines,
)
from transfer import chain_connection, meeting_points, visits_frame, walk_minutes
from ui_components import (
    current_lang,
    english_names,
    example_line_number,
    example_transfer_pair,
    fetch_line_pings_adaptive,
    fetch_nearby_arrivals,
    fetch_route_shape,
    fetch_trip_schedules,
    get_routes,
    israel_now,
    israel_today,
    legend,
    location_control,
    map_deck,
    my_location,
    page_intro,
    report_api_error,
    section,
    street_shapes,
    tooltip_html,
    vehicle_prefs,
    you_are_here_layers,
)

from modes.route_explorer import (
    _choice_label,
    _fit_view,
    _line_groups,
    _pick_direction,
    _vehicle,
)

MAX_LEGS = len(LEG_COLORS)  # three: see LEG_COLORS in config.py
LEGS_KEY = "tx_legs"
BOARD_PREFIX = "tx_board_"
MAP_KEY = "tx_map"
MAP_HEIGHT = 560
WINDOW_MIN = 180  # how far ahead the timetable is read for connections
CONTEXT_STOPS = 8  # stops shown before your boarding stop when fitting the map
_SHARE_HOSTS = {"bus.ziondata.link", "localhost:8720", "127.0.0.1:8720"}


def render() -> None:
    page_intro(
        "Transfer",
        "Pick the lines you're riding, in order. See their routes, their vehicles right now and "
        "where you are on one map, where to change, and the next connection.",
    )
    routes = get_routes()
    if routes.empty:
        st.warning("Today's schedule hasn't loaded yet. Try again in a minute.", icon="⏳")
        return

    here = my_location()

    n = _leg_count()
    cols = st.columns(n, gap="medium")
    legs: list[dict] = []
    gaps = 0
    for i in range(n):
        with cols[i].container(border=True):
            leg = _pick_leg(i, routes, here, legs[-1] if legs else None)
        if leg is not None:
            legs.append(leg)
        elif str(st.session_state.get(f"leg{i + 1}") or "").strip():
            gaps += 1  # typed, but can't be shown
    _leg_buttons(n)

    if not legs:
        st.info(
            "Type a line number in each box, in the order you ride them. You can also open a "
            "shared link with your lines already filled in — and, if you share your location, "
            "where you are.",
            icon=":material/directions_bus:",
        )
        with st.expander("Share this transfer", expanded=False):
            pair = example_transfer_pair()
            if pair:
                a, b, stop = pair
                st.caption(
                    "A shared link opens this page with your lines already filled in. For "
                    f"example, {a} and {b} both run today and call at {stop}:"
                )
                st.code(
                    f"https://bus.ziondata.link/transfer?leg1={a}&leg2={b}",
                    language=None,
                )
            else:
                st.caption(
                    "A shared link opens this page with your lines already filled in. Add "
                    "?leg1=…&leg2=… to this page's address."
                )
        return

    if gaps:
        st.warning(
            "One of the lines you typed can't be shown (see its box), so no connection is "
            "planned. Pick another line with that number, or change the number.",
            icon=":material/warning:",
        )
    with st.container(key="tx_boarding"):
        c_board, c_loc = st.columns([1.8, 1], vertical_alignment="bottom")
        with c_loc:
            here = location_control("geo_transfer", on_first_fix=_reset_boarding) or here
        with c_board:
            _boarding_stop(legs[0], here)
    _share_transfer(legs)
    planned = not gaps and len(legs) >= 2 and _change_points(legs)
    _transfer_live(legs, here, planned)


# ---------------------------------------------------------------------------
# Picking the lines
# ---------------------------------------------------------------------------


def _leg_count() -> int:
    if LEGS_KEY not in st.session_state:
        filled = sum(1 for i in range(MAX_LEGS) if st.query_params.get(f"leg{i + 1}"))
        st.session_state[LEGS_KEY] = max(2, filled)
    return int(st.session_state[LEGS_KEY])


def _leg_buttons(n: int) -> None:
    c_add, c_drop, _ = st.columns([1, 1, 3])
    if n < MAX_LEGS:
        c_add.button(
            "Add a third line",
            icon=":material/add:",
            on_click=_set_legs,
            args=(n + 1,),
            width="stretch",
        )
    if n > 2:
        c_drop.button(
            "Remove the last line",
            icon=":material/remove:",
            on_click=_drop_leg,
            args=(n,),
            width="stretch",
        )


def _set_legs(n: int) -> None:
    st.session_state[LEGS_KEY] = n


def _drop_leg(n: int) -> None:
    st.session_state[f"leg{n}"] = ""
    st.query_params.pop(f"leg{n}", None)
    st.session_state[LEGS_KEY] = n - 1


def _sync_leg_query_param(i: int) -> None:
    """Keep query params in sync with leg widget values so links stay shareable,
    without using bind="query-params" (which blocks st.switch_page)."""
    key = f"leg{i + 1}"
    val = st.session_state.get(key, "").strip()
    if val:
        st.query_params[key] = val
    else:
        st.query_params.pop(key, None)


def _reset_boarding() -> None:
    """When a location first arrives, let the boarding stop and the line choices jump
    to the ones nearest you."""
    for key in [k for k in st.session_state if str(k).startswith((BOARD_PREFIX, "tx_pick"))]:
        del st.session_state[key]


def _pick_leg(
    i: int, routes: pd.DataFrame, here: dict | None, prev: dict | None = None
) -> dict | None:
    """Line number, which of the lines with that number, and which way. None until set.

    When several lines share the number, the first line is ranked by distance from you;
    each later one by how close it comes to the line before it, so a link like
    ?leg1=5&leg2=18 opens the 18 that meets your 5, not the first town alphabetically."""
    color = LEG_COLORS[i]
    ordinal = ("First", "Then", "Then")[i]
    heading = (
        f"<span style='display:inline-block;width:14px;height:4px;border-radius:2px;"
        f"background:{color};vertical-align:middle;margin-right:6px'></span>"
        f"<b>{ordinal} line</b>"
    )
    key = f"leg{i + 1}"
    current = st.session_state.get(key)
    if current is None:
        current = st.query_params.get(key, "")
    current = str(current or "").strip()
    if current:
        summary = st.session_state.get(f"tx_sum_{i}") or f"Line {current} · change line"
        with st.expander(summary, expanded=False):
            return _pick_leg_fields(i, routes, here, prev, color, ordinal)
    st.markdown(heading, unsafe_allow_html=True)
    return _pick_leg_fields(i, routes, here, prev, color, ordinal)


def _pick_leg_fields(
    i: int,
    routes: pd.DataFrame,
    here: dict | None,
    prev: dict | None,
    color: str,
    ordinal: str,
) -> dict | None:
    query = st.text_input(
        f"Line number ({ordinal.lower()})",
        key=f"leg{i + 1}",
        value=st.query_params.get(f"leg{i + 1}", ""),
        placeholder=f"e.g. {example_line_number()}" if example_line_number() else "line number",
        max_chars=8,
        label_visibility="collapsed",
        on_change=lambda i=i: _sync_leg_query_param(i),
    ).strip()
    if not query:
        return None
    matches = routes[routes["route_short_name"].str.casefold() == query.casefold()]
    if matches.empty:
        st.caption(f"There's no line {esc(query)} in today's schedule.")
        return None

    if prev is None:
        groups = _line_groups(matches, here)
        labels = groups.apply(_choice_label, axis=1).tolist() if len(groups) > 1 else []
    else:
        groups = _rank_by_previous(_line_groups(matches, None), prev)
        labels = [
            f"{r['kind']} · {iso(r['area'])} · {iso(r['operator'])}"
            + (
                f" · passes {format_distance(r['meet_km'])} from line {prev['num']}"
                if pd.notna(r["meet_km"])
                else ""
            )
            for _, r in groups.iterrows()
        ]
    keys = groups["key"].tolist()
    if len(keys) == 1:
        chosen = keys[0]
    else:
        # Two lines can share kind, town and company: tell them apart by where they run.
        labels = [
            f"{label} · {iso(r['end_a'])} – {iso(r['end_b'])}" if labels.count(label) > 1 else label
            for label, (_, r) in zip(labels, groups.iterrows(), strict=True)
        ]
        labels = dict(zip(keys, labels, strict=True))
        pick_key = f"tx_pick{i}_{query.casefold()}"
        _default_pick(st.session_state, pick_key, keys, prev)
        chosen = st.selectbox(
            f"{len(keys)} lines are numbered {query}. Which one?",
            keys,
            format_func=labels.get,
            key=pick_key,
        )
    info = groups.loc[groups["key"] == chosen].iloc[0]
    ordered = (
        matches[matches["route_mkt"].astype(str) == chosen]
        .sort_values(["route_direction", "route_alternative", "id"])
        .reset_index(drop=True)
    )

    if info["kind"] == "Train":
        variants = ordered.drop_duplicates(["origin_stop", "dest_stop"]).reset_index(drop=True)
        labels = [f"To {iso(r.to_label)}, from {iso(r.origin_stop)}" for r in variants.itertuples()]
        idx = st.selectbox(
            "Direction",
            range(len(variants)),
            format_func=lambda k: labels[k],
            key=f"tx{i}_train_{chosen}",
        )
        variant = variants.iloc[idx]
        own = {int(variant["line_ref"])}
    else:
        directions = line_directions(ordered)
        if not directions:
            st.caption("No routes for this line today.")
            return None
        shown, variant = _pick_direction(directions, f"tx{i}_{chosen}")
        own = set(directions[shown]["line_refs"])

    try:
        shape = fetch_route_shape(int(variant["id"]))
    except StrideAPIError as e:
        report_api_error(e, where=f"line {query}")
        return None
    if not shape or len(shape.stops) < 2:
        st.caption("No stop list for this route today.")
        return None
    shapes = street_shapes()
    street = shapes.path(variant["line_ref"]) if shapes is not None else None
    geometry = "gtfs_shape" if street else "missing"
    path = street or shape.path  # missing: stop-order schematic only
    operator = iso(variant.get("operator") or "")
    destination = iso(variant.get("to_label") or "")
    summary = f"Line {query} · {operator} · to {destination}"
    if st.session_state.get(f"tx_sum_{i}") != summary:
        st.session_state[f"tx_sum_{i}"] = summary
        st.rerun()
    return {
        "i": i,
        "num": query,
        "color": color,
        "kind": info["kind"],
        "noun": _vehicle(info["kind"]),
        "operator": str(variant.get("operator") or ""),
        "to": str(variant.get("to_label") or ""),
        "variant": variant,
        "route_id": int(variant["id"]),
        "own_refs": own,
        "all_refs": tuple(int(x) for x in ordered["line_ref"].dropna().unique())[:40],
        "stops": shape.stops,
        "path": path,
        "geometry": geometry,
        "board": 0,  # index into stops; set below
        "alight": None,
        "change": None,  # the meeting point with the next leg
    }


def _default_pick(state, pick_key: str, keys: list, prev: dict | None) -> None:
    """Start the "which one?" box on keys[0], the best match.

    A later line is ranked by the line before it, so when that line changes (another
    town's 5, the other direction) the box starts again from the one that meets it best
    instead of keeping a choice made for the old one."""
    anchor = None if prev is None else prev.get("route_id")
    anchor_key = f"{pick_key}_for"
    if state.get(pick_key) not in keys or (prev is not None and state.get(anchor_key) != anchor):
        state[pick_key] = keys[0]
    state[anchor_key] = anchor


def _change_key(n: int, a: dict, b: dict) -> str:
    """Widget key for the change-point choice. The boarding stop is part of it: a new
    boarding stop gives a new list of change points, so the choice starts again from the
    shortest walk."""
    return f"tx_change_{n}_{a['route_id']}_{b['route_id']}_{a['board']}"


def _rank_by_previous(groups: pd.DataFrame, prev: dict) -> pd.DataFrame:
    """Lines sharing a number, closest to the previous leg's route first (`meet_km`)."""
    pts = prev["stops"]
    p_lat = np.array([s["coordinates"][1] for s in pts])[:, None]
    p_lon = np.array([s["coordinates"][0] for s in pts])[:, None]
    meet = []
    for r in groups.itertuples():
        path = r.path if isinstance(r.path, list) and len(r.path) >= 2 else None
        if path is None:
            path = [[r.o_lon, r.o_lat], [r.d_lon, r.d_lat]]
        path = [p for p in path if pd.notna(p[0]) and pd.notna(p[1])]
        if not path:
            meet.append(np.nan)
            continue
        step = max(1, len(path) // 300)  # a few hundred points is plenty for "how close"
        arr = np.array(path[::step], dtype=float)
        d = distance_km(p_lat, p_lon, arr[None, :, 1], arr[None, :, 0])
        meet.append(float(np.nanmin(d)))
    return (
        groups.assign(meet_km=meet)
        .sort_values(["meet_km", "area", "operator"], na_position="last")
        .reset_index(drop=True)
    )


# ---------------------------------------------------------------------------
# Where you get on, and where you change
# ---------------------------------------------------------------------------


def _stop_label(s: dict) -> str:
    place = bilingual_text(s["name"], s.get("name_he"))
    if s.get("city"):
        place += f", {bilingual_text(s['city'], s.get('city_he'))}"
    return f"{s['seq']}. {place}"


def _boarding_stop(leg: dict, here: dict | None) -> None:
    """Where you get on the first line: nearest to you once your location is on."""
    stops = leg["stops"]
    choices = list(range(len(stops) - 1))  # not the last stop
    key = f"{BOARD_PREFIX}{leg['route_id']}"
    near_km = None
    if here:
        d = distance_km(
            float(here["lat"]),
            float(here["lon"]),
            [s["coordinates"][1] for s in stops[:-1]],
            [s["coordinates"][0] for s in stops[:-1]],
        )
        nearest = int(d.argmin())
        near_km = float(d[nearest])
    else:
        nearest = 0
    if st.session_state.get(key) not in choices:
        st.session_state[key] = nearest
    hint = (
        f"Nearest to you: {_stop_label(stops[nearest])}, {format_distance(near_km)} away."
        if near_km is not None
        else "Share your location to start from the stop nearest you."
    )
    leg["board"] = st.selectbox(
        "Boarding stop",
        choices,
        format_func=lambda k: _stop_label(stops[k]),
        key=key,
        filter_mode="fuzzy",
        help=f"Type to search this line's stops, in English or Hebrew. "
        f"The stop where you get on the first line. {hint}",
    )


def _share_transfer(legs: list[dict]) -> None:
    """A copyable link that reopens these lines in the same order."""
    params = {}
    for i, leg in enumerate(legs):
        value = str(st.session_state.get(f"leg{i + 1}") or leg.get("num") or "").strip()
        if value:
            params[f"leg{i + 1}"] = value
    if len(params) < 2:
        return
    host = "bus.ziondata.link"
    try:
        seen = st.context.headers.get("Host", "")
    except Exception:  # no request context (tests, some runtimes)
        seen = ""
    if seen in _SHARE_HOSTS:
        host = seen
    with st.expander("Share this transfer", expanded=False):
        st.caption("This link reopens the transfer page with the same lines in the same order.")
        st.code(f"https://{host}/transfer?{urlencode(params)}", language=None)


def _change_points(legs: list[dict]) -> bool:
    """For each pair of lines in a row, where to change. False when one pair never meets."""
    section(
        "Where to change",
        f"Stops where the two lines come within {format_distance(0.35)} of each other. "
        "The shortest walk is picked to start with.",
    )
    cols = st.columns(len(legs) - 1)
    for n in range(len(legs) - 1):
        a, b = legs[n], legs[n + 1]
        points = meeting_points(a["stops"], b["stops"], after_a=a["board"])
        with cols[n]:
            if not points:
                st.warning(
                    f"Line {esc(a['num'])} doesn't pass within {format_distance(0.35)} of line "
                    f"{esc(b['num'])} after where you get on. Try the other direction, or the "
                    "other line with that number.",
                    icon=":material/route:",
                )
                return False

            def label(k: int, points=points) -> str:
                p = points[k]
                if p["same_stop"]:
                    return f"{_stop_label(p['a_stop'])} (same stop)"
                return (
                    f"Off at {_stop_label(p['a_stop'])}, walk {format_distance(p['km'])} to "
                    f"{iso(p['b_stop']['name'])}"
                )

            shortest = min(range(len(points)), key=lambda k: points[k]["km"])
            idx = st.radio(
                f"Change from line {a['num']} to line {b['num']}",
                range(len(points)),
                index=shortest,  # listed in route order, the shortest walk picked
                format_func=label,
                key=_change_key(n, a, b),
            )
        p = points[idx]
        a["alight"] = p["a_index"]
        a["change"] = p
        b["board"] = p["b_index"]
    return True


# ---------------------------------------------------------------------------
# The live part: boards, the plan and the map (refreshes on its own)
# ---------------------------------------------------------------------------


@st.fragment(run_every=LIVE_REFRESH_EVERY)
def _transfer_live(legs: list[dict], here: dict | None, planned: bool) -> None:
    now = israel_now()
    day = str(legs[0]["variant"].get("date") or israel_today())[:10]
    stop_ids = {
        int(leg["stops"][k]["stop_id"])
        for leg in legs
        for k in (leg["board"], leg["alight"])
        if k is not None and leg["stops"][k].get("stop_id") is not None
    }
    refs = tuple(sorted({r for leg in legs for r in leg["all_refs"]}))[:60]
    try:
        pings, lookback, newest_age_s = fetch_line_pings_adaptive(refs, 10)
        rows = fetch_nearby_arrivals(
            tuple(sorted(stop_ids)), day, now.floor("min") - pd.Timedelta(minutes=2), WINDOW_MIN
        )
    except StrideAPIError as e:
        report_api_error(e, where="the vehicles on these lines")
        return
    live = latest_per_vehicle(pings)

    if planned:
        _plan(legs, rows, now, here)
    # Until the lines meet, only the first line's stop is known.
    _boards(legs if planned else legs[:1], rows, pings, now, here)
    _map(legs, live, here)
    freshness = f"Updated {now:%H:%M:%S} · last {lookback} min"
    if lookback > 10:
        freshness += " (widened automatically)"
    if newest_age_s is not None and newest_age_s > LIVE_STALE_NEWEST_MIN * 60:
        freshness += (
            f" · newest report on these lines is {humanize_age(newest_age_s)}, so "
            "these are the last known positions"
        )
    elif newest_age_s is not None:
        freshness += f" · newest report on these lines {humanize_age(newest_age_s)}"
    st.caption(
        freshness + ". Changes assume 5 km/h walking on real streets; the distance is a "
        "little longer than a straight line."
    )


def _plan(legs: list[dict], rows: list[dict], now: pd.Timestamp, here: dict | None) -> None:
    """The next trip through every leg, by the timetable."""
    plan_legs = []
    for leg in legs:
        board = leg["stops"][leg["board"]]
        alight = leg["stops"][leg["alight"]] if leg["alight"] is not None else None
        if board.get("stop_id") is None or (alight is not None and alight.get("stop_id") is None):
            st.info("This route's stops have no ids today, so connections can't be timed.")
            return
        plan_legs.append(
            {
                "route_id": leg["route_id"],
                "board_stop_id": int(board["stop_id"]),
                "alight_stop_id": int(alight["stop_id"]) if alight else None,
                "walk_min": walk_minutes(leg["change"]["km"]) if leg["change"] else 0,
            }
        )
    start = now - pd.Timedelta(minutes=1)
    if here:
        first = legs[0]["stops"][legs[0]["board"]]
        km = float(
            distance_km(
                float(here["lat"]),
                float(here["lon"]),
                first["coordinates"][1],
                first["coordinates"][0],
            )
        )
        if km <= 3:  # within walking range: you can't catch a bus before you reach the stop
            start = now + pd.Timedelta(minutes=walk_minutes(km))
    trip = chain_connection(visits_frame(rows), plan_legs, start.tz_convert("UTC"))

    section("Next connection", "By today's timetable. Live vehicles can run early or late.")
    if not trip:
        st.info(
            f"No line {esc(legs[0]['num'])} stops at {_stop_label(legs[0]['stops'][legs[0]['board']])} "
            f"in the next {WINDOW_MIN // 60} hours.",
            icon=":material/schedule:",
        )
        return
    lines = []
    for n, (leg, t) in enumerate(zip(legs, trip, strict=False)):
        board = leg["stops"][leg["board"]]
        b = t["board"].tz_convert(now.tz)
        step = f"Line **{esc(leg['num'])}** leaves {esc(_stop_label(board))} at **{b:%H:%M}**"
        if n > 0:
            step += f" ({t['change_min']} min to change)"
        if t["alight"] is not None:
            alight = leg["stops"][leg["alight"]]
            off = t["alight"].tz_convert(now.tz)
            step += f", gets to {esc(_stop_label(alight))} at **{off:%H:%M}**"
            ch = leg["change"]
            if ch and not ch["same_stop"]:
                step += f". Walk {format_distance(ch['km'])} to {esc(iso(ch['b_stop']['name']))}"
        lines.append(f"{n + 1}. {step}.")
    if len(trip) < len(legs):
        missing = legs[len(trip)]
        lines.append(
            f"{len(trip) + 1}. No line **{esc(missing['num'])}** leaves "
            f"{_stop_label(missing['stops'][missing['board']])} after that in the next "
            f"{WINDOW_MIN // 60} hours."
        )
    with st.container(border=True):
        st.markdown("\n".join(lines))


def _boards(
    legs: list[dict], rows: list[dict], pings: pd.DataFrame, now: pd.Timestamp, here: dict | None
) -> None:
    """For each line: the next ones at the stop where you get on it, live when we can see them."""
    section("Next at your stops", "Live distance when the vehicle is reporting, else by the timetable.")
    names = english_names()
    cols = st.columns(len(legs))
    for leg, col in zip(legs, cols, strict=False):
        stop = leg["stops"][leg["board"]]
        mine = [
            r
            for r in rows
            if str(r.get("gtfs_ride__gtfs_route_id")) == str(leg["route_id"])
            and str(r.get("gtfs_stop_id")) == str(stop.get("stop_id"))
        ]
        at = (
            (float(here["lat"]), float(here["lon"]))
            if here and leg["i"] == 0
            else (stop["coordinates"][1], stop["coordinates"][0])
        )
        board = (
            nearby_departures_board(
                mine,
                at,
                now,
                pings,
                names=names,
                schedules=fetch_trip_schedules(mine, pings),
                lang=current_lang(),
            )
            if mine
            else pd.DataFrame()
        )
        head = (
            f"<span style='color:{leg['color']}' aria-hidden='true'>●</span> **Line {esc(leg['num'])}** to "
            f"{esc(iso(leg['to']))}  \n<span style='color:{INK_2}'>at {esc(_stop_label(stop))}</span>"
        )
        with col.container(border=True):
            if board.empty:
                st.markdown(
                    head + f"  \nNo {leg['noun']} due there in the next {WINDOW_MIN // 60} hours.",
                    unsafe_allow_html=True,
                )
                continue
            b = board.iloc[0]
            nxt = "due **now**" if b["next"] == "now" else f"next in **{esc(b['next'])}**"
            live = (
                f" · live: {esc(b['live'][0].lower() + b['live'][1:])}"
                if b["live"]
                else " · scheduled"
            )
            if b["expected"]:
                eta = "now" if b["expected"] == "now" else f"in {b['expected']}"
                live += f" · expected **{esc(eta)}**"
            later = f"  \nThen {esc(b['later'])}" if b["later"] else ""
            vehicle = b.get("vehicle") if vehicle_prefs()["details"] else ""
            vehicle_text = f"  \n{esc(vehicle)}" if vehicle else ""
            st.markdown(head + f"  \n{nxt}{live}{later}{vehicle_text}", unsafe_allow_html=True)


def _map(legs: list[dict], live: pd.DataFrame, here: dict | None) -> None:
    now_utc = pd.Timestamp.now(tz="UTC")
    items = [
        (f"Line {leg['num']} to {iso(leg['to'])}"
         + (" (GTFS street shape)" if leg.get("geometry") == "gtfs_shape"
            else " (geometry missing: dashed schematic)"),
         leg["color"], "line")
        for leg in legs
    ]
    items.append(("Vehicles going your way, with their line", INK, "dot"))
    if any(leg["change"] for leg in legs):
        items.append(("Where you get on and change", INK, "ring"))
    if here:
        items.append(("You", INK, "ring"))
    legend("", items)

    layers: list[pdk.Layer] = []
    stops_data, key_stops, buses, fit = [], [], [], []
    for leg in legs:
        rgb = hex_to_rgb(leg["color"])
        gtfs = leg.get("geometry") == "gtfs_shape"
        layers.append(
            pdk.Layer(
                "PathLayer",
                id=f"route_{leg['i']}",
                data=[{"path": leg["path"]}] if gtfs else [],
                get_path="path",
                get_color=rgb + [230],
                width_min_pixels=4,
                cap_rounded=True,
                joint_rounded=True,
            )
        )
        layers.append(
            pdk.Layer(
                "PathLayer",
                id=f"route_{leg['i']}_schematic",
                data=(
                    []
                    if gtfs
                    else [{"path": d}
                          for d in tp.dashed(leg["path"], dash_m=70.0, gap_m=50.0)]
                ),
                get_path="path",
                get_color=rgb + [170],
                width_min_pixels=3,
                cap_rounded=True,
            )
        )
        total = len(leg["stops"])
        for k, s in enumerate(leg["stops"]):
            row = {
                "coordinates": s["coordinates"],
                "color": rgb,
                "title_html": bilingual_text(s["name"], s.get("name_he"))
                + (f", {bilingual_text(s['city'])}" if s.get("city") else ""),
                "to_html": f"Line {leg['num']} · stop {s['seq']:,} of {total:,}",
                "info": "",
            }
            if k == leg["board"]:
                key_stops.append({**row, "info": f"Get on line {leg['num']} here"})
            elif k == leg["alight"]:
                key_stops.append({**row, "info": f"Get off line {leg['num']} here"})
            else:
                stops_data.append(row)

        # Fit the map to the stretch that matters: a few stops before you get on,
        # to where you get off (or a few stops on, for the last line).
        lo = max(0, leg["board"] - CONTEXT_STOPS)
        hi = (
            min(total - 1, leg["alight"] + 2)
            if leg["alight"] is not None
            else min(total - 1, leg["board"] + CONTEXT_STOPS)
        )
        fit += [s["coordinates"] for s in leg["stops"][lo : hi + 1]]

        mine = live[live["line_ref"].isin(leg["own_refs"])] if not live.empty else live
        prefs = vehicle_prefs()
        for r in mine.itertuples():
            age = (now_utc - r.recorded_at_time).total_seconds()
            buses.append(
                {
                    "lon": float(r.lon),
                    "lat": float(r.lat),
                    "color": rgb,
                    "label": leg["num"],
                    "title_html": f"Line {leg['num']} to {bilingual_text(leg['to'])}",
                    "to_html": f"{max(0, round(r.velocity))} km/h" if pd.notna(r.velocity) else "",
                    "info": "\n".join(
                        [
                            f"Reported {int(age // 60)} min {int(age % 60)} s ago",
                            *vehicle_info_lines(
                                r._asdict(),
                                show=prefs["details"],
                                accessible_only=prefs["accessible_only"],
                                electric_only=prefs["electric_only"],
                                lang=current_lang(),
                            ),
                        ]
                    ),
                }
            )
    if here:
        first = legs[0]["stops"][legs[0]["board"]]["coordinates"]
        if distance_km(float(here["lat"]), float(here["lon"]), first[1], first[0]) <= 3:
            fit.append([float(here["lon"]), float(here["lat"])])
            layers.append(
                pdk.Layer(
                    "PathLayer",
                    id="walk_to_stop",
                    data=[{"path": [[float(here["lon"]), float(here["lat"])], first]}],
                    get_path="path",
                    get_color=hex_to_rgb(INK, 150),
                    width_min_pixels=1.5,
                )
            )
    for leg in legs:
        ch = leg["change"]
        if ch and not ch["same_stop"]:
            layers.append(
                pdk.Layer(
                    "PathLayer",
                    id=f"walk_{leg['i']}",
                    data=[{"path": [ch["a_stop"]["coordinates"], ch["b_stop"]["coordinates"]]}],
                    get_path="path",
                    get_color=hex_to_rgb(INK, 200),
                    width_min_pixels=2,
                )
            )

    lat, lon, zoom = _fit_view(fit or [p for leg in legs for p in leg["path"]], height=MAP_HEIGHT)
    # Re-mount the map when the legs or the chosen stretch change, so the new fit
    # is applied; live-only refreshes keep the key and the visitor's pan/zoom.
    view_key = MAP_KEY + "_" + "_".join(
        f"{leg['route_id']}:{leg['board']}:{leg['alight']}" for leg in legs
    )
    layers += [
        pdk.Layer(
            "ScatterplotLayer",
            id="stops",
            data=stops_data,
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
            id="buses",
            data=buses,
            get_position="[lon, lat]",
            get_fill_color="color",
            get_line_color=hex_to_rgb(SURFACE),
            stroked=True,
            get_radius=80,
            radius_min_pixels=8,
            radius_max_pixels=12,
            line_width_min_pixels=2,
            pickable=True,
        ),
        # The line number on each bus, so colour isn't the only way to tell them apart.
        pdk.Layer(
            "TextLayer",
            id="bus_labels",
            data=buses,
            get_position="[lon, lat]",
            get_text="label",
            get_color=hex_to_rgb(INK),
            get_size=12,
            get_pixel_offset=[0, -16],
            character_set='"auto"',  # a JS expression: the string "auto", as in live_traffic.py
            outline_width=3,
            outline_color=hex_to_rgb(SURFACE),
            font_settings={"sdf": True},
        ),
        *you_are_here_layers(here),
    ]
    map_deck(
        layers,
        lat=lat,
        lon=lon,
        zoom=zoom,
        height=MAP_HEIGHT,
        key=view_key,
        tooltip=tooltip_html([("", "{to_html}"), ("", "{info}")], title="{title_html}"),
    )
    missing = [leg for leg in legs if leg.get("geometry") != "gtfs_shape"]
    if missing:
        st.caption(
            "Geometry missing for "
            + ", ".join(f"line {leg['num']}" for leg in missing)
            + ": dashed schematic through the stops in order, not the street. "
            "Solid lines follow GTFS street shapes."
        )
    if not buses:
        st.caption("None of these lines has a vehicle reporting on the way you picked right now.")
