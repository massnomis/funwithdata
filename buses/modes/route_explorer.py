"""
Lines: look up a line number and see where it goes, every stop, today's
departures and where its buses are right now.

Many numbers are used by several different lines (line 1 runs in dozens of
cities). The chooser says what kind of line each one is and where it runs,
on a list and a map, nearest first once the visitor shares their location.

The line number is synced to the URL (?line=480), so any line has a link.
"""

from __future__ import annotations

import math

import altair as alt
import pandas as pd
import pydeck as pdk
import streamlit as st
from api_client import StrideAPIError
from config import HIGHLIGHT, INK, INK_2, MUTED, SERIES_1, SURFACE, hex_to_rgb
from data_processor import (
    distance_km,
    format_distance,
    humanize_age,
    iso,
    latest_per_vehicle,
    nearby_departures_board,
    refine_line_distances,
    summarize_line_groups,
)
from ui_components import (
    column_chart,
    english_names,
    fetch_departures,
    fetch_line_pings,
    fetch_nearby_arrivals,
    fetch_route_shape,
    fetch_route_shapes,
    get_place_lookup,
    get_routes,
    israel_now,
    israel_today,
    legend,
    location_control,
    map_deck,
    newest_stops_day,
    page_intro,
    report_api_error,
    section,
    stat_tiles,
    street_shapes,
    tooltip_html,
    you_are_here_layers,
)

EXAMPLES = [
    ("480", "Tel Aviv – Jerusalem"),
    ("1", "city lines everywhere"),
    ("405", "Tel Aviv – Jerusalem"),
    ("18", "Jerusalem"),
    ("947", "Haifa – Jerusalem"),
]

PICK_KEY = "line_pick"
KIND_KEY = "line_kind"
CHOOSER_MAP_KEY = "line_chooser_map"
CHOOSER_MAP_HEIGHT = 430
ALL_KINDS = "All"
REFINE_NEAREST = 8  # lines whose distance from you is measured stop by stop


def render() -> None:
    page_intro(
        "Lines",
        "Look up any line: what kind it is, where it runs, every stop, today's "
        "departures, and where its buses are right now.",
    )

    routes = get_routes()
    if routes.empty:
        st.warning("Today's schedule hasn't loaded yet. Try again in a minute.", icon="⏳")
        return

    c_q, _, c_loc = st.columns([1.2, 1.6, 1.3], vertical_alignment="bottom")
    query = c_q.text_input(
        "Line number", key="line", bind="query-params", placeholder="e.g. 480", max_chars=8
    ).strip()
    with c_loc:
        here = location_control("geo_lines", on_first_fix=_nearest_first)

    if not query:
        st.markdown("Try one of these:")
        cols = st.columns(len(EXAMPLES))
        for col, (num, hint) in zip(cols, EXAMPLES, strict=False):
            col.button(f"Line {num}", help=hint, on_click=_set_line, args=(num,), width="stretch")
        return

    matches = routes[routes["route_short_name"].str.casefold() == query.casefold()]
    if matches.empty:
        st.info(f"There's no line {query} in today's schedule.", icon="🔎")
        return

    groups = _line_groups(matches, here)
    chosen = _choose_line(groups, query, here)
    info = groups.loc[groups["key"] == chosen].iloc[0]
    group = matches[matches["route_mkt"].astype(str) == chosen]
    variants = group.sort_values(["route_direction", "route_alternative", "id"]).reset_index(
        drop=True
    )
    variant = _pick_variant(variants)

    _render_line(variant, variants, info, here)


def _set_line(num: str) -> None:
    st.session_state["line"] = num


def _nearest_first() -> None:
    """When a location first arrives, let the chooser jump to the nearest line."""
    st.session_state.pop(PICK_KEY, None)


# ---------------------------------------------------------------------------
# Choosing which line / direction
# ---------------------------------------------------------------------------


def _line_groups(matches: pd.DataFrame, here: dict | None) -> pd.DataFrame:
    try:
        by_stop, by_city = get_place_lookup(newest_stops_day())
    except StrideAPIError:
        by_stop, by_city = {}, {}
    point = (float(here["lat"]), float(here["lon"])) if here else None
    shapes = street_shapes()
    groups = summarize_line_groups(matches, by_stop, by_city, point, shapes)
    if point is not None and len(groups) > 1 and not groups["away_exact"].all():
        # Lines without a street shape were estimated from their two ends;
        # measure the closest few of those to their nearest stop instead.
        todo = groups[~groups["away_exact"]].head(REFINE_NEAREST)
        ids = tuple(int(r) for r in todo["route_id"])
        groups = refine_line_distances(groups, fetch_route_shapes(ids), point)
    return groups


def _choice_label(row: pd.Series) -> str:
    label = f"{row['kind']} · {iso(row['area'])} · {iso(row['operator'])}"
    if pd.notna(row["away_km"]):
        label += " · " + _away_text(row)
    return label


def _away_text(row: pd.Series) -> str:
    """'350 m from you' when measured to the route, 'about 4 km from you' when estimated."""
    if row["away_exact"]:
        return f"{format_distance(row['away_km'])} from you"
    return f"about {format_distance(row['away_km'])} from you"


def _choose_line(groups: pd.DataFrame, query: str, here: dict | None) -> str:
    """List + map of every line that uses this number. Returns the chosen key."""
    if len(groups) == 1:
        return groups["key"].iloc[0]

    kinds = groups["kind"].value_counts()
    title = f"{len(groups)} different lines are numbered {query}"
    hint = "Nearest to you first. " if here else "Share your location to sort them by distance. "
    section(title, hint + "Pick one from the list, or click it on the map.")

    shown = groups
    if len(kinds) > 1:
        options = [ALL_KINDS, *kinds.index.tolist()]
        if st.session_state.get(KIND_KEY) not in options:
            st.session_state[KIND_KEY] = ALL_KINDS
        kind = st.pills(
            "Kind of line",
            options,
            key=KIND_KEY,
            format_func=lambda k: f"All ({len(groups)})" if k == ALL_KINDS else f"{k} ({kinds[k]})",
        )
        if kind and kind != ALL_KINDS:
            shown = groups[groups["kind"] == kind]
    keys = shown["key"].tolist()

    c_list, c_map = st.columns([1, 1.45], gap="medium")
    with c_list:
        _apply_chooser_click(set(keys))
        if st.session_state.get(PICK_KEY) not in keys:
            st.session_state[PICK_KEY] = keys[0]
        labels = dict(zip(groups["key"], groups.apply(_choice_label, axis=1), strict=False))
        chosen = st.selectbox(f"Which line {query}?", keys, format_func=labels.get, key=PICK_KEY)

        row = groups.loc[groups["key"] == chosen].iloc[0]
        facts = [
            f"**{row['kind']}** run by **{row['operator']}**",
            f"<span style='color:{INK_2}'>Runs between</span> <bdi>{row['end_a']}</bdi>",
            f"<span style='color:{INK_2}'>and</span> <bdi>{row['end_b']}</bdi>",
        ]
        extra = []
        if pd.notna(row["length_km"]) and row["length_km"] >= 1:
            extra.append(f"{format_distance(row['length_km'])} end to end as the crow flies")
        if pd.notna(row["away_km"]):
            extra.append(("passes " if row["away_exact"] else "") + _away_text(row))
        if extra:
            facts.append(f"<span style='color:{INK_2}'>{' · '.join(extra).capitalize()}</span>")
        st.markdown("<br>".join(facts), unsafe_allow_html=True)

    with c_map:
        legend(
            "",
            [("Your pick", HIGHLIGHT, "line"), (f"Other lines {query}", SERIES_1, "line")]
            + ([("You", INK, "ring")] if here else []),
        )
        _chooser_map(shown, chosen, here)
    return chosen


def _apply_chooser_click(allowed: set[str]) -> None:
    """A click on a line in the chooser map picks it (applied before the selectbox exists)."""
    state = st.session_state.get(CHOOSER_MAP_KEY)
    try:
        objects = state["selection"]["objects"] or {}
    except (KeyError, TypeError):
        objects = {}
    clicked = (objects.get("candidates") or []) + (objects.get("candidate_ends") or [])
    if not clicked:
        st.session_state["_chooser_click"] = None
        return
    key = str(clicked[0].get("key"))
    if st.session_state.get("_chooser_click") == key:
        return  # the same, already-applied click is still selected
    st.session_state["_chooser_click"] = key
    if key in allowed:
        st.session_state[PICK_KEY] = key


def _chooser_map(groups: pd.DataFrame, chosen: str, here: dict | None) -> None:
    placed = groups.dropna(subset=["o_lat", "o_lon"]).copy()
    placed["d_lat"] = placed["d_lat"].fillna(placed["o_lat"])
    placed["d_lon"] = placed["d_lon"].fillna(placed["o_lon"])
    if placed.empty:
        st.caption("No map positions for these lines.")
        return
    placed["is_pick"] = placed["key"] == chosen
    placed = placed.sort_values("is_pick")  # the pick is drawn last, on top
    away = placed.apply(lambda r: _away_text(r) if pd.notna(r["away_km"]) else "", axis=1)
    records = pd.DataFrame(
        {
            "key": placed["key"],
            # Along the streets when the feed has the line's shape, else end to end.
            "path": [
                p if isinstance(p, list) and len(p) >= 2 else [[a, b], [c, d]]
                for p, a, b, c, d in zip(
                    placed["path"],
                    placed["o_lon"],
                    placed["o_lat"],
                    placed["d_lon"],
                    placed["d_lat"],
                    strict=False,
                )
            ],
            "title": placed["kind"] + " · " + placed["operator"],
            "area": placed["area"],
            "away": away,
            "color": [
                hex_to_rgb(HIGHLIGHT, 255) if p else hex_to_rgb(SERIES_1, 200)
                for p in placed["is_pick"]
            ],
            "width": [6 if p else 3 for p in placed["is_pick"]],
        }
    )
    ends = (
        pd.concat(
            [
                records.assign(position=[p[0] for p in records["path"]]),
                records.assign(position=[p[-1] for p in records["path"]]),
            ]
        )
        .drop(columns="path")
        .to_dict("records")
    )

    every = [pt for p in records["path"] for pt in p]
    lons = [pt[0] for pt in every]
    lats = [pt[1] for pt in every]
    if here:
        lats.append(float(here["lat"]))
        lons.append(float(here["lon"]))
    lat, lon, zoom = _fit_view(
        [[x, y] for x, y in zip(lons, lats, strict=False)], width=700, height=CHOOSER_MAP_HEIGHT
    )

    layers = [
        pdk.Layer(
            "PathLayer",
            id="candidates",
            data=records.to_dict("records"),
            get_path="path",
            get_color="color",
            get_width="width",
            width_units='"pixels"',
            cap_rounded=True,
            pickable=True,
            auto_highlight=True,
            highlight_color=[255, 255, 255, 120],
        ),
        pdk.Layer(
            "ScatterplotLayer",
            id="candidate_ends",
            data=ends,
            get_position="position",
            get_fill_color="color",
            get_line_color=hex_to_rgb(SURFACE),
            stroked=True,
            get_radius=1,
            radius_min_pixels=5,
            radius_max_pixels=5,
            line_width_min_pixels=2,
            pickable=True,
        ),
        *you_are_here_layers(here),
    ]
    map_deck(
        layers,
        lat=lat,
        lon=lon,
        zoom=zoom,
        height=CHOOSER_MAP_HEIGHT,
        key=CHOOSER_MAP_KEY,
        on_select="rerun",
        tooltip=tooltip_html([("", "<bdi>{area}</bdi>"), ("", "{away}")], title="{title}"),
    )


def _pick_variant(variants: pd.DataFrame) -> pd.Series:
    if len(variants) == 1:
        return variants.iloc[0]
    dup_to = variants["to_label"].duplicated(keep=False)
    labels = []
    for row, dup in zip(variants.itertuples(), dup_to, strict=False):
        label = f"To {row.to_label}"
        if dup:
            label += f", from {row.origin_stop}"
        if label in labels:  # still ambiguous: number it
            label += f" ({labels.count(label) + 1})"
        labels.append(label)
    key = f"dir_{variants['route_mkt'].iloc[0]}"
    if len(variants) <= 3:
        idx = st.radio(
            "Direction",
            range(len(variants)),
            format_func=lambda i: labels[i],
            horizontal=True,
            key=key,
        )
    else:
        idx = st.selectbox(
            f"Direction ({len(variants)} variants)",
            range(len(variants)),
            format_func=lambda i: labels[i],
            key=key,
        )
    return variants.iloc[idx]


# ---------------------------------------------------------------------------
# The line itself
# ---------------------------------------------------------------------------


def _render_line(v: pd.Series, variants: pd.DataFrame, info: pd.Series, here: dict | None) -> None:
    try:
        shape = fetch_route_shape(int(v["id"]))
        first_stop = shape.stops[0].get("stop_id") if shape and shape.stops else None
        departures = fetch_departures(
            int(v["id"]), first_stop, str(v.get("date") or israel_today())[:10]
        )
        refs = tuple(int(x) for x in variants["line_ref"].dropna().unique())
        line_pings = fetch_line_pings(refs, 10)
    except StrideAPIError as e:
        report_api_error(e, where=f"line {v['route_short_name']}")
        return
    live = latest_per_vehicle(line_pings)

    st.markdown(
        f"<div style='font-size:1.6rem;font-weight:650;margin-top:.6rem'>Line {v['route_short_name']}"
        f" <span style='color:{INK_2};font-weight:400'>· {v['operator']} · {info['kind']}</span></div>"
        f"<div style='color:{INK_2};margin-bottom:.8rem'>From <bdi>{v['origin_stop']}"
        f"{', ' + v['origin_city'] if v['origin_city'] else ''}</bdi> to <bdi>{v['dest_stop']}"
        f"{', ' + v['dest_city'] if v['dest_city'] else ''}</bdi></div>",
        unsafe_allow_html=True,
    )

    now = israel_now()
    noun = _vehicle(info["kind"])
    this_way = live[live["line_ref"] == v["line_ref"]] if not live.empty else live
    other_way = live[live["line_ref"] != v["line_ref"]] if not live.empty else live
    trip_min = shape.stops[-1]["minutes"] if shape and shape.stops else None
    upcoming = departures[departures > now] if not departures.empty else departures

    stat_tiles(
        [
            (
                "Running now",
                f"{len(this_way)}",
                f"{noun.capitalize()}s on this direction that reported in the last 10 minutes.",
            ),
            ("Stops", f"{len(shape.stops)}" if shape else "–", None),
            ("Trips today", f"{len(departures)}", "Scheduled departures in today's timetable."),
            ("Trip time", f"{trip_min} min" if trip_min else "–", "Scheduled, first stop to last."),
            (
                "Next departure",
                f"{upcoming.iloc[0]:%H:%M}" if not upcoming.empty else "None today",
                "From the first stop, per the timetable.",
            ),
        ]
    )

    mine = _your_stop(shape, here)
    if mine is not None:
        _your_stop_callout(v, mine, line_pings, here, noun)

    # ---- Map ---------------------------------------------------------------
    items = [
        ("Route", SERIES_1, "line"),
        (f"{noun.capitalize()} heading to {iso(v['to_label'])}", HIGHLIGHT, "dot"),
    ]
    if not other_way.empty:
        items.append((f"{noun.capitalize()} going the other way", MUTED, "dot"))
    if here:
        items.append(("You", INK, "ring"))
    legend("", items)
    if shape and shape.is_drawable:
        _line_map(shape, v["line_ref"], this_way, other_way, here, mine)
    else:
        st.info("No stop list for this variant today.")

    # ---- Timetable ---------------------------------------------------------
    c_dep, c_stops = st.columns([1.15, 1], gap="large")
    with c_dep:
        section("Departures by hour", "Scheduled trips leaving the first stop, today.")
        if departures.empty:
            st.caption("No trips scheduled today.")
        else:
            per_hour = departures.dt.hour.value_counts().reindex(range(24), fill_value=0)
            df = pd.DataFrame({"hour": [f"{h:02d}" for h in range(24)], "trips": per_hour.values})
            column_chart(
                df,
                x="hour",
                y="trips",
                x_title="Hour of day",
                y_title="Trips",
                tooltip=[
                    alt.Tooltip("hour:O", title="Hour"),
                    alt.Tooltip("trips:Q", title="Trips"),
                ],
            )
            if not upcoming.empty:
                nxt = " · ".join(f"{t:%H:%M}" for t in upcoming.head(8))
                st.markdown(f"**Next departures:** {nxt}")
            with st.expander("Full timetable"):
                st.write(" · ".join(f"{t:%H:%M}" for t in departures))
    with c_stops:
        section("Stops", "In order, with scheduled minutes from the first stop.")
        if shape:
            stops = pd.DataFrame(shape.stops)[["seq", "name", "city", "minutes"]]
            if mine is not None:
                stops["you"] = [
                    "◉ nearest to you" if i == mine["index"] else "" for i in range(len(stops))
                ]
            st.dataframe(
                stops,
                hide_index=True,
                width="stretch",
                height=min(420, 36 * len(stops) + 40),
                column_config={
                    "seq": st.column_config.NumberColumn("#", width="small"),
                    "name": st.column_config.TextColumn("Stop", width="large"),
                    "city": st.column_config.TextColumn("City", width="small"),
                    "minutes": st.column_config.NumberColumn("Min", format="+%d", width="small"),
                    "you": st.column_config.TextColumn("", width="small"),
                },
            )


def _vehicle(kind: str) -> str:
    """What to call one vehicle of this kind of line."""
    if kind == "Light rail":
        return "tram"
    if kind in ("Train", "Metro", "Underground funicular"):
        return "train"
    if kind in ("Cable car",):
        return "cabin"
    if kind == "Shared taxi":
        return "taxi"
    if kind == "Ferry":
        return "ferry"
    return "bus"


# ---------------------------------------------------------------------------
# Where you are relative to the line
# ---------------------------------------------------------------------------

YOUR_STOP_MAX_KM = 3.0


def _your_stop(shape, here: dict | None) -> dict | None:
    """The stop on this route nearest the visitor: {index, stop, km}."""
    if not here or not shape or not shape.stops:
        return None
    lons = [s["coordinates"][0] for s in shape.stops]
    lats = [s["coordinates"][1] for s in shape.stops]
    dists = distance_km(float(here["lat"]), float(here["lon"]), lats, lons)
    i = int(dists.argmin())
    return {"index": i, "stop": shape.stops[i], "km": float(dists[i])}


def _your_stop_callout(
    v: pd.Series, mine: dict, line_pings: pd.DataFrame, here: dict, noun: str
) -> None:
    stop, km = mine["stop"], mine["km"]
    if km > YOUR_STOP_MAX_KM:
        place = stop["name"] + (", " + stop["city"] if stop["city"] else "")
        st.info(
            f"You're about {format_distance(km)} from this line. Its nearest stop to you is "
            f"{iso(place)}.",
            icon=":material/near_me:",
        )
        return
    where = f"**Your stop: {iso(stop['name'])}**, {format_distance(km)} from you"
    board = pd.DataFrame()
    if stop.get("stop_id") is not None:
        now = israel_now()
        day = str(v.get("date") or israel_today())[:10]
        try:
            rows = fetch_nearby_arrivals(
                (int(stop["stop_id"]),),
                day,
                now.floor("min") - pd.Timedelta(minutes=2),
                window_min=180,
            )
        except StrideAPIError:
            rows = []
        rows = [r for r in rows if str(r.get("gtfs_ride__gtfs_route_id")) == str(int(v["id"]))]
        board = nearby_departures_board(
            rows, (float(here["lat"]), float(here["lon"])), now, line_pings, names=english_names()
        )
    if board.empty:
        st.info(
            f"{where}. Nothing more on this direction stops there in the next 3 hours.",
            icon=":material/near_me:",
        )
        return
    b = board.iloc[0]
    nxt = f"a {noun} is due now" if b["next"] == "now" else f"next {noun} in {b['next']}"
    live = f" (live: {b['live'][0].lower() + b['live'][1:]})" if b["live"] else " (scheduled)"
    later = f", then {b['later']}" if b["later"] else ""
    st.info(f"{where}: {nxt}{live}{later}.", icon=":material/near_me:")


# ---------------------------------------------------------------------------
# The line map
# ---------------------------------------------------------------------------


def _fit_view(
    points: list[list[float]], width: int = 1100, height: int = 520
) -> tuple[float, float, float]:
    """Centre and zoom that fit [lon, lat] points in a width×height map (deck.gl 512-px tiles)."""
    lons = [p[0] for p in points]
    lats = [p[1] for p in points]
    lon_span = max(max(lons) - min(lons), 0.005)
    lat_span = max(max(lats) - min(lats), 0.005)
    zoom = (
        min(
            math.log2(width * 360 / (512 * lon_span)),
            math.log2(height * 360 / (512 * lat_span * 1.25)),
        )
        - 0.3
    )
    return (min(lats) + max(lats)) / 2, (min(lons) + max(lons)) / 2, max(6.6, min(15.0, zoom))


def _line_map(
    shape,
    line_ref,
    this_way: pd.DataFrame,
    other_way: pd.DataFrame,
    here: dict | None,
    mine: dict | None,
) -> None:
    near = here is not None and mine is not None and mine["km"] <= YOUR_STOP_MAX_KM
    shapes = street_shapes()
    route = (shapes.path(line_ref) if shapes is not None else None) or shape.path
    fit = list(route) + ([[float(here["lon"]), float(here["lat"])]] if near else [])
    lat, lon, zoom = _fit_view(fit)
    now_utc = pd.Timestamp.now(tz="UTC")

    def bus_records(df: pd.DataFrame, color: list[int]) -> list[dict]:
        if df.empty:
            return []
        age = (now_utc - df["recorded_at_time"]).dt.total_seconds()
        return pd.DataFrame(
            {
                "lon": df["lon"],
                "lat": df["lat"],
                "title": "Line " + df["route_short_name"] + " to " + df["to_label"],
                "detail": df["velocity"].fillna(0).round().astype(int).astype(str)
                + " km/h · "
                + [humanize_age(a) for a in age],
                "color": [color] * len(df),
            }
        ).to_dict("records")

    stops = [
        {
            "coordinates": s["coordinates"],
            "title": f"{s['seq']}. {s['name']}",
            "detail": (f"+{s['minutes']} min" if s["minutes"] is not None else ""),
        }
        for s in shape.stops
    ]
    buses = bus_records(other_way, hex_to_rgb(MUTED, 220)) + bus_records(
        this_way, hex_to_rgb(HIGHLIGHT, 245)
    )

    layers = [
        pdk.Layer(
            "PathLayer",
            id="route",
            data=[{"path": route}],
            get_path="path",
            get_color=hex_to_rgb(SERIES_1, 220),
            width_min_pixels=3,
            cap_rounded=True,
            joint_rounded=True,
        ),
    ]
    if near:
        # A thin line from you to your stop.
        layers.append(
            pdk.Layer(
                "PathLayer",
                id="walk",
                data=[
                    {
                        "path": [
                            [float(here["lon"]), float(here["lat"])],
                            mine["stop"]["coordinates"],
                        ]
                    }
                ],
                get_path="path",
                get_color=hex_to_rgb(INK, 150),
                width_min_pixels=1.5,
            )
        )
    layers += [
        pdk.Layer(
            "ScatterplotLayer",
            id="stops",
            data=stops,
            get_position="coordinates",
            get_fill_color=hex_to_rgb(SURFACE),
            get_line_color=hex_to_rgb(SERIES_1),
            stroked=True,
            get_radius=30,
            radius_min_pixels=3,
            radius_max_pixels=6,
            line_width_min_pixels=2,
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
            radius_min_pixels=6,
            radius_max_pixels=10,
            line_width_min_pixels=2,
            pickable=True,
        ),
        *you_are_here_layers(here),
    ]
    map_deck(
        layers,
        lat=lat,
        lon=lon,
        zoom=zoom,
        height=520,
        tooltip=tooltip_html([("", "<bdi>{detail}</bdi>")], title="<bdi>{title}</bdi>"),
    )
