"""
Lines: look up a line number and see where it goes, every stop, today's
departures and where its buses are right now.

The line number is synced to the URL (?line=480), so any line has a link.
"""
from __future__ import annotations

import math

import altair as alt
import pandas as pd
import pydeck as pdk
import streamlit as st

from api_client import StrideAPIError
from config import HIGHLIGHT, INK_2, MUTED, SERIES_1, SURFACE, hex_to_rgb
from data_processor import humanize_age, latest_per_vehicle
from ui_components import (
    column_chart,
    fetch_departures,
    fetch_line_pings,
    fetch_route_shape,
    get_routes,
    israel_now,
    legend,
    map_deck,
    page_intro,
    report_api_error,
    section,
    stat_tiles,
    tooltip_html,
)

EXAMPLES = [("480", "Tel Aviv – Jerusalem"), ("1", "city lines everywhere"),
            ("405", "Tel Aviv – Jerusalem"), ("18", "Jerusalem"), ("947", "Haifa – Jerusalem")]


def render() -> None:
    page_intro(
        "Lines",
        "Look up any bus line: where it goes, every stop, today's departures, "
        "and where its buses are right now.",
    )

    routes = get_routes()
    if routes.empty:
        st.warning("Today's schedule hasn't loaded yet. Try again in a minute.", icon="⏳")
        return

    c_q, c_pick = st.columns([1, 2.4], vertical_alignment="bottom")
    query = c_q.text_input("Line number", key="line", bind="query-params",
                           placeholder="e.g. 480", max_chars=8).strip()

    if not query:
        st.markdown("Try one of these:")
        cols = st.columns(len(EXAMPLES))
        for col, (num, hint) in zip(cols, EXAMPLES):
            col.button(f"Line {num}", help=hint, on_click=_set_line, args=(num,), width="stretch")
        return

    matches = routes[routes["route_short_name"].str.casefold() == query.casefold()]
    if matches.empty:
        st.info(f"There's no line {query} in today's schedule.", icon="🔎")
        return

    group = _pick_group(matches, c_pick)
    variants = group.sort_values(["route_direction", "route_alternative", "id"]).reset_index(drop=True)
    variant = _pick_variant(variants)

    _render_line(variant, variants)


def _set_line(num: str) -> None:
    st.session_state["line"] = num


# ---------------------------------------------------------------------------
# Choosing which line / direction
# ---------------------------------------------------------------------------

def _group_label(g: pd.DataFrame) -> str:
    first = g.iloc[0]
    cities = [c for c in (first["origin_city"], first["dest_city"]) if c]
    if len(set(cities)) == 2:
        area = f"{cities[0]} ↔ {cities[1]}"
    else:
        area = cities[0] if cities else first["to_label"]
    return f"{first['operator']} · {area}"


def _pick_group(matches: pd.DataFrame, container) -> pd.DataFrame:
    """The same number can be several different lines (different cities/operators)."""
    groups = {}
    for mkt, g in matches.groupby("route_mkt", sort=False):
        groups[str(mkt)] = g
    keys = sorted(groups, key=lambda k: _group_label(groups[k]))
    if len(keys) == 1:
        return groups[keys[0]]
    if st.session_state.get("line_pick") not in keys:
        st.session_state["line_pick"] = keys[0]
    chosen = container.selectbox(
        f"{len(keys)} different lines use this number. Which one?", keys,
        format_func=lambda k: _group_label(groups[k]), key="line_pick",
    )
    return groups[chosen]


def _pick_variant(variants: pd.DataFrame) -> pd.Series:
    if len(variants) == 1:
        return variants.iloc[0]
    dup_to = variants["to_label"].duplicated(keep=False)
    labels = []
    for row, dup in zip(variants.itertuples(), dup_to):
        label = f"To {row.to_label}"
        if dup:
            label += f", from {row.origin_stop}"
        if label in labels:  # still ambiguous: number it
            label += f" ({labels.count(label) + 1})"
        labels.append(label)
    key = f"dir_{variants['route_mkt'].iloc[0]}"
    if len(variants) <= 3:
        idx = st.radio("Direction", range(len(variants)), format_func=lambda i: labels[i],
                       horizontal=True, key=key)
    else:
        idx = st.selectbox(f"Direction ({len(variants)} variants)", range(len(variants)),
                           format_func=lambda i: labels[i], key=key)
    return variants.iloc[idx]


# ---------------------------------------------------------------------------
# The line itself
# ---------------------------------------------------------------------------

def _render_line(v: pd.Series, variants: pd.DataFrame) -> None:
    try:
        shape = fetch_route_shape(int(v["id"]))
        departures = fetch_departures(int(v["id"]))
        refs = tuple(int(x) for x in variants["line_ref"].dropna().unique())
        live = latest_per_vehicle(fetch_line_pings(refs, 10))
    except StrideAPIError as e:
        report_api_error(e, where=f"line {v['route_short_name']}")
        return

    st.markdown(
        f"<div style='font-size:1.6rem;font-weight:650;margin-top:.6rem'>Line {v['route_short_name']}"
        f" <span style='color:{INK_2};font-weight:400'>· {v['operator']}</span></div>"
        f"<div style='color:{INK_2};margin-bottom:.8rem'>From <bdi>{v['origin_stop']}"
        f"{', ' + v['origin_city'] if v['origin_city'] else ''}</bdi> to <bdi>{v['dest_stop']}"
        f"{', ' + v['dest_city'] if v['dest_city'] else ''}</bdi></div>",
        unsafe_allow_html=True,
    )

    now = israel_now()
    this_way = live[live["line_ref"] == v["line_ref"]] if not live.empty else live
    other_way = live[live["line_ref"] != v["line_ref"]] if not live.empty else live
    trip_min = shape.stops[-1]["minutes"] if shape and shape.stops else None
    upcoming = departures[departures > now] if not departures.empty else departures

    stat_tiles([
        ("Buses on the road", f"{len(this_way)}",
         "Buses on this direction that reported in the last 10 minutes."),
        ("Stops", f"{len(shape.stops)}" if shape else "–", None),
        ("Trips today", f"{len(departures)}", "Scheduled departures in today's timetable."),
        ("Trip time", f"{trip_min} min" if trip_min else "–", "Scheduled, first stop to last."),
        ("Next departure", f"{upcoming.iloc[0]:%H:%M}" if not upcoming.empty else "None today",
         "From the first stop, per the timetable."),
    ])

    # ---- Map ---------------------------------------------------------------
    items = [("Route", SERIES_1, "line"), (f"Bus heading to {v['to_label']}", HIGHLIGHT, "dot")]
    if not other_way.empty:
        items.append(("Bus going the other way", MUTED, "dot"))
    legend("", items)
    if shape and shape.is_drawable:
        _line_map(shape, this_way, other_way)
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
            column_chart(df, x="hour", y="trips", x_title="Hour of day", y_title="Trips",
                         tooltip=[alt.Tooltip("hour:O", title="Hour"), alt.Tooltip("trips:Q", title="Trips")])
            if not upcoming.empty:
                nxt = " · ".join(f"{t:%H:%M}" for t in upcoming.head(8))
                st.markdown(f"**Next departures:** {nxt}")
            with st.expander("Full timetable"):
                st.write(" · ".join(f"{t:%H:%M}" for t in departures))
    with c_stops:
        section("Stops", "In order, with scheduled minutes from the first stop.")
        if shape:
            stops = pd.DataFrame(shape.stops)[["seq", "name", "city", "minutes"]]
            st.dataframe(
                stops, hide_index=True, width="stretch", height=min(420, 36 * len(stops) + 40),
                column_config={
                    "seq": st.column_config.NumberColumn("#", width="small"),
                    "name": st.column_config.TextColumn("Stop", width="medium"),
                    "city": st.column_config.TextColumn("City", width="small"),
                    "minutes": st.column_config.NumberColumn("Min", format="+%d", width="small"),
                },
            )


def _fit_view(path: list[list[float]]) -> tuple[float, float, float]:
    lons = [p[0] for p in path]
    lats = [p[1] for p in path]
    lon_span = max(max(lons) - min(lons), 0.005)
    lat_span = max(max(lats) - min(lats), 0.005)
    zoom = min(
        math.log2(1100 * 360 / (512 * lon_span)),
        math.log2(520 * 360 / (512 * lat_span * 1.25)),
    ) - 0.3
    return (min(lats) + max(lats)) / 2, (min(lons) + max(lons)) / 2, max(7.0, min(15.0, zoom))


def _line_map(shape, this_way: pd.DataFrame, other_way: pd.DataFrame) -> None:
    lat, lon, zoom = _fit_view(shape.path)
    now_utc = pd.Timestamp.now(tz="UTC")

    def bus_records(df: pd.DataFrame, color: list[int]) -> list[dict]:
        if df.empty:
            return []
        age = (now_utc - df["recorded_at_time"]).dt.total_seconds()
        return pd.DataFrame({
            "lon": df["lon"], "lat": df["lat"],
            "title": "Line " + df["route_short_name"] + " to " + df["to_label"],
            "detail": df["velocity"].fillna(0).round().astype(int).astype(str) + " km/h · "
                      + [humanize_age(a) for a in age],
            "color": [color] * len(df),
        }).to_dict("records")

    stops = [{"coordinates": s["coordinates"], "title": f"{s['seq']}. {s['name']}",
              "detail": (f"+{s['minutes']} min" if s["minutes"] is not None else "")}
             for s in shape.stops]
    buses = bus_records(other_way, hex_to_rgb(MUTED, 220)) + bus_records(this_way, hex_to_rgb(HIGHLIGHT, 245))

    layers = [
        pdk.Layer("PathLayer", id="route", data=[{"path": shape.path}], get_path="path",
                  get_color=hex_to_rgb(SERIES_1, 220), width_min_pixels=3,
                  cap_rounded=True, joint_rounded=True),
        pdk.Layer("ScatterplotLayer", id="stops", data=stops, get_position="coordinates",
                  get_fill_color=hex_to_rgb(SURFACE), get_line_color=hex_to_rgb(SERIES_1),
                  stroked=True, get_radius=30, radius_min_pixels=3, radius_max_pixels=6,
                  line_width_min_pixels=2, pickable=True),
        pdk.Layer("ScatterplotLayer", id="buses", data=buses, get_position="[lon, lat]",
                  get_fill_color="color", get_line_color=hex_to_rgb(SURFACE), stroked=True,
                  get_radius=80, radius_min_pixels=6, radius_max_pixels=10,
                  line_width_min_pixels=2, pickable=True),
    ]
    map_deck(layers, lat=lat, lon=lon, zoom=zoom, height=520,
             tooltip=tooltip_html([("", "<bdi>{detail}</bdi>")], title="<bdi>{title}</bdi>"))
