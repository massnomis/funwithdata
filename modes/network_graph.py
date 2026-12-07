"""
Busiest corridors: from the planned timetable, which stop-to-stop segments in
an area carry the most buses, and which stops see the most service.

Fetches only the stops inside the area (in parallel batches) instead of the
whole country's timetable, so a view builds in seconds and is then cached for
everyone for an hour.
"""
from __future__ import annotations

import altair as alt
import pandas as pd
import pydeck as pdk
import streamlit as st

from api_client import StrideAPIError
from config import CITY_PLACES, PLACES, SURFACE, VOLUME_RAMP, hex_to_rgb
from data_processor import busiest_stops, corridor_segments, volume_colors
from ui_components import (
    fetch_stop_visits,
    hbar_chart,
    hero,
    israel_today,
    map_deck,
    page_intro,
    ramp_legend,
    report_api_error,
    section,
    stat_tiles,
    street_shapes,
    tooltip_html,
)

MAX_WINDOW_HOURS = 3


def render() -> None:
    page_intro(
        "Busiest corridors",
        "Which streets carry the most buses and which stops see the most service, "
        "from today's planned timetable.",
    )

    with st.form("corridors", border=False):
        c_area, c_time, c_go = st.columns([2, 2.6, 0.8], vertical_alignment="bottom")
        place_name = c_area.selectbox("Area", CITY_PLACES, key="cor_area")
        h0, h1 = c_time.slider("Time of day", 0, 24, (7, 9), step=1, format="%d:00",
                               help=f"Up to {MAX_WINDOW_HOURS} hours at a time.", key="cor_hours")
        c_go.form_submit_button("Show", type="primary", width="stretch")

    if h1 <= h0:
        h1 = h0 + 1
    if h1 - h0 > MAX_WINDOW_HOURS:
        st.caption(f"Showing {h0:02d}:00–{h0 + MAX_WINDOW_HOURS:02d}:00 "
                   f"(windows are capped at {MAX_WINDOW_HOURS} hours).")
        h1 = h0 + MAX_WINDOW_HOURS
    hours = h1 - h0
    day = israel_today()

    try:
        with st.spinner(f"Counting every scheduled bus at every stop around {place_name}. "
                        "The first view of an area takes up to 20 seconds; after that it is instant."):
            visits = fetch_stop_visits(place_name, day, h0, h1)
    except StrideAPIError as e:
        report_api_error(e, where="the timetable")
        return

    if visits.empty:
        st.info("No buses are scheduled here in that window.", icon="🌙")
        return

    segments = corridor_segments(visits, hours, street_shapes())
    stops = busiest_stops(visits, hours)

    trips = visits["gtfs_ride_id"].nunique()
    hero(f"{trips:,}", f"bus trips pass through central {place_name}",
         f"Scheduled between {h0:02d}:00 and {h1:02d}:00 today, within 3 km of the centre.")
    top_stop = stops.iloc[0]
    top_seg = segments.iloc[0] if not segments.empty else None
    stat_tiles([
        ("Stops served", f"{len(stops):,}", None),
        ("Lines", f"{visits['line'].nunique():,}" if "line" in visits else "–", None),
        ("Busiest stop", f"{top_stop['per_hour']:.0f} buses/hour", str(top_stop["name"])),
        ("Busiest segment", f"{top_seg['per_hour']:.0f} buses/hour" if top_seg is not None else "–",
         f"{top_seg['from_name']} – {top_seg['to_name']}" if top_seg is not None else None),
    ])

    ramp_legend("Scheduled buses per hour",
                f"{segments['per_hour'].min():g}" if not segments.empty else "0",
                f"{segments['per_hour'].max():.0f}" if not segments.empty else "0",
                VOLUME_RAMP)
    _corridor_map(place_name, segments, stops)

    c_stops, c_segs = st.columns(2, gap="large")
    with c_stops:
        section("Busiest stops", "Scheduled buses per hour.")
        top = stops.head(10).copy()
        top["label"] = top["name"].astype(str).str.slice(0, 38)
        dup = top["label"].duplicated(keep=False)
        top.loc[dup, "label"] += ", " + top.loc[dup, "city"].astype(str)
        hbar_chart(top, label="label", value="per_hour", value_title="Buses per hour",
                   tooltip=[alt.Tooltip("name:N", title="Stop"), alt.Tooltip("city:N", title="City"),
                            alt.Tooltip("per_hour:Q", title="Buses per hour")])
    with c_segs:
        section("Busiest segments", "Stop-to-stop stretches, both directions combined.")
        st.dataframe(
            segments.head(25)[["from_name", "to_name", "per_hour"]],
            hide_index=True, width="stretch", height=380,
            column_config={
                "from_name": st.column_config.TextColumn("Between", width="medium"),
                "to_name": st.column_config.TextColumn("And", width="medium"),
                "per_hour": st.column_config.NumberColumn("Buses/hour", format="%.0f", width="small"),
            },
        )


def _corridor_map(place_name: str, segments: pd.DataFrame, stops: pd.DataFrame) -> None:
    place = PLACES[place_name]
    seg = segments.copy()
    if not seg.empty:
        peak = max(seg["per_hour"].max(), 1)
        seg["color"] = volume_colors(seg["per_hour"])
        seg["width"] = 1.5 + 8.5 * (seg["per_hour"] / peak) ** 0.5
        seg["title"] = seg["per_hour"].map(lambda v: f"{v:.0f} buses/hour")
        seg["detail"] = seg["from_name"].astype(str) + " – " + seg["to_name"].astype(str)
        seg = seg.sort_values("per_hour")  # busiest drawn on top
    st_rows = stops.assign(
        title=stops["name"].astype(str),
        detail=stops["per_hour"].map(lambda v: f"{v:.0f} buses/hour"),
    )[["lon", "lat", "title", "detail"]]

    layers = [
        pdk.Layer("PathLayer", id="segments",
                  data=seg[["path", "color", "width", "title", "detail"]].to_dict("records") if not seg.empty else [],
                  get_path="path", get_color="color", get_width="width", width_units='"pixels"',
                  cap_rounded=True, pickable=True, auto_highlight=True,
                  highlight_color=[255, 255, 255, 80]),
        pdk.Layer("ScatterplotLayer", id="stops", data=st_rows.to_dict("records"),
                  get_position="[lon, lat]", get_fill_color=hex_to_rgb("#9c9c9c", 200),
                  get_line_color=hex_to_rgb(SURFACE), stroked=True, get_radius=12,
                  radius_min_pixels=1.5, radius_max_pixels=4, line_width_min_pixels=1,
                  pickable=True),
    ]
    map_deck(layers, lat=place.lat, lon=place.lon, zoom=13.2, height=580,
             tooltip=tooltip_html([("", "<bdi>{detail}</bdi>")], title="<bdi>{title}</bdi>"))
