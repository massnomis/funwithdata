"""
Busiest stations: which bus stops see the most scheduled service, from today's
planned timetable.

Sibling of Busiest corridors: same once-a-day timetable store, but ranked by stop
instead of by street stretch. For an area and a time window it counts every
scheduled stop visit, the number of lines calling there, and the busiest line.
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd
import pydeck as pdk
import streamlit as st
from config import PLACES, SURFACE, VOLUME_RAMP, hex_to_rgb
from data_processor import bilingual_text, esc
from ui_components import (
    FONT_STACK,
    day_timetable,
    fetch_route_shapes,
    hero,
    israel_today,
    map_deck,
    page_intro,
    section,
    street_shapes,
    tooltip_html,
)

_LOG = logging.getLogger(__name__)

AREAS = list(PLACES)
HOURS = [f"{h:02d}:00" for h in range(25)]
TOP_STATIONS = 25


def _area_mask(table, place) -> np.ndarray | None:
    """Per-stop mask inside the chosen area (None for the whole country)."""
    if place.is_country:
        return None
    dlat = place.radius_km / 111.0
    dlon = place.radius_km / (111.0 * max(0.2, np.cos(np.radians(place.lat))))
    return table.in_box((place.lat - dlat, place.lat + dlat), (place.lon - dlon, place.lon + dlon))


def station_stats(
    table,
    stops: pd.DataFrame,
    h0: int,
    h1: int,
    area: np.ndarray | None = None,
    top: int = TOP_STATIONS,
) -> pd.DataFrame:
    """Top stops by scheduled visits between h0 and h1, with lines and the busiest line."""
    minute = np.asarray(table.minute)
    mask = (minute >= h0 * 60) & (minute < h1 * 60)
    stop_arr = np.asarray(table.stop)
    if area is not None:
        mask &= area[stop_arr]
    rows = np.flatnonzero(mask)
    if len(rows) == 0:
        return pd.DataFrame(
            columns=[
                "stop",
                "name",
                "city",
                "visits",
                "per_hour",
                "lines",
                "top_line",
                "top_line_n",
            ]
        )
    st_idx = stop_arr[rows]
    visits = np.bincount(st_idx, minlength=len(stops))
    hit = np.flatnonzero(visits)
    inst = np.asarray(table.inst)[rows]
    route = np.asarray(table.inst_route)[inst]
    short = table.routes["route_short_name"].astype(str).to_numpy()[route]
    df = pd.DataFrame({"stop": st_idx, "route": route, "line": short})
    lines_per_stop = df.groupby("stop")["route"].nunique()
    top_line = (
        df.groupby(["stop", "line"])
        .size()
        .reset_index(name="n")
        .sort_values(["stop", "n"], ascending=[True, False])
        .drop_duplicates("stop")
        .set_index("stop")
    )
    out = pd.DataFrame({"stop": hit, "visits": visits[hit]}).set_index("stop")
    out["lines"] = lines_per_stop.reindex(out.index).fillna(0).astype(int)
    out["top_line"] = top_line["line"].reindex(out.index).fillna("—")
    out["top_line_n"] = top_line["n"].reindex(out.index).fillna(0).astype(int)
    out = out.reset_index()
    s = stops.loc[out["stop"].to_numpy()]
    out["name"] = s["name_en"].to_numpy()
    out["city"] = s["city_en"].fillna("").to_numpy()
    out["lat"] = s["lat"].to_numpy()
    out["lon"] = s["lon"].to_numpy()
    out["per_hour"] = (out["visits"] / max(1, h1 - h0)).round(1)
    return (
        out.sort_values(["visits", "stop"], ascending=[False, True])
        .head(top)
        .reset_index(drop=True)
    )


def busiest_routes(
    table,
    h0: int,
    h1: int,
    area: np.ndarray | None = None,
    top: int = 5,
) -> pd.DataFrame:
    """The lines with the most scheduled stop visits in the window and area."""
    minute = np.asarray(table.minute)
    mask = (minute >= h0 * 60) & (minute < h1 * 60)
    stop_arr = np.asarray(table.stop)
    if area is not None:
        mask &= area[stop_arr]
    rows = np.flatnonzero(mask)
    if len(rows) == 0:
        return pd.DataFrame(columns=["route", "line", "visits"])
    inst = np.asarray(table.inst)[rows]
    route = np.asarray(table.inst_route)[inst]
    counts = pd.Series(route).value_counts().head(top)
    short = table.routes["route_short_name"].astype(str).to_numpy()
    return pd.DataFrame(
        {
            "route": counts.index.astype(int),
            "line": short[counts.index.to_numpy()],
            "visits": counts.to_numpy(),
        }
    )


def _ramp_color(i: int, n: int) -> list[int]:
    """Volume-ramp colour for the i-th of n stations (busiest brightest)."""
    if n <= 1:
        return hex_to_rgb(VOLUME_RAMP[-1], 230)
    pos = 1 - i / (n - 1)
    idx = min(len(VOLUME_RAMP) - 1, int(round(pos * (len(VOLUME_RAMP) - 1))))
    return hex_to_rgb(VOLUME_RAMP[idx], 235)


def render() -> None:
    page_intro(
        "Busiest stations",
        "The stops with the most scheduled buses, from today's timetable.",
    )
    with st.form("stations", border=False):
        c_area, c_time, c_go = st.columns([2, 2.6, 0.8], vertical_alignment="bottom")
        place_name = c_area.selectbox("Area", AREAS, key="st_area")
        t0, t1 = c_time.select_slider(
            "Time of day", options=HOURS, value=("07:00", "09:00"), key="st_hours"
        )
        h0, h1 = int(t0[:2]), int(t1[:2])
        c_go.form_submit_button("Show", type="primary", width="stretch")
    if h1 <= h0:
        h1, h0 = min(h0 + 1, 24), h0
    place = PLACES[place_name]
    day = israel_today()
    loaded = day_timetable(day)
    if loaded is None:
        st.info(
            "Today's national timetable is still being prepared. It is ready a minute or two "
            "after the site starts — try again shortly.",
            icon="⏳",
        )
        return
    table, stops = loaded
    with st.spinner("Counting every scheduled stop visit…"):
        stats = station_stats(table, stops, h0, h1, _area_mask(table, place))
    if stats.empty:
        st.info("No buses are scheduled here in that window.", icon="🌙")
        return

    window = f"between {h0:02d}:00 and {h1:02d}:00 today"
    where = "across Israel" if place.is_country else f"in {place_name}"
    hero(
        f"{int(stats['visits'].sum()):,}",
        f"scheduled stop visits at the {len(stats)} busiest stops {where}",
        f"Planned {window}. The busiest stop sees {stats['per_hour'].iat[0]:g} buses an hour.",
    )

    section(
        "Busiest stops",
        "Every scheduled stop visit in the window; 'Lines' is how many different lines call there, "
        "and 'Buses/hour' is visits divided by the number of hours shown.",
    )
    frame = pd.DataFrame(
        {
            "Station": stats["name"],
            "Town": stats["city"].replace("", "—"),
            "Buses/hour": stats["per_hour"],
            "Stop visits": stats["visits"].astype(int),
            "Lines": stats["lines"].astype(int),
            "Busiest line": stats["top_line"],
            "Open": [f"/lines?line={n}" if n and n != "—" else None for n in stats["top_line"]],
        }
    )
    st.dataframe(
        frame,
        hide_index=True,
        width="stretch",
        column_config={
            "Station": st.column_config.TextColumn(width="large"),
            "Buses/hour": st.column_config.NumberColumn(format="%.1f"),
            "Open": st.column_config.LinkColumn("Line page", display_text="Open"),
        },
    )

    section(
        "On the map",
        "Busier stops are drawn brighter and larger; the top 8 are numbered and listed under "
        "the map. The five busiest lines in the window are drawn along their streets.",
    )
    n = len(stats)
    rows = []
    for i, r in stats.iterrows():
        rows.append(
            {
                "lon": float(r["lon"]),
                "lat": float(r["lat"]),
                "color": _ramp_color(i, n),
                "radius": 70 + 12 * float(r["per_hour"]) ** 0.5,
                "title_html": bilingual_text(r["name"]),
                "to_html": f"{int(r['visits'])} visits · {r['per_hour']:g}/hour · {int(r['lines'])} lines",
                "info": f"{r['city']} · busiest line {r['top_line']}",
                "rank": str(i + 1) if i < 8 else "",
            }
        )
    layers = []
    # The busiest lines' street routes, underneath the station dots.
    shapes = street_shapes()
    routes = busiest_routes(table, h0, h1, _area_mask(table, place))
    if not routes.empty:
        route_colors = ["#4ccb7a", "#338ced", "#e76624", "#b07cf0", "#d9a400"]
        missing = [
            int(r["route"])
            for _, r in routes.iterrows()
            if shapes is None or not shapes.path(int(r["route"]))
        ]
        fallback: dict[int, list[list[float]]] = {}
        if missing:
            try:
                with st.spinner("Looking up the busiest lines' routes…"):
                    geoms = fetch_route_shapes(tuple(missing))
                for rid, g in geoms.items():
                    if g is not None and g.is_drawable:
                        fallback[rid] = g.path
            except Exception:  # API unreachable: draw what the local shapes have
                _LOG.warning("Route shapes unavailable; drawing local shapes only.", exc_info=True)
                fallback = {}
        paths = []
        for i, r in routes.iterrows():
            pts = shapes.path(int(r["route"])) if shapes is not None else None
            if not pts:
                pts = fallback.get(int(r["route"]))
            if pts:
                paths.append(
                    {
                        "path": pts,
                        "color": hex_to_rgb(route_colors[i % len(route_colors)], 200),
                        "line": r["line"],
                        "title_html": f"Line {r['line']}",
                        "to_html": f"{int(r['visits']):,} scheduled stop visits",
                        "info": "One of the busiest lines in this window",
                    }
                )
        if paths:
            layers.append(
                pdk.Layer(
                    "PathLayer",
                    id="station_routes",
                    data=paths,
                    get_path="path",
                    get_color="color",
                    get_width=3,
                    width_min_pixels=2.5,
                    cap_rounded=True,
                    joint_rounded=True,
                    pickable=True,
                )
            )
            st.markdown(
                "Lines: "
                + " · ".join(
                    f"<span style='color:rgb({p['color'][0]},{p['color'][1]},{p['color'][2]})'>█</span> "
                    f"<b>{esc(p['line'])}</b>"
                    for p in paths
                ),
                unsafe_allow_html=True,
            )
    layers += [
        pdk.Layer(
            "ScatterplotLayer",
            id="stations",
            data=rows,
            get_position="[lon, lat]",
            get_fill_color="color",
            get_radius="radius",
            get_line_color=hex_to_rgb(SURFACE),
            stroked=True,
            line_width_min_pixels=2,
            radius_min_pixels=5,
            radius_max_pixels=22,
            pickable=True,
            auto_highlight=True,
        ),
        pdk.Layer(
            "TextLayer",
            id="station_ranks",
            data=rows,
            get_position="[lon, lat]",
            get_text="rank",
            get_color=hex_to_rgb("#08110d"),
            get_size=11,
            get_alignment_baseline='"center"',
            get_text_anchor='"middle"',
            font_family=f'"{FONT_STACK}"',
            font_weight=700,
        ),
    ]
    map_deck(
        layers,
        lat=float(stats["lat"].mean()),
        lon=float(stats["lon"].mean()),
        zoom=7.0 if place.is_country else 12.0,
        height=520,
        key="stations_map",
        tooltip=tooltip_html([("", "{to_html}"), ("", "{info}")], title="{title_html}"),
    )
    top = stats.head(8)
    legend = " · ".join(
        f"**{i + 1}** {esc(row['name'])} ({esc(row['city'])})"
        for i, (_, row) in enumerate(top.iterrows())
    )
    st.caption(legend)
    st.caption(
        "Counts are scheduled stop visits from the Ministry of Transport's GTFS timetable, not "
        "live buses or passenger numbers. See Busiest corridors for the street stretches between stops."
    )
