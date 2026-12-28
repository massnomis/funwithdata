"""
Busiest stations: which stops see the most scheduled service, from today's
planned timetable.

Sibling of Busiest corridors: same once-a-day timetable store, but ranked by stop
instead of by street stretch. For an area and a time window it counts every
scheduled visit, the number of lines calling there, and the busiest line.
"""

from __future__ import annotations

import logging
import math
from urllib.parse import quote

import numpy as np
import pandas as pd
import pydeck as pdk
import streamlit as st
from config import GRID, INK, INK_2, PLACES, SURFACE, VOLUME_RAMP, hex_to_rgb
from data_processor import bilingual_text, esc
from ui_components import (
    FONT_STACK,
    area_option_label,
    day_timetable,
    fetch_route_shapes,
    hero,
    israel_today,
    map_deck,
    page_intro,
    scroll_marker,
    scroll_to_anchor,
    section,
    street_shapes,
    tooltip_html,
)

_LOG = logging.getLogger(__name__)

AREAS = list(PLACES)
HOURS = [f"{h:02d}:00" for h in range(25)]
TOP_STATIONS = 25

_PAGE_CSS = f"""
<style>
@media (max-width: 640px) {{
  [data-testid="stMainBlockContainer"]:has(h1#busiest-stations) {{ padding-top: 1rem; }}
  [data-testid="stMainBlockContainer"] h1#busiest-stations {{
      font-size: 1.45rem; line-height: 1.2; padding: 0 0 .2rem 0; margin: 0; white-space: nowrap;
  }}
  [data-testid="stMainBlockContainer"]:has(h1#busiest-stations) .hero {{ margin: 0; }}
  [data-testid="stMainBlockContainer"]:has(h1#busiest-stations) .hero-number {{ font-size: 36px; }}
  [data-testid="stMainBlockContainer"]:has(h1#busiest-stations) .hero-label {{ font-size: 1.05rem; }}
  [data-testid="stMainBlockContainer"]:has(h1#busiest-stations) .hero-sub {{
      font-size: .84rem; margin-bottom: .5rem;
  }}
  [data-testid="stMainBlockContainer"]:has(h1#busiest-stations) .section-title {{
      margin-top: .65rem; font-size: 1.08rem; line-height: 1.25; padding: 0;
  }}
  [data-testid="stMainBlockContainer"]:has(h1#busiest-stations) .section-sub {{
      font-size: .84rem; margin-bottom: .3rem;
  }}
}}
[data-testid="stMainBlockContainer"]:has(h1#busiest-stations)
    :is(.maplibregl-ctrl-group, .mapboxgl-ctrl-group) button {{ width: 40px; height: 40px; }}
.top-lines-key {{ display: flex; flex-direction: column; gap: .28rem; color: #b3b3b3;
    font-size: .88rem; margin: .45rem 0 .1rem 0; }}
.top-lines-key .top-lines-head {{ display: flex; flex-wrap: wrap; gap: .15rem .55rem;
    align-items: baseline; }}
.top-lines-key .top-lines-title {{ color: {INK}; font-weight: 600; }}
.top-lines-key .top-lines-unit {{ color: {INK_2}; font-size: .78rem; }}
.top-lines-key .top-lines-rows {{ display: flex; flex-wrap: wrap; gap: .25rem .9rem;
    align-items: baseline; }}
.top-lines-key .top-line-item {{ white-space: nowrap; }}
.top-lines-key .top-line-item b {{ color: {INK}; font-weight: 600; }}
@media (max-width: 640px) {{
  .top-lines-key {{ gap: .3rem; margin: .4rem 0 .1rem 0; }}
  .top-lines-key .top-lines-head {{ display: block; }}
  .top-lines-key .top-lines-title {{ display: block; }}
  .top-lines-key .top-lines-unit {{ display: block; margin-top: .05rem; font-size: .74rem; }}
  .top-lines-key .top-lines-rows {{ gap: .3rem; }}
  .top-lines-key .top-line-item {{ display: inline-flex; align-items: baseline; white-space: nowrap;
      padding: .14rem .48rem; border: 1px solid {GRID}; border-radius: 999px; background: {SURFACE};
      font-size: .78rem; line-height: 1.3; }}
}}
</style>
"""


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
    out["code"] = s["code"].fillna("").astype(str).to_numpy()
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
    """The lines with the most scheduled visits in the window and area."""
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
    if "route_id" in table.routes:
        route_ids = (
            pd.to_numeric(table.routes["route_id"], errors="coerce").fillna(-1).astype("int64")
        )
    else:
        route_ids = pd.Series(table.routes.index, index=table.routes.index)
    return pd.DataFrame(
        {
            "route": counts.index.astype(int),
            "route_id": route_ids.to_numpy()[counts.index.to_numpy()],
            "line": short[counts.index.to_numpy()],
            "visits": counts.to_numpy(),
        }
    )


def _ramp_color(i: int, n: int) -> list[int]:
    """Volume-ramp colour for the i-th of n stations (busiest green, quietest red)."""
    if n <= 1:
        return hex_to_rgb(VOLUME_RAMP[-1], 255)
    pos = 1 - i / (n - 1)
    idx = min(len(VOLUME_RAMP) - 1, int(round(pos * (len(VOLUME_RAMP) - 1))))
    return hex_to_rgb(VOLUME_RAMP[idx], 255)


def _spread_numbered_pins(stats: pd.DataFrame, zoom: float, min_px: float = 36.0) -> dict[int, tuple[float, float]]:
    """Nudge overlapping top-8 pins apart in screen space so every rank stays readable.

    Returns `{row index: (lon, lat)}` for pins that were moved; others keep their true spot.
    """
    points = stats.head(8)
    n = len(points)
    if n < 2:
        return {}
    scale = 256.0 * (2.0**zoom)

    def to_px(lat: float, lon: float) -> tuple[float, float]:
        x = (lon + 180.0) / 360.0 * scale
        s = math.sin(math.radians(lat))
        y = (0.5 - math.log((1.0 + s) / (1.0 - s)) / (4.0 * math.pi)) * scale
        return x, y

    def from_px(x: float, y: float) -> tuple[float, float]:
        lon = x / scale * 360.0 - 180.0
        merc = 2.0 * math.pi * (0.5 - y / scale)
        lat = math.degrees(math.atan(math.sinh(merc)))
        return lon, lat

    xy = [to_px(float(r["lat"]), float(r["lon"])) for _, r in points.iterrows()]
    parent = list(range(n))

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for i in range(n):
        for j in range(i + 1, n):
            if math.hypot(xy[i][0] - xy[j][0], xy[i][1] - xy[j][1]) < min_px:
                parent[find(i)] = find(j)
    groups: dict[int, list[int]] = {}
    for i in range(n):
        groups.setdefault(find(i), []).append(i)

    moved: dict[int, tuple[float, float]] = {}
    for members in groups.values():
        if len(members) < 2:
            continue
        cx = sum(xy[i][0] for i in members) / len(members)
        cy = sum(xy[i][1] for i in members) / len(members)
        # A ring whose neighbours are `min_px` apart.
        radius = min_px / (2.0 * math.sin(math.pi / len(members)))
        members.sort(
            key=lambda i: (
                math.atan2(xy[i][1] - cy, xy[i][0] - cx),
                i,
            )
        )
        start = math.atan2(xy[members[0]][1] - cy, xy[members[0]][0] - cx)
        for k, i in enumerate(members):
            angle = start + 2.0 * math.pi * k / len(members)
            px = cx + radius * math.cos(angle)
            py = cy + radius * math.sin(angle)
            moved[i] = from_px(px, py)
    return moved


def _fit_view(stats: pd.DataFrame, *, width: int = 520, height: int = 480) -> tuple[float, float, float]:
    """Centre and zoom that keep every drawn station inside the map, phone included."""
    lat0, lat1 = float(stats["lat"].min()), float(stats["lat"].max())
    lon0, lon1 = float(stats["lon"].min()), float(stats["lon"].max())
    lat_c, lon_c = (lat0 + lat1) / 2, (lon0 + lon1) / 2
    lat_span = max((lat1 - lat0) * 1.18, 0.01)
    lon_span = max((lon1 - lon0) * 1.18, 0.01)

    def merc(lat: float) -> float:
        return math.log(math.tan(math.pi / 4 + math.radians(lat) / 2))

    dy = max(abs(merc(lat1 + lat_span / 2) - merc(lat0 - lat_span / 2)) / (2 * math.pi), 1e-6)
    dx = lon_span / 360
    z_lon = math.log2(width / (512 * dx))
    z_lat = math.log2(height / (512 * dy))
    return lat_c, lon_c, max(3.0, min(13.0, min(z_lon, z_lat)))


def _side_labels(stats: pd.DataFrame) -> pd.Series:
    """A compass side for every stop whose name appears more than once.

    The feed gives no platform code for these stops, so the stops are told apart
    by where they sit around the shared name: e.g. 'east side' / 'west side'."""
    labels = pd.Series("", index=stats.index, dtype=object)
    winds = (
        "north",
        "north-east",
        "east",
        "south-east",
        "south",
        "south-west",
        "west",
        "north-west",
    )
    names = stats["name"].fillna("")
    for _, group in stats.groupby(names):
        if len(group) < 2:
            continue
        lat0, lon0 = float(group["lat"].mean()), float(group["lon"].mean())
        for i, row in group.iterrows():
            dy = float(row["lat"]) - lat0
            dx = (float(row["lon"]) - lon0) * math.cos(math.radians(lat0))
            if abs(dx) < 1e-9 and abs(dy) < 1e-9:
                continue
            angle = math.degrees(math.atan2(dx, dy)) % 360
            labels.loc[i] = winds[int((angle + 22.5) // 45) % 8] + " side"
    return labels


def _line_cell(raw_line) -> str:
    """A busiest-line cell as 'Line 60', linked to the line page, or a dash."""
    line = str(raw_line or "").strip()
    if not line or line == "—":
        return "—"
    return (
        f"<a href='/lines?line={quote(line)}' aria-label='Open line {esc(line)}'>"
        f"Line {esc(line)}</a>"
    )


def _top_lines_key(paths: list[dict]) -> None:
    """Which lines are drawn, named as a plain legend (no colour swatches)."""
    items = "".join(
        f"<span class='top-line-item'><b>Line {esc(p['line'])}</b>"
        f"<span class='tl-sep'> · </span>{int(p['visits']):,} scheduled visits</span>"
        for p in paths
    )
    st.html(
        "<div class='top-lines-key' role='group' "
        "aria-label='Busiest lines by scheduled visits, not passengers'>"
        "<div class='top-lines-head'>"
        "<span class='top-lines-title'>Busiest lines by scheduled visits</span>"
        "<span class='top-lines-unit'>counts from the timetable, not passengers</span>"
        "</div>"
        f"<div class='top-lines-rows'>{items}</div>"
        "</div>"
    )


def _stations_table(stats: pd.DataFrame, caption: str = "") -> None:
    """A semantic table: real links with accessible names, codes for duplicate names."""
    dup = stats["name"].fillna("").duplicated(keep=False)
    sides = _side_labels(stats)
    rows = []
    cards = []
    for i, r in stats.iterrows():
        code = str(r.get("code") or "").strip()
        name_html = esc(r["name"])
        if code:
            name_html = (
                f"<a href='?station={quote(code)}' "
                f"title='Zoom the map to this station'>{name_html}</a>"
            )
        extras = []
        if dup.iloc[i]:
            extras.append(f"code {esc(code)}" if code else "code unavailable")
            if sides.iloc[i]:
                extras.append(esc(sides.iloc[i]))
        elif not code:
            extras.append("code unavailable")
        station = name_html
        if extras:
            station += f" <span class='station-code'>· {' · '.join(extras)}</span>"
        line_html = _line_cell(r["top_line"])
        rows.append(
            "<tr>"
            f"<td>{station}</td>"
            f"<td class='station-town'>{esc(r['city'] or '—')}</td>"
            f"<td>{float(r['per_hour']):g}</td>"
            f"<td>{int(r['visits']):,}</td>"
            f"<td>{int(r['lines'])}</td>"
            f"<td>{line_html}</td>"
            "</tr>"
        )
        cards.append(
            "<article class='station-card'>"
            "<div class='station-card-head'>"
            f"<span class='station-rank'>{i + 1}</span>"
            f"<span class='station-card-name'>{station}</span>"
            "</div>"
            f"<div class='station-card-meta'>{esc(r['city'] or '—')}</div>"
            "<div class='station-card-metrics'>"
            f"<span><b>{float(r['per_hour']):g}</b> visits per hour</span>"
            f"<span><b>{int(r['visits']):,}</b> scheduled visits</span>"
            f"<span><b>{int(r['lines'])}</b> lines</span>"
            f"<span>Busiest line: {line_html}</span>"
            "</div>"
            "</article>"
        )
    caption_html = f"<caption class='sr-only'>{esc(caption)}</caption>" if caption else ""
    st.html(
        "<div class='station-table-wrap'>"
        "<table class='station-table'>"
        f"{caption_html}"
        "<thead><tr>"
        "<th scope='col'>Station</th><th scope='col'>Town</th>"
        "<th scope='col'>Visits per hour</th><th scope='col'>Scheduled visits</th>"
        "<th scope='col'>Lines</th><th scope='col'>Busiest line</th>"
        "</tr></thead>"
        f"<tbody>{''.join(rows)}</tbody>"
        "</table></div>"
        "<div class='station-cards' aria-label='Busiest stations'>"
        f"{''.join(cards)}</div>"
        "<p class='scroll-hint'>Scroll the table sideways to see every column →</p>"
    )


def _clear_station_focus() -> None:
    st.query_params.pop("station", None)


def render() -> None:
    st.html(_PAGE_CSS)
    page_intro(
        "Busiest stations",
        "The stations with the most scheduled visits, from today's timetable.",
    )
    with st.form("stations", border=False):
        c_area, c_time, c_go = st.columns([2, 2.6, 0.8], vertical_alignment="bottom")
        place_name = c_area.selectbox(
            "Area", AREAS, key="st_area", format_func=area_option_label,
            filter_mode="fuzzy", help="Type to search, in English or Hebrew.",
        )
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
    with st.spinner("Counting scheduled visits…"):
        stats = station_stats(table, stops, h0, h1, _area_mask(table, place))
    if stats.empty:
        st.info("No scheduled visits here in that window.", icon="🌙")
        return

    window = f"between {h0:02d}:00 and {h1:02d}:00 today"
    where = "across Israel" if place.is_country else f"in {place_name}"
    hero(
        f"{int(stats['visits'].sum()):,}",
        f"scheduled visits at the {len(stats)} busiest stations {where}",
        f"Planned {window}. The busiest station sees {stats['per_hour'].iat[0]:g} visits per hour.",
    )

    section(
        "Top 8 stations",
        "Markers are sized and shaded by scheduled visits; the top 8 are numbered to match the "
        "list below. Scroll or pinch the map to zoom in, or tap a station name to zoom to it. "
        "The busiest lines are drawn along their streets where shape data is available.",
    )
    n = len(stats)
    _, _, pin_zoom = _fit_view(stats.head(8))
    spread = _spread_numbered_pins(stats, pin_zoom)
    rows = []
    for i, r in stats.iterrows():
        marker_lon, marker_lat = spread.get(i, (float(r["lon"]), float(r["lat"])))
        rows.append(
            {
                "lon": float(r["lon"]),
                "lat": float(r["lat"]),
                "marker_lon": marker_lon,
                "marker_lat": marker_lat,
                "color": _ramp_color(i, n),
                "radius": 70 + 12 * float(r["per_hour"]) ** 0.5,
                "title_html": bilingual_text(r["name"]),
                "to_html": (
                    f"{int(r['visits']):,} scheduled visits · {r['per_hour']:g} visits per hour · "
                    f"{int(r['lines'])} lines"
                ),
                "info": f"{r['city']} · busiest line: Line {r['top_line']}",
                "rank": str(i + 1) if i < 8 else "",
            }
        )
    layers = []
    # The busiest lines' street routes, underneath the station dots.
    shapes = street_shapes()
    routes = busiest_routes(table, h0, h1, _area_mask(table, place))
    paths: list[dict] = []
    if not routes.empty:
        route_colors = ["#4ccb7a", "#338ced", "#e76624", "#b07cf0", "#d9a400"]
        missing = [
            int(r["route_id"])
            for _, r in routes.iterrows()
            if int(r["route_id"]) > 0 and (shapes is None or not shapes.path(int(r["route_id"])))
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
        for i, r in routes.iterrows():
            route_id = int(r["route_id"])
            if route_id <= 0:
                continue
            pts = shapes.path(route_id) if shapes is not None else None
            if not pts:
                pts = fallback.get(route_id)
            if pts:
                paths.append(
                    {
                        "path": pts,
                        "color": hex_to_rgb(route_colors[i % len(route_colors)], 200),
                        "line": r["line"],
                        "visits": int(r["visits"]),
                        "title_html": f"Line {r['line']}",
                        "to_html": f"{int(r['visits']):,} scheduled visits",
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
            "ScatterplotLayer",
            id="stations_top",
            data=rows[:8],
            get_position="[marker_lon, marker_lat]",
            get_fill_color="color",
            get_radius="radius",
            get_line_color=hex_to_rgb("#ffffff"),
            stroked=True,
            line_width_min_pixels=2.5,
            radius_min_pixels=15,
            radius_max_pixels=27,
            pickable=True,
            auto_highlight=True,
        ),
        pdk.Layer(
            "TextLayer",
            id="station_ranks",
            data=rows[:8],
            get_position="[marker_lon, marker_lat]",
            get_text="rank",
            get_color=hex_to_rgb("#08110d"),
            get_size=14,
            get_alignment_baseline='"center"',
            get_text_anchor='"middle"',
            font_family=f'"{FONT_STACK}"',
            font_weight=700,
        ),
    ]
    # The numbered top 8 are the point of this map; fit the view to them so their
    # numbers are readable instead of collapsing into one dot at country scale.
    # A tap on a station name puts ?station=<code> in the URL and zooms to that station.
    focus_code = st.query_params.get("station")
    if isinstance(focus_code, list):
        focus_code = focus_code[0] if focus_code else ""
    focus = (
        stats[stats["code"].astype(str) == str(focus_code)]
        if focus_code
        else stats.iloc[0:0]
    )
    lat_c, lon_c, zoom = _fit_view(focus if not focus.empty else stats.head(8))
    # The key includes the focus code so a station link remounts the map with the
    # zoomed view instead of keeping the previous pan/zoom state.
    scroll_marker("stations_map")
    map_deck(
        layers,
        lat=lat_c,
        lon=lon_c,
        zoom=zoom,
        height=520,
        key=f"stations_map_{focus_code or 'all'}",
        tooltip=tooltip_html([("", "{to_html}"), ("", "{info}")], title="{title_html}"),
    )
    if paths:
        _top_lines_key(paths)
    if not focus.empty:
        row = focus.iloc[0]
        c_msg, c_clear = st.columns([4, 1], vertical_alignment="center")
        c_msg.caption(
            f"Zoomed to station {row['code']} — {row['name']}, {row['city']}. "
            "The numbers on the map still match the top 8 list."
        )
        c_clear.button(
            "Show all 8",
            icon=":material/zoom_out_map:",
            on_click=_clear_station_focus,
            key="stations_clear_focus",
            width="stretch",
        )
    top = stats.head(8)
    dup = stats["name"].fillna("").duplicated(keep=False)
    sides = _side_labels(stats)
    items = []
    for i, (_, row) in enumerate(top.iterrows()):
        code = str(row.get("code") or "").strip()
        detail = esc(row["city"] or "—")
        if dup.iloc[i]:
            detail += f" · code {esc(code)}" if code else " · code unavailable"
            if sides.loc[i]:
                detail += f" · {esc(sides.loc[i])}"
        elif not code:
            detail += " · code unavailable"
        name_html = esc(row["name"])
        if code:
            name_html = (
                f"<a href='?station={quote(code)}' "
                f"title='Zoom the map to this station'>{name_html}</a>"
            )
        items.append(
            f"<li><b>{name_html}</b>, {detail} "
            f"<span class='top-station-figure'>{row['per_hour']:g} visits per hour</span></li>"
        )
    st.html(
        "<div class='top-stations-wrap'><b>Top 8 stations</b>"
        f"<ol class='top-stations'>{''.join(items)}</ol></div>"
    )
    # Coming from a station link: bring the zoomed map to the top of the screen.
    focus_scroll_key = f"_stations_scrolled_{focus_code}"
    if focus_code and not st.session_state.get(focus_scroll_key):
        st.session_state[focus_scroll_key] = True
        scroll_to_anchor("stations_map", 400)
    with st.expander(f"All {len(stats)} stations", expanded=False):
        table_caption = (
            f"The full ranking for {h0:02d}:00–{h1:02d}:00 · {h1 - h0}-hour window. 'Lines' is "
            "how many different lines call at a station, and 'Visits per hour' is scheduled visits "
            "divided by the number of hours shown."
        )
        st.caption(table_caption)
        _stations_table(stats, caption=table_caption)
    st.caption(
        "Counts are scheduled visits from the Ministry of Transport's GTFS timetable, not "
        "live tracking or passenger numbers. See Busiest corridors for the street stretches between "
        "stations."
    )
