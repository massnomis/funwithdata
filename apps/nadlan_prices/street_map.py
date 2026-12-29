"""Map of the hot streets: each street as a line, coloured by its median ₪/m².

There is no street centreline in the data. What there is: the parcel each sale falls on (the sale's
gush and helka, matched to history_data/parcels). Drawing those parcels filled read as plots, not
streets, so a street is now drawn as a line fitted through the centres of its sale parcels
(``street_segments``), with a small dot on each parcel itself. The line is an honest join-the-plots
approximation, not a surveyed centreline: averaging plots on both sides settles it near the middle
of the street, and it breaks where sale parcels are far apart rather than inventing the way the
street runs between them. A street with one placed parcel is just its dot. Sales whose parcel has no
outline are left off, and ``Placed`` says how many streets that leaves without any position.

The functions above ``render`` have no Streamlit in them, so the tests can run them directly.
"""

from __future__ import annotations

import gzip
import json
import math
from functools import lru_cache
from typing import NamedTuple

import colors
import hoods_deals
import numpy as np
import pandas as pd
import present as pr
import pydeck as pdk
import streamlit as st

BADGES = 10  # streets that carry their rank number on the map
MAP_HEIGHT = 560
LINE_LAYER, DOT_LAYER = "street-lines", "street-dots"
# Sale parcels further apart than this are not joined: the line would be guessing how the street
# runs between them (it may turn, or end). Town streets with 8+ sales are usually far denser.
MAX_GAP_M = 450.0


class Placed(NamedTuple):
    """One row per (street, parcel), dearest street last so it is drawn on top."""

    parcels: pd.DataFrame
    streets_placed: int
    streets_total: int


# Parsed town files are large, so few are kept. The nationwide map needs one per town in its top 50.
@lru_cache(maxsize=24)
def parcel_shapes(code: str) -> dict[tuple[int, int], tuple[float, float, dict]]:
    """(gush, chelka) -> (lon, lat, GeoJSON geometry) for one settlement code."""
    path = hoods_deals.PARCELS / f"{code}_parcels.geojson.gz"
    if not code or not path.exists():
        return {}
    with gzip.open(path, "rt", encoding="utf-8") as f:
        doc = json.load(f)
    out = {}
    for feat in doc.get("features") or []:
        p = feat.get("properties") or {}
        key = (hoods_deals._number(p.get("gush")), hoods_deals._number(p.get("chelka")))
        if None in key or p.get("lat") is None or p.get("lon") is None or not feat.get("geometry"):
            continue
        out[key] = (float(p["lon"]), float(p["lat"]), feat["geometry"])
    return out


def place(streets: pd.DataFrame, sales: pd.DataFrame, shapes_fn=parcel_shapes) -> Placed:
    """Put ranked streets on their parcels.

    ``streets`` is ``street_ranks.town_streets`` or ``top_streets``. ``sales`` has the window's priced
    sales with a ``street`` column (``street_ranks.window_sales``).
    """
    total = len(streets)
    empty = pd.DataFrame(columns=[*streets.columns, "lon", "lat", "geometry", "parcel_sales"])
    if streets.empty or sales.empty:
        return Placed(empty, 0, total)
    keys = ["settlement", "street"]
    s = sales.merge(streets[keys], on=keys)
    s["block"], s["parcel"] = (
        s["gush"].map(hoods_deals._number),
        s["helka"].map(hoods_deals._number),
    )
    s = s.dropna(subset=["block", "parcel", "settlement_code"])
    if s.empty:
        return Placed(empty, 0, total)
    s["code"] = s["settlement_code"].astype(str)
    g = s.groupby([*keys, "code", "block", "parcel"]).size().rename("parcel_sales").reset_index()
    found = [
        shapes_fn(c).get((int(b), int(p)))
        for c, b, p in zip(g["code"], g["block"], g["parcel"], strict=True)
    ]
    g = g[[f is not None for f in found]].copy()
    if g.empty:
        return Placed(empty, 0, total)
    found = [f for f in found if f is not None]
    g["lon"], g["lat"] = [f[0] for f in found], [f[1] for f in found]
    g["geometry"] = [f[2] for f in found]
    out = g.merge(streets, on=keys).sort_values("rank", ascending=False).reset_index(drop=True)
    return Placed(out, int(out["rank"].nunique()), total)


def _clusters(xy: np.ndarray) -> list[np.ndarray]:
    """Point groups chained by steps of at most ``MAX_GAP_M``: sales further apart than that
    are not joined by a line, however the street runs between them."""
    n = len(xy)
    seen = np.zeros(n, dtype=bool)
    out = []
    for seed in range(n):
        if seen[seed]:
            continue
        seen[seed] = True
        group, todo = [seed], [seed]
        while todo:
            i = todo.pop()
            near = np.flatnonzero(
                ~seen & (np.hypot(*(xy - xy[i]).T) <= MAX_GAP_M)
            )
            seen[near] = True
            group.extend(near.tolist())
            todo.extend(near.tolist())
        out.append(xy[group])
    return out


def _fit_curve(xy: np.ndarray) -> np.ndarray:
    """A principal curve through one cluster of sale plots, in metres.

    Starts as the plots' main axis (PCA), then repeatedly moves each vertex to the
    kernel-weighted average of the plots nearest it. Plots sit on both sides of the street,
    so the average settles near its middle; the kernel (about 55 m along the street) lets the
    line bend with a curved street without zigzagging from plot to plot. It is still only
    where sales are: a street whose sales are all on one side gets its line on that side, and
    a hairpin bend can be cut across. The dots on the plots themselves stay visible either way.
    """
    if len(xy) == 2:
        return xy
    centre = xy.mean(axis=0)
    _, axes = np.linalg.eigh(np.cov((xy - centre).T))
    axis = axes[:, -1]
    along = (xy - centre) @ axis
    extent = float(along.max() - along.min())
    if extent < 20:  # a tight knot of plots: join its extremes, no curve to fit
        return xy[[int(np.argmin(along)), int(np.argmax(along))]]
    count = int(min(80, max(2, round(extent / 35) + 1)))
    verts = centre + np.outer(np.linspace(along.min(), along.max(), count), axis)
    bandwidth = max(1.2, 55.0 / (extent / (count - 1)))  # kernel width, in vertices
    slots = np.arange(count)
    for _ in range(60):
        nearest = np.argmin(((xy[:, None, :] - verts[None, :, :]) ** 2).sum(axis=2), axis=1)
        weights = np.exp(-(((nearest[None, :] - slots[:, None]) / bandwidth) ** 2))
        total = weights.sum(axis=1)
        moved = verts.copy()
        held = total > 0.02  # a vertex no plot is near keeps its place instead of jumping
        moved[held] = (weights[held] @ xy) / total[held, None]
        if np.max(np.abs(moved - verts)) < 0.05:
            verts = moved
            break
        verts = moved
    keep = [verts[0]]
    for point in verts[1:-1]:
        if np.hypot(*(point - keep[-1])) >= 12:
            keep.append(point)
    keep.append(verts[-1])
    return np.array(keep)


def street_segments(points: list[tuple[float, float]]) -> list[list[list[float]]]:
    """Line segments ([[lon, lat], ...] each) through one street's sale-parcel centres.

    One segment per cluster of plots chained within ``MAX_GAP_M``; a lone parcel makes no
    segment at all - its dot is drawn instead. Nothing here knows where the street itself
    runs between plots; see the module docstring.
    """
    unique = list(dict.fromkeys((round(lon, 6), round(lat, 6)) for lon, lat in points))
    if len(unique) < 2:
        return []
    lon = np.array([p[0] for p in unique])
    lat = np.array([p[1] for p in unique])
    kx = 111_320.0 * math.cos(math.radians(float(lat.mean())))
    xy = np.column_stack([lon * kx, lat * 111_320.0])
    return [
        [[float(x / kx), float(y / 111_320.0)] for x, y in _fit_curve(cluster)]
        for cluster in _clusters(xy)
        if len(cluster) >= 2
    ]


def badges(parcels: pd.DataFrame, n: int = BADGES) -> pd.DataFrame:
    """Rank number for the top streets, on the parcel nearest the middle of the street.

    A real parcel, not the average point, which on a curved street can fall on another street.
    """
    rows = []
    for rank, g in parcels[parcels["rank"] <= n].groupby("rank"):
        away = (g["lon"] - g["lon"].median()) ** 2 + (g["lat"] - g["lat"].median()) ** 2
        mid = g.loc[away.idxmin()]
        rows.append(
            {"rank": int(rank), "text": str(int(rank)), "lon": mid["lon"], "lat": mid["lat"]}
        )
    return pd.DataFrame(rows, columns=["rank", "text", "lon", "lat"])


def view(
    parcels: pd.DataFrame, width: int = 900, height: int = MAP_HEIGHT
) -> tuple[float, float, float]:
    """(lat, lon, zoom) that fits the parcels, ignoring the outermost 1% on each side.

    The numbered streets are always inside: one with a single parcel in another town is part of that
    1%, and must not open out of view. A lower-ranked one can, so it does not shrink the rest.
    """
    # A stray coordinate (0,0, swapped lat/lon, another country) must not drag
    # the opening view off the town: bounds come from parcels in Israel only.
    inside = parcels[
        parcels["lon"].between(34.0, 36.7) & parcels["lat"].between(29.0, 33.6)
    ]
    if inside.empty:
        return 32.0, 34.95, 7.3
    parcels = inside
    middles = badges(parcels)
    lon0, lon1 = parcels["lon"].quantile([0.01, 0.99])
    lat0, lat1 = parcels["lat"].quantile([0.01, 0.99])
    if not middles.empty:
        lon0, lon1 = min(lon0, middles["lon"].min()), max(lon1, middles["lon"].max())
        lat0, lat1 = min(lat0, middles["lat"].min()), max(lat1, middles["lat"].max())
    lat = (lat0 + lat1) / 2
    # At zoom z the world is 512 * 2^z pixels wide; a degree of latitude is 1/cos(lat) taller.
    per_degree = 512 / 360
    spans = [
        width / (max(lon1 - lon0, 1e-4) * per_degree),
        height * math.cos(math.radians(lat)) / (max(lat1 - lat0, 1e-4) * per_degree),
    ]
    zoom = math.log2(min(spans)) - 0.35  # a little air around the edge
    return float(lat), float((lon0 + lon1) / 2), float(np.clip(zoom, 6.5, 16))


def spread(marks: pd.DataFrame, zoom: float) -> pd.DataFrame:
    """Add each badge's pixel ``offset``, moved off the badges already placed at the opening zoom.

    The best rank keeps its place just above its parcel; later ones take the nearest free spot.
    """
    w, h = 28, 24  # one badge with its border and a small gap
    spots = sorted(
        ((dx * w, dy * h - 17) for dx in range(-4, 5) for dy in range(-4, 5)),
        key=lambda s: (math.hypot(s[0], s[1] + 17), s[1], s[0]),
    )
    scale = 512 * 2**zoom / 360
    taken: list[tuple[float, float]] = []
    offsets = []
    for m in marks.sort_values("rank").to_dict("records"):
        x, y = m["lon"] * scale, -m["lat"] * scale / math.cos(math.radians(m["lat"]))
        free = (
            (dx, dy)
            for dx, dy in spots
            if all(abs(x + dx - a) >= w or abs(y + dy - b) >= h for a, b in taken)
        )
        dx, dy = next(free, spots[0])
        taken.append((x + dx, y + dy))
        offsets.append([dx, dy])
    return marks.sort_values("rank").assign(offset=offsets).reset_index(drop=True)


def _tip(r: dict, plots: int | None = None) -> dict[str, str]:
    """Hover text. ``plots`` is set for a street line (how many sale plots it joins); a dot
    instead says how many of the street's sales fell on its own parcel."""
    hood = r.get("neighbourhood")
    town = str(r["settlement"])
    where = pr.town(town)
    if isinstance(hood, str) and hood:
        where = f"{pr.neighbourhood_name(hood, town)}, {where}"
    premium = r["premium_town_pct"]
    on = (
        ("Plots with sales on the map", f"{plots:,}")
        if plots is not None
        else ("Sales on this plot", f"{int(r['parcel_sales']):,}")
    )
    return pr.tooltip(
        str(r["street"]),
        [
            ("Rank", f"#{int(r['rank'])}"),
            ("Sales on the street", f"{int(r['sales']):,}"),
            on,
            ("Against the town", pr.MISSING if pd.isna(premium) else f"{premium:+.0f}%"),
            ("Median sale", pr.full_money(r["median_amount"])),
        ],
        headline=("Street median per m²", pr.full_money(r["median_ppm"])),
        sub=where,
    )


def _fills(medians: pd.Series) -> dict:
    """Median -> colour. The scale spans ``medians``, one per street, so a street with many
    parcels does not weigh more than the rest."""
    return dict(zip(medians, colors.scale(medians), strict=True))


def line_records(parcels: pd.DataFrame, medians: pd.Series) -> list[dict]:
    """One PathLayer record per street segment, dearest street last so it is drawn on top
    (``parcels`` already runs that way, and grouping keeps first-appearance order)."""
    fills = _fills(medians)
    out = []
    for (town, street), g in parcels.groupby(["settlement", "street"], sort=False):
        first = g.iloc[0].to_dict()
        for path in street_segments(list(zip(g["lon"], g["lat"], strict=True))):
            out.append(
                {
                    "settlement": str(town),
                    "street": str(street),
                    "path": path,
                    "fill": fills[first["median_ppm"]],
                    **_tip(first, plots=len(g)),
                }
            )
    return out


def dot_records(parcels: pd.DataFrame, medians: pd.Series) -> list[dict]:
    """One small dot per sale parcel: where the sales actually are, under the street line."""
    fills = _fills(medians)
    return [
        {
            "settlement": str(r["settlement"]),
            "street": str(r["street"]),
            "lon": r["lon"],
            "lat": r["lat"],
            "fill": fills[r["median_ppm"]],
            **_tip(r),
        }
        for r in parcels.to_dict("records")
    ]


def _path_layer(records: list[dict], layer_id: str, width_m: float, min_px: float,
                max_px: float, colour, pickable: bool = False) -> pdk.Layer:
    return pdk.Layer(
        "PathLayer",
        records,
        id=layer_id,
        get_path="path",
        get_color=colour,
        get_width=width_m,  # metres, about a street's width; pixels clamp it at both zooms
        width_min_pixels=min_px,
        width_max_pixels=max_px,
        cap_rounded=True,
        joint_rounded=True,
        pickable=pickable,
        auto_highlight=pickable,
        highlight_color=[15, 15, 15, 255],
    )


def deck(
    parcels: pd.DataFrame,
    medians: pd.Series,
    selected: tuple[str, str] | None = None,
    focus: tuple[str, str] | None = None,
) -> pdk.Deck:
    """The street map. ``focus`` (town, street) zooms the opening view to
    fit that street's sale parcels; the street also gets the selected halo."""
    lines, dots = _records(parcels, medians)
    lat, lon, zoom = view(parcels)
    if focus:
        on_focus = parcels[
            parcels["settlement"].eq(focus[0]) & parcels["street"].eq(focus[1])
        ]
        if not on_focus.empty:
            lat, lon, zoom = view(on_focus)
            selected = selected or focus
    marks = spread(badges(parcels), zoom)
    # The whole clicked street, not just the segment under the cursor.
    on_street = [
        r for r in lines if selected and (r["settlement"], r["street"]) == selected
    ]
    return pdk.Deck(
        layers=[
            # The clicked street gets a white halo under everything else.
            _path_layer(on_street, "street-selected", 26, 8, 16, [255, 255, 255, 255]),
            # Dark casing, then the coloured street line on it, so pale streets still read
            # as streets against the pale basemap.
            _path_layer(lines, "street-casing", 20, 5.5, 13, [15, 15, 15, 255]),
            _path_layer(lines, LINE_LAYER, 14, 3.5, 10, "fill", pickable=True),
            # The sale plots themselves, small: the line joins these, and a street with a
            # single placed plot is only this dot.
            pdk.Layer(
                "ScatterplotLayer",
                dots,
                id=DOT_LAYER,
                get_position="[lon, lat]",
                get_fill_color="fill",
                get_line_color=[255, 255, 255, 255],
                stroked=True,
                line_width_min_pixels=1,
                get_radius=7,
                radius_min_pixels=2,
                radius_max_pixels=4.5,
                pickable=True,
            ),
            pdk.Layer(
                "TextLayer",
                marks,
                id="street-ranks",
                get_position="[lon, lat]",
                get_text="text",
                get_size=13,
                get_color=[255, 255, 255, 255],
                font_weight=700,
                get_pixel_offset="offset",
                background=True,
                get_background_color=[15, 15, 15, 255],
                background_padding=[6, 3],
                get_border_color=[255, 255, 255, 255],
                get_border_width=1.5,
            ),
        ],
        initial_view_state=pdk.ViewState(latitude=lat, longitude=lon, zoom=zoom),
        map_style=None,
        tooltip={"html": pr.TIP_HTML, "style": pr.TOOLTIP_STYLE},
    )


def legend_html(medians: pd.Series) -> str:
    """The app's gradient bar (its CSS classes) with the low, middle and high ₪/m²."""
    stops = colors.legend_stops(medians)
    if not stops:
        return ""
    bar = "".join(f"<div style='background:{c}'></div>" for _, c in stops)
    ends = (stops[0], stops[len(stops) // 2], stops[-1])
    words = ("cheaper \u00b7 ", "", " \u00b7 dearer (hotter)")
    labels = "".join(
        f"<span>{w}{pr.full_money(v)}</span>" for (v, _), w in zip(ends, words, strict=True)
    )
    return (
        "<div class='map-legend'>"
        f"<div class='legend'>{bar}</div><div class='legend-labels'>{labels}</div>"
        "<div class='legend-labels'><span>green = cheaper, red = dearer; "
        "solid colours, no half-shading</span></div></div>"
    )


def picked(state) -> tuple[str, str] | None:
    """(town, street) of the street line or dot clicked, from the chart's selection state."""
    selection = (state or {}).get("selection") or {}
    objects = selection.get("objects") or {}
    for layer in (LINE_LAYER, DOT_LAYER):
        for obj in objects.get(layer) or []:
            props = obj.get("properties") or obj
            if props.get("settlement") and props.get("street"):
                return str(props["settlement"]), str(props["street"])
    return None


def _open_street(chart_key: str) -> None:
    """A click on the map opens that street's sales below, switching town when it has to."""
    hit = picked(st.session_state.get(chart_key))
    if hit:
        st.session_state["streets_town"] = hit[0]
        # Both zoom pickers take (town, street); the one whose map does not
        # show this street resets itself when it next renders.
        st.session_state["streets_pick"] = hit
        st.session_state["streets_pick_nation"] = hit


@st.cache_data(ttl=3600, show_spinner=False)
def _placed(streets: pd.DataFrame, sales: pd.DataFrame) -> Placed:
    """Placement joins every sale to its parcel outline; recomputing it on
    each rerun is what left the previous section faded on screen."""
    return place(streets, sales)


@st.cache_data(ttl=3600, show_spinner=False)
def _records(parcels: pd.DataFrame, medians: pd.Series) -> tuple[list[dict], list[dict]]:
    """Street lines (curve fitting) and dots, cached with the parcels."""
    return line_records(parcels, medians), dot_records(parcels, medians)


def chart_key(base: str, focus: tuple[str, str] | None) -> str:
    """Key for the chart element. Streamlit keeps an existing chart's view
    state, so a changed opening view (zoom to a street, back to the town)
    only applies under a new key."""
    return base if focus is None else f"{base}__{focus[0]}__{focus[1]}"


def render(
    streets: pd.DataFrame,
    sales: pd.DataFrame,
    chart_key_base: str,
    focus: tuple[str, str] | None = None,
) -> None:
    placed = _placed(streets, sales)
    if placed.parcels.empty:
        st.info("None of these streets' sales are on a parcel with an outline, so there is no map.")
        return
    st.markdown(legend_html(streets["median_ppm"]), unsafe_allow_html=True)
    key = chart_key(chart_key_base, focus)
    # The last click on the map (from the previous run), so its street stays highlighted.
    st.pydeck_chart(
        deck(
            placed.parcels,
            streets["median_ppm"],
            picked(st.session_state.get(key)),
            focus=focus,
        ),
        height=MAP_HEIGHT,
        key=key,
        on_select=lambda: _open_street(key),
        selection_mode="single-object",
    )
    missing = placed.streets_total - placed.streets_placed
    note = f" {missing:,} of {placed.streets_total:,} streets have no parcel outline and are not on it."
    st.caption(
        "Each line is a street, coloured by its median ₪/m² (green cheaper, red dearer/hotter). "
        "Pick a street above and the map zooms to it. The line joins the "
        "building plots with a sale in the window - the small dots - so it follows the street only where "
        "sales are, and breaks across long gaps with none; it is not a surveyed street centreline. "
        "Numbers mark the top streets, as ranked in the table. Click a line to list its sales below."
        + (note if missing else "")
    )
