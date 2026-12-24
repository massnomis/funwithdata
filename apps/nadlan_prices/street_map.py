"""Map of the expensive streets: every building sold on a street, coloured by the street's median ₪/m².

There is no street line in the data, so a street is drawn as the parcels its sales fall on: the sale's
gush and helka give the outline from history_data/parcels. Sales whose parcel has no outline are left
off, and ``Placed`` says how many streets that leaves without any position.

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
PARCEL_LAYER, DOT_LAYER = "street-parcels", "street-dots"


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


def _tip(r: dict) -> dict[str, str]:
    hood = r.get("neighbourhood")
    town = str(r["settlement"])
    where = pr.town(town)
    if isinstance(hood, str) and hood:
        where = f"{pr.neighbourhood_name(hood, town)}, {where}"
    premium = r["premium_town_pct"]
    return pr.tooltip(
        str(r["street"]),
        [
            ("Rank", f"#{int(r['rank'])}"),
            ("Sales on the street", f"{int(r['sales']):,}"),
            ("Sales on this parcel", f"{int(r['parcel_sales']):,}"),
            ("Against the town", pr.MISSING if pd.isna(premium) else f"{premium:+.0f}%"),
            ("Median sale", pr.full_money(r["median_amount"])),
        ],
        headline=("Street median per m²", pr.full_money(r["median_ppm"])),
        sub=where,
    )


def features(parcels: pd.DataFrame, medians: pd.Series) -> list[dict]:
    """GeoJSON features with the street's colour and hover text. The scale spans ``medians``, one per
    street, so a street with many parcels does not weigh more than the rest."""
    fills = dict(zip(medians, colors.scale(medians), strict=True))
    return [
        {
            "type": "Feature",
            "geometry": r["geometry"],
            "properties": {
                "settlement": str(r["settlement"]),
                "street": str(r["street"]),
                "lon": r["lon"],
                "lat": r["lat"],
                "fill": fills[r["median_ppm"]],
                **_tip(r),
            },
        }
        for r in parcels.to_dict("records")
    ]


def deck(
    parcels: pd.DataFrame, medians: pd.Series, selected: tuple[str, str] | None = None
) -> pdk.Deck:
    feats = features(parcels, medians)
    lat, lon, zoom = view(parcels)
    marks = spread(badges(parcels), zoom)
    # Every parcel of the clicked street, not just the one under the cursor.
    on_street = [
        f
        for f in feats
        if selected
        and (f["properties"]["settlement"], f["properties"]["street"]) == selected
    ]
    return pdk.Deck(
        layers=[
            # A parcel is about a pixel wide on a whole-town view: the dots keep it visible there, and
            # the outlines take over on zooming in.
            pdk.Layer(
                "ScatterplotLayer",
                [f["properties"] for f in feats],
                id=DOT_LAYER,
                get_position="[lon, lat]",
                get_fill_color="fill",
                get_radius=9,
                radius_min_pixels=3.5,
                radius_max_pixels=9,
                pickable=True,
            ),
            pdk.Layer(
                "GeoJsonLayer",
                {"type": "FeatureCollection", "features": feats},
                id=PARCEL_LAYER,
                filled=True,
                stroked=True,
                get_fill_color="properties.fill",
                get_line_color=[20, 20, 20, 200],
                get_line_width=0.7,  # metres, so it never blackens the dots on a whole-town view
                pickable=True,
                auto_highlight=True,
                highlight_color=[255, 255, 255, 80],
            ),
            # The clicked street as one shape: all its parcels lit together, with a white outline.
            pdk.Layer(
                "GeoJsonLayer",
                {"type": "FeatureCollection", "features": on_street},
                id="street-selected",
                filled=True,
                stroked=True,
                get_fill_color=[255, 255, 255, 90],
                get_line_color=[255, 255, 255, 255],
                get_line_width=2,
                line_width_min_pixels=2,
                pickable=False,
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
                get_background_color=[15, 15, 15, 235],
                background_padding=[6, 3],
                get_border_color=[255, 255, 255, 230],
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
    labels = "".join(f"<span>{pr.full_money(v)}</span>" for v, _ in ends)
    return f"<div class='legend'>{bar}</div><div class='legend-labels'>{labels}</div>"


def picked(state) -> tuple[str, str] | None:
    """(town, street) of the parcel or dot clicked, from the chart's selection state."""
    selection = (state or {}).get("selection") or {}
    objects = selection.get("objects") or {}
    for layer in (PARCEL_LAYER, DOT_LAYER):
        for obj in objects.get(layer) or []:
            props = obj.get("properties") or obj
            if props.get("settlement") and props.get("street"):
                return str(props["settlement"]), str(props["street"])
    return None


def _open_street(chart_key: str) -> None:
    """A click on the map opens that street's sales below, switching town when it has to."""
    hit = picked(st.session_state.get(chart_key))
    if hit:
        st.session_state["streets_town"], st.session_state["streets_pick"] = hit


def render(streets: pd.DataFrame, sales: pd.DataFrame, chart_key: str) -> None:
    placed = place(streets, sales)
    if placed.parcels.empty:
        st.info("None of these streets' sales are on a parcel with an outline, so there is no map.")
        return
    st.markdown(legend_html(streets["median_ppm"]), unsafe_allow_html=True)
    # The last click on the map (from the previous run), so its street stays highlighted.
    st.pydeck_chart(
        deck(placed.parcels, streets["median_ppm"], picked(st.session_state.get(chart_key))),
        height=MAP_HEIGHT,
        key=chart_key,
        on_select=lambda: _open_street(chart_key),
        selection_mode="single-object",
    )
    missing = placed.streets_total - placed.streets_placed
    note = f" {missing:,} of {placed.streets_total:,} streets have no parcel outline and are not on it."
    st.caption(
        "Each shape is a building plot with a sale in the window, coloured by its whole street's median "
        "₪/m² (red is dearest). Numbers mark the top streets, as ranked in the table. Click one to list "
        "its sales below." + (note if missing else "")
    )
