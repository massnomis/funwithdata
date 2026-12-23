"""Neighbourhood prices for all of Israel: one polygon per neighbourhood, coloured by median
price per m² of apartment sales, from pipeline.hood_prices (over.org.il price-map tiles)."""

from __future__ import annotations

import gzip
import json
from pathlib import Path

import longrun
import pandas as pd
import present as pr
import pydeck as pdk
import streamlit as st

DATA = Path(__file__).resolve().parent / "history_data"


def path_for(years: int) -> Path:
    return DATA / f"hood_prices_{years}y.geojson.gz"


@st.cache_data(show_spinner=False)
def load(path: str) -> dict | None:
    p = Path(path)
    if not p.exists():
        return None
    with gzip.open(p, "rt", encoding="utf-8") as f:
        return json.load(f)


def table(collection: dict) -> pd.DataFrame:
    rows = [f["properties"] for f in collection["features"]]
    frame = pd.DataFrame(rows, columns=["id", "name", "hood", "town", "n", "med", "n0", "chg"])
    return frame


def tooltip_props(props: dict) -> dict[str, str]:
    """Plain-text fields for the hover card (pr.TIP_HTML supplies the layout)."""
    med = props.get("med")
    chg = props.get("chg")
    rows = [("Sales in the period", f"{props.get('n') or 0:,}")]
    if chg is not None:
        rows.append(("Change on the period before", f"{chg:+.0f}%"))
    return pr.tooltip(
        pr.neighbourhood_name(
            str(props.get("hood") or props.get("name") or ""), str(props.get("town") or "")
        ),
        rows,
        ("Median per m²", f"{med:,.0f} ₪" if med is not None else "too few sales"),
        sub=pr.town(str(props["town"])) if props.get("town") else "",
    )


def render(path: Path | None = None) -> None:
    years = 1
    data = load(str(path or path_for(years)))
    if data is None:
        st.info(
            "The neighbourhood price map has not been built yet. "
            "Run `python -m pipeline.hood_prices` in nadlan_prices/."
        )
        return
    meta = data.get("meta", {})
    frame = table(data)
    towns = sorted(t for t in frame["town"].dropna().unique() if t)
    c1, c2 = st.columns([2, 1])
    picked = c1.multiselect(
        "Towns (none selected = all towns)", towns, format_func=pr.town, key="hood_towns"
    )
    measure = c2.radio(
        "Colour by", ["Median ₪ per m²", "Change on the period before"], key="hood_measure"
    )
    key = "med" if measure.startswith("Median") else "chg"
    features = []
    for f in data["features"]:
        props = f["properties"]
        if picked and props.get("town") not in picked:
            continue
        features.append({**f, "properties": {**props, **tooltip_props(props)}})
    if not features:
        st.info("No neighbourhoods for that choice.")
        return
    values = pd.Series([f["properties"].get(key) for f in features], dtype="float")
    cuts = longrun.bins_for(values)
    for f in features:
        f["properties"]["colour"] = longrun.colour_for(f["properties"].get(key), cuts)
    centre = frame if not picked else frame[frame["town"].isin(picked)]
    lons, lats = [], []
    for f in features[:400]:
        ring = f["geometry"]["coordinates"][0]
        ring = ring[0] if f["geometry"]["type"] == "MultiPolygon" else ring
        lons.append(ring[0][0])
        lats.append(ring[0][1])
    layer = pdk.Layer(
        "GeoJsonLayer",
        data={"type": "FeatureCollection", "features": features},
        get_fill_color="properties.colour",
        get_line_color=[60, 60, 60, 140],
        line_width_min_pixels=0.4,
        pickable=True,
    )
    st.pydeck_chart(
        pdk.Deck(
            layers=[layer],
            initial_view_state=pdk.ViewState(
                latitude=sum(lats) / len(lats),
                longitude=sum(lons) / len(lons),
                zoom=8 if not picked else 11.5,
            ),
            map_style=None,
            tooltip={"html": pr.TIP_HTML, "style": pr.TOOLTIP_STYLE},
        ),
        height=620,
    )
    unit = "Median ₪ per m²" if key == "med" else "Change on the period before, %"
    st.markdown(longrun.legend_html(cuts, unit), unsafe_allow_html=True)
    priced = int(centre["med"].notna().sum())
    st.caption(
        f"{len(centre):,} neighbourhoods, {priced:,} with a median price for apartment sales in "
        f"the last {meta.get('years', years)} year(s). Grey means too few sales. "
        "Source: Tax Authority deals as aggregated by over.org.il "
        "(price-map tiles, neighbourhood level)."
    )
    top = centre.dropna(subset=["med"]).sort_values("med", ascending=False)
    top = top.assign(town_disp=[pr.town(t) for t in top["town"]])
    st.dataframe(
        top[["hood", "town_disp", "med", "n", "chg"]].rename(
            columns={
                "hood": "Neighbourhood",
                "town_disp": "Town",
                "med": "Median ₪/m²",
                "n": "Sales",
                "chg": "Change %",
            }
        ),
        hide_index=True,
        width="stretch",
    )
