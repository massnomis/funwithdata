"""Neighbourhood prices for all of Israel: one polygon per neighbourhood, coloured by median
price per m² of apartment sales, from pipeline.hood_prices (over.org.il price-map tiles)."""

from __future__ import annotations

import gzip
import json
from pathlib import Path

import colors
import longrun
import pandas as pd
import present as pr
import pydeck as pdk
import streamlit as st

DATA = Path(__file__).resolve().parent / "history_data"


def path_for(years: int) -> Path:
    return DATA / f"hood_prices_{years}y.geojson.gz"


@st.cache_data(ttl=3600, show_spinner=False)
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
            "The neighbourhood price map is not available right now. "
            "Town prices are on the Map and Rankings views meanwhile."
        )
        return
    meta = data.get("meta", {})
    frame = table(data)
    towns = sorted(t for t in frame["town"].dropna().unique() if t)
    c1, c2 = st.columns([2, 1])
    picked = c1.multiselect(
        "Towns (none selected = all towns)", towns, format_func=pr.town, key="hood_towns", persist_state="session"
    )
    measure = c2.radio(
        "Colour by", ["Median ₪ per m²", "Change on the period before"], key="hood_measure", persist_state="session"
    )
    key = "med" if measure.startswith("Median") else "chg"
    features = []
    for f in data["features"]:
        props = f["properties"]
        if picked and props.get("town") not in picked:
            continue
        features.append({**f, "properties": {**props, **tooltip_props(props)}})
    if not features:
        st.info("No neighbourhoods for that choice. Clear the town selection to see all towns.")
        return
    values = pd.Series([f["properties"].get(key) for f in features], dtype="float")
    cuts = longrun.bins_for(values)
    # Canonical green -> red both ways: price cheaper green / dearer red;
    # change falling green / rising red.
    palette = [list(c) for c in colors.DIVERGING] if key == "chg" else None
    for f in features:
        f["properties"]["colour"] = longrun.colour_for(f["properties"].get(key), cuts, palette)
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
        get_line_color=[255, 255, 255, 255],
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
    words = ("cheaper", "dearer") if key == "med" else ("falling", "rising")
    st.markdown(longrun.legend_html(cuts, unit, palette, words), unsafe_allow_html=True)
    priced = int(centre["med"].notna().sum())
    st.caption(
        f"{len(centre):,} neighbourhoods, {priced:,} with a median price for apartment sales in "
        f"the last {meta.get('years', years)} year(s). Grey means too few sales. "
        "Source: Tax Authority deals as aggregated by over.org.il "
        "(price-map tiles, neighbourhood level)."
    )
    st.markdown("**By town, then neighbourhood**")
    st.dataframe(
        by_town(centre[centre["med"].notna()]).sort_values(
            "Sales", key=lambda c: pd.to_numeric(c.str.replace(",", ""), errors="coerce"), ascending=False
        ),
        hide_index=True,
        width="stretch",
        column_config={
            c: st.column_config.TextColumn(alignment="center")
            for c in ("Median ₪/m²", "Sales", "Change %")
        },
    )
    st.caption(
        "Sales is the number of apartment sales behind each median. Where it is small the median "
        "is a weak guide. The source gives one median per neighbourhood, not one per unit size, so "
        "there is no neighbourhood-by-size split here; Sales → By size and age has sizes by town."
    )


def by_town(frame: pd.DataFrame) -> pd.DataFrame:
    """Neighbourhood rows ordered town by town (English name), then neighbourhood, with sample size.

    Neighbourhoods with no median stay in the list (Sales shows how few deals there were) so a
    thin place is visible instead of missing."""
    f = frame.copy()
    f["town_disp"] = [pr.town(t) for t in f["town"]]
    f["hood_disp"] = [
        pr.neighbourhood_name(str(h or ""), str(t or ""))
        for h, t in zip(f["hood"], f["town"], strict=True)
    ]
    f = f.sort_values(["town_disp", "hood_disp"], kind="stable")
    return pd.DataFrame(
        {
            "Town": f["town_disp"].to_numpy(),
            "Neighbourhood": f["hood_disp"].to_numpy(),
            "Median ₪/m²": [pr.MISSING if pd.isna(v) else f"{v:,.0f}" for v in f["med"]],
            "Sales": [f"{int(n or 0):,}" for n in f["n"]],
            "Change %": [pr.MISSING if pd.isna(v) else f"{v:+.0f}%" for v in f["chg"]],
        }
    )
