"""Popular items: stocked by the most stores, price spread, add to basket.
Plus neighbourhood costs for the same popular basket."""

from __future__ import annotations

import statistics
from collections import defaultdict

import catalog as C
import hoods
import nav
import pandas as pd
import streamlit as st
import ui


def _popular(limit: int = 100) -> pd.DataFrame:
    df = C.products()
    if df.empty:
        return df
    return df.sort_values(["stores", "banners"], ascending=False).head(limit).reset_index(drop=True)


def render() -> None:
    ui.section(
        "Popular items",
        "Collected everyday products stocked by the most stores first. We "
        "have no sales figures, so popular means widely stocked, not "
        "best-selling.",
    )
    top = _popular(100)
    if top.empty:
        st.info("The catalogue has not been collected yet. Try again later.")
        return
    full = C.products().sort_values(["stores", "banners"], ascending=False)
    cats = ["All aisles"] + sorted(full["category"].dropna().unique().tolist())
    picked = st.pills("Aisle", cats, default="All aisles", key="pop_cat")
    shown = top if picked in (None, "All aisles") else full[full["category"] == picked].head(100).reset_index(drop=True)
    table = shown.assign(
        rank=range(1, len(shown) + 1),
        spread=lambda d: ((d["max"] / d["min"] - 1) * 100).round(1),
    )[["rank", "name", "stores", "banners", "typical", "min", "max", "spread",
       "cheapest_banner", "cheapest_city"]]
    event = st.dataframe(
        table.rename(columns={
            "rank": "#", "name": "Product", "stores": "Stores", "banners": "Chains",
            "typical": "Typical ₪", "min": "Cheapest ₪", "max": "Dearest ₪",
            "spread": "Spread %", "cheapest_banner": "Cheapest store chain",
            "cheapest_city": "Town",
        }),
        hide_index=True, width="stretch", on_select="rerun", selection_mode="single-row",
        key="pop_table",
    )
    rows = event.selection.rows if event and event.selection else []
    if rows:
        row = shown.iloc[rows[0]]
        if st.button(f"Add to basket: {row['name']}", type="primary"):
            nav.basket_add(int(row["barcode"]), str(row["name"]))
            st.toast("Added to basket")
    _neighbourhoods(top.head(20))


def _neighbourhoods(top: pd.DataFrame) -> None:
    ui.section(
        "Neighbourhood shopping costs",
        "The same 20 most popular items in every neighbourhood: median "
        "estimated basket, green cheaper, red dearer. Missing items are "
        "estimated at the national typical price; stores carrying under "
        "half the basket and stores with no mapped neighbourhood are left "
        "out, never guessed.",
    )
    matrix = C.store_prices()
    hood_of = hoods.store_hoods()
    polys = hoods.polygons()
    if matrix.empty or not hood_of or polys.empty:
        st.info("Neighbourhood costs are not collected yet.")
        return
    typical = {int(r.barcode): float(r.typical) for r in top.itertuples() if r.typical}
    sub = matrix[matrix["barcode"].astype("int64").isin(typical)]
    per_store: dict[str, dict[int, float]] = defaultdict(dict)
    for bc, sid, price in zip(sub["barcode"], sub["store_id"], sub["price"], strict=False):
        if price and float(price) > 0:
            per_store[str(sid)][int(bc)] = float(price)
    by_hood: dict[int, list[float]] = defaultdict(list)
    for sid, prices in per_store.items():
        if len(prices) < max(1, len(typical) // 2) or sid not in hood_of:
            continue
        by_hood[hood_of[sid]].append(sum(prices.get(b, t) for b, t in typical.items()))
    if not by_hood:
        st.info("No neighbourhood has enough compared stores yet.")
        return
    rows = [
        {"hood": h, "stores": len(v), "median_total": round(statistics.median(v), 2),
         "cheapest_total": round(min(v), 2)}
        for h, v in by_hood.items()
    ]
    frame = pd.DataFrame(rows).merge(polys[["hood", "name", "settlement"]], on="hood", how="left")
    frame = frame.sort_values("median_total", ignore_index=True)
    typical_total = sum(typical.values())
    frame["vs_typical"] = ((frame["median_total"] / typical_total - 1) * 100).round(1)
    lo, hi = frame["median_total"].min(), frame["median_total"].max()
    frame["_fill"] = [
        ui.diverging_rgb(v, limit=max(1.0, (hi - lo) / 2)) if hi > lo else ui.diverging_rgb(0, 1)
        for v in frame["median_total"] - (lo + hi) / 2
    ]
    tip = {
        "title": "{name} · {settlement}",
        "rows": [("Median basket", "₪{median_total}"), ("Stores", "{stores}")],
        "sub": "Green cheaper, red dearer",
    }
    ui.map_deck(
        ui.hood_choropleth(frame, tooltip=tip, polygons=polys, carry=("median_total",)),
        height=520, key="pop_hood_map",
    )
    st.dataframe(
        (frame if len(frame) <= 20 else pd.concat([frame.head(15), frame.tail(5)]))[
            ["name", "settlement", "stores", "median_total", "cheapest_total", "vs_typical"]
        ].rename(columns={
            "name": "Neighbourhood", "settlement": "Town", "stores": "Stores",
            "median_total": "Median basket ₪", "cheapest_total": "Cheapest store ₪",
            "vs_typical": "vs typical %",
        }),
        hide_index=True, width="stretch",
    )
