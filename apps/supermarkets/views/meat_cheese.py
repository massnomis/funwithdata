"""Meat & cheese: beef and cheese per kilo, banner by banner."""

from __future__ import annotations

import altair as alt
import data as D
import meat_cheese as MC
import nav
import streamlit as st
import ui


@st.cache_data(ttl=6 * 3600, show_spinner=False)
def _load(aisle: str):
    return MC.load(aisle)


def render() -> None:
    ui.page_intro(
        "Meat & cheese",
        "Beef and cheese per kilo at every chain. 100 is the national typical price; 95 means 5% "
        "cheaper. Includes Eilat, which is VAT-free (about 15% lower).",
    )
    labels = {key: spec["label"] for key, spec in MC.AISLES.items()}
    aisle = (
        st.segmented_control(
            "Aisle",
            list(labels),
            default="beef",
            format_func=labels.get,
            key="mc_aisle",
        )
        or "beef"
    )
    name = labels[aisle].lower()

    with st.spinner(f"Pricing {name} per kilo at every store…"):
        rows, products = _load(aisle)
    if rows.empty:
        ui.waiting(
            "Meat and cheese prices aren't in yet",
            "The chains haven't returned enough per-kilo prices just now. Try again in a few minutes, or:",
            [
                (nav.page("prices"), "Compare a product", ":material/sell:"),
                (nav.page("index"), "Cheapest chains", ":material/leaderboard:"),
                (nav.page("wholesale"), "Wholesale prices", ":material/agriculture:"),
            ],
        )
        return

    idx = MC.banner_index(rows)
    if idx.empty:
        st.info(
            f"No chain carries at least {MC.MIN_PRODUCTS} of the {name} products, "
            "so there is nothing to rank yet."
        )
        return

    best, worst = idx.iloc[0], idx.iloc[-1]
    gap = (worst["index"] / best["index"] - 1) * 100
    ui.hero(
        f"{best['index']:.0f}",
        f"{best['banner']}: the cheapest for {name} per kilo",
        ui.markup(
            f"<b>{abs(best['vs_typical']):.1f}% below</b> the national typical across the "
            f"{int(best['products'])} {name} products it sells · the priciest, "
            f"<b>{ui.esc(worst['banner'])}</b>, sits at {worst['index']:.0f}"
        ),
    )
    ui.stat_tiles(
        [
            ("Products compared", f"{len(products)}", f"{labels[aisle]} products priced per kilo."),
            (
                "Chains ranked",
                f"{len(idx)}",
                f"Chains selling at least {MC.MIN_PRODUCTS} of these products.",
            ),
            ("Cheapest", f"{best['index']:.1f}", best["banner"]),
            (
                "Priciest vs cheapest",
                f"+{gap:.0f}%",
                "Same products, priciest banner against cheapest.",
            ),
        ]
    )

    ui.section(
        "Index by chain",
        "Average gap to the typical price, on the products each chain sells. "
        "Check the product count: a few products can swing it.",
    )
    ui.diverging_bars(
        idx,
        label="banner",
        value="vs_typical",
        x_title="Versus the national typical price per kilo (%)",
        tooltip=[
            alt.Tooltip("banner:N", title="Chain"),
            alt.Tooltip("brand:N", title="Group"),
            alt.Tooltip("index:Q", title="Index", format=".1f"),
            alt.Tooltip("products:Q", title="Products compared", format=","),
            alt.Tooltip("stores:Q", title="Stores", format=","),
        ],
    )

    ui.section(
        "Price by town",
        f"Each town's average gap to the national typical price per kilo for {name}, over the "
        f"products its stores list (at least {MC.MIN_STORE_PRODUCTS}). Hover an area for its "
        "typical and cheapest store.",
    )
    stores = MC.store_index(rows).drop(columns="products").rename(columns={"vs_typical": "vs"})
    meta = D.stores_df().drop_duplicates("store_id")
    stores = stores.merge(meta, on="store_id", how="left")
    if stores.empty or not ui.gap_map(
        stores,
        key=f"mc_map_{aisle}",
        title=f"Typical {name} price per kilo in the area",
    ):
        st.caption("No stores in a mapped town list enough of these products.")

    ui.section(
        "Products",
        "Each product's typical price per kilo across the chains, and where it is cheapest.",
    )
    st.dataframe(
        products,
        hide_index=True,
        width="stretch",
        column_config={
            "product": st.column_config.TextColumn("Product", width="large"),
            "typical_kg": st.column_config.NumberColumn("Typical ₪/kg", format="₪%.2f"),
            "cheapest_kg": st.column_config.NumberColumn("Lowest ₪/kg", format="₪%.2f"),
            "cheapest_banner": "Cheapest chain",
            "cheapest_store": "Cheapest store",
            "stores": st.column_config.NumberColumn("Stores", format="localized"),
        },
    )
    st.caption(
        "Per-kilo prices are the shelf price divided by the pack's weight in the chain's file. "
        "Products are the most widely listed matches for each search word."
    )
