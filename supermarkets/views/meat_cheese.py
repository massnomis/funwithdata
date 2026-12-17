"""Meat & cheese: beef and cheese per kilo, banner by banner."""

from __future__ import annotations

import altair as alt
import data as D
import meat_cheese as MC
import streamlit as st
import ui


@st.cache_data(ttl=6 * 3600, show_spinner=False)
def _load(aisle: str):
    return MC.load(aisle)


def render() -> None:
    ui.page_intro(
        "Meat & cheese",
        "Beef and cheese priced per kilo at every banner. Each banner is scored on the same "
        "products by the average of its percent gaps (not the geometric staples index): "
        "100 is the national typical price per kilo, 95 means 5% cheaper on average. "
        "Eilat prices are VAT-free, about 15% lower, and are included.",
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
        st.info(
            f"No {name} products with a known pack size came back right now. "
            "Try again in a few minutes."
        )
        return

    idx = MC.banner_index(rows)
    if idx.empty:
        st.info(
            f"No banner carries at least {MC.MIN_PRODUCTS} of the {name} products, "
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
                "Banners ranked",
                f"{len(idx)}",
                f"Banners selling at least {MC.MIN_PRODUCTS} of these products.",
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
        "Index by banner",
        "Average percent gap, not the geometric staples index. Green: cheaper than typical. "
        "Red: pricier. Each banner is compared only on the products it sells, so check the "
        "product count before reading too much into a gap.",
    )
    ui.diverging_bars(
        idx,
        label="banner",
        value="vs_typical",
        x_title="Versus the national typical price per kilo (%)",
        tooltip=[
            alt.Tooltip("banner:N", title="Banner"),
            alt.Tooltip("brand:N", title="Group"),
            alt.Tooltip("index:Q", title="Index", format=".1f"),
            alt.Tooltip("products:Q", title="Products compared", format=","),
            alt.Tooltip("stores:Q", title="Stores", format=","),
        ],
    )

    ui.section(
        "Price by store",
        f"Each store's average gap to the national typical price per kilo for {name}, over the "
        f"products it lists (at least {MC.MIN_STORE_PRODUCTS}). Towns are shaded by their typical "
        "store; hover a dot for one store.",
    )
    stores = MC.store_index(rows).drop(columns="products").rename(columns={"vs_typical": "vs"})
    meta = D.stores_df().drop_duplicates("store_id")
    stores = stores.merge(meta, on="store_id", how="left")
    if stores.empty or not ui.gap_map(
        stores,
        key=f"mc_map_{aisle}",
        title=f"Typical {name} price per kilo in the area",
    ):
        st.caption("No stores with a known location list enough of these products.")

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
            "cheapest_banner": "Cheapest banner",
            "cheapest_store": "Cheapest store",
            "stores": st.column_config.NumberColumn("Stores", format="localized"),
        },
    )
    st.caption(
        "Per-kilo prices are the shelf price divided by the pack's weight in the chain's file. "
        "Products are the most widely listed matches for each search word."
    )
