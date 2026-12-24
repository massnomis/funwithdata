"""Staples index: the staples basket across banners."""

from __future__ import annotations

import altair as alt
import data as D
import nav
import pandas as pd
import streamlit as st
import ui
from config import CHAIN_MIN_STORES, DIV_HIGH, DIV_LOW, DIV_MID, INDEX_MIN_ITEMS, STAPLES

SIZES = {"All chains": 1, "5+ stores": 5, "20+ stores": 20}


def render() -> None:
    ui.page_intro(
        "Staples index",
        "Which chain is cheapest for sixteen everyday items, against the national typical price.",
    )
    staples = D.staples_prices(block=False)
    if staples is None:
        with st.spinner("Collecting staples prices from about 1,500 stores…"):
            staples = D.staples_prices(block=True)
    pi = D.price_index(staples)
    if pi.index.empty:
        st.warning("The staples' prices aren't available right now. Try again in a minute.")
        return

    size = (
        st.segmented_control(
            "Chain size",
            list(SIZES),
            default="5+ stores",
            key="ix_size",
            help="Leave out small chains, where one store's prices decide the index.",
        )
        or "5+ stores"
    )
    idx = pi.index[pi.index["stores"] >= SIZES[size]].reset_index(drop=True)
    if idx.empty:
        st.info("No chains of that size.")
        return
    best, worst = idx.iloc[0], idx.iloc[-1]
    ui.answer(
        str(best["banner"]),
        "is the cheapest chain for everyday items",
        ui.markup(
            f"<b>{abs(best['vs_typical']):.1f}% below</b> the national typical on "
            f"{int(best['items'])} staples. The priciest, <b>{ui.esc(worst['banner'])}</b>, is "
            f"<b>{abs(worst['vs_typical']):.1f}% {'above' if worst['vs_typical'] > 0 else 'below'}</b>."
        ),
    )
    ui.section(
        "Chains, cheapest first",
        "Green: cheaper than typical. Red: pricier. Tap a bar for how many staples and "
        "stores it rests on.",
    )
    every = len(idx) <= 15 or st.toggle(f"Show all {len(idx)} chains", key="ix_all")
    ui.diverging_bars(
        idx if every else pd.concat([idx.head(10), idx.tail(5)]),
        label="banner",
        value="vs_typical",
        x_title="Versus the national typical price (%)",
        tooltip=[
            alt.Tooltip("banner:N", title="Chain"),
            alt.Tooltip("brand:N", title="Group"),
            alt.Tooltip("items:Q", title="Staples carried", format=","),
            alt.Tooltip("stores:Q", title="Stores", format=","),
        ],
    )

    with st.expander("Item by item, every chain", icon=":material/grid_on:"):
        ui.section(
            "Item by item",
            "Each cell: the chain's typical price for that item against the national "
            "typical. Chains in index order; empty cells are items the chain doesn't list.",
        )
        ui.ramp_legend(
            "Price vs. typical",
            "30% cheaper",
            "30% pricier",
            (DIV_LOW, DIV_MID, DIV_HIGH),
            mid="amber = typical",
        )
        cells = pi.cells[pi.cells["banner"].isin(idx["banner"])]
        x_order = [f"{e} {lbl}" for _, lbl, e in STAPLES]
        ui.heatmap(
            cells,
            x="item",
            y="banner",
            value="pct",
            x_order=x_order,
            y_order=idx["banner"].tolist(),
            tooltip=[
                alt.Tooltip("banner:N", title="Chain"),
                alt.Tooltip("item:N", title="Item"),
                alt.Tooltip("median:Q", title="Typical here (₪)", format=",.2f"),
                alt.Tooltip("typical:Q", title="National typical (₪)", format=",.2f"),
                alt.Tooltip("pct:Q", title="Difference (%)", format="+.1f"),
                alt.Tooltip("stores:Q", title="Stores", format=","),
            ],
        )

    ui.section(
        "The staples", "Picked because 650 to 1,700 stores in 35 to 60 chains list each one."
    )
    # "Cheapest" follows the site's one rule: the lowest usual price among chains with enough stores.
    t = pi.typical.copy()
    for i, bc in t["barcode"].items():
        pp = staples.get(int(bc))
        if pp is not None and not pp.empty:
            chains = D.banner_summary(pp.stores, pp.typical)
            chains = chains[chains["stores"] >= CHAIN_MIN_STORES]
            if not chains.empty:
                t.loc[i, ["cheapest", "cheapest_price"]] = [
                    chains.iloc[0]["banner"],
                    chains.iloc[0]["median"],
                ]
    st.dataframe(
        t[
            [
                "item",
                "name_he",
                "typical",
                "min",
                "max",
                "stores",
                "chains",
                "cheapest",
                "cheapest_price",
                "barcode",
            ]
        ],
        hide_index=True,
        column_config={
            "item": st.column_config.TextColumn("Item", width="medium"),
            "name_he": st.column_config.TextColumn("Name in the feeds", width="medium"),
            "typical": st.column_config.NumberColumn("Typical", format="₪%.2f"),
            "min": st.column_config.NumberColumn("Cheapest", format="₪%.2f"),
            "max": st.column_config.NumberColumn("Dearest", format="₪%.2f"),
            "stores": "Stores",
            "chains": "Chains",
            "cheapest": "Cheapest chain",
            "cheapest_price": st.column_config.NumberColumn("Usual price there", format="₪%.2f"),
            "barcode": st.column_config.NumberColumn("Barcode", format="%d"),
        },
    )
    c1, c2 = st.columns(2)
    c1.page_link(
        nav.page("basket"),
        label="Price these staples in your town (Basket)",
        icon=":material/shopping_cart:",
    )
    with st.expander("How the index works", icon=":material/help:"):
        st.markdown(
            f"""
* For each staple, the **national typical price** is the median shelf price across every store that lists it.
* For each chain, its **typical price** per item is the median across its own stores.
* The **index** is the geometric mean of (banner price ÷ national typical) over the staples the banner
  carries, × 100. Geometric, so a cheap item and an expensive one weigh the same.
* Chains carrying fewer than {INDEX_MIN_ITEMS} of the 16 staples aren't ranked.
* Shelf prices only: club cards, coupons and multi-buy deals are left out (see **Deals** on any product).
* Store prices more than 3× or under 0.35× an item's national median are treated as unit mix-ups and dropped.
* Prices refresh every few hours from the chains' own files.
* **Eilat is VAT-free.** A shelf price there is about 15% lower than the same price elsewhere, and those
  prices are included in the national typical and in this index.
* This index is a **geometric** mean. Meat & cheese uses a different figure: the average of percent gaps.
"""
        )
