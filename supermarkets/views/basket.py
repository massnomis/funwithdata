"""Basket: price a shopping list across banners and stores."""
from __future__ import annotations

import math

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

import data as D
import nav
import ui
from config import STAPLE_EMOJI, STAPLE_LABELS
from osm_client import OSMError

ANYWHERE = "Anywhere in Israel"


def _adder() -> None:
    with st.container(border=True):
        st.markdown("**Add a product**")
        q = st.text_input("Product", key="bk_query", label_visibility="collapsed", icon=":material/search:",
                          placeholder="Search in Hebrew or paste a barcode")
        if not q.strip():
            return
        try:
            with st.spinner("Searching…"):
                res = D.search_products(q).head(25)
        except OSMError as err:
            ui.report_error(err, "the search")
            return
        if res.empty:
            st.caption("No match. Try a shorter word.")
            return
        c1, c2, c3 = st.columns([5, 1, 1.4], vertical_alignment="bottom")
        pick = c1.selectbox("Match", res.index, key=f"bk_pick_{q}", label_visibility="collapsed",
                            format_func=lambda i: f"{res.loc[i, 'name']}  ·  {res.loc[i, 'barcode']}")
        qty = c2.number_input("Qty", 1, 50, 1, key=f"bk_qty_{q}")
        if c3.button("Add", icon=":material/add:", type="primary", key=f"bk_add_{q}", width="stretch"):
            row = res.loc[pick]
            bc = int(row["barcode"])
            label = f"{STAPLE_EMOJI[bc]} {STAPLE_LABELS[bc]}" if bc in STAPLE_LABELS else row["name"]
            nav.basket_add(bc, label, int(qty))
            st.toast(f"Added {label}", icon=":material/shopping_cart:")
            st.rerun()


def _editor() -> None:
    items = nav.basket()
    df = pd.DataFrame(items)[["label", "qty", "barcode"]]
    df.insert(0, "remove", False)
    edited = st.data_editor(
        df, hide_index=True, key=f"bk_editor_{len(items)}_{sum(int(i['barcode']) for i in items) % 99991}",
        column_config={
            "remove": st.column_config.CheckboxColumn("✕", help="Tick to remove", width="small"),
            "label": st.column_config.TextColumn("Item", disabled=True, width="large"),
            "qty": st.column_config.NumberColumn("Qty", min_value=1, max_value=50, step=1, width="small"),
            "barcode": st.column_config.NumberColumn("Barcode", format="%d", disabled=True),
        },
    )
    new = [{"barcode": int(r.barcode), "label": r.label, "qty": int(r.qty or 1)}
           for r in edited.itertuples() if not r.remove]
    if new != items:
        st.session_state["basket"] = new
        st.rerun()


def render() -> None:
    ui.page_intro("Basket", "Build a shopping list and find where the whole basket costs least: which banner "
                  "is cheapest overall, and which store in your town.")

    left, right = st.columns([3, 2], gap="large")
    with left:
        _adder()
    with right, st.container(border=True):
        st.markdown("**Quick start**")
        b1, b2 = st.columns(2)
        if b1.button("Load the 16 staples", icon=":material/playlist_add:", width="stretch"):
            nav.basket_load_staples()
            st.rerun()
        if b2.button("Clear basket", icon=":material/delete_sweep:", width="stretch", disabled=not nav.basket()):
            nav.basket_clear()
            st.rerun()
        st.caption("Add items from here or from any product's Price check page.")

    items = nav.basket()
    if not items:
        st.info("Your basket is empty. Load the staples or add products to compare.",
                icon=":material/shopping_cart:")
        return

    ui.section(f"Your basket · {len(items)} item{'s' if len(items) != 1 else ''}")
    _editor()

    barcodes = [int(it["barcode"]) for it in items]
    with st.spinner(f"Pricing {len(barcodes)} items at every store…"):
        prices = D.many_product_prices(barcodes)
    missing = [it["label"] for it in items if int(it["barcode"]) not in prices]
    if missing:
        st.warning("Couldn't load prices for: " + ", ".join(missing), icon=":material/warning:")
    res = D.compute_basket(items, prices)
    if res.stores.empty:
        st.warning("No store lists any of these items right now.")
        return

    towns = (res.stores[res.stores["city"] != ""].groupby("city")["store_id"].count()
             .sort_values(ascending=False))
    c1, c2 = st.columns([3, 2], vertical_alignment="bottom")
    where = c1.selectbox("Where are you shopping?", [ANYWHERE] + towns.index.tolist(), key="bk_town",
                         format_func=lambda c: c if c == ANYWHERE else f"{c} · {towns[c]} stores")
    n = res.n_items
    default_min = max(1, math.ceil(n * 0.75))
    min_items = c2.slider("Compare stores that carry at least", 1, n, value=min(default_min, n),
                          key=f"bk_min_{n}", format=f"%d of {n} items",
                          help="Few stores list every item of a long basket. Items a store doesn't list are "
                               "counted at their national typical price, so stores stay comparable.") if n > 1 else 1
    local = res.stores if where == ANYWHERE else res.stores[res.stores["city"] == where]
    place = "in Israel" if where == ANYWHERE else f"in {where}"
    pool = local[local["carried"] >= min_items].sort_values(["est_total", "carried"], ascending=[True, False])

    if pool.empty:
        best_cov = int(local["carried"].max())
        ui.hero(f"{best_cov} of {n}", f"items is the most any store {place} carries",
                "Lower the 'carry at least' setting, remove a rarely stocked item, or widen the town.")
    else:
        best = pool.iloc[0]
        saving = (1 - best["est_total"] / res.typical_total) * 100 if res.typical_total else np.nan
        cover = ("carries everything" if best["carried"] == n else
                 f"carries {int(best['carried'])} of {n}; the rest counted at typical prices")
        sub = (f"at <b>{ui.esc(best['banner'])}</b>, {ui.rtl(best['store_name'])}"
               + (f", {ui.rtl(best['city'])}" if best["city"] else "")
               + f" ({cover}) · the same basket at typical prices: <b>{ui.ils(res.typical_total)}</b>")
        if np.isfinite(saving) and saving > 0.5:
            sub += (f" · <span class='good'>you save {ui.ils(res.typical_total - best['est_total'])} "
                    f"({saving:.0f}%)</span>")
        ui.hero(ui.ils(best["est_total"]), f"cheapest basket {place}", sub)

        priciest = pool.iloc[-1]
        full = int((local["carried"] == n).sum())
        ui.stat_tiles([
            ("Typical basket", ui.ils(res.typical_total), "Sum of each item's national typical price × quantity."),
            ("Most expensive store", ui.ils(priciest["est_total"]), f"{priciest['banner']}, {priciest['store_name']}"),
            ("Cheapest vs dearest", ui.ils(priciest["est_total"] - best["est_total"]),
             "What you'd save at the cheapest store versus the most expensive one compared."),
            ("Stores compared", f"{len(pool):,}", f"{full:,} {place} list every item."),
        ])

        banners = D.banner_baskets(pool, res.typical_total)
        ui.section("Basket total by banner", "Line: cheapest to dearest store of the banner; dot and label: "
                   "its typical basket. Dashed: the basket at national typical prices.")
        ui.range_chart(
            banners.head(30), x_title="Basket total (₪)", reference=res.typical_total, reference_label="typical",
            tooltip=[alt.Tooltip("banner:N", title="Banner"), alt.Tooltip("stores:Q", title="Stores"),
                     alt.Tooltip("carried:Q", title=f"Items listed (median, of {n})", format=".0f"),
                     alt.Tooltip("min:Q", title="Cheapest store (₪)", format=",.2f"),
                     alt.Tooltip("median:Q", title="Typical store (₪)", format=",.2f"),
                     alt.Tooltip("max:Q", title="Dearest store (₪)", format=",.2f"),
                     alt.Tooltip("vs_typical:Q", title="vs. typical (%)", format="+.1f")],
        )
        if len(banners) > 30:
            st.caption(f"The 30 cheapest of {len(banners)} banners.")

        ui.section("Cheapest stores", f"The 50 cheapest stores {place}. 'Missing' items are counted at their "
                   "national typical price.")
        top = pool.head(50).copy()
        top["vs_typical"] = (top["est_total"] / res.typical_total - 1) * 100
        st.dataframe(
            top[["est_total", "vs_typical", "carried", "banner", "store_name", "address", "city", "missing"]],
            hide_index=True,
            column_config={
                "est_total": st.column_config.NumberColumn("Basket", format="₪%.2f"),
                "vs_typical": st.column_config.NumberColumn("vs. typical", format="%+.1f%%"),
                "carried": st.column_config.ProgressColumn("Items listed", format=f"%d of {n}",
                                                           min_value=0, max_value=n),
                "banner": "Banner", "store_name": "Store", "address": "Address", "city": "Town",
                "missing": "Missing",
            },
        )

    ui.section("Item by item", "Each item's typical price and the banner where it's cheapest (by that "
               "banner's typical price).")
    items_df = res.items.copy()
    items_df["line"] = items_df["typical"] * items_df["qty"]
    st.dataframe(
        items_df[["label", "qty", "typical", "line", "cheapest_banner", "cheapest_price", "stores"]],
        hide_index=True,
        column_config={
            "label": st.column_config.TextColumn("Item", width="large"), "qty": "Qty",
            "typical": st.column_config.NumberColumn("Typical", format="₪%.2f"),
            "line": st.column_config.NumberColumn("× qty", format="₪%.2f"),
            "cheapest_banner": "Cheapest at",
            "cheapest_price": st.column_config.NumberColumn("There", format="₪%.2f"),
            "stores": st.column_config.NumberColumn("Stores selling", format="%d"),
        },
    )
