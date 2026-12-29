"""Deals: the deepest discounts we can find right now."""

from __future__ import annotations

import altair as alt
import catalog as C
import data as D
import nav
import numpy as np
import pandas as pd
import produce as P
import streamlit as st
from views import rows
import ui
from categories import CATEGORIES, CATEGORY_EMOJI, category_name
from config import INK_2


def _status() -> bool:
    if not C.products().empty:
        age = C.built_age()
        note = f"Scanned {age:.0f} h ago" if age is not None and age >= 1 else "Scanned just now"
        if C.is_building():
            note += " · rescanning now"
        st.caption(
            f"{note}: the most widely sold products in every aisle, at every store, plus the big chains' "
            "promotions on the most popular of them; fruit & veg from the In-season data."
        )
        return True
    s = C.STATUS
    if C.is_building() and s.total:
        st.progress(
            s.progress,
            text=f"Scanning for the first time: {s.step.lower()}… {s.done:,} of {s.total:,}",
        )
    else:
        ui.waiting(
            "Deals are being collected",
            "We're checking the most sold products at every store for unusually low prices. This page fills in on its own, usually within half an hour.",
            [
                (nav.page("prices"), "Compare a product", ":material/sell:"),
                (nav.page("index"), "Cheapest chains", ":material/leaderboard:"),
                (nav.page("wholesale"), "Wholesale prices", ":material/agriculture:"),
            ],
        )
        rows.meanwhile()
    return False


def _bargains(min_off: float) -> pd.DataFrame:
    """Store-level prices far under typical: packaged goods and produce."""
    parts = []
    sd = C.store_deals()
    if not sd.empty:
        # Only prices other stores back up (see catalog.store_deals): a lone price far under
        # everyone else's is more often a typo or a clearance than a real bargain.
        # Each catalog product is one package; label the denominator so meat and
        # packaged goods read in the same unit vocabulary as produce (/kg, /unit).
        sd = sd[sd["confirmed"]].assign(unit="/unit", kind="product")
        parts.append(
            sd[
                [
                    "barcode",
                    "name",
                    "name_en",
                    "category",
                    "price",
                    "typical",
                    "off",
                    "save",
                    "banner",
                    "brand",
                    "store_name",
                    "store_en",
                    "city",
                    "city_en",
                    "address",
                    "feed_at",
                    "products",
                    "agree",
                    "area_id",
                    "store_id",
                    "unit",
                    "kind",
                    "last_changed",
                ]
            ].rename(columns={"last_changed": "updated"})
        )
    pdeals = P.deals(min_off=min_off)
    if not pdeals.empty:
        # Same rule as for packaged goods: backed by another store, not a typo-deep cut, and
        # priced by the store within the last year.
        pdeals = pdeals.assign(agree=C._agreeing_stores(pdeals))
        pdeals = pdeals[
            (pdeals["agree"] >= C.MIN_AGREE)
            & (pdeals["off"] <= C.CONFIRMED_MAX_OFF)
            & (
                pdeals["updated"]
                >= pd.Timestamp.now(tz="UTC") - pd.Timedelta(days=C.MAX_PRICE_AGE_DAYS)
            )
        ]
    if not pdeals.empty:
        pdeals = pdeals.assign(
            barcode=pdeals["barcode"],
            category=pdeals["kind"],
            save=pdeals["typical"] - pdeals["price"],
            unit=np.where(pdeals["basis"] == "kg", "/kg", "/unit"),
            kind="produce",
            name_en=pdeals["item"],
            name=pdeals["name"],
        )
        parts.append(
            pdeals[
                [
                    "barcode",
                    "name",
                    "name_en",
                    "category",
                    "price",
                    "typical",
                    "off",
                    "save",
                    "banner",
                    "brand",
                    "store_name",
                    "store_en",
                    "city",
                    "city_en",
                    "address",
                    "feed_at",
                    "products",
                    "agree",
                    "area_id",
                    "store_id",
                    "unit",
                    "kind",
                    "updated",
                ]
            ]
        )
    if not parts:
        return pd.DataFrame()
    df = pd.concat(parts, ignore_index=True)
    df = df[df["off"] >= min_off]
    return df.sort_values("off", ascending=False, ignore_index=True)


def _bargain_map(store: pd.DataFrame, focus: str | None = None) -> None:
    """Towns shaded by their deepest confirmed bargain, optionally one aisle."""
    if store.empty or "store_id" not in store.columns:
        st.caption("No store bargains to map for these filters.")
        return
    have = set(store["category"].dropna()) if "category" in store.columns else set()
    cats = [k for k, _, _ in CATEGORIES if k != "other" and k in have]
    chosen = focus if focus in cats else None
    if cats:
        options = ["all"] + cats
        default = chosen or "all"
        selected = st.pills(
            "Shade this map by aisle",
            options,
            default=default,
            key=f"dl_map_aisle_{default}",
            format_func=lambda k: "All aisles" if k == "all" else category_name(k),
        )
        if selected and selected != "all":
            chosen = selected
        elif selected == "all":
            chosen = None
    view = store[store["category"] == chosen] if chosen else store
    if view.empty:
        st.caption(f"No confirmed bargains in {category_name(chosen)} at this discount.")
        return
    heading = "Where the bargains are"
    if chosen:
        heading = f"{heading} · {category_name(chosen)}"
    ui.section(
        heading,
        "Each town or council by its deepest confirmed discount. Hover an area for the deal.",
    )
    best = view.dropna(subset=["store_id"]).sort_values("off", ascending=False)
    best = ui.with_coords(best).dropna(subset=["area_id"])
    if best.empty:
        st.caption("None of these bargains is in a mapped town.")
        return
    areas = (
        best.drop_duplicates("area_id")
        .merge(
            best.groupby("area_id").agg(deals=("store_id", "size"), stores=("store_id", "nunique")),
            on="area_id",
        )
        .merge(D.area_meta(), on="area_id", how="left")
    )
    lo, top = float(areas["off"].min()), float(areas["off"].max())
    # Green is the deepest discount (best deal); red is the shallowest one on the map.
    areas["_fill"] = (top - areas["off"]).map(
        lambda v: ui.seq_rgb(v, max(top - lo, 1.0), log=False)
    )
    recs = areas.to_dict("records")
    areas["_deal"] = [
        f"−{r['off']:.0f}% · {ui.plain_bilingual(r.get('name_en'), r.get('name'))}" for r in recs
    ]
    areas["_store"] = [
        ui.plain_place(r.get("banner"), r.get("store_name"), r.get("city"), r.get("city_en", ""))
        for r in recs
    ]
    areas["_price"] = [
        f"{ui.ils(r['price'])}{'' if pd.isna(r.get('unit')) else (r.get('unit') or '')} "
        f"(typical {ui.ils(r['typical'])})"
        for r in recs
    ]
    tip = ui.tooltip_html(
        [
            ("Best deal", "{_deal}"),
            ("Store", "{_store}"),
            ("Price", "{_price}"),
            ("Bargains here", "{deals}"),
            ("Stores", "{stores}"),
        ],
        title="{area}",
    )
    ui.ramp_legend(
        "Deepest confirmed discount in the area",
        f"{top:.0f}% off",
        f"{lo:.0f}% off",
        ui.SEQ_GREEN_RED,
        mid="unshaded = no confirmed bargain in a mapped town",
    )
    ui.map_deck(ui.choropleth(areas, tooltip=tip), height=520, key="dl_map", **ui.fit_view(areas))


def _name_html(r) -> ui.Markup:
    """English first: 'Snack · CLIF חטיף…' (the chains name products in Hebrew only, so the
    English is the word the product was found under) or 'Apples · תפוחים' for produce.
    Hebrew is isolated so it cannot reorder the numbers around it."""
    return ui.bilingual(r.get("name_en", ""), r["name"])


def _where(r) -> ui.Markup:
    return ui.place(r["banner"], r["store_name"], r["city"], r.get("city_en", ""))


def _card(r) -> ui.Markup:
    emo = CATEGORY_EMOJI.get(r["category"], "🛒")
    return ui.markup(
        f"<div class='card'><div class='top'><span class='emo'>{ui.esc(emo)}</span>"
        f"<span class='badge low'>−{r['off']:.0f}%</span></div>"
        f"<div class='name'>{_name_html(r)}</div>"
        f"<div class='price'>{ui.ils(r['price'])}<small>{ui.esc(r['unit'])}</small></div>"
        f"<div class='was'>usually <s>{ui.ils(r['typical'])}</s> · save {ui.ils(r['save'])}</div>"
        f"<div class='where'>{_where(r)}</div></div>"
    )


def _featured(df: pd.DataFrame) -> pd.DataFrame:
    """One row per product (per fruit or vegetable) for the hero and the cards: the deepest
    confirmed discount first, but a product with an English name or brand edges ahead of a
    Hebrew-only one (a few points). Products backed by only two stores come after the rest
    at the same depth, and never lead."""
    if df.empty:
        return df
    key = df["name"].where(df["kind"] != "produce", df["name_en"])
    one = df.assign(_key=key).drop_duplicates("_key")
    english = one["name"].map(ui.has_english) | (one["kind"] == "produce")
    bonus = english.astype(float) * 6.0
    one = one.assign(_rank=one["off"] + bonus)
    strong = one["agree"] >= C.HERO_MIN_AGREE
    return pd.concat(
        [
            one[strong].sort_values("_rank", ascending=False),
            one[~strong].sort_values("_rank", ascending=False),
        ]
    )


def render() -> None:
    ui.page_intro(
        "Deals",
        "The deepest discounts right now, by store, chain and promotion.",
    )
    if not _status():
        return

    cats = [k for k, _, _ in CATEGORIES if k != "other"]
    c1, c2 = st.columns([3, 1], vertical_alignment="bottom")
    picked = c1.pills(
        "Aisles",
        cats,
        selection_mode="multi",
        key="dl_cats",
        format_func=category_name,
        label_visibility="collapsed",
    )
    picked = picked or []
    min_off = c2.slider("At least this much off", 15, 70, 30, 5, format="%d%%", key="dl_min")

    all_store = _bargains(float(min_off))
    store = all_store
    promos = C.promo_deals()
    chains_cheap = C.banner_deals(min_off=max(10.0, float(min_off) / 2))
    if picked:
        store = store[store["category"].isin(picked)] if not store.empty else store
        promos = promos[promos["category"].isin(picked)] if not promos.empty else promos
        chains_cheap = (
            chains_cheap[chains_cheap["category"].isin(picked)]
            if not chains_cheap.empty
            else chains_cheap
        )
    if not promos.empty:
        promos = promos[promos["saving_pct"] >= min_off]

    towns = (
        sorted(store["city"].dropna().loc[lambda s: s != ""].unique().tolist())
        if not store.empty
        else []
    )
    brands = (
        sorted(
            set(store["brand"].dropna())
            | set(
                promos.get("banner", pd.Series(dtype=str)).dropna().map(lambda b: b.split(" · ")[0])
            )
        )
        if not store.empty
        else []
    )
    f1, f2 = st.columns(2)
    where = f1.multiselect(
        "Towns",
        towns,
        key="dl_towns",
        placeholder="Anywhere in Israel",
        format_func=ui.town_text,
    )
    chains = f2.multiselect("Chains", brands, key="dl_chains", placeholder="Any chain")
    if where and not store.empty:
        store = store[store["city"].isin(where)]
    if chains:
        if not store.empty:
            store = store[store["brand"].isin(chains)]
        if not promos.empty:
            promos = promos[promos["banner"].map(lambda b: b.split(" · ")[0]).isin(chains)]
        if not chains_cheap.empty:
            chains_cheap = chains_cheap[chains_cheap["brand"].isin(chains)]

    if store.empty and promos.empty:
        st.info("No deals match these filters. Try a lower discount or more aisles.")
        return

    best_per_product = _featured(store)
    if not best_per_product.empty:
        top = best_per_product.iloc[0]
        ui.hero(
            f"−{top['off']:.0f}%",
            _name_html(top),
            ui.markup(
                f"<b>{ui.ils(top['price'])}{ui.esc(top['unit'])}</b> at {_where(top)}"
                f" · usually {ui.ils(top['typical'])} · confirmed at {int(top['agree'])} stores"
            ),
        )
    # Date the deal prices where they stand, not only in the page footer:
    # "Scanned ... ago" above is when the catalogue was scanned, not when
    # the chain feeds behind these prices were published. Same honest
    # label as Overview and Basket; it says the feed age is unknown when
    # no feed has been seen yet, so no date is invented.
    st.caption(D.price_age_label())
    ui.stat_tiles(
        [
            (
                "Store bargains",
                f"{len(store):,}",
                f"Store prices at least {min_off}% under the product's typical price.",
            ),
            (
                "Products",
                f"{best_per_product['name'].nunique() if not store.empty else 0:,}",
                "Different products with at least one such store.",
            ),
            (
                "Promotions",
                f"{len(promos):,}",
                f"Chain promotions cutting the shelf price by {min_off}% or more.",
            ),
            (
                "Cheap chains",
                f"{chains_cheap['banner'].nunique() if not chains_cheap.empty else 0:,}",
                "Chains whose usual price for a product is well under everyone else's.",
            ),
        ]
    )
    ui.render_html(
        ui.markup(
            "<div class='note'>Prices are as the chains publish them. A price far under typical is sometimes "
            "a clearance, a pack-size mix-up or a typo in the file, so <b>check on the shelf</b>. Store prices "
            "come from each chain's file; they don't include club or coupon deals. Only prices that at least "
            f"{C.MIN_AGREE} stores agree on (within {C.AGREE_BAND:.0%}), set within the last year, "
            f"no more than {C.CONFIRMED_MAX_OFF:.0f}% under typical, and from chains still publishing, "
            "are counted as store bargains.</div>"
        )
    )

    tabs = st.tabs(
        [
            ":material/storefront: Store bargains",
            ":material/sell: Promotions",
            ":material/trending_down: Cheapest chains",
            ":material/bar_chart: By aisle",
            ":material/map: Map",
        ]
    )
    with tabs[0]:
        if store.empty:
            st.caption("No store prices this far under typical for these filters.")
        else:
            ui.section(
                "Biggest bargains",
                "One card per product: its deepest confirmed discount. Products with an English "
                "name or brand are favoured slightly.",
            )
            ui.cards([_card(r) for _, r in best_per_product.head(16).iterrows()])
            ui.section(
                "Every store bargain", f"{len(store):,} store prices, deepest discount first."
            )
            q = st.text_input(
                "Filter",
                key="dl_q",
                placeholder="Filter by product, banner, store or town",
                label_visibility="collapsed",
                icon=":material/filter_list:",
            )
            tbl = store
            if q:
                hay = (
                    tbl["name"].fillna("")
                    + " "
                    + tbl["banner"].fillna("")
                    + " "
                    + tbl["store_name"].fillna("")
                    + " "
                    + tbl["city"].fillna("")
                )
                tbl = tbl[hay.str.contains(q, case=False, regex=False)]
            tbl = tbl.assign(
                name=[
                    ui.plain_bilingual(e, n)
                    for e, n in zip(tbl["name_en"], tbl["name"], strict=False)
                ],
                aisle=tbl["category"].map(category_name),
                store=[
                    ui.plain_place(r.banner, r.store_name, r.city, r.city_en)
                    for r in tbl.itertuples()
                ],
                town=tbl["city"].map(ui.town_text),
            )
            st.dataframe(
                tbl[
                    [
                        "off",
                        "name",
                        "aisle",
                        "price",
                        "unit",
                        "typical",
                        "save",
                        "agree",
                        "store",
                        "town",
                        "updated",
                    ]
                ],
                hide_index=True,
                height=480,
                column_config={
                    "off": st.column_config.ProgressColumn(
                        "Off", format="%.0f%%", min_value=0, max_value=80
                    ),
                    "name": st.column_config.TextColumn("Product", width="large"),
                    "aisle": "Aisle",
                    "price": st.column_config.NumberColumn("Price", format="₪%.2f"),
                    "unit": "Per",
                    "typical": st.column_config.NumberColumn("Usually", format="₪%.2f"),
                    "save": st.column_config.NumberColumn("Save", format="₪%.2f"),
                    "agree": st.column_config.NumberColumn(
                        "Stores agree",
                        format="localized",
                        help="Stores selling it within 10% of this price.",
                    ),
                    "store": "Store",
                    "town": "Town",
                    "updated": st.column_config.DatetimeColumn("Price set", format="D MMM"),
                },
            )
    with tabs[1]:
        if promos.empty:
            st.caption(f"No promotions cut {min_off}% or more for these filters.")
        else:
            ui.section(
                "Promotions",
                "'Per item' is the price of one under the deal; 'Off' is against that chain's shelf "
                "price. Club and coupon deals need a membership or coupon.",
            )
            p = promos.assign(
                aisle=promos["category"].map(category_name),
                name=[
                    ui.plain_bilingual(e, n)
                    for e, n in zip(promos["name_en"], promos["name"], strict=False)
                ],
            )
            st.dataframe(
                p[
                    [
                        "saving_pct",
                        "name",
                        "aisle",
                        "banner",
                        "deal",
                        "kind",
                        "buy",
                        "pay",
                        "per_unit",
                        "shelf",
                        "branches",
                        "ends",
                    ]
                ],
                hide_index=True,
                height=480,
                column_config={
                    "saving_pct": st.column_config.ProgressColumn(
                        "Off", format="%.0f%%", min_value=0, max_value=80
                    ),
                    "name": st.column_config.TextColumn("Product", width="medium"),
                    "aisle": "Aisle",
                    "banner": "Chain",
                    "deal": st.column_config.TextColumn("Deal", width="medium"),
                    "kind": "Type",
                    "buy": st.column_config.NumberColumn("Buy", format="localized"),
                    "pay": st.column_config.NumberColumn("Pay", format="₪%.2f"),
                    "per_unit": st.column_config.NumberColumn("Per item", format="₪%.2f"),
                    "shelf": st.column_config.NumberColumn("Shelf", format="₪%.2f"),
                    "branches": st.column_config.NumberColumn("Branches", format="localized"),
                    "ends": st.column_config.DatetimeColumn("Ends", format="D MMM"),
                },
            )
    with tabs[2]:
        if chains_cheap.empty:
            st.caption("No chain prices a product this far under everyone else for these filters.")
        else:
            ui.section(
                "Chains that are cheapest across the board",
                "Chains whose typical price for a product, "
                "over all their stores, is well under the product's typical price nationally.",
            )
            cc = chains_cheap.assign(
                aisle=chains_cheap["category"].map(category_name),
                name=[
                    ui.plain_bilingual(e, n)
                    for e, n in zip(chains_cheap["name_en"], chains_cheap["name"], strict=False)
                ],
            )
            st.dataframe(
                cc[["off", "name", "aisle", "banner", "median", "typical", "min", "stores"]],
                hide_index=True,
                height=460,
                column_config={
                    "off": st.column_config.ProgressColumn(
                        "Under typical", format="%.0f%%", min_value=0, max_value=60
                    ),
                    "name": st.column_config.TextColumn("Product", width="large"),
                    "aisle": "Aisle",
                    "banner": "Chain",
                    "median": st.column_config.NumberColumn("Its typical", format="₪%.2f"),
                    "typical": st.column_config.NumberColumn("National typical", format="₪%.2f"),
                    "min": st.column_config.NumberColumn("Its cheapest store", format="₪%.2f"),
                    "stores": st.column_config.NumberColumn("Stores", format="localized"),
                },
            )
            leaders = (
                chains_cheap.groupby("banner")["barcode"]
                .nunique()
                .sort_values(ascending=False)
                .head(15)
                .reset_index(name="products")
            )
            ui.section(
                "Who has the most of them",
                "Products each chain sells well under the national typical.",
            )
            ui.hbar_chart(
                leaders,
                label="banner",
                value="products",
                value_title="Products",
                keep_order=True,
                axis_fmt="d",
                tooltip=[
                    alt.Tooltip("banner:N", title="Chain"),
                    alt.Tooltip("products:Q", title="Products", format=","),
                ],
            )
    with tabs[3]:
        if store.empty:
            st.caption("Nothing to chart.")
        else:
            by = (
                store.groupby("category")
                .agg(deals=("name", "size"), products=("name", "nunique"), best=("off", "max"))
                .reset_index()
            )
            by["aisle"] = by["category"].map(category_name)
            by = by.sort_values("deals", ascending=False)
            ui.section(
                "Bargains by aisle", "Store prices at least this far under typical, per aisle."
            )
            ui.hbar_chart(
                by,
                label="aisle",
                value="deals",
                value_title="Store bargains",
                keep_order=True,
                axis_fmt="d",
                tooltip=[
                    alt.Tooltip("aisle:N", title="Aisle"),
                    alt.Tooltip("deals:Q", title="Store bargains", format=","),
                    alt.Tooltip("products:Q", title="Products", format=","),
                    alt.Tooltip("best:Q", title="Deepest (%)", format=".0f"),
                ],
            )

    with tabs[4]:
        _bargain_map(store, focus=picked[0] if len(picked) == 1 else None)

    ui.render_html(
        ui.markup(
            f"<span style='color:{INK_2};font-size:.85rem'>Want the full picture for one product?</span>"
        )
    )
    st.page_link(nav.page("prices"), label="Open Compare prices", icon=":material/sell:")
