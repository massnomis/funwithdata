"""Store finder: every store, a map, and a per-store shelf search."""

from __future__ import annotations

import altair as alt
import data as D
import nav
import pandas as pd
import streamlit as st
import ui
from config import LIVE_FEED_DAYS, SEQ_COUNT
from osm_client import OSMError

ALL = "All towns"


def _store_detail(store: pd.Series) -> None:
    last = D.ago(store["last_seen"]) if pd.notna(store["last_seen"]) else "unknown"
    en = store.get("store_en") or store["banner"]
    addr = ", ".join(x for x in (store["address"], store["city"]) if x)
    ui.product_card(
        en,
        ui.markup(
            f"{ui.bdi(store['store_name'])} · {ui.esc(store['banner'])} · store #{ui.esc(store['store_number'])}"
            + (f" · {ui.bdi(addr)}" if addr else "")
            + f" · last file {ui.esc(last)}"
            + (
                f" · location {ui.esc(str(store.get('location_how', '')).lower())}"
                f" (the file's town: {ui.bdi(store.get('city_feed') or 'none')})"
                if store.get("location_source") == "filled"
                else ""
            )
        ),
        "🏪",
        rtl_name=False,
    )
    st.markdown("**Search this store's shelf**")
    q = st.text_input(
        "Search this store",
        key=f"sd_q_{store['store_id']}",
        label_visibility="collapsed",
        placeholder="A product name in Hebrew, e.g. חלב, קפה, שוקולד",
        icon=":material/search:",
    )
    if not q.strip():
        st.caption(
            "Search returns what this store lists; pick a product to see its price here against every "
            "other store."
        )
        return
    try:
        with st.spinner("Searching this store's catalogue…"):
            res = D.search_products(q, store_id=store["store_id"])
    except OSMError as err:
        ui.report_error(err, "the store search")
        return
    if res.empty:
        st.caption("This store doesn't list anything matching that.")
        return
    pick = st.selectbox(
        "Product",
        res.index[:60],
        key=f"sd_pick_{store['store_id']}_{q}",
        format_func=lambda i: f"{res.loc[i, 'name']}  ·  {res.loc[i, 'barcode']}",
    )
    bc = int(res.loc[pick, "barcode"])
    try:
        pp = D.product_prices(bc)
    except OSMError as err:
        ui.report_error(err, "this product's prices")
        return
    here = pp.stores[pp.stores["store_id"] == store["store_id"]]
    town = pp.stores[(pp.stores["city_key"] == store["city_key"]) & (store["city_key"] != "")]
    if here.empty:
        st.info("This store doesn't publish a current price for it.", icon=":material/info:")
    else:
        price = float(here["price"].iloc[0])
        rank = int((pp.stores["price"] < price).sum()) + 1
        ui.stat_tiles(
            [
                ("Price here", ui.ils(price), None),
                (
                    "Typical in Israel",
                    ui.ils(pp.typical),
                    f"vs. here: {ui.pct((price / pp.typical - 1) * 100, 1)}",
                ),
                (
                    "Cheapest in town",
                    ui.ils(town["price"].min()) if not town.empty else "—",
                    f"{town.iloc[0]['banner']}, {town.iloc[0]['store_name']}"
                    if not town.empty
                    else None,
                ),
                (
                    "Rank in Israel",
                    f"{rank:,} of {len(pp.stores):,}",
                    "1 = cheapest store in the country",
                ),
            ]
        )
        # The typical/cheapest/rank tiles are national figures, so date
        # them here, not only in the page footer.
        st.caption(D.price_age_label())
    st.page_link(
        nav.page("prices"),
        label="Full price comparison for this product",
        icon=":material/arrow_forward:",
        query_params={"barcode": str(bc)},
    )


PAGE = 12


def _directory(df: pd.DataFrame, filters: str) -> None:
    """The stores as tappable rows; the one tapped opens its shelf above the list."""
    if st.session_state.get("sf_filters") != filters:
        st.session_state.update(sf_filters=filters, sf_shown=PAGE, sf_open=None)
    opened = st.session_state.get("sf_open")
    if len(df) == 1:
        opened = df.iloc[0]["store_id"]
    if opened is not None and opened in set(df["store_id"]):
        _store_detail(df[df["store_id"] == opened].iloc[0])
    ui.section("Stores", "Pick a town above for stores near you. Tap a store to see its prices.")
    # Complete records first: a store with no address or town is the least useful row.
    listed = df.assign(
        _gaps=(df["address"].fillna("") == "").astype(int)
        + (df["city"].fillna("") == "").astype(int),
        _hebrew=df["city_en"].fillna("") == "",
        # main supermarkets in the biggest towns come first, not the alphabet
        _town=-df.groupby("city_key")["store_id"].transform("size"),
        _chain=-df.groupby("banner")["store_id"].transform("size"),
    )
    # Stores whose newest file is over a week old go to the end too.
    old = pd.Timestamp.now(tz="UTC") - pd.Timedelta(days=LIVE_FEED_DAYS)
    listed = listed.assign(_old=(listed["last_seen"] < old).astype(int)).sort_values(
        ["_old", "_gaps", "_hebrew", "_town", "city_en", "_chain", "banner", "store_name"]
    )
    shown = listed.head(st.session_state.get("sf_shown", PAGE))
    with st.container(gap=None):
            for r in shown.to_dict("records"):
                street = r["address"] if r["address"] not in ("", r["city"]) else ""
                street = street or (r["store_name"] if r["store_name"] != r["city"] else "")
                town = ui.bilingual(r["city_en"], r["city"]) or "Town not listed"
                line = f"{town}<br>{ui.bdi(street)}" if street else str(town)
                # prices are normally a day old at most; only say so when they aren't
                stale = pd.isna(r["last_seen"]) or (
                    pd.Timestamp.now(tz="UTC") - r["last_seen"] > pd.Timedelta(days=2)
                )
                seen = D.ago(r["last_seen"]) if pd.notna(r["last_seen"]) else "unknown"
                when = f"Updated<br>{ui.esc(seen)}" if stale else ""
                with st.container(key=f"tap_store_{r['store_id']}"):
                    ui.render_html(
                        ui.markup(
                            f"<div class='row plain'><span class='mono'>{ui.esc(str(r['brand'])[:1])}</span>"
                            f"<span class='nm'>{ui.esc(r['banner'])}<small>{line}</small></span>"
                            f"<span class='p'><small>{when}</small></span>"
                            f"<span class='go'>›</span></div>"
                        )
                    )
                    if st.button(f"Open {r['banner']}", key=f"sf_go_{r['store_id']}"):
                        st.session_state["sf_open"] = r["store_id"]
                        st.rerun()
    if len(listed) > len(shown) and st.button(
        f"Show more stores ({len(listed) - len(shown):,} left)", key="sf_more"
    ):
        st.session_state["sf_shown"] += PAGE * 2
        st.rerun()


def render() -> None:
    ui.page_intro(
        "Stores",
        "Every store that publishes its prices (feeds with no new file for a week are left out). "
        "Filter by town or chain, then pick a store to search its shelf.",
    )
    try:
        stores = D.stores_df()
    except OSMError as err:
        ui.report_error(err, "the store list")
        st.stop()
    stores = stores[stores["is_live"]]  # feeds that stopped publishing are left out

    towns = stores.loc[stores["city"] != "", "city"].value_counts()
    en_of = stores.drop_duplicates("city").set_index("city")["city_en"]
    brands = stores["brand"].value_counts()
    key_of = stores.drop_duplicates("city").set_index("city")["city_key"]
    if "sf_town" not in st.session_state and nav.home_town():
        mine = [c for c in towns.index if key_of[c] == nav.home_town()]
        if mine:
            st.session_state["sf_town"] = mine[0]
    c1, c2, c3 = st.columns([2, 3, 2], vertical_alignment="bottom")
    town = c1.selectbox(
        "Town",
        [ALL] + towns.index.tolist(),
        key="sf_town",
        format_func=lambda t: (
            t if t == ALL else f"{ui.plain_bilingual(en_of.get(t, ''), t)} · {towns[t]:,}"
        ),
        on_change=lambda: nav.set_home_town(key_of.get(st.session_state["sf_town"], "")),
    )
    picked = c2.multiselect(
        "Chains",
        brands.index.tolist(),
        key="sf_brands",
        placeholder="All chains",
        format_func=lambda b: f"{b} · {brands[b]:,}",
    )
    text = c3.text_input(
        "Name or street",
        key="sf_text",
        placeholder="Store name or street",
        icon=":material/filter_list:",
    )

    df = stores
    if town != ALL:
        df = df[df["city"] == town]
    if picked:
        df = df[df["brand"].isin(picked)]
    if text:
        hay = (
            df["store_name"].fillna("")
            + " "
            + df["address"].fillna("")
            + " "
            + df["banner"].fillna("")
            + " "
            + df["city_en"].fillna("")
        )
        df = df[hay.str.contains(text, case=False, regex=False)]

    st.caption(
        f"{len(df):,} stores in {df.loc[df['city'] != '', 'city'].nunique():,} towns, "
        f"{df['brand'].nunique()} chains."
    )
    if df.empty:
        st.info("No stores match these filters.")
        return

    listing, beside = st.columns([3, 2], gap="large")
    with listing:
        _directory(df, f"{town}|{'-'.join(picked)}|{text}")
    with beside:
        ui.section("On the map", "Stores by town, and the biggest chains in this list.")
        with st.container():
            towns_df = D.area_summary(df)
            view = ui.fit_view(towns_df) if (town != ALL or picked or text) else ui.ISRAEL_VIEW
            vmax = float(towns_df["stores"].max()) if not towns_df.empty else 1.0
            towns_df["_fill"] = towns_df["stores"].map(lambda v: ui.count_rgb(v, vmax))
            tip = ui.tooltip_html(
                [
                    ("Stores", "{stores}"),
                    ("Chains", "{brand_list}"),
                    ("Includes", "{places}"),
                ],
                title="{area}",
            )
            ui.map_deck(
                ui.choropleth(towns_df, tooltip=tip),
                height=520,
                key=f"sf_map_{town}_{'-'.join(picked)}",
                **view,
            )
            ui.ramp_legend("Stores", "few \u00b7 1", f"many \u00b7 {vmax:,.0f}", SEQ_COUNT, mid="grey = no data")
        with st.container():
            by_banner = (
                df.groupby("banner")["store_id"]
                .count()
                .sort_values(ascending=False)
                .reset_index(name="stores")
                .head(14)
            )
            ui.hbar_chart(
                by_banner,
                label="banner",
                value="stores",
                value_title="Stores",
                keep_order=True,
                axis_fmt="d",
                tooltip=[
                    alt.Tooltip("banner:N", title="Banner"),
                    alt.Tooltip("stores:Q", title="Stores", format=","),
                ],
            )
