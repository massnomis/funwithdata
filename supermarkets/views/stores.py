"""Store finder: every store, a map, and a per-store shelf search."""

from __future__ import annotations

import altair as alt
import data as D
import nav
import pandas as pd
import streamlit as st
import ui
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
    st.page_link(
        nav.page("prices"),
        label="Full price comparison for this product",
        icon=":material/arrow_forward:",
        query_params={"barcode": str(bc)},
    )


def render() -> None:
    ui.page_intro(
        "Stores",
        "Every store that publishes its prices (feeds with no new file for a week are left out). "
        "Filter by town or chain, hover a dot for the store's details, and search any store's shelf.",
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
    c1, c2, c3 = st.columns([2, 3, 2])
    town = c1.selectbox(
        "Town",
        [ALL] + towns.index.tolist(),
        key="sf_town",
        format_func=lambda t: (
            t if t == ALL else f"{ui.plain_bilingual(en_of.get(t, ''), t)} · {towns[t]:,}"
        ),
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

    ui.stat_tiles(
        [
            ("Stores", f"{len(df):,}", None),
            ("Towns", f"{df.loc[df['city'] != '', 'city'].nunique():,}", None),
            ("Chains", f"{df['brand'].nunique()}", None),
            ("Banners", f"{df['banner'].nunique()}", None),
        ]
    )
    if df.empty:
        st.info("No stores match these filters.")
        return

    left, right = st.columns([3, 2], gap="large")
    with left:
        towns_df = D.area_summary(df)
        view = ui.fit_view(towns_df) if (town != ALL or picked or text) else ui.ISRAEL_VIEW
        vmax = float(towns_df["stores"].max()) if not towns_df.empty else 1.0
        towns_df["_fill"] = towns_df["stores"].map(lambda v: ui.seq_rgb(v, vmax))
        tip = ui.tooltip_html(
            [
                ("Stores", "{stores}"),
                ("Chains", "{brand_list}"),
                ("Includes", "{places}"),
            ],
            title="{area}",
        )
        ui.map_deck(
            ui.choropleth(towns_df, tooltip=tip) + ui.store_dots(df),
            height=520,
            key=f"sf_map_{town}_{'-'.join(picked)}",
            **view,
        )
        ui.ramp_legend("Stores", "1", f"{vmax:,.0f}", ui.SEQ_DARK_TO_LIGHT)
    with right:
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

    ui.section("Directory", "Pick a store to search its shelf and compare its prices.")
    table = df.sort_values(["city", "banner", "store_name"])[
        [
            "banner",
            "store_name",
            "address",
            "city_en",
            "city",
            "postal",
            "location_how",
            "store_number",
            "last_seen",
            "store_id",
        ]
    ].reset_index(drop=True)
    event = st.dataframe(
        table.drop(columns="store_id"),
        hide_index=True,
        on_select="rerun",
        selection_mode="single-row",
        key=f"sf_table_{town}_{'-'.join(picked)}_{text}",
        height=420,
        column_config={
            "banner": "Banner",
            "store_name": "Store",
            "address": "Address",
            "city_en": "Town",
            "city": "Town (Hebrew)",
            "postal": st.column_config.NumberColumn("Postcode", format="%d"),
            "location_how": st.column_config.TextColumn(
                "Location",
                help="Where the map point comes from: the chain's own file, or filled in "
                "from open data when the file gives no town we can place.",
            ),
            "store_number": st.column_config.NumberColumn("No.", format="%d"),
            "last_seen": st.column_config.DatetimeColumn("Last file", format="D MMM, HH:mm"),
        },
    )
    rows = event.selection.rows if event and event.selection else []
    if rows:
        store = df.set_index("store_id").loc[table.iloc[rows[0]]["store_id"]]
        store = pd.concat([store, pd.Series({"store_id": table.iloc[rows[0]]["store_id"]})])
        _store_detail(store)
    elif len(df) == 1:
        _store_detail(df.iloc[0])
