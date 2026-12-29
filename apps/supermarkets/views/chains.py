"""Chains: one retail group's banners, footprint, prices and freshness."""

from __future__ import annotations

import altair as alt
import data as D
import nav
import pandas as pd
import streamlit as st
import ui
from config import SEQ_COUNT
from config import LIVE_FEED_DAYS
from osm_client import OSMError


def render() -> None:
    ui.page_intro(
        "Chains",
        "A profile of each retail group publishing prices: its store banners, where it "
        "operates, how it prices the staples, and how fresh its files are.",
    )
    try:
        brands = D.brands_df()
        chains, stores = D.chains_df(), D.stores_df()
    except OSMError as err:
        ui.report_error(err, "the chain list")
        st.stop()

    names = brands["brand"].tolist()
    by_brand = brands.set_index("brand")
    cutoff = pd.Timestamp.now(tz="UTC") - pd.Timedelta(days=LIVE_FEED_DAYS)
    wanted = st.query_params.get("brand")
    default = names.index(wanted) if wanted in names else 0
    brand = st.selectbox(
        "Chain",
        names,
        index=default,
        key="ch_brand",
        format_func=lambda b: (
            f"{b} · {int(by_brand.loc[b, 'stores']):,} stores"
            + (" · no recent feed" if by_brand.loc[b, "last_update"] < cutoff else "")
        ),
    )
    if brand != wanted:
        st.query_params["brand"] = brand

    row = brands.set_index("brand").loc[brand]
    banners = chains[(chains["brand"] == brand) & chains["is_real"]].sort_values(
        "stores", ascending=False
    )
    bstores = stores[(stores["brand"] == brand) & (stores["is_real"] == True)]  # noqa: E712
    he_names = sorted({n for n in banners["name_he"] if n})
    ui.hero(
        f"{int(row['stores']):,}",
        f"{brand} stores",
        ui.markup(
            f"<b>{int(row['banners'])}</b> banner{'s' if row['banners'] != 1 else ''} in <b>{int(row['cities'])}</b> "
            f"towns · <b>{row['per_store']:,.0f}</b> products listed per store on average · "
            f"newest file {D.ago(row['last_update'])}"
            + (
                f" · Hebrew name in the feeds: {', '.join(str(ui.bdi(n)) for n in he_names[:3])}"
                if he_names
                else ""
            )
        ),
    )
    if row["last_update"] < cutoff:
        st.warning(
            f"{brand} has not published a new file for {D.ago(row['last_update']).replace(' ago', '')}, "
            f'so it is left out of the headline numbers, price comparisons and "cheapest at" '
            f"(feeds older than {LIVE_FEED_DAYS} days).",
            icon=":material/schedule:",
        )

    # Staples index for this group's banners (if the warm data is there).
    staples = D.staples_prices(block=False)
    if staples is not None:
        pi = D.price_index(staples)
        mine = pi.index[pi.index["brand"] == brand]
        if not mine.empty:
            ui.section(
                "Everyday item prices",
                "Against the national typical price for 16 staples. Below zero is cheaper.",
            )
            ui.diverging_bars(
                mine,
                label="banner",
                value="vs_typical",
                x_title="Versus the national typical price (%)",
                tooltip=[
                    alt.Tooltip("banner:N", title="Banner"),
                    alt.Tooltip("index:Q", title="Index", format=".1f"),
                    alt.Tooltip("items:Q", title="Staples carried", format=","),
                    alt.Tooltip("stores:Q", title="Stores", format=","),
                ],
            )
            rank = pi.index.reset_index(drop=True)
            first = mine.iloc[0]
            place = int(rank.index[rank["banner"] == first["banner"]][0]) + 1
            st.caption(f"{first['banner']} ranks {place} of {len(rank)} chains (1 is cheapest).")
            # Date the chart where it stands, like Overview/Basket do;
            # the sample behind the bar is part of trusting it.
            st.caption(
                f"Based on {int(first['items'])} of the 16 staples this banner carries. "
                f"{D.price_age_label()}"
            )

    ui.section(
        "Banners", "Each banner is a separate price feed: its own stores and its own prices."
    )
    try:
        _, feeds = D.pipeline()
        fresh = feeds.set_index("chain_id")[["status", "hours", "promo_rows"]]
    except (OSMError, KeyError):
        fresh = pd.DataFrame(columns=["status", "hours", "promo_rows"])
    table = banners.join(fresh, on="chain_id")
    table = table.dropna(axis=1, how="all")  # no all-empty columns
    st.dataframe(
        table[
            [
                c
                for c in [
                "banner",
                "sub_he",
                "stores",
                "listings",
                "per_store",
                "promo_rows",
                "feed_at",
                "status",
                ]
                if c in table.columns
            ]
        ],
        hide_index=True,
        column_config={
            "banner": "Banner",
            "sub_he": "Name in the feed",
            "stores": "Stores",
            "listings": st.column_config.NumberColumn("Shelf prices", format="localized"),
            "per_store": st.column_config.NumberColumn("Per store", format="localized"),
            "promo_rows": st.column_config.NumberColumn("Deal rows", format="localized"),
            "feed_at": st.column_config.DatetimeColumn("Newest file", format="D MMM, HH:mm"),
            "status": "Freshness",
        },
    )

    ui.section("Where it operates", "Towns and councils with its stores, shaded by how many.")
    towns = D.area_summary(bstores)
    vmax = float(towns["stores"].max()) if not towns.empty else 1.0
    towns["_fill"] = towns["stores"].map(lambda v: ui.count_rgb(v, vmax))
    ui.ramp_legend("Stores", "few \u00b7 1", f"many \u00b7 {vmax:,.0f}", SEQ_COUNT, mid="grey = no data")
    left, right = st.columns([3, 2], gap="large")
    with left:
        tip = ui.tooltip_html([("Stores", "{stores}"), ("Includes", "{places}")], title="{area}")
        ui.map_deck(
            ui.choropleth(towns, tooltip=tip),
            height=520,
            key=f"ch_map_{brand}",
            **ui.fit_view(towns),
        )
    with right:
        ui.hbar_chart(
            towns.head(15),
            label="area",
            value="stores",
            value_title="Stores",
            keep_order=True,
            axis_fmt="d",
            tooltip=[
                alt.Tooltip("area:N", title="Town / council"),
                alt.Tooltip("stores:Q", title="Stores", format=","),
                alt.Tooltip("places:N", title="Includes"),
            ],
        )

    with st.expander(f"All {len(bstores):,} stores", icon=":material/list:"):
        st.dataframe(
            bstores.sort_values(["city", "store_name"])[
                ["banner", "store_name", "address", "city_en", "city", "store_number", "last_seen"]
            ],
            hide_index=True,
            column_config={
                "banner": "Banner",
                "store_name": "Store",
                "address": "Address",
                "city_en": "Town",
                "city": "Town (Hebrew)",
                "store_number": st.column_config.NumberColumn("No.", format="%d"),
                "last_seen": st.column_config.DatetimeColumn("Last file", format="D MMM, HH:mm"),
            },
        )
    st.page_link(
        nav.page("stores"),
        label="Search a store's shelf in the Store finder",
        icon=":material/map:",
    )
