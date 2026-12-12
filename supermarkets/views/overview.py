"""Overview: the market at a glance."""

from __future__ import annotations

import altair as alt
import catalog as C
import data as D
import nav
import pandas as pd
import produce as P
import streamlit as st
import ui
from config import LIVE_FEED_DAYS, PROJECT_SITE, SEARCH_SUGGESTIONS, STAPLES
from osm_client import OSMError

from views import deals as deals_view
from views import season as season_view


def _teasers() -> None:
    """In season now and today's biggest bargains, side by side."""
    summ = P.summary()
    bargains = deals_view._bargains(35.0) if not C.products().empty else None
    if summ.empty and (bargains is None or bargains.empty):
        return
    left, right = st.columns(2, gap="large")
    with left:
        if not summ.empty:
            month = D.now_il().strftime("%B")
            ui.section(
                f"In season this {month}",
                "Fruit and veg in their usual harvest, cheapest per kilo first.",
            )
            seasonal = summ[summ["in_season"] & ~summ["year_round"] & (summ["basis"] == "kg")]
            pick = (
                (seasonal if len(seasonal) >= 4 else summ[summ["basis"] == "kg"])
                .sort_values("typical")
                .head(4)
            )
            ui.cards([season_view._card(r) for _, r in pick.iterrows()])
            st.page_link(
                nav.page("season"),
                label="Every fruit & vegetable, per kilo",
                icon=":material/nutrition:",
            )
    with right:
        if bargains is not None and not bargains.empty:
            ui.section(
                "Today's biggest bargains",
                "Single stores selling a product at least 35% under its typical price, confirmed by "
                "other stores' prices.",
            )
            ui.cards(
                [deals_view._card(r) for _, r in deals_view._featured(bargains).head(4).iterrows()]
            )
            st.page_link(
                nav.page("deals"), label="All deals, by aisle", icon=":material/local_offer:"
            )


def _staple_tiles(pi: D.PriceIndex) -> None:
    typ = pi.typical.set_index("barcode") if not pi.typical.empty else pd.DataFrame()
    per_row = 4
    rows = [STAPLES[i : i + per_row] for i in range(0, len(STAPLES), per_row)]
    for row in rows:
        cols = st.columns(per_row)
        for col, (bc, label, emoji) in zip(cols, row, strict=False):
            with col.container(border=True):
                if bc in typ.index:
                    t = typ.loc[bc]
                    sub = (
                        f"from <b>{ui.ils(t['cheapest_price'])}</b> at {ui.esc(t['cheapest'])}"
                        f"<br>{int(t['stores']):,} stores · range {ui.ils(t['min'])}–{ui.ils(t['max'])}"
                    )
                    price = ui.ils(t["typical"])
                else:
                    sub, price = "No current prices", "—"
                ui.render_html(
                    ui.markup(
                        f"<div class='tile-emoji'>{ui.esc(emoji)}</div><div class='tile-label'>{ui.esc(label)}</div>"
                        f"<div class='tile-price'>{price}</div><div class='tile-sub'>{sub}</div>"
                    )
                )
                st.page_link(
                    nav.page("prices"),
                    label="Compare every store",
                    icon=":material/arrow_forward:",
                    query_params={"barcode": str(bc)},
                )


def _open_search(query: str) -> None:
    query = query.strip()
    if query:
        st.switch_page(nav.page("prices"), query_params={"q": query})


def _jump_from_pill() -> None:
    choice = st.session_state.get("ov_pills")
    if choice:
        _open_search(choice)


def _find_price() -> None:
    """The question most visitors arrive with, before the market-wide numbers."""
    ui.section(
        "Find a price",
        "Chain catalogues are published in Hebrew. Type a Hebrew name or a barcode, or start from one of these.",
    )
    query = st.text_input(
        "Find a product",
        key="ov_query",
        label_visibility="collapsed",
        placeholder="קוטג', נוטלה, במבה, or a barcode such as 7290000066318",
        icon=":material/search:",
    )
    if st.button("Compare prices", type="primary", icon=":material/arrow_forward:"):
        if (query or "").strip():
            _open_search(query)
        else:
            st.caption("Type a product name, or pick one below.")
    hints = {q: f"{q}  ·  {en}" for q, en in SEARCH_SUGGESTIONS}
    st.pills(
        "Common products",
        list(hints),
        format_func=hints.get,
        key="ov_pills",
        on_change=_jump_from_pill,
        label_visibility="collapsed",
    )


def render() -> None:
    ui.page_intro(
        "Supermarket Explorer",
        ui.markup(
            "Israel's grocery prices, in the open. By law, every Israeli food chain publishes its prices, stores and promotions every day. "
            f"The <a href='{ui.esc(PROJECT_SITE)}' target='_blank'>Open Israeli Supermarkets</a> project collects "
            "those files; this app turns them into answers: what things cost, who is cheapest, and where."
        ),
    )
    _find_price()
    try:
        chains, stores, brands = D.chains_df(), D.stores_df(), D.brands_df(live_only=True)
    except OSMError as err:
        ui.report_error(err, "the chain and store list")
        st.stop()

    # Headline numbers count only feeds still publishing (newest file within LIVE_FEED_DAYS).
    real = chains[chains["is_live"]]
    real_stores = stores[stores["is_live"]]
    n_stale = int((chains["is_real"] & ~chains["is_live"]).sum())
    towns = real_stores.loc[real_stores["city_key"] != "", "city_key"].nunique()
    ui.hero(
        f"{len(real_stores):,}",
        "stores publishing their prices",
        ui.markup(
            f"<b>{len(brands)}</b> retail groups running <b>{len(real)}</b> store banners in <b>{towns}</b> towns "
            f"· <b>{ui.compact(real['listings'].sum())}</b> shelf prices on file right now"
            + (
                f"<br>Counts leave out {n_stale} feeds whose newest file is more than "
                f"{LIVE_FEED_DAYS} days old (see Data pipeline)."
                if n_stale
                else ""
            )
        ),
    )

    try:
        health, feeds = D.pipeline()
    except OSMError:
        health, feeds = {}, pd.DataFrame()
    last = (
        pd.to_datetime(health.get("lastOverallUpdate"), utc=True, errors="coerce")
        if health
        else None
    )
    ui.stat_tiles(
        [
            (
                "Shelf prices on file",
                ui.compact(real["listings"].sum()),
                "One row per product per store, from each chain's latest full price file.",
            ),
            (
                "Promotion records",
                ui.compact(feeds["promo_rows"].sum()) if not feeds.empty else "—",
                "Deal rows currently held for all chains (one per deal per branch).",
            ),
            (
                "Feeds updated in a day",
                f"{health.get('chainsWithRecentData', '—')} of {health.get('totalChains', '—')}",
                "Chain feeds whose newest published file is under 24 hours old.",
            ),
            (
                "Pipeline last ran",
                D.ago(last) if last is not None else "—",
                "When the data pipeline last finished processing any chain's file. This is the "
                "pipeline's own clock, not how old the chains' prices are: each chain's feed age is "
                "on the Data pipeline page.",
            ),
        ]
    )

    # --- staples -----------------------------------------------------------
    ui.section(
        "What everyday items cost",
        "The typical shelf price (the median across every store that sells it) of 16 staples, and the "
        "banner where each is cheapest. Eilat prices are VAT-free, about 15% lower, and are included "
        "in these medians.",
    )
    staples = D.staples_prices(block=False)
    if staples is None:
        with st.spinner("Collecting staples prices from about 1,500 stores…"):
            staples = D.staples_prices(block=True)
    pi = D.price_index(staples)
    _staple_tiles(pi)
    _teasers()

    # --- index teaser ------------------------------------------------------
    if not pi.index.empty:
        idx = pi.index[pi.index["stores"] >= 5]
        show = pd.concat([idx.head(6), idx.tail(4)]).drop_duplicates("banner")
        ui.section(
            "Who's cheapest for the staples",
            "Each banner's typical price for the staples it carries, against the national typical. The six "
            "cheapest and four priciest banners with at least 5 stores; green is cheaper, red pricier.",
        )
        ui.diverging_bars(
            show,
            label="banner",
            value="vs_typical",
            x_title="Versus the national typical price (%)",
            tooltip=[
                alt.Tooltip("banner:N", title="Banner"),
                alt.Tooltip("index:Q", title="Index (100 = typical)", format=".1f"),
                alt.Tooltip("items:Q", title="Staples carried", format=","),
                alt.Tooltip("stores:Q", title="Stores", format=","),
            ],
        )
        st.page_link(
            nav.page("index"),
            label="Full price index and item-by-item heatmap",
            icon=":material/leaderboard:",
        )

    # --- who runs the stores -------------------------------------------------
    ui.section(
        "Who runs the stores",
        "Retail groups by store count, and how big a typical shelf is: "
        "the average number of products each group lists per store.",
    )
    top = brands.head(14)
    rest = brands.iloc[14:]
    left, right = st.columns(2, gap="large")
    with left:
        df = top[["brand", "stores", "banners", "cities"]]
        if not rest.empty:
            df = pd.concat(
                [
                    df,
                    pd.DataFrame(
                        [
                            {
                                "brand": f"Other {len(rest)} groups",
                                "stores": rest["stores"].sum(),
                                "banners": rest["banners"].sum(),
                                "cities": None,
                            }
                        ]
                    ),
                ],
                ignore_index=True,
            )
        ui.hbar_chart(
            df,
            label="brand",
            value="stores",
            value_title="Stores",
            keep_order=True,
            tooltip=[
                alt.Tooltip("brand:N", title="Group"),
                alt.Tooltip("stores:Q", title="Stores", format=","),
                alt.Tooltip("banners:Q", title="Banners", format=","),
                alt.Tooltip("cities:Q", title="Towns", format=","),
            ],
        )
    with right:
        df = top.sort_values("per_store", ascending=False)[["brand", "per_store", "stores"]]
        ui.hbar_chart(
            df,
            label="brand",
            value="per_store",
            value_title="Products listed per store (average)",
            keep_order=True,
            fmt=",.0f",
            tooltip=[
                alt.Tooltip("brand:N", title="Group"),
                alt.Tooltip("per_store:Q", title="Products per store", format=",.0f"),
                alt.Tooltip("stores:Q", title="Stores", format=","),
            ],
        )

    # --- where ---------------------------------------------------------------
    ui.section(
        "Where the stores are",
        "Each town, local council and regional council shaded by its stores. Hover an area for "
        "the chains there, or a dot for one store. The dots sit around their town's centre: the "
        "feeds give a town, not a street position. Right: the places with the most competing groups.",
    )
    areas = D.area_summary(real_stores)
    shade = st.segmented_control(
        "Shade by",
        ["Stores", "Competing groups"],
        default="Stores",
        key="ov_shade",
        label_visibility="collapsed",
    )
    col = "brands" if shade == "Competing groups" else "stores"
    vmax = float(areas[col].max()) if not areas.empty else 1.0
    areas["_fill"] = areas[col].map(lambda v: ui.seq_rgb(v, vmax, log=col == "stores"))
    ui.ramp_legend(
        "Stores in the area" if col == "stores" else "Retail groups with a store there",
        "1",
        f"{vmax:,.0f}",
        ui.SEQ_DARK_TO_LIGHT,
        mid="unshaded = no store publishes prices",
    )
    left, right = st.columns([3, 2], gap="large")
    with left:
        tip = ui.tooltip_html(
            [
                ("Stores", "{stores}"),
                ("Groups", "{brands}"),
                ("Chains", "{brand_list}"),
                ("Includes", "{places}"),
            ],
            title="{area}",
        )
        ui.map_deck(
            ui.choropleth(areas, tooltip=tip) + ui.store_dots(real_stores),
            height=640,
            key=f"ov_map_{col}",
        )
    with right:
        comp = areas.sort_values(["brands", "stores"], ascending=False).head(18)
        ui.hbar_chart(
            comp,
            label="area",
            value="brands",
            value_title="Retail groups with a store there",
            keep_order=True,
            axis_fmt="d",
            tooltip=[
                alt.Tooltip("area:N", title="Area"),
                alt.Tooltip("brands:Q", title="Groups", format=","),
                alt.Tooltip("stores:Q", title="Stores", format=","),
                alt.Tooltip("brand_list:N", title="Biggest"),
            ],
        )
    unplaced = int((real_stores["area_id"].isna()).sum())
    filled = int((real_stores.get("location_source", pd.Series(dtype=str)) == "filled").sum())
    notes = []
    if filled:
        notes.append(
            f"{filled} stores whose chain's file gives no town we could place are placed from "
            "a corrected town name, their address or store name, or the CBS locality list "
            "(marked on the Stores page)."
        )
    if unplaced:
        notes.append(
            f"{unplaced} stores have no town in their chain's file (or one we couldn't place) "
            "and are left off the map."
        )
    if notes:
        st.caption(" ".join(notes))
