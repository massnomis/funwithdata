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
from config import LIVE_FEED_DAYS, PROJECT_SITE, SEARCH_SUGGESTIONS, CHAIN_MIN_STORES, SEQ_COUNT, STAPLES
from osm_client import OSMError

from views import deals as deals_view
from views import rows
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
    # Date these card prices where they stand: the page's price-age caption
    # sits above "Everyday items", a long phone scroll above these cards,
    # and "Today's" must not imply fresher feeds than we have. Same honest
    # label as the rest of the page; it says the feed age is unknown when
    # no feed has been seen yet, so no date is invented.
    st.caption(D.price_age_label())


def _cheapest_chain(pi: D.PriceIndex) -> None:
    """The answer, with the runners-up beside it."""
    idx = pi.index[pi.index["stores"] >= CHAIN_MIN_STORES] if not pi.index.empty else pi.index
    left, right = st.columns(2, gap="large")
    with left:
        if not idx.empty:
            best = idx.iloc[0]
            ui.answer(
                str(best["banner"]),
                "is the cheapest chain in Israel for everyday items",
                ui.markup(
                    f"<b>{abs(best['vs_typical']):.1f}% below</b> the national typical price, "
                    f"based on the {int(best['items'])} of our {len(STAPLES)} everyday items it "
                    f"sells. Only chains with {CHAIN_MIN_STORES}+ stores are ranked."
                ),
            )
        else:
            # No silent gap where the headline answer belongs: say why
            # there is no ranking yet and point at what still works.
            st.info(
                "No chain has enough everyday-item prices to rank yet — "
                "prices may still be collecting. Search a product above, "
                "or price a basket instead.",
                icon=":material/info:",
            )
        ui.actions(
            [
                (nav.page("basket"), "Price my basket", ":material/shopping_cart:"),
            ],
            key="overview",
        )
    with right, st.container(key="runners"):
        if len(idx) > 1:
            ui.section("Next cheapest")
            ui.render_html(
                ui.markup(
                    "".join(
                        f"<div class='row rank'><span class='emo'>{i}</span>"
                        f"<span class='nm'>{ui.esc(r['banner'])}<small>{int(r['stores']):,} stores</small>"
                        f"</span><span class='p'><small class='less'>{abs(r['vs_typical']):.1f}% "
                        f"{'below' if r['vs_typical'] < 0 else 'above'} typical</small></span></div>"
                        for i, r in enumerate(idx.iloc[1:5].to_dict("records"), 2)
                    )
                )
            )
            st.page_link(
                nav.page("index"), label="All chains compared", icon=":material/arrow_forward:"
            )


def _open_search(query: str) -> None:
    query = query.strip()
    if query:
        st.switch_page(nav.page("prices"), query_params={"q": query})


def _jump_from_pill() -> None:
    choice = st.session_state.get("ov_pills")
    if choice:
        _open_search(choice)


def _town_choice(stores: pd.DataFrame) -> None:
    named = stores[stores["city_key"] != ""]
    counts = named.groupby("city_key")["store_id"].count().sort_values(ascending=False)
    first = named.drop_duplicates("city_key").set_index("city_key")
    options = [""] + counts.index.tolist()
    current = nav.home_town()
    st.selectbox(
        "Your town, for product prices",
        options,
        index=options.index(current) if current in options else 0,
        key="ov_town",
        format_func=lambda k: (
            "All of Israel"
            if not k
            else ui.plain_bilingual(first.loc[k, "city_en"], first.loc[k, "city"])
        ),
        on_change=lambda: nav.set_home_town(st.session_state["ov_town"]),
    )


def _find_price(stores: pd.DataFrame | None) -> None:
    """The question most visitors arrive with: what, and where."""
    with st.container(key="ov_find"):
        field, town, go = st.columns([4, 2, 1.3], vertical_alignment="bottom")
        query = field.text_input(
            "Search a product (name or barcode)",
            key="ov_query",
            placeholder="milk, \u2067במבה\u2069 or a barcode",
            icon=":material/search:",
            on_change=lambda: st.session_state.update(ov_enter=True),
        )
        if stores is not None:
            with town:
                _town_choice(stores)
        sent = go.button("Compare prices", type="primary", width="stretch", key="ov_go")
    sent = st.session_state.pop("ov_enter", False) or sent
    if sent:
        if (query or "").strip():
            _open_search(query)
        else:
            st.caption("Type a product name, or pick one below.")
    hints = {q: f"{en}  ·  \u2067{q}\u2069" for q, en in SEARCH_SUGGESTIONS}
    st.pills(
        "Common products",
        list(hints),
        format_func=hints.get,
        key="ov_pills",
        on_change=_jump_from_pill,
        label_visibility="collapsed",
    )


def _who_and_where(brands: pd.DataFrame, real_stores: pd.DataFrame) -> None:
    ui.section(
        "Who runs the stores",
        "Retail groups by store count, and how many products each lists per store.",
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

    ui.section(
        "Where the stores are",
        "By town or council, not street address. Hover or tap an area for its chains.",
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
    areas["_fill"] = areas[col].map(lambda v: ui.count_rgb(v, vmax, log=col == "stores"))
    ui.ramp_legend(
        "Stores in the area" if col == "stores" else "Retail groups with a store there",
        "few \u00b7 1",
        f"many \u00b7 {vmax:,.0f}",
        SEQ_COUNT,
        mid="grey = no store publishes prices",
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
        ui.map_deck(ui.choropleth(areas, tooltip=tip), height=560, key=f"ov_map_{col}")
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
    if unplaced:
        st.caption(
            f"{unplaced} stores have no town in their chain's file (or one we couldn't place) "
            "and are left off the map."
        )


def render() -> None:
    ui.page_intro(
        "What do groceries cost today?",
        ui.markup(
            "Real shelf prices from every Israeli chain, from the files they publish daily "
            f"(<a href='{ui.esc(PROJECT_SITE)}' target='_blank'>Open Israeli Supermarkets</a>)."
        ),
    )
    try:
        chains, stores, brands = D.chains_df(), D.stores_df(), D.brands_df(live_only=True)
    except OSMError as err:
        _find_price(None)
        ui.report_error(err, "the chain and store list")
        st.stop()

    # Headline numbers count only feeds still publishing (newest file within LIVE_FEED_DAYS).
    real = chains[chains["is_live"]]
    real_stores = stores[stores["is_live"]]
    towns = real_stores.loc[real_stores["city_key"] != "", "city_key"].nunique()
    _find_price(real_stores)
    staples = D.staples_prices(block=False)
    if staples is None:
        with st.spinner("Collecting staples prices from about 1,500 stores…"):
            staples = D.staples_prices(block=True)
    pi = D.price_index(staples)
    _cheapest_chain(pi)
    st.caption(D.price_age_label())

    ui.section(
        "Everyday items",
        "Yellow: the usual price at the cheapest chain. Single stores can be lower; "
        "tap an item to see them all.",
    )
    rows.staple_list(staples)
    _teasers()

    if st.toggle("Show who runs the stores, and a map", key="ov_more"):
        _who_and_where(brands, real_stores)
    listings = int(real["listings"].sum())
    shelf = f", {ui.compact(listings)} shelf prices" if listings > 0 else ""
    st.caption(
        f"{len(real_stores):,} stores, {len(brands)} chains, {towns} towns"
        f"{shelf}. Feeds with no file for "
        f"{LIVE_FEED_DAYS} days are left out."
    )
