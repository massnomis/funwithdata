"""
Supermarket Explorer: Israel's grocery prices, in the open.

Data: the Open Israeli Supermarkets API (prices, stores and promotions that
every Israeli food chain must publish daily). Pages live in views/:

    Overview     – the market at a glance, staples prices, where stores are
    Compare prices – any product: every chain's and store's price, deals
    In season    – fruit & veg per kilo at every store; what's cheap and falling
    Exotic fruit – dragon fruit, mango & co.: chain and store prices, wholesale
                   markets and markup, who carries what, cheapest right now
    Wholesale    – the Ministry of Agriculture's daily wholesale market prices,
                   and the gap between market and shelf
    Deals        – the deepest store-level discounts and promotions, by aisle
    Basket       – price a shopping list; cheapest banner, store or store pair
    Staples index – 16 staples across banners, ranked
    Meat & cheese – beef and cheese per kilo, banners compared on the same products
    Stores       – store finder with a per-store shelf search
    Chains       – one retail group's banners, footprint and freshness
    Who sells what – a stores-by-items matrix and a profile of every chain and store
    Pipeline     – how fresh each feed is, what was processed lately

Run (from this folder):  streamlit run app.py
"""

from __future__ import annotations

import logging

import alerts
import data
import jobs
import nav
import site_polish
import streamlit as st
import ui
from views import (
    alert_list,
    assortment,
    basket,
    chains,
    deals,
    exotic,
    meat_cheese,
    overview,
    pipeline,
    price_check,
    price_history,
    price_index,
    season,
    stores,
    wholesale,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")

st.set_page_config(
    page_title="Supermarket Explorer · Israel's grocery prices",
    page_icon="🛒",
    layout="wide",
    initial_sidebar_state="collapsed",
    menu_items={
        "About": "Prices, stores and promotions published by Israel's food chains, via the "
        "Open Israeli Supermarkets API (openisraelisupermarkets.co.il).",
    },
)
site_polish.apply(
    site_polish.Preview(
        title="Supermarket Explorer · Israel's grocery prices",
        description="Grocery prices, stores and promotions from every Israeli chain, "
        "by product, town and season.",
        url="https://supermarkets.ziondata.link",
    )
)

ui.inject_css()
data.start_warmer()
jobs.start()

nav.PAGES.update(
    {
        "overview": st.Page(
            overview.render,
            title="Overview",
            icon=":material/storefront:",
            url_path="overview",
            default=True,
        ),
        "prices": st.Page(
            price_check.render, title="Compare prices", icon=":material/sell:", url_path="prices"
        ),
        "history": st.Page(
            price_history.render,
            title="Price history",
            icon=":material/timeline:",
            url_path="history",
        ),
        "season": st.Page(
            season.render, title="In season", icon=":material/nutrition:", url_path="season"
        ),
        "exotic": st.Page(
            exotic.render,
            title="Exotic fruit",
            icon=":material/eco:",
            url_path="exotic",
        ),
        "wholesale": st.Page(
            wholesale.render,
            title="Wholesale",
            icon=":material/agriculture:",
            url_path="wholesale",
        ),
        "deals": st.Page(
            deals.render, title="Deals", icon=":material/local_offer:", url_path="deals"
        ),
        "basket": st.Page(
            basket.render, title="Basket", icon=":material/shopping_cart:", url_path="basket"
        ),
        "index": st.Page(
            price_index.render, title="Staples index", icon=":material/leaderboard:", url_path="index"
        ),
        "meat": st.Page(
            meat_cheese.render,
            title="Meat & cheese",
            icon=":material/restaurant:",
            url_path="meat",
        ),
        "stores": st.Page(stores.render, title="Stores", icon=":material/map:", url_path="stores"),
        "chains": st.Page(
            chains.render, title="Chains", icon=":material/apartment:", url_path="chains"
        ),
        "who": st.Page(
            assortment.render,
            title="Who sells what",
            icon=":material/grid_view:",
            url_path="who-sells-what",
        ),
        "pipeline": st.Page(
            pipeline.render,
            title="Data pipeline",
            icon=":material/monitor_heart:",
            url_path="pipeline",
        ),
    }
)
# Basket alerts are the owner's: the page exists only with the owner key in the address.
OWNER = alerts.owner_key_ok(st.query_params.get("owner"))
if OWNER:
    nav.PAGES["alerts"] = st.Page(
        alert_list.render,
        title="Basket alerts",
        icon=":material/notifications:",
        url_path="alerts",
    )

st.logo(
    "data:image/svg+xml;utf8,"
    "<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24'>"
    "<path d='M2.5 4h2.6l2.3 10.2a1.6 1.6 0 0 0 1.6 1.3h8.6a1.6 1.6 0 0 0 1.6-1.2L21 7.5H6.2' "
    "fill='none' stroke='%234ccb7a' stroke-width='2' stroke-linecap='round' stroke-linejoin='round'/>"
    "<circle cx='9.5' cy='19.5' r='1.7' fill='%23efefef'/><circle cx='17' cy='19.5' r='1.7' fill='%23efefef'/></svg>",
    size="large",
)

# Pages grouped by what a visitor is trying to do. Layout only: titles and URLs are unchanged.
SECTIONS = {
    "Prices": ["overview", "prices", "history", "index", "deals"],
    "Produce & meat": ["season", "exotic", "wholesale", "meat"],
    "Shop & stores": ["basket", "stores", "chains", "who"],
    "Data": ["pipeline"] + (["alerts"] if OWNER else []),
}
grouped = {
    title: [nav.PAGES[k] for k in keys] for title, keys in SECTIONS.items()
}
assert sorted(k for keys in SECTIONS.values() for k in keys) == sorted(nav.PAGES), (
    "every page belongs to exactly one section"
)
st.navigation(grouped, position="top").run()
ui.footer()
