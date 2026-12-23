"""Supermarket Explorer, SUPERMARKETS_URL, default port 8730."""

from __future__ import annotations

import pytest
from ui_helpers import (
    assert_clean,
    assert_link_preview,
    assert_links_answer,
    multi_pick,
    open_app,
    pick_option,
    require_up,
    site_url,
    type_into,
    visit_all_tabs,
)

PAGES = [
    "overview",
    "prices",
    "history",
    "index",
    "deals",
    "season",
    "exotic",
    "wholesale",
    "meat",
    "basket",
    "stores",
    "chains",
    "who-sells-what",
    "pipeline",
]


@pytest.fixture(scope="module")
def base():
    return require_up(site_url("SUPERMARKETS_URL"), "supermarkets")


@pytest.mark.parametrize("path", PAGES)
def test_every_page_renders(page, vp, base, path):
    open_app(page, f"{base}/{path}")
    assert_clean(page, vp)


def test_home_links_and_preview(page, vp, base):
    open_app(page, base + "/overview")
    assert_clean(page, vp)
    assert_links_answer(page, base)
    page.goto(base + "/", wait_until="domcontentloaded")
    assert_link_preview(page)


def test_search_product_and_compare_prices(page, vp, base):
    open_app(page, f"{base}/prices")
    type_into(page, "Search products", "Bamba")
    assert_clean(page, vp)
    page.get_by_text("Bamba").first.wait_for(timeout=60_000)
    assert_clean(page, vp)


def test_chain_and_town_filters(page, vp, base):
    open_app(page, f"{base}/deals")
    multi_pick(page, "Towns", "Tel-Aviv")
    multi_pick(page, "Chains", "Carrefour")
    assert_clean(page, vp)
    open_app(page, f"{base}/stores")
    pick_option(page, "Town", "Haifa")
    assert_clean(page, vp)


def test_deals_every_tab(page, vp, base):
    open_app(page, f"{base}/deals")
    names = visit_all_tabs(page, vp)
    assert len(names) >= 4, f"deals tabs missing: {names}"


def test_basket_add_item(page, vp, base):
    open_app(page, f"{base}/basket")
    type_into(page, "Product", "Bamba")
    assert_clean(page, vp)
    visit_all_tabs(page, vp)


def test_price_history_chart(page, vp, base):
    open_app(page, f"{base}/history")
    type_into(page, "Product name or barcode", "במבה")
    page.locator(
        '[data-testid="stVegaLiteChart"], [data-testid="stArrowVegaLiteChart"]'
    ).first.wait_for(timeout=60_000)
    assert_clean(page, vp)


def test_store_map_and_shelf(page, vp, base):
    open_app(page, f"{base}/stores")
    assert_clean(page, vp)
    open_app(page, f"{base}/who-sells-what")
    multi_pick(page, "Town", "Haifa")
    assert_clean(page, vp)


def test_who_sells_what(page, vp, base):
    open_app(page, f"{base}/who-sells-what")
    assert_clean(page, vp)
    assert page.locator('[data-testid="stWidgetLabel"]', has_text="Chains").count() >= 1
