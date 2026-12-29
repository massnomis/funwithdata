"""The Deals prices are dated where they stand.

Overview, Compare prices and Basket already show data.price_age_label()
beside their figures; the Deals page showed its headline bargain price
with only "Scanned ... ago" above it (when the catalogue was scanned,
not when the chain feeds were published) and the feed date in the page
footer, far below the cards and tables. These tests render the real
page with invented prices and a stubbed label, so no chain is called
and no date is invented.
"""

from pathlib import Path

from streamlit.testing.v1 import AppTest

ROOT = str(Path(__file__).resolve().parents[1])

SCRIPT = """
import sys
sys.path.insert(0, {root!r})

import pandas as pd
import streamlit as st
import catalog as C
import data as D
import nav
from views import deals

# AppTest runs this script in the test process, so every stub is restored
# in the finally below; leaking them would break later tests in the suite.
_orig = (
    C.products, C.built_age, C.is_building, C.promo_deals,
    C.banner_deals, deals._bargains, deals._bargain_map,
    D.price_age_label, nav.page,
)
C.products = lambda: pd.DataFrame([{{"barcode": 1}}])
C.built_age = lambda: 2.0
C.is_building = lambda: False
C.promo_deals = lambda: pd.DataFrame()
C.banner_deals = lambda min_off=15.0: pd.DataFrame()
deals._bargain_map = lambda store, focus=None: None
D.price_age_label = lambda: {label!r}
nav.page = lambda name: st.Page(lambda: None, title="Compare prices")

row = {{
    "barcode": 1, "name": "Milk 1L", "name_en": "Milk",
    "category": "dairy", "price": 4.0, "typical": 8.0, "off": 50.0,
    "save": 4.0, "banner": "BannerA", "brand": "BrandA",
    "store_name": "Store A", "store_en": "Store A", "city": "Tel Aviv",
    "city_en": "Tel Aviv", "address": "", "feed_at": None,
    "products": 10, "agree": 4, "area_id": "x", "store_id": "s1",
    "unit": "/unit", "kind": "product",
    "updated": pd.Timestamp("2026-12-28", tz="UTC"),
}}
deals._bargains = lambda min_off: pd.DataFrame([row])
try:
    deals.render()
finally:
    (
        C.products, C.built_age, C.is_building, C.promo_deals,
        C.banner_deals, deals._bargains, deals._bargain_map,
        D.price_age_label, nav.page,
    ) = _orig
"""


def _render(label: str):
    at = AppTest.from_string(
        SCRIPT.format(root=ROOT, label=label), default_timeout=120
    ).run()
    assert not at.exception, [str(e.value) for e in at.exception]
    return at


def test_deals_headline_price_carries_the_price_age_label():
    label = "Median chain feed still counted was published 3 hours ago."
    at = _render(label)
    # The headline bargain itself is on the page (50% off, \u20aa4.00).
    assert any("\u20aa4.00" in m.value for m in at.markdown)
    assert label in [c.value for c in at.caption]


def test_deals_prices_say_unknown_when_no_feed_seen():
    at = _render("Price feed age unknown yet.")
    assert any("\u20aa4.00" in m.value for m in at.markdown)
    assert "Price feed age unknown yet." in [c.value for c in at.caption]
