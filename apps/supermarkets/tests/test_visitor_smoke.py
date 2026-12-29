"""Visitor smoke: search result -> prices -> freshness -> basket total.

One invented product, no chain called. This is the phone visitor's whole
job in one test: a search match shows a typical price, opening it shows
the cheapest store and the typical price with the price-age wording
beside them, Add to basket puts it in the basket, and the basket page
then totals it with the same age wording. Layout at phone width is not
asserted here (AppTest has no viewport); the result rows are the
phone-first markup by design.
"""

from pathlib import Path

from streamlit.testing.v1 import AppTest

ROOT = str(Path(__file__).resolve().parents[1])
LABEL = "Median chain feed still counted was published 3 hours ago."

SCRIPT = """
import sys
sys.path.insert(0, {root!r})

import pandas as pd
import catalog as C
import data as D
import nav
import views.basket as B
import views.price_check as P

# AppTest runs this script in the test process; restore every stub.
import streamlit as st
_orig = (C.search_catalogue, C.built_age, D.product_prices, D.product_info,
         D.price_age_label, B.hoods.store_hoods, B._store_map, B._hood_map,
         nav.PAGES)
# app.py fills the page registry; stand in for it so page links render.
nav.PAGES = {{name: st.Page(lambda: None, title=name)
             for name in ("prices", "basket")}}
stores = pd.DataFrame(
    [
        ("s1", "CheapStore", "BannerA", "BrandA", "Town", "Town", "town", "", "", 6.0),
        ("s2", "MidStore", "BannerB", "BrandB", "Town", "Town", "town", "", "", 7.0),
        ("s3", "DearStore", "BannerC", "BrandC", "Town", "Town", "town", "", "", 8.0),
    ],
    columns=["store_id", "store_name", "banner", "brand", "city", "city_en",
             "city_key", "address", "area_id", "price"],
)
pp = D.ProductPrices(barcode=7290000000017, name="Milk 1L", manufacturer="Maker",
                     stores=stores, outliers=pd.DataFrame(), typical=7.0)
C.search_catalogue = lambda term: pd.DataFrame([{{
    "barcode": 7290000000017, "name": "Milk 1L", "manufacturer": "Maker",
    "category": "dairy", "stores": 3, "typical": 7.0,
}}])
C.built_age = lambda: 3.0
D.product_prices = lambda barcode: pp
D.product_info = lambda barcode: {{}}
D.price_age_label = lambda: {label!r}
B.hoods.store_hoods = lambda: {{}}
B._store_map = lambda pool, res: None
B._hood_map = lambda pool, res, where: None
try:
    assert P._instant_matches("milk", "milk")
    P._render_product(7290000000017)
    items = nav.basket()
    if items:  # second run, after Add to basket was clicked
        B._results(D.compute_basket(items, {{7290000000017: pp}}))
finally:
    (C.search_catalogue, C.built_age, D.product_prices, D.product_info,
     D.price_age_label, B.hoods.store_hoods, B._store_map, B._hood_map,
     nav.PAGES) = _orig
"""


def _all_text(at) -> str:
    parts = [m.value for m in at.markdown] + [c.value for c in at.caption]
    return "\n".join(parts)


def test_search_to_basket_total_with_freshness_wording():
    at = AppTest.from_string(
        SCRIPT.format(root=ROOT, label=LABEL), default_timeout=120
    ).run()
    assert not at.exception, [str(e.value) for e in at.exception]
    text = _all_text(at)
    # Search match and product page both carry prices and the age wording.
    assert "Milk 1L" in text
    assert "₪7.00" in text  # typical price
    assert "₪6.00" in text  # cheapest single store
    assert LABEL in text

    add = [b for b in at.button if b.key == "pc_add_7290000000017"]
    assert add, "Add to basket button missing"
    at = add[0].click().run()
    assert not at.exception, [str(e.value) for e in at.exception]
    # Basket page totals the added item, dated where it stands.
    text = _all_text(at)
    assert "₪6.00" in text
    assert LABEL in [c.value for c in at.caption]
