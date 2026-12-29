"""The everyday visitor path, end to end on invented data.

Search a Hebrew word, read the typical price and the price-age line,
add the product to the basket, then read the cheapest store total for
that basket. AppTest renders the real search, add-to-basket and basket
results code with stubbed catalogue/prices, so no chain is called and
no date is invented. It is not a browser: the phone-width part is
asserted on the stylesheet the page injects (the 640px breakpoint and
the search-row grid), not on rendered pixels.
"""

from pathlib import Path

from streamlit.testing.v1 import AppTest

ROOT = str(Path(__file__).resolve().parents[1])
LABEL = "Median chain feed still counted was published 3 hours ago."
MILK = "חלב טרי 3%"
BREAD = "לחם אחיד"

SEARCH_SCRIPT = """
import sys
sys.path.insert(0, __ROOT__)

import pandas as pd
import streamlit as st
import catalog as C
import data as D
import nav
import ui
import views.price_check as PC

# AppTest runs this script in the test process, so every stub is restored
# in the finally below; leaking them would break later tests in the suite.
_orig = (C.products, C.built_age, D.price_age_label, st.container)
_pages = dict(nav.PAGES)
catalogue = pd.DataFrame({
    "barcode": [1, 2],
    "name": [__MILK__, __BREAD__],
    "category": ["dairy", "bread"],
    "stores": [1200, 800],
    "typical": [7.35, 6.0],
})
C.products = lambda: catalogue
C.built_age = lambda: 2.0
D.price_age_label = lambda: __LABEL__
nav.PAGES.update({
    "prices": st.Page(lambda: None, title="Compare prices", url_path="prices"),
    "basket": st.Page(lambda: None, title="Basket", url_path="basket"),
})
keys = []
_real_container = st.container
def _recording_container(*args, **kwargs):
    keys.append(kwargs.get("key"))
    return _real_container(*args, **kwargs)
st.container = _recording_container
try:
    ui.inject_css()
    assert PC._instant_matches("חלב", "חלב")
    pp = D.ProductPrices(
        barcode=1, name=__MILK__, manufacturer="",
        stores=pd.DataFrame(), outliers=pd.DataFrame(), typical=7.35,
    )
    PC._add_to_basket(pp)
    st.session_state["row_keys"] = keys
finally:
    C.products, C.built_age, D.price_age_label, st.container = _orig
    nav.PAGES.clear()
    nav.PAGES.update(_pages)
"""

BASKET_SCRIPT = """
import sys
sys.path.insert(0, __ROOT__)

import pandas as pd
import data as D
import views.basket as B

_orig = (B.hoods.store_hoods, B._store_map, B._hood_map, D.price_age_label)
B.hoods.store_hoods = lambda: {}
B._store_map = lambda pool, res: None
B._hood_map = lambda pool, res, where: None
D.price_age_label = lambda: __LABEL__


def prices(barcode, name, rows, typical):
    stores = pd.DataFrame(
        rows,
        columns=["store_id", "store_name", "banner", "brand", "city",
                 "area_id", "address", "price"],
    )
    return D.ProductPrices(
        barcode=barcode, name=name, manufacturer="", stores=stores,
        outliers=pd.DataFrame(), typical=typical,
    )


town = D.DEFAULT_TOWN
milk = prices(1, __MILK__, [
    ("s1", "A", "BannerA", "BrandA", town, "", "", 6.0),
    ("s2", "B", "BannerB", "BrandB", town, "", "", 7.0),
    ("s3", "C", "BannerC", "BrandC", town, "", "", 8.0),
], typical=7.35)
bread = prices(2, __BREAD__, [
    ("s1", "A", "BannerA", "BrandA", town, "", "", 5.0),
    ("s2", "B", "BannerB", "BrandB", town, "", "", 5.0),
    ("s3", "C", "BannerC", "BrandC", town, "", "", 5.0),
], typical=6.0)
basket = [
    {"id": "milk", "label": __MILK__, "qty": 1, "kind": "product", "barcodes": [1]},
    {"id": "bread", "label": __BREAD__, "qty": 1, "kind": "product", "barcodes": [2]},
]
try:
    B._results(D.compute_basket(basket, {1: milk, 2: bread}))
finally:
    B.hoods.store_hoods, B._store_map, B._hood_map, D.price_age_label = _orig
"""


def _run(script: str):
    script = (
        script.replace("__ROOT__", repr(ROOT))
        .replace("__LABEL__", repr(LABEL))
        .replace("__MILK__", repr(MILK))
        .replace("__BREAD__", repr(BREAD))
    )
    at = AppTest.from_string(script, default_timeout=120).run()
    assert not at.exception, [str(e.value) for e in at.exception]
    return at


def test_search_row_hebrew_price_date_and_tappable_phone_row():
    at = _run(SEARCH_SCRIPT)
    html = "\n".join(m.value for m in at.markdown)
    # Hebrew name isolated right-to-left, typical price beside it.
    assert f"<bdi dir='rtl' lang='he' class='he'>{MILK}</bdi>" in html
    assert "₪7.35" in html
    # The price-age line stands with the matches, not only in a footer.
    assert any(LABEL in c.value for c in at.caption)
    # The row's link names the product, Hebrew isolated in plain text.
    labels = [link.label for link in at.page_link]
    assert f"Compare prices for \u2068{MILK}\u2069" in labels


    # The search row has no emoji cell, so it needs its own grid: name
    # in the flexible column, not squeezed into the 2rem emoji column
    # the staple rows use.
    assert "class='row search'" in html
    assert ".row.search { grid-template-columns: 1fr auto .8rem; }" in html
    # Phone rules and a visible keyboard focus ring ship with the page.
    assert "@media (max-width: 640px)" in html
    assert '[class*="st-key-row_"]:focus-within' in html
    # The row container key must match that stylesheet: the whole-row
    # link overlay, hover and focus rules key off the st-key-row_
    # prefix, so a differently named key leaves a visible duplicate
    # link under the row and the row itself untappable.
    row_keys = [k for k in at.session_state["row_keys"] if k]
    assert row_keys and all(k.startswith("row_") for k in row_keys), row_keys


def test_add_to_basket_keeps_hebrew_label_and_isolates_it():
    at = _run(SEARCH_SCRIPT)
    add = [b for b in at.button if b.label == "Add to basket"]
    assert len(add) == 1
    add[0].click().run()
    assert not at.exception, [str(e.value) for e in at.exception]
    basket = at.session_state["basket"]
    assert len(basket) == 1
    assert basket[0]["barcodes"] == [1]
    assert basket[0]["label"] == MILK
    # Plain-text toast: the Hebrew label is bidi-isolated so the
    # quantity and wording around it cannot be reordered.
    assert any(f"\u2068{MILK}\u2069" in t.value for t in at.toast)


def test_basket_store_total_for_the_same_items():
    at = _run(BASKET_SCRIPT)
    html = "\n".join(m.value for m in at.markdown)
    # Cheapest store: milk 6.00 + bread 5.00, dated where it stands.
    assert "₪11.00" in html
    assert LABEL in [c.value for c in at.caption]
    # Hebrew item names in the item-by-item breakdown, isolated.
    assert f"<span dir='rtl' lang='he'>{MILK}</span>" in html
    assert f"<span dir='rtl' lang='he'>{BREAD}</span>" in html
