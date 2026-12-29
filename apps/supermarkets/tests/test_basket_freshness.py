"""The basket headline total is dated where it stands.

Overview and Compare prices already show data.price_age_label() beside
their figures; the Basket page showed its cheapest-basket total with the
label only in the page footer, far below the tables. These tests render
the real results section with invented prices and a stubbed label, so no
chain is called and no date is invented.
"""

from pathlib import Path

from streamlit.testing.v1 import AppTest

ROOT = str(Path(__file__).resolve().parents[1])

SCRIPT = """
import sys
sys.path.insert(0, {root!r})

import pandas as pd
import data as D
import views.basket as B

# AppTest runs this script in the test process, so every stub is restored
# in the finally below; leaking them would break later tests in the suite.
_orig = (B.hoods.store_hoods, B._store_map, B._hood_map, D.price_age_label)
B.hoods.store_hoods = lambda: {{}}
B._store_map = lambda pool, res: None
B._hood_map = lambda pool, res, where: None
D.price_age_label = lambda: {label!r}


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
milk = prices(1, "Milk", [
    ("s1", "A", "BannerA", "BrandA", town, "", "", 6.0),
    ("s2", "B", "BannerB", "BrandB", town, "", "", 7.0),
    ("s3", "C", "BannerC", "BrandC", town, "", "", 8.0),
], typical=7.0)
bread = prices(2, "Bread", [
    ("s1", "A", "BannerA", "BrandA", town, "", "", 5.0),
    ("s2", "B", "BannerB", "BrandB", town, "", "", 5.0),
    ("s3", "C", "BannerC", "BrandC", town, "", "", 5.0),
], typical=5.0)
basket = [
    {{"id": "milk", "label": "Milk", "qty": 1, "kind": "product", "barcodes": [1]}},
    {{"id": "bread", "label": "Bread", "qty": 1, "kind": "product", "barcodes": [2]}},
]
try:
    B._results(D.compute_basket(basket, {{1: milk, 2: bread}}))
finally:
    B.hoods.store_hoods, B._store_map, B._hood_map, D.price_age_label = _orig
"""


def _render(label: str):
    at = AppTest.from_string(
        SCRIPT.format(root=ROOT, label=label), default_timeout=120
    ).run()
    assert not at.exception, [str(e.value) for e in at.exception]
    return at


def test_basket_total_carries_the_price_age_label():
    label = "Median chain feed still counted was published 3 hours ago."
    at = _render(label)
    # The headline total itself is on the page (cheapest store: 6 + 5).
    assert any("₪11.00" in m.value for m in at.markdown)
    assert label in [c.value for c in at.caption]


def test_basket_total_says_unknown_when_no_feed_seen():
    at = _render("Price feed age unknown yet.")
    assert any("₪11.00" in m.value for m in at.markdown)
    assert "Price feed age unknown yet." in [c.value for c in at.caption]
