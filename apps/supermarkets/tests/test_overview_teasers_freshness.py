"""Overview teaser prices are dated where they stand, and an unrankable
chain index says so instead of leaving a silent gap.

The page's price-age caption sits above "Everyday items"; the seasonal
per-kilo cards and "Today's biggest bargains" cards render far below it
(a long phone scroll), so a visitor reading those prices — under a
"Today's" heading — had no date beside them, only the page footer.
These tests render the real functions with invented prices and a stubbed
label, so no chain is called and no date is invented.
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
import produce as P
import ui
from views import deals as deals_view
from views import overview

# AppTest runs this script in the test process, so every stub is restored
# in the finally below; leaking them would break later tests in the suite.
_saved = (P.summary, C.products, deals_view._bargains, deals_view._featured,
          deals_view._card, D.price_age_label, nav.page)
try:
    P.summary = lambda: pd.DataFrame()
    C.products = lambda: pd.DataFrame({{"barcode": [1]}})
    deals_view._bargains = lambda _min: pd.DataFrame({{"name": ["Invented cola"]}})
    deals_view._featured = lambda df: df
    deals_view._card = lambda r: ui.markup("<div class='card'>₪3.50</div>")
    D.price_age_label = lambda: "Price feed age unknown yet."
    nav.page = lambda name: "https://example.invalid/" + name
    overview._teasers()
    empty = pd.DataFrame(
        columns=["banner", "brand", "items", "stores", "index", "vs_typical"])
    overview._cheapest_chain(D.PriceIndex(empty, empty, empty))
finally:
    (P.summary, C.products, deals_view._bargains, deals_view._featured,
     deals_view._card, D.price_age_label, nav.page) = _saved
"""


def _run() -> AppTest:
    at = AppTest.from_string(SCRIPT.format(root=ROOT), default_timeout=120).run()
    assert not at.exception, [str(e.value) for e in at.exception]
    return at


def test_teaser_bargains_carry_the_price_age_caption():
    at = _run()
    captions = [c.value for c in at.caption]
    assert "Price feed age unknown yet." in captions


def test_unrankable_chain_index_explains_itself():
    at = _run()
    texts = [c.value for c in at.caption] + [i.value for i in at.info]
    assert any("enough everyday-item prices to rank" in t for t in texts)
