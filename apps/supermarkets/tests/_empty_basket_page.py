"""Helper for test_basket_empty.py: renders the Basket page with an empty basket.

The tab bodies and the network calls are replaced with fakes, so the test checks what
the page shows with no basket: the Sales near you panel and the aisle best sellers."""

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import pandas as pd  # noqa: E402
import views.basket as B  # noqa: E402

# Take the modules from the page, not by a fresh import: when several projects are tested in one
# run, a fresh import can be a second copy, and fakes put on it would not reach the page.
AL = B.AL
C = AL.C
D = AL.D

MILK = 7290000000011
TS = pd.Timestamp.now(tz="UTC")
STORES = [
    dict(
        store_id="s1",
        chain_id="c1",
        banner="Rami",
        store_name="Rami TLV",
        city="תל אביב",
        area_id="",
        lat=32.07,
        lon=34.78,
        price=8.0,
        last_changed=TS - pd.Timedelta(days=1),
    ),
    dict(
        store_id="s2",
        chain_id="c1",
        banner="Rami",
        store_name="Rami TLV 2",
        city="תל אביב",
        area_id="",
        lat=32.08,
        lon=34.79,
        price=8.1,
        last_changed=TS - pd.Timedelta(days=1),
    ),
    dict(
        store_id="s3",
        chain_id="c2",
        banner="Osher",
        store_name="Osher",
        city="חיפה",
        area_id="",
        lat=32.79,
        lon=34.99,
        price=10.0,
        last_changed=TS - pd.Timedelta(days=1),
    ),
]
PP = D.ProductPrices(
    MILK, "חלב תנובה 3%", "", pd.DataFrame(STORES), pd.DataFrame(), 10.0, pd.DataFrame()
)
PROMO = pd.DataFrame(
    [
        dict(
            chain_id="c1",
            banner="Rami",
            deal="מבצע",
            kind="Deal",
            buy=1,
            pay=8.8,
            per_unit=8.8,
            shelf=10.0,
            saving_pct=12.0,
            item_deal=True,
            min_basket=float("nan"),
            ends=pd.NaT,
        )
    ]
)


def _fake_promos(prices, workers=6, max_chains=16):
    return {MILK: PROMO}


def _fake_prices(barcodes, workers=6):
    return {MILK: PP} if MILK in barcodes else {}


def _no_network(*args, **kwargs):
    raise AssertionError("the sales view must read the aisle snapshot, not the chains")


B._tab_search = B._tab_aisles = B._tab_produce = B._tab_presets = B._tab_share = lambda: None
C.products = lambda: pd.DataFrame(
    [{"barcode": MILK, "category": "dairy", "stores": 9, "name": "x"}]
)
AL.promos_for = _fake_promos
D.many_product_prices = _fake_prices

# the test points the snapshots at a temp folder
AL.AISLE_DIR = os.environ["AISLE_TEST_DIR"]
if os.environ.get("BUILD_SNAPSHOT") == "1":
    AL.build_aisle("dairy")
    # from here on, any chain lookup is a failure: the aisle view must not make one
    D.many_product_prices = _no_network
    AL.promos_for = _no_network

B.render()
