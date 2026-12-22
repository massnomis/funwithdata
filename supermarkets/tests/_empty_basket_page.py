"""Helper for test_basket_empty.py: renders the Basket page with an empty basket.

The tab bodies and the network calls are replaced with fakes, so the test checks what
the page shows with no basket: the Sales near you panel and the aisle best sellers."""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import pandas as pd  # noqa: E402

import alerts as AL  # noqa: E402
import catalog as C  # noqa: E402
import data as D  # noqa: E402
import views.basket as B  # noqa: E402

MILK = 7290000000011
TS = pd.Timestamp.now(tz="UTC")
STORES = [
    dict(store_id="s1", chain_id="c1", banner="Rami", store_name="Rami TLV", city="תל אביב",
         area_id="", lat=32.07, lon=34.78, price=8.0, last_changed=TS - pd.Timedelta(days=1)),
    dict(store_id="s2", chain_id="c1", banner="Rami", store_name="Rami TLV 2", city="תל אביב",
         area_id="", lat=32.08, lon=34.79, price=8.1, last_changed=TS - pd.Timedelta(days=1)),
    dict(store_id="s3", chain_id="c2", banner="Osher", store_name="Osher", city="חיפה",
         area_id="", lat=32.79, lon=34.99, price=10.0, last_changed=TS - pd.Timedelta(days=1)),
]
PP = D.ProductPrices(MILK, "חלב תנובה 3%", "", pd.DataFrame(STORES), pd.DataFrame(), 10.0, pd.DataFrame())
PROMO = pd.DataFrame([dict(chain_id="c1", banner="Rami", deal="מבצע", kind="Deal", buy=1, pay=8.8,
                           per_unit=8.8, shelf=10.0, saving_pct=12.0, item_deal=True,
                           min_basket=float("nan"), ends=pd.NaT)])

B._tab_search = B._tab_aisles = B._tab_produce = B._tab_presets = B._tab_share = lambda: None
C.products = lambda: pd.DataFrame([{"barcode": MILK, "category": "dairy", "stores": 9, "name": "x"}])
D.many_product_prices = lambda barcodes, workers=6: {MILK: PP} if MILK in barcodes else {}
AL.promos_for = lambda prices: {MILK: PROMO}

B.render()
