"""Tests run against a stub of the Streamlit app's data layer, so no cache or token is needed."""

from __future__ import annotations

import os
import sys
import tempfile
from pathlib import Path

STUB = Path(tempfile.mkdtemp(prefix="supermarkets-stub-"))
(STUB / "config.py").write_text("LIVE_FEED_DAYS = 7\nENGLISH_TERMS = {'milk': 'חלב', 'bread': 'לחם'}\nSTAPLES = ((7290004131074, 'Milk', '🥛'),)\n")
(STUB / "categories.py").write_text("")
(STUB / "catalog.py").write_text("")
for name in ("store_locations", "assortment", "meat_cheese", "produce", "wholesale"):
    (STUB / f"{name}.py").write_text("")
(STUB / "exotic.py").write_text("EXOTIC_KEYS = ()\n")
(STUB / "collection_queue.py").write_text(
    "def enqueue(kind, value): return {'state': 'collecting', 'retry_after': 5}\n"
    "def stats(): return {'depth': 0}\n"
)
(STUB / "osm_client.py").write_text(
    "class OSMError(RuntimeError):\n"
    "    def __init__(self, msg='', status=None, path=None):\n"
    "        super().__init__(msg)\n"
    "class OSMNotFound(OSMError):\n"
    "    pass\n"
    "def load_token():\n"
    "    return 'test'\n"
)
(STUB / "data.py").write_text(
    "import pandas as pd\n"
    "def brands_df(): return pd.DataFrame(columns=['brand','stores','listings','banners','last_update','cities','per_store'])\n"
    "def chains_df(): return pd.DataFrame()\n"
    "def search_cache_name(query, store_id=None): return 'search_' + query\n"
    "def _disk_read(name, max_age=None): return None\n"
    "def _disk_read_at(name, max_age=None): return None, None\n"
    "def note_disk_echo(name, fetched_at): pass\n"
    "def source_fetched_at(name): return None\n"
    "def stores_df(): return pd.DataFrame(columns=['store_id','is_live','city','brand','banner','store_name','address','city_en'])\n"
    "def pipeline(): return {'status': 'healthy', 'totalChains': 0}, pd.DataFrame(columns=['status','hours','last_update','chain_id','banner','stores','listings_now','price_rows','promo_rows','is_real'])\n"
    "def banner_baskets(stores, typical_total):\n"
    "    if stores.empty: return pd.DataFrame()\n"
    "    out = stores.groupby(['banner','brand']).agg(stores=('store_id','count'), min=('est_total','min'), median=('est_total','median'), max=('est_total','max'), carried=('carried','median')).reset_index().sort_values('median', ignore_index=True)\n"
    "    out['vs_typical'] = (out['median'] / typical_total - 1) * 100\n"
    "    return out\n"
)
os.environ["SUPERMARKETS_SRC"] = str(STUB)
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pytest  # noqa: E402
from app.bridge import data  # noqa: E402
from app.main import app  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402


@pytest.fixture
def client() -> TestClient:
    return TestClient(app)


@pytest.fixture
def fake(monkeypatch):
    """The stub data module; tests set the functions they need on it."""

    def put(obj, name, value):
        monkeypatch.setattr(obj, name, value, raising=False)

    return put, data
