"""Complete searches and cross-chain prices are saved to the cache folder, for the read-only Basket Map
API. A partial search is not saved, because the API would then serve an incomplete answer."""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import data as D  # noqa: E402


def test_search_name_is_per_query_and_store():
    assert D.search_cache_name(" milk ") == D.search_cache_name("milk")
    assert D.search_cache_name("milk") != D.search_cache_name("milk", "store-1")
    assert D.search_cache_name("milk").startswith("search_")


def test_complete_search_is_saved(monkeypatch, tmp_path):
    monkeypatch.setattr(D, "CACHE_DIR", str(tmp_path))
    items = [{"productBarcode": 10_000_001, "productName": "saved-milk-test"}]
    monkeypatch.setattr(D, "_search_pages", lambda query, store_id: (items, True))
    assert D._search_raw("saved-milk-test", None) == items
    assert D._disk_read(D.search_cache_name("saved-milk-test"), None) == items


def test_partial_search_is_not_saved(monkeypatch, tmp_path):
    monkeypatch.setattr(D, "CACHE_DIR", str(tmp_path))
    partial = [{"productBarcode": 10_000_002, "productName": "partial-milk-test"}]
    monkeypatch.setattr(D, "_search_pages", lambda query, store_id: (partial, False))
    with pytest.raises(D._PartialSearch):
        D._search_raw("partial-milk-test", None)
    assert D._disk_read(D.search_cache_name("partial-milk-test"), None) is None


def test_cross_chain_answer_is_saved_for_any_barcode(monkeypatch, tmp_path):
    monkeypatch.setattr(D, "CACHE_DIR", str(tmp_path))

    class Stub:
        def cross_chain(self, barcode):
            return {"chainComparison": [{"barcode": barcode}]}

    monkeypatch.setattr(D, "client", lambda: Stub())
    barcode = 7290999999999  # not a staple
    D._cross_chain_raw(barcode)
    assert D._disk_read(f"xchain_{barcode}.json", None) == {
        "chainComparison": [{"barcode": barcode}]
    }
