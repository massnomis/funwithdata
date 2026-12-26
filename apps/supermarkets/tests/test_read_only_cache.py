"""Basket Map reads this app's cache files back through the data layer. A read must never
rewrite the file: the mtime is the only record of when the prices were fetched, and resetting
it hides the age there and makes this app see its own stale copy as fresh, skipping the
upstream refresh and freezing a touched barcode at first-save prices."""

import json
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import data as D  # noqa: E402

OLD = time.time() - 7 * 24 * 3600  # a week-old saved copy


def _save_old(tmp_path, name, value):
    path = tmp_path / name
    path.write_text(json.dumps(value), encoding="utf-8")
    os.utime(path, (OLD, OLD))
    return path


class EchoClient:
    """What Basket Map's read-only client does: answer from the saved file, age ignored."""

    def cross_chain(self, barcode):
        name = f"xchain_{barcode}.json"
        raw, fetched_at = D._disk_read_at(name, None)
        D.note_disk_echo(name, fetched_at)
        return raw

    def search(self, query, *, limit=60, offset=0, store_id=None, chain_id=None):
        name = D.search_cache_name(query, store_id)
        items, fetched_at = D._disk_read_at(name, None)
        D.note_disk_echo(name, fetched_at)
        return {"items": items[offset : offset + limit], "has_more": False}


def test_read_only_cross_chain_read_does_not_reset_the_fetch_time(monkeypatch, tmp_path):
    monkeypatch.setattr(D, "CACHE_DIR", str(tmp_path))
    monkeypatch.setattr(D, "READ_ONLY_CACHE", True)
    barcode = 7290999999901
    saved = {"chainComparison": [{"barcode": barcode}]}
    path = _save_old(tmp_path, f"xchain_{barcode}.json", saved)
    monkeypatch.setattr(D, "client", lambda: EchoClient())

    assert D._cross_chain_raw(barcode) == saved
    assert path.stat().st_mtime == OLD  # the read did not rejuvenate the copy
    assert json.loads(path.read_text(encoding="utf-8")) == saved
    assert D.source_fetched_at(f"xchain_{barcode}.json") == OLD


def test_read_only_search_read_does_not_reset_the_fetch_time(monkeypatch, tmp_path):
    monkeypatch.setattr(D, "CACHE_DIR", str(tmp_path))
    monkeypatch.setattr(D, "READ_ONLY_CACHE", True)
    items = [{"productBarcode": 10_000_003, "productName": "echo-milk-test"}]
    path = _save_old(tmp_path, D.search_cache_name("echo-milk-test"), items)
    monkeypatch.setattr(D, "client", lambda: EchoClient())

    assert D._search_raw("echo-milk-test", None) == items
    assert path.stat().st_mtime == OLD
    assert D.source_fetched_at(D.search_cache_name("echo-milk-test")) == OLD


def test_a_basket_map_read_does_not_suppress_the_next_upstream_refresh(monkeypatch, tmp_path):
    monkeypatch.setattr(D, "CACHE_DIR", str(tmp_path))
    barcode = 7290999999902
    name = f"xchain_{barcode}.json"
    path = _save_old(tmp_path, name, {"chainComparison": [{"price": 1}]})

    # Basket Map reads the week-old copy first.
    monkeypatch.setattr(D, "READ_ONLY_CACHE", True)
    monkeypatch.setattr(D, "client", lambda: EchoClient())
    D._cross_chain_raw(barcode)
    assert path.stat().st_mtime == OLD

    # This app's next refresh still sees an old file, so it calls upstream and saves anew.
    monkeypatch.setattr(D, "READ_ONLY_CACHE", False)
    calls = []

    class Upstream:
        def cross_chain(self, bc):
            calls.append(bc)
            return {"chainComparison": [{"price": 2}]}

    monkeypatch.setattr(D, "client", lambda: Upstream())
    fresh = D._with_disk(name, D.TTL_PRICES, lambda: D.client().cross_chain(barcode))
    assert calls == [barcode]
    assert fresh == {"chainComparison": [{"price": 2}]}
    assert path.stat().st_mtime > OLD


def test_a_genuine_fetch_still_updates_the_fetch_time_even_when_prices_are_unchanged(
    monkeypatch, tmp_path
):
    monkeypatch.setattr(D, "CACHE_DIR", str(tmp_path))
    monkeypatch.setattr(D, "READ_ONLY_CACHE", False)
    saved = {"chainComparison": [{"price": 1}]}
    path = _save_old(tmp_path, "xchain_7290999999903.json", saved)
    assert D._with_disk("xchain_7290999999903.json", D.TTL_PRICES, lambda: saved) == saved
    assert path.stat().st_mtime > OLD  # fetched just now, so the copy is fresh again


def test_read_only_writes_are_refused_on_every_path(monkeypatch, tmp_path):
    monkeypatch.setattr(D, "CACHE_DIR", str(tmp_path))
    monkeypatch.setattr(D, "READ_ONLY_CACHE", True)
    path = _save_old(tmp_path, "pipeline.json", {"saved_at": "old", "raw": {}})
    D._disk_write("pipeline.json", {"saved_at": "new", "raw": {}})
    assert path.stat().st_mtime == OLD
    assert json.loads(path.read_text(encoding="utf-8"))["saved_at"] == "old"
