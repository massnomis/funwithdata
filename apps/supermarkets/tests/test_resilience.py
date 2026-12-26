"""Failures must not destroy good data, pin old data, or let one request do unbounded work."""

import json
import os
import threading

import pandas as pd
import pytest

import alerts
import data as D
import jobs
import nav
import over_prices
import produce
from osm_client import OSMError


def test_file_lock_is_exclusive_and_ignores_a_leftover_file(tmp_path, monkeypatch):
    monkeypatch.setattr(jobs, "CACHE_DIR", str(tmp_path))
    (tmp_path / ".x.lock").write_text("12345")  # left by a killed process
    with jobs.file_lock("x") as first:
        with jobs.file_lock("x") as second:
            assert first and not second
    with jobs.file_lock("x") as again:
        assert again


def test_an_empty_chain_list_does_not_replace_the_saved_one(tmp_path, monkeypatch):
    monkeypatch.setattr(D, "CACHE_DIR", str(tmp_path))
    (tmp_path / "c.json").write_text(json.dumps([1, 2, 3]))
    os.utime(tmp_path / "c.json", (0, 0))  # expired
    out = D._with_disk("c.json", 60, lambda: [], valid=D._plausible_chains)
    assert out == [1, 2, 3]
    assert json.loads((tmp_path / "c.json").read_text()) == [1, 2, 3]


def test_a_stale_fallback_is_retried_soon(tmp_path, monkeypatch):
    monkeypatch.setattr(D, "CACHE_DIR", str(tmp_path))
    (tmp_path / "s.json").write_text("[1]")
    os.utime(tmp_path / "s.json", (0, 0))
    clock = [10_000.0]
    monkeypatch.setattr(D.time, "monotonic", lambda: clock[0])

    def down():
        raise OSMError("down")

    calls = []

    @D.cached(ttl=3600)
    def read():
        calls.append(1)
        return D._with_disk("s.json", 60, down)

    assert read() == [1]
    assert read.peek() == [1]
    clock[0] += D.RETRY_STALE_SEC + 1
    assert read.peek() is None  # due for another try, long before the hour is up


def test_a_mostly_failed_run_is_rejected():
    produce._check_complete("x", 1, 20)
    with pytest.raises(produce.IncompleteRun):
        produce._check_complete("x", 5, 20)


def test_produce_discovery_keeps_the_old_file_when_the_upstream_is_down(tmp_path, monkeypatch):
    target = tmp_path / "records.json"
    target.write_text("old")
    monkeypatch.setattr(produce, "RECORDS_FILE", str(target))
    monkeypatch.setattr(produce, "_job_client", lambda: None)
    monkeypatch.setattr(produce, "_pick_stores", lambda: [{"brand": "b", "store_id": "s"}])

    def down(*_args):
        raise OSMError("down")

    monkeypatch.setattr(produce, "_search_store", down)
    with pytest.raises(produce.IncompleteRun):
        produce.discover()
    assert target.read_text() == "old"


def _line(i, codes):
    return {"id": f"i{i}", "kind": "product", "barcodes": codes, "label": "x" * 200, "qty": 1}


def test_a_shared_basket_is_bounded():
    huge = [_line(i, list(range(i * 100 + 1, i * 100 + 100))) for i in range(500)]
    out = nav._bounded(huge)
    codes = {b for it in out for b in it["barcodes"]}
    assert len(out) <= nav.MAX_LINES
    assert len(codes) <= nav.MAX_BARCODES
    assert all(len(it["barcodes"]) <= nav.MAX_PER_LINE and len(it["label"]) <= 80 for it in out)


def test_an_unreadable_history_answer_is_an_over_error(monkeypatch):
    class Reply:
        status_code = 200
        headers = {}

        def json(self):
            raise ValueError("not json")

    monkeypatch.setattr(over_prices.requests, "get", lambda *a, **k: Reply())
    with pytest.raises(over_prices.OverError):
        over_prices._get("/x", {})


@pytest.mark.parametrize(
    ("desc", "qty", "pay", "shelf", "unit"),
    [
        ("3 for 14", 3, 14.0, 6.0, 14 / 3),
        ("4+1 free", 5, 6.0, 6.0, 6.0 * 4 / 5),  # pay is the unit price
        ("1+1", 2, 10.0, 10.0, 5.0),
        ("half price", 1, 5.0, 10.0, 5.0),
    ],
)
def test_deal_unit_price(desc, qty, pay, shelf, unit):
    assert D._deal_unit_price(desc, qty, pay, shelf) == pytest.approx(unit)


def test_a_failed_discovery_still_prices_the_last_list(tmp_path, monkeypatch):
    priced = []

    def down(deadline=None):
        raise OSMError("down")

    monkeypatch.setattr(produce, "RECORDS_FILE", str(tmp_path / "none"))
    monkeypatch.setattr(produce, "PRICES_FILE", str(tmp_path / "none2"))
    monkeypatch.setattr(produce, "discover", down)
    monkeypatch.setattr(produce, "_load_records", lambda: {"records": [1]})
    monkeypatch.setattr(produce, "price", lambda deadline=None: priced.append(1))
    produce.refresh()
    assert priced == [1]


def test_job_backoff_doubles_and_resets(tmp_path, monkeypatch):
    monkeypatch.setattr(jobs, "CACHE_DIR", str(tmp_path))
    monkeypatch.setattr(jobs.time, "time", lambda: 1000.0)
    jobs._note_started("t", 600)
    jobs._note_outcome("t", True)
    assert jobs._retry_at["t"] == 1000.0 + jobs.BACKOFF_FIRST_SEC
    jobs._note_started("t", 600)
    jobs._note_outcome("t", True)
    assert jobs._retry_at["t"] == 1000.0 + 2 * jobs.BACKOFF_FIRST_SEC
    jobs._note_started("t", 600)
    jobs._note_outcome("t", False)
    assert "t" not in jobs._retry_at


def test_marks_made_during_a_check_survive_it(tmp_path, monkeypatch):
    monkeypatch.setattr(alerts, "STATE_FILE", str(tmp_path / "state.json"))
    monkeypatch.setattr(alerts, "WATCHES_FILE", str(tmp_path / "watches.json"))
    old = {"key": "k", "line": "x", "watch": "w", "at": "2026-01-01", "seen": False}
    alerts._save_state({**alerts._load_state(), "feed": [old]})
    monkeypatch.setattr(
        alerts,
        "load_watches",
        lambda: [{"id": "w1", "code": "p|7290000066318|1|x", "area": {}, "aisles": []}],
    )

    def slow_prices(_barcodes):
        alerts.mark_all_seen()  # the owner reads the feed while the chains answer
        return {}

    alerts.check_watches(price_fetch=slow_prices, promo_fetch=lambda p: {})
    assert alerts._load_state()["feed"][0]["seen"]


def test_a_total_promotion_outage_is_counted(monkeypatch):
    monkeypatch.setattr(
        D, "chains_df", lambda: pd.DataFrame({"chain_id": ["c1"], "banner": ["b"], "brand": ["b"]})
    )
    stores = pd.DataFrame({"chain_id": ["c1"], "store_id": ["s1"], "price": [5.0]})
    pp = D.ProductPrices(1, "x", "", stores, pd.DataFrame(), 5.0)

    def down(_barcode, _chain):
        raise OSMError("down")

    out = D.product_promotions(pp, fetch=down)
    assert out.empty
    assert (out.attrs["failed"], out.attrs["asked"]) == (1, 1)
