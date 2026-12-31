"""A basket list is priced once at a time; a retry waits for the run in flight.

Repeats of the same list while it is still being priced used to each reprice
every store (the browser gives up, the user taps again, the first run keeps
going on the server). Now they share one run and its cached answer.
"""

from __future__ import annotations

import threading
import time
from contextlib import contextmanager

import pandas as pd
import pytest

from app.bridge import data
from app.routers import basket as basket_router
from app.routers.basket import BasketRequest

from .test_basket_date import _item, _setup

ITEMS = [
    {"kind": "produce", "label": "Potatoes", "qty": 1, "key": "potato"},
    {"kind": "produce", "label": "Tomatoes", "qty": 1, "key": "tomato"},
]


def _cheap_setup(client, fake, monkeypatch):
    _setup(
        client, fake, monkeypatch,
        produce_rows=[
            {"key": "potato", "store_id": "1", "price": 4.0,
             "updated": pd.Timestamp("2026-12-29T06:00:00Z")},
            {"key": "potato", "store_id": "2", "price": 9.0,
             "updated": pd.Timestamp("2021-02-14T06:00:00Z")},
            {"key": "tomato", "store_id": "1", "price": 6.0,
             "updated": pd.Timestamp("2026-12-28T06:00:00Z")},
            {"key": "tomato", "store_id": "2", "price": 9.0,
             "updated": pd.Timestamp("2026-12-28T06:00:00Z")},
        ],
        store_rows=[
            {"store_id": "1", "store_name": "S1", "total": 10.0, "carried": 2, "est_total": 10.0},
            {"store_id": "2", "store_name": "S2", "total": 18.0, "carried": 2, "est_total": 18.0},
        ],
        item_rows=[_item(0, "Potatoes"), _item(1, "Tomatoes")],
        lines=[{"store_id": "1", 0: 4.0, 1: 6.0}, {"store_id": "2", 0: 9.0, 1: 9.0}],
    )


def _count_pricing_runs(monkeypatch, delay: float = 0.0) -> list[int]:
    """Count how many times the data layer prices the list; optionally slow it down."""
    runs: list[int] = []
    original = data.compute_basket

    def counted(*args, **kwargs):
        runs.append(1)
        if delay:
            time.sleep(delay)
        return original(*args, **kwargs)

    monkeypatch.setattr(data, "compute_basket", counted, raising=False)
    return runs


def _run_concurrently(req: BasketRequest, workers: int = 8) -> list[dict]:
    barrier = threading.Barrier(workers)
    out: list[dict | Exception] = [None] * workers  # type: ignore[list-item]

    def work(i: int) -> None:
        barrier.wait()
        try:
            out[i] = basket_router._core(req)
        except Exception as err:  # pragma: no cover - surfaced by the assertions below
            out[i] = err

    threads = [threading.Thread(target=work, args=(i,)) for i in range(workers)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=30)
    return out


def test_concurrent_repeats_of_a_list_price_it_once(client, fake, monkeypatch):
    _cheap_setup(client, fake, monkeypatch)
    basket_router.CACHE.clear()
    basket_router.CORE_CACHE.clear()
    runs = _count_pricing_runs(monkeypatch, delay=0.2)

    results = _run_concurrently(BasketRequest(items=ITEMS))

    assert len(runs) == 1, f"list was priced {len(runs)} times"
    assert all(isinstance(r, dict) for r in results), results
    assert {r["prices_as_of"] for r in results} == {"2026-12-28T06:00:00+00:00"}
    assert all(r["undated_barcodes"] == 0 for r in results)
    assert basket_router._FLIGHTS == {}  # nothing left in flight


def test_a_failed_run_is_not_cached_and_the_retry_prices_again(client, fake, monkeypatch):
    _cheap_setup(client, fake, monkeypatch)
    basket_router.CACHE.clear()
    basket_router.CORE_CACHE.clear()
    original = data.compute_basket
    attempts: list[int] = []

    def flaky(*args, **kwargs):
        attempts.append(1)
        if len(attempts) == 1:
            raise RuntimeError("data layer hiccup")
        return original(*args, **kwargs)

    monkeypatch.setattr(data, "compute_basket", flaky, raising=False)
    req = BasketRequest(items=ITEMS)
    with pytest.raises(Exception):
        basket_router._core(req)
    core = basket_router._core(req)

    assert len(attempts) == 2
    assert core["prices_as_of"] == "2026-12-28T06:00:00+00:00"
    assert basket_router._FLIGHTS == {}


def test_partial_basket_is_not_dated_as_fully_priced(client, fake, monkeypatch):
    # Milk has no row at any store and no fetch date: it is left out of the
    # dating, counted as undated, and its barcode is reported as missing, so
    # the total is never presented as a complete, dated basket.
    milk = 7290004131074
    _setup(
        client, fake, monkeypatch,
        produce_rows=[
            {"key": "potato", "store_id": "1", "price": 4.0,
             "updated": pd.Timestamp("2026-12-29T06:00:00Z")},
        ],
        store_rows=[
            {"store_id": "1", "store_name": "S1", "total": 4.0, "carried": 1, "est_total": 4.0},
        ],
        item_rows=[_item(0, "Milk"), _item(1, "Potatoes")],
        lines=[{"store_id": "1", 0: float("nan"), 1: 4.0}],
    )
    monkeypatch.setattr(data, "many_product_prices", lambda bcs: {}, raising=False)
    basket_router.CACHE.clear()
    basket_router.CORE_CACHE.clear()
    answer = client.post("/api/basket", json={"items": [
        {"kind": "product", "label": "Milk", "qty": 1, "barcodes": [milk]},
        {"kind": "produce", "label": "Potatoes", "qty": 1, "key": "potato"},
    ]}).json()
    basket_router.CACHE.clear()
    basket_router.CORE_CACHE.clear()

    assert answer["missing_barcodes"] == [milk]
    assert answer["undated_barcodes"] == 1
    assert answer["prices_as_of"] == "2026-12-29T06:00:00+00:00"
