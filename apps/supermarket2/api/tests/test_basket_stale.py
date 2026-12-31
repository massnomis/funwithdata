"""Stale price files: warned after 7 days, kept listed, never silently cheapest.

Samuel 2026-12-31 (Duet supermarket stale-data decisions): basket total dated
prominently by the winning store's latest price file, stale warning after
7 days, stale stores keep-flagged below fresh stores in ranking.
"""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from types import SimpleNamespace

import pandas as pd

from app.logic import towns
from app.routers import basket as basket_router

NOW = datetime(2026, 12, 31, 12, 0, tzinfo=UTC).timestamp()


def _stores(rows):
    base = {"banner": "A", "brand": "A", "city": "x", "area_id": "r1",
            "address": "", "missing": "", "filled": 0.0, "carried": 1}
    return pd.DataFrame([{**base, **row} for row in rows])


def test_stale_store_demoted_below_fresh_even_when_cheaper():
    stores = _stores([
        {"store_id": "stale-cheap", "store_name": "Old", "total": 5.0, "est_total": 5.0, "stale": True},
        {"store_id": "fresh", "store_name": "New", "total": 9.0, "est_total": 9.0, "stale": False},
    ])
    ranked = towns.ranked_stores(stores, 1)
    assert list(ranked["store_id"]) == ["fresh", "stale-cheap"]


def test_all_stale_cheapest_still_headlines_flagged():
    stores = _stores([
        {"store_id": "b", "store_name": "B", "total": 9.0, "est_total": 9.0, "stale": True},
        {"store_id": "a", "store_name": "A", "total": 5.0, "est_total": 5.0, "stale": True},
    ])
    ranked = towns.ranked_stores(stores, 1)
    assert ranked.iloc[0]["store_id"] == "a"
    assert bool(ranked.iloc[0]["stale"]) is True


def test_annotate_dates_by_store_feed_and_flags_over_7_days():
    old = datetime.fromtimestamp(NOW, UTC) - timedelta(days=10)
    fresh = datetime.fromtimestamp(NOW, UTC) - timedelta(days=1)
    stores = _stores([
        {"store_id": "old", "store_name": "Old", "total": 5.0, "est_total": 5.0,
         "feed_at": old.isoformat()},
        {"store_id": "new", "store_name": "New", "total": 9.0, "est_total": 9.0,
         "feed_at": fresh.isoformat()},
        {"store_id": "undated", "store_name": "?", "total": 7.0, "est_total": 7.0,
         "feed_at": None},
    ])
    items = [{"id": 0, "kind": "product", "barcodes": [123], "key": None}]
    res = SimpleNamespace(lines=pd.DataFrame(
        [{"store_id": "old", 0: 5.0}, {"store_id": "new", 0: 9.0},
         {"store_id": "undated", 0: 7.0}]).set_index("store_id"))
    out = basket_router._annotate_staleness(stores, items, res, {}, None, now=NOW)
    by_id = {r["store_id"]: r for r in out.to_dict("records")}
    assert by_id["old"]["stale"] is True or by_id["old"]["stale"] == True  # noqa: E712
    assert by_id["old"]["price_age_days"] == 10.0
    assert by_id["old"]["prices_as_of"].startswith(old.date().isoformat())
    assert not by_id["new"]["stale"]
    assert by_id["undated"]["stale"]  # undated never silently wins
    assert pd.isna(by_id["undated"]["prices_as_of"])  # clean() -> None in JSON
