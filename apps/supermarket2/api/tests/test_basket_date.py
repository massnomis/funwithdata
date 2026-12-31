"""The basket total is dated by the price rows behind the cheapest basket.

Samuel's call 2026-12-29: prices_as_of is the oldest collection time among
the actual rows that make up the cheapest basket total shown (that store's
own rows, plus the typical-price source for items it does not list). Dating
by the oldest row anywhere for each item made a produce basket read
"14 Feb 2021" because some other store's row was years old, even though
every price in the total shown was collected this week. Rows at the
cheapest store that are genuinely old still date the total old: no stale
rows are excluded and no median is taken over the basket.
"""

from __future__ import annotations

from types import SimpleNamespace

import pandas as pd

from app.routers import basket as basket_router

MILK = 7290004131074
MILK_ALT = 7290004131081


def _stores(rows):
    base = {"banner": "A", "brand": "A", "city": "x", "area_id": "r1",
            "address": "", "missing": "", "filled": 0.0}
    return pd.DataFrame([{**base, **row} for row in rows])


def _setup(client, fake, monkeypatch, *, produce_rows, store_rows, item_rows,
           lines, prices=None, fetched=None):
    setattr_, mod = fake
    res = SimpleNamespace(
        items=pd.DataFrame(item_rows),
        stores=_stores(store_rows),
        lines=pd.DataFrame(lines).set_index("store_id") if lines else pd.DataFrame(),
        typical_total=5.5,
        n_items=len(item_rows),
    )
    setattr_(mod, "many_product_prices",
             lambda bcs: {bc: (prices or {}).get(bc, object()) for bc in bcs})
    setattr_(mod, "compute_basket", lambda payload, prices_, produce: res)
    setattr_(mod, "best_store_pairs", lambda r, ranked: pd.DataFrame())
    setattr_(
        mod,
        "stores_df",
        lambda: pd.DataFrame(
            [{"store_id": sid, "lat": 32.0, "lon": 34.8, "dot_lat": 32.0,
              "dot_lon": 34.8, "area_id": "r1", "city_en": "X"}
             for sid in {r["store_id"] for r in store_rows}]
        ),
    )
    stamps = fetched or {}
    setattr_(mod, "source_fetched_at", lambda name: stamps.get(name))
    from app.bridge import produce as produce_bridge

    frame = pd.DataFrame(produce_rows)
    monkeypatch.setattr(produce_bridge, "standard", lambda: frame, raising=False)
    monkeypatch.setattr(produce_bridge, "main_basis", lambda x: x, raising=False)
    basket_router.CACHE.clear()
    basket_router.CORE_CACHE.clear()
    return client


def _item(idx, label, stores=1):
    return {"id": idx, "label": label, "qty": 1, "unit": "kg", "typical": 5.5,
            "line_typical": 5.5, "options": 1, "cheapest_banner": "A",
            "cheapest_price": 5.0, "stores": stores}


def _post(client, items):
    answer = client.post("/api/basket", json={"items": items}).json()
    basket_router.CACHE.clear()
    basket_router.CORE_CACHE.clear()
    return answer


def test_old_row_at_another_store_does_not_date_the_cheapest_total(client, fake, monkeypatch):
    # The live defect: potato/tomato rows from 2021 exist at store 2, but the
    # cheapest basket (store 1) is priced from this week's rows.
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
             "updated": pd.Timestamp("2021-06-01T06:00:00Z")},
        ],
        store_rows=[
            {"store_id": "1", "store_name": "S1", "total": 10.0, "carried": 2, "est_total": 10.0},
            {"store_id": "2", "store_name": "S2", "total": 18.0, "carried": 2, "est_total": 18.0},
        ],
        item_rows=[_item(0, "Potatoes"), _item(1, "Tomatoes")],
        lines=[{"store_id": "1", 0: 4.0, 1: 6.0}, {"store_id": "2", 0: 9.0, 1: 9.0}],
    )
    answer = _post(client, [
        {"kind": "produce", "label": "Potatoes", "qty": 1, "key": "potato"},
        {"kind": "produce", "label": "Tomatoes", "qty": 1, "key": "tomato"},
    ])
    assert answer["prices_as_of"] == "2026-12-28T06:00:00+00:00"
    # Newest of the same stamps: other stores' rows never enter the range.
    assert answer["prices_newest"] == "2026-12-29T06:00:00+00:00"
    assert answer["undated_barcodes"] == 0


def test_genuinely_old_rows_at_the_cheapest_store_still_date_it_old(client, fake, monkeypatch):
    _setup(
        client, fake, monkeypatch,
        produce_rows=[
            {"key": "potato", "store_id": "1", "price": 4.0,
             "updated": pd.Timestamp("2021-02-14T06:00:00Z")},
            {"key": "potato", "store_id": "2", "price": 9.0,
             "updated": pd.Timestamp("2026-12-29T06:00:00Z")},
        ],
        store_rows=[
            {"store_id": "1", "store_name": "S1", "total": 4.0, "carried": 1, "est_total": 4.0},
            {"store_id": "2", "store_name": "S2", "total": 9.0, "carried": 1, "est_total": 9.0},
        ],
        item_rows=[_item(0, "Potatoes")],
        lines=[{"store_id": "1", 0: 4.0}, {"store_id": "2", 0: 9.0}],
    )
    answer = _post(client, [{"kind": "produce", "label": "Potatoes", "qty": 1, "key": "potato"}])
    # Samuel 2026-12-31: the 2021 store is stale (>7 days) — kept listed and
    # flagged, but the fresh store headlines, dated by its own rows.
    assert answer["prices_as_of"] == "2026-12-29T06:00:00+00:00"
    assert answer["prices_stale"] is False
    assert answer["stale_stores"] == 1
    stale = [s for s in answer["stores"] if s["store_id"] == "1"]
    assert stale and stale[0]["stale"] is True
    assert stale[0]["prices_as_of"].startswith("2021-02-14")
    assert answer["undated_barcodes"] == 0


def test_cheapest_variety_row_at_the_store_is_the_one_that_dates_it(client, fake, monkeypatch):
    # Two potato varieties at the cheapest store: the total uses the cheaper
    # one, so its row's date is the one behind the total.
    _setup(
        client, fake, monkeypatch,
        produce_rows=[
            {"key": "potato", "store_id": "1", "price": 4.0,
             "updated": pd.Timestamp("2026-12-28T06:00:00Z")},
            {"key": "potato", "store_id": "1", "price": 6.0,
             "updated": pd.Timestamp("2021-02-14T06:00:00Z")},
        ],
        store_rows=[
            {"store_id": "1", "store_name": "S1", "total": 4.0, "carried": 1, "est_total": 4.0},
        ],
        item_rows=[_item(0, "Potatoes")],
        lines=[{"store_id": "1", 0: 4.0}],
    )
    answer = _post(client, [{"kind": "produce", "label": "Potatoes", "qty": 1, "key": "potato"}])
    assert answer["prices_as_of"] == "2026-12-28T06:00:00+00:00"


def test_missing_item_dates_by_its_typical_price_source(client, fake, monkeypatch):
    # Milk is not listed at the cheapest store, so the total estimates it at
    # the typical price; that estimate dates from the milk price fetch.
    milk_prices = SimpleNamespace(
        typical=7.0,
        stores=pd.DataFrame([{"store_id": "2", "price": 7.0}]),
    )
    _setup(
        client, fake, monkeypatch,
        produce_rows=[
            {"key": "potato", "store_id": "1", "price": 4.0,
             "updated": pd.Timestamp("2026-12-29T06:00:00Z")},
            {"key": "potato", "store_id": "2", "price": 9.0,
             "updated": pd.Timestamp("2026-12-29T06:00:00Z")},
        ],
        store_rows=[
            {"store_id": "1", "store_name": "S1", "total": 4.0, "carried": 1, "est_total": 11.0},
            {"store_id": "2", "store_name": "S2", "total": 16.0, "carried": 2, "est_total": 16.0},
        ],
        item_rows=[_item(0, "Milk"), _item(1, "Potatoes")],
        lines=[{"store_id": "1", 0: float("nan"), 1: 4.0},
               {"store_id": "2", 0: 7.0, 1: 9.0}],
        prices={MILK: milk_prices},
        fetched={f"xchain_{MILK}.json": pd.Timestamp("2026-12-26T06:00:00Z").timestamp()},
    )
    answer = _post(client, [
        {"kind": "product", "label": "Milk", "qty": 1, "barcodes": [MILK]},
        {"kind": "produce", "label": "Potatoes", "qty": 1, "key": "potato"},
    ])
    assert answer["prices_as_of"] == "2026-12-26T06:00:00+00:00"
    assert answer["undated_barcodes"] == 0


def test_product_row_dates_by_the_barcode_the_store_charges_for(client, fake, monkeypatch):
    # "Any of these" milk: the store charges for the cheaper barcode, fetched
    # this week. The other barcode's old fetch must not date the total.
    prices = {
        MILK: SimpleNamespace(typical=8.0, stores=pd.DataFrame(
            [{"store_id": "1", "price": 8.0}])),
        MILK_ALT: SimpleNamespace(typical=6.0, stores=pd.DataFrame(
            [{"store_id": "1", "price": 6.0}])),
    }
    _setup(
        client, fake, monkeypatch,
        produce_rows=[],
        store_rows=[
            {"store_id": "1", "store_name": "S1", "total": 6.0, "carried": 1, "est_total": 6.0},
        ],
        item_rows=[_item(0, "Milk")],
        lines=[{"store_id": "1", 0: 6.0}],
        prices=prices,
        fetched={
            f"xchain_{MILK}.json": pd.Timestamp("2021-02-14T06:00:00Z").timestamp(),
            f"xchain_{MILK_ALT}.json": pd.Timestamp("2026-12-29T06:00:00Z").timestamp(),
        },
    )
    answer = _post(client, [
        {"kind": "product", "label": "Milk", "qty": 1, "barcodes": [MILK, MILK_ALT]},
    ])
    assert answer["prices_as_of"] == "2026-12-29T06:00:00+00:00"
    assert answer["undated_barcodes"] == 0


def test_item_priced_nowhere_counts_undated_and_unknown_stays_unknown(client, fake, monkeypatch):
    _setup(
        client, fake, monkeypatch,
        produce_rows=[
            {"key": "potato", "store_id": "1", "price": 4.0, "updated": pd.NaT},
        ],
        store_rows=[
            {"store_id": "1", "store_name": "S1", "total": 4.0, "carried": 1, "est_total": 4.0},
        ],
        item_rows=[_item(0, "Potatoes"), _item(1, "Mango", stores=0)],
        lines=[{"store_id": "1", 0: 4.0, 1: float("nan")}],
    )
    answer = _post(client, [
        {"kind": "produce", "label": "Potatoes", "qty": 1, "key": "potato"},
        {"kind": "produce", "label": "Mango", "qty": 1, "key": "mango"},
    ])
    # NaT at the cheapest store stays unknown, never becomes now; the mango
    # has no price anywhere and is counted, not dated by the rest.
    assert answer["prices_as_of"] is None
    assert answer["prices_newest"] is None
    assert answer["undated_barcodes"] == 2


def test_tied_totals_headline_the_first_ranked_store_like_the_page():
    ranked = pd.DataFrame([
        {"store_id": "z9", "est_total": 10.0, "carried": 2},
        {"store_id": "a1", "est_total": 10.0, "carried": 2},
        {"store_id": "m5", "est_total": 9.0, "carried": 1},
    ])
    assert basket_router._cheapest_store_id(ranked, 2) == "z9"
