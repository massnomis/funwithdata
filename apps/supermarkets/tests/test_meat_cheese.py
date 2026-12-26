import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import data as D  # noqa: E402
import meat_cheese as MC  # noqa: E402
from data import ProductPrices  # noqa: E402


def prices(barcode, name, rows):
    """A ProductPrices from (store_id, banner, price) tuples."""
    stores = pd.DataFrame(
        [
            {
                "store_id": sid,
                "banner": banner,
                "brand": banner,
                "store_name": f"{banner} {sid}",
                "city": "Tel Aviv",
                "price": price,
            }
            for sid, banner, price in rows
        ]
    )
    return ProductPrices(barcode, name, "", stores, pd.DataFrame())


def test_wanted_needs_a_match_and_no_exclusion():
    assert MC.wanted("סטייק אנטריקוט בקר 500 גרם", ("בקר",), ("עוף",))
    assert not MC.wanted("סטייק עוף", ("סטייק",), ("עוף",))
    assert not MC.wanted("גבינה בטעם פיצה", ("גבינ",), ("טעם",))


def test_per_kilo_divides_the_shelf_price_by_the_pack_weight():
    pp = prices(1, "גבינה צהובה 500 גרם", [("s1", "A", 25.0), ("s2", "B", 30.0)])
    rows = MC.per_kilo_rows(pp, kilos=0.5)
    assert sorted(rows["per_kg"]) == [50.0, 60.0]
    assert list(rows.columns) == MC.ROW_COLS


def test_per_kilo_is_empty_without_stores_or_pack_size():
    assert MC.per_kilo_rows(prices(1, "x", []), 1.0).empty
    assert MC.per_kilo_rows(prices(1, "x", [("s1", "A", 10.0)]), 0).empty


def test_eilat_is_the_only_vat_free_city():
    from config import is_vat_free_city

    assert is_vat_free_city("אילת")
    assert is_vat_free_city("  אילת ")
    assert not is_vat_free_city("תל אביב")
    assert not is_vat_free_city("אילתית")


def test_banner_index_is_the_mean_of_percent_gaps():
    # 50% under on one product and 50% over on the other: the average gap is 0 (index 100).
    # A geometric mean of the ratios would be about 86.6, which this index is not.
    rows = pd.concat(
        [
            MC.per_kilo_rows(
                prices(1, "p1", [("s1", "A", 50.0), ("s2", "B", 100.0), ("s3", "C", 100.0)]), 1.0
            ),
            MC.per_kilo_rows(
                prices(2, "p2", [("s1", "A", 150.0), ("s2", "B", 100.0), ("s3", "C", 100.0)]), 1.0
            ),
        ],
        ignore_index=True,
    )
    by = MC.banner_index(rows, min_products=2).set_index("banner")
    assert by.loc["A", "index"] == pytest.approx(100.0)


def test_banner_index_compares_banners_on_the_same_products():
    # Product 1: national median 100/kg. Product 2: median 50/kg.
    # Banner A is 10% under on both; banner B is 20% over on both.
    rows = pd.concat(
        [
            MC.per_kilo_rows(
                prices(1, "p1", [("s1", "A", 90.0), ("s2", "B", 120.0), ("s3", "C", 100.0)]), 1.0
            ),
            MC.per_kilo_rows(
                prices(2, "p2", [("s1", "A", 45.0), ("s2", "B", 60.0), ("s3", "C", 50.0)]), 1.0
            ),
        ],
        ignore_index=True,
    )
    idx = MC.banner_index(rows, min_products=2)
    by = idx.set_index("banner")
    assert by.loc["A", "index"] == pytest.approx(90.0)
    assert by.loc["B", "index"] == pytest.approx(120.0)
    assert idx.iloc[0]["banner"] == "A"
    assert by.loc["A", "products"] == 2


def test_banner_index_drops_banners_with_too_few_products():
    rows = MC.per_kilo_rows(prices(1, "p1", [("s1", "A", 90.0), ("s2", "B", 100.0)]), 1.0)
    assert MC.banner_index(rows, min_products=2).empty
    assert list(MC.banner_index(rows, min_products=1)["banner"]) == ["A", "B"]


def test_product_summary_reports_typical_and_cheapest():
    rows = pd.concat(
        [
            MC.per_kilo_rows(
                prices(7, "אנטריקוט", [("s1", "A", 80.0), ("s2", "B", 100.0), ("s3", "C", 120.0)]),
                1.0,
            )
        ],
        ignore_index=True,
    )
    summary = MC.product_summary(rows).iloc[0]
    assert summary["typical_kg"] == pytest.approx(100.0)
    assert summary["cheapest_kg"] == pytest.approx(80.0)
    assert summary["cheapest_banner"] == "A"
    assert summary["stores"] == 3


def test_find_products_keeps_the_most_listed_matches_per_kilo(monkeypatch):
    def item(barcode, name, feeds_for=1, weighted=False, uom="G", qty=500):
        return [
            {
                "productBarcode": barcode,
                "productName": name,
                "isWeighted": "1" if weighted else "0",
                "unitOfMeasure": uom,
                "productQuantity": qty,
            }
        ] * feeds_for

    hits = (
        item(10_000_001, "גבינה צהובה 500 גרם", feeds_for=5)
        + item(10_000_002, "גבינה צהובה 250 גרם", feeds_for=2, qty=250)
        + item(10_000_003, "גבינה בטעם פיצה 200 גרם", feeds_for=9)
        + item(10_000_004, "קוטג' 250 גרם יח", feeds_for=3, uom="יח", qty=1)
        + item(42, "קוד פנימי גבינה 500 גרם", feeds_for=9)
    )
    monkeypatch.setattr(D, "raw_search_items", lambda term: hits)
    kilos = MC.find_products(("גבינה צהובה",), ("גבינ",), ("טעם",), per_term=5)
    assert kilos == {10_000_001: 0.5, 10_000_002: 0.25}


def test_find_products_accepts_weighted_items_as_one_kilo(monkeypatch):
    hits = [
        {
            "productBarcode": 10_000_009,
            "productName": "אנטריקוט בקר",
            "isWeighted": "1",
            "unitOfMeasure": "",
            "productQuantity": 0,
        }
    ]
    monkeypatch.setattr(D, "raw_search_items", lambda term: hits)
    assert MC.find_products(("אנטריקוט",), ("בקר",), ()) == {10_000_009: 1.0}


def test_load_with_nothing_found_returns_empty_frames(monkeypatch):
    monkeypatch.setattr(MC, "find_products", lambda *a, **k: {})
    rows, products = MC.load("cheese")
    assert rows.empty and products.empty
    assert list(rows.columns) == MC.ROW_COLS


def test_load_can_be_limited_to_the_search_words_already_collected(monkeypatch):
    searched = []
    monkeypatch.setattr(MC, "find_products", lambda search, *a, **k: searched.append(search) or {})
    rows, products = MC.load("beef", search=("כתף בקר",))
    assert searched == [("כתף בקר",)]
    assert rows.empty and products.empty


def test_load_drops_excluded_names_shown_by_the_price_record(monkeypatch):
    # The search listing said "בקר", but the price record names a ready meal.
    from types import SimpleNamespace

    stores = pd.DataFrame(
        {
            "store_id": [1],
            "banner": ["X"],
            "brand": ["X"],
            "store_name": ["S"],
            "city": ["C"],
            "price": [50.0],
        }
    )
    prices = {
        10_000_020: SimpleNamespace(barcode=10_000_020, name="מנה עסקית צלי בקר", stores=stores),
        10_000_021: SimpleNamespace(barcode=10_000_021, name="כתף בקר", stores=stores),
    }
    monkeypatch.setattr(MC, "find_products", lambda *a, **k: {10_000_020: 0.5, 10_000_021: 0.5})
    monkeypatch.setattr(MC.D, "many_product_prices", lambda barcodes: prices)
    rows, products = MC.load("beef")
    assert list(products["product"]) == ["כתף בקר"]
    assert set(rows["barcode"]) == {10_000_021}


# ---------------------------------------------------------------------------
# Background collection: one cut the upstream refuses must not block the rest
# ---------------------------------------------------------------------------


def _collect_setup(monkeypatch, tmp_path, failing=()):
    """Stub the upstream: `failing` terms always raise, the rest answer."""
    searched = []

    def raw(term):
        searched.append(term)
        if term in failing:
            raise RuntimeError("504 from upstream")
        return []

    monkeypatch.setattr(MC.D, "refresh_search", raw)
    monkeypatch.setattr(MC, "find_products", lambda terms, *a, **k: {10_000_001: 0.5})
    monkeypatch.setattr(MC.D, "refresh_prices", lambda barcode: True)
    monkeypatch.setattr(MC.D, "disk_fetched_at", lambda name: None)
    monkeypatch.setattr(MC, "RECORD_FILE", str(tmp_path / "meat_collection.json"))
    monkeypatch.setattr(MC, "CACHE_DIR", str(tmp_path))
    MC.STATUS.state, MC.STATUS.error = "idle", ""
    return searched


def test_collect_prices_the_cuts_that_answered_when_one_term_504s(monkeypatch, tmp_path):
    searched = _collect_setup(monkeypatch, tmp_path, failing={"אנטריקוט"})
    MC.refresh(force=True)
    assert MC.STATUS.state == "idle"
    record = MC.STATUS.last_run
    assert record["failed_terms"] == ["אנטריקוט"]
    beef = record["aisles"]["beef"]
    assert beef["terms"] == beef["terms_total"] - 1
    assert beef["priced"] == 1  # the collected cuts still got priced
    assert record["aisles"]["cheese"]["terms"] == record["aisles"]["cheese"]["terms_total"]
    # The failing term got exactly one spaced retry, not a hammering.
    assert searched.count("אנטריקוט") == 2
    assert (tmp_path / "meat_collection.json").exists()


def test_collect_retry_can_recover_a_term(monkeypatch, tmp_path):
    searched = _collect_setup(monkeypatch, tmp_path)
    attempts = {"n": 0}
    real_raw = MC.D.refresh_search

    def flaky(term):
        if term == "אנטריקוט":
            attempts["n"] += 1
            if attempts["n"] == 1:
                raise RuntimeError("504 from upstream")
        return real_raw(term)

    monkeypatch.setattr(MC.D, "refresh_search", flaky)
    MC.refresh(force=True)
    assert MC.STATUS.last_run["failed_terms"] == []
    assert searched.count("אנטריקוט") == 1  # second try answered


def test_collect_all_terms_failing_is_an_error_without_a_run_record(monkeypatch, tmp_path):
    every = {t for spec in MC.AISLES.values() for t in spec["search"]}
    _collect_setup(monkeypatch, tmp_path, failing=every)
    MC.refresh(force=True)
    # No record: the jobs loop's backoff paces the next try, not the 6 h gate.
    assert MC.STATUS.state == "error"
    assert not (tmp_path / "meat_collection.json").exists()


def test_refresh_skips_inside_six_hours_of_the_last_run(monkeypatch, tmp_path):
    searched = _collect_setup(monkeypatch, tmp_path)
    MC.refresh(force=True)
    first = len(searched)
    assert first > 0
    MC.refresh()  # the jobs loop wakes every 15 min; this must be a no-op
    assert len(searched) == first


def test_refresh_does_not_overlap_itself(monkeypatch, tmp_path):
    searched = _collect_setup(monkeypatch, tmp_path)
    assert MC._LOCK.acquire(blocking=False)
    try:
        MC.refresh(force=True)
    finally:
        MC._LOCK.release()
    assert searched == []


def test_refresh_search_waits_when_the_saved_copy_is_past_its_ttl(monkeypatch, tmp_path):
    # The steady state the job lives in: a saved search older than TTL_SEARCH
    # must be refetched synchronously (and a failure must raise), never
    # served stale while a background thread retries unseen.
    import json
    import os
    import time

    monkeypatch.setattr(D, "CACHE_DIR", str(tmp_path))
    name = D.search_cache_name("אנטריקוט")
    path = tmp_path / name
    path.write_text(json.dumps([{"old": True}]), encoding="utf-8")
    old = time.time() - D.TTL_SEARCH - 60
    os.utime(path, (old, old))
    monkeypatch.setattr(D, "_search_pages", lambda q, s: ([{"new": True}], True))
    assert D.refresh_search("אנטריקוט") == [{"new": True}]
    assert json.loads(path.read_text(encoding="utf-8")) == [{"new": True}]
    # Inside the TTL now: no upstream call.
    monkeypatch.setattr(
        D, "_search_pages", lambda q, s: (_ for _ in ()).throw(AssertionError("upstream called"))
    )
    assert D.refresh_search("אנטריקוט") == [{"new": True}]
    # Past the TTL with the upstream refusing: raises, old copy untouched.
    os.utime(path, (old, old))

    def refuse(q, s):
        raise RuntimeError("504 from upstream")

    monkeypatch.setattr(D, "_search_pages", refuse)
    with pytest.raises(RuntimeError):
        D.refresh_search("אנטריקוט")
    assert json.loads(path.read_text(encoding="utf-8")) == [{"new": True}]
