"""A slow later search page must not fail the whole search, and partial answers are never cached."""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import data as D  # noqa: E402
from osm_client import OSMError  # noqa: E402


class StubClient:
    """Answers each search page from `pages`, keyed by offset; an exception value is raised."""

    def __init__(self, pages):
        self.pages = pages
        self.calls = []

    def search(self, query, *, limit, offset, store_id=None, chain_id=None):
        self.calls.append(offset)
        reply = self.pages[offset]
        if isinstance(reply, Exception):
            raise reply
        return {"items": reply}


def item(barcode, name):
    return {"productBarcode": barcode, "productName": name, "manufacturerOrImporterName": "יצרן"}


def pages_for(query_tag):
    return {
        0: [item(10_000_001, f"{query_tag} אחד")],
        100: [item(10_000_002, f"{query_tag} שניים")],
        200: [item(10_000_003, f"{query_tag} שלושה")],
    }


def test_all_pages_answer_gives_a_complete_cached_result(monkeypatch):
    stub = StubClient(pages_for("מלא"))
    monkeypatch.setattr(D, "client", lambda: stub)

    items, complete = D._search_any("מלא", None)
    assert complete is True
    assert len(items) == 3

    D._search_any("מלא", None)  # second call comes from the cache
    assert sorted(stub.calls) == [0, 100, 200]


def test_a_failing_later_page_returns_the_rest_and_is_not_cached(monkeypatch):
    stub = StubClient({**pages_for("חלקי"), 100: OSMError("HTTP 504", status=504)})
    monkeypatch.setattr(D, "client", lambda: stub)

    items, complete = D._search_any("חלקי", None)
    assert complete is False
    assert [i["productBarcode"] for i in items] == [10_000_001, 10_000_003]

    # Not cached: the next call asks the upstream again and can now get everything.
    stub.pages[100] = pages_for("חלקי")[100]
    items, complete = D._search_any("חלקי", None)
    assert complete is True
    assert len(items) == 3


def test_a_failing_first_page_still_raises(monkeypatch):
    stub = StubClient({0: OSMError("Network error: ReadTimeout"), 100: [], 200: []})
    monkeypatch.setattr(D, "client", lambda: stub)

    with pytest.raises(OSMError):
        D._search_any("נכשל", None)


def test_search_products_marks_a_partial_answer(monkeypatch):
    stub = StubClient({**pages_for("תוצאה"), 200: OSMError("HTTP 503", status=503)})
    monkeypatch.setattr(D, "client", lambda: stub)

    df = D.search_products("תוצאה")
    assert df.attrs["complete"] is False
    assert set(df["barcode"]) == {10_000_001, 10_000_002}


def test_search_products_partial_with_nothing_loaded_is_empty_and_flagged(monkeypatch):
    stub = StubClient({0: [item(5, "קצר")], 100: OSMError("HTTP 504", status=504), 200: []})
    monkeypatch.setattr(D, "client", lambda: stub)

    df = D.search_products("ריק")  # barcode 5 is below the product range, so no rows survive
    assert df.empty
    assert df.attrs["complete"] is False


def test_raw_search_items_raises_on_partial_answer(monkeypatch):
    stub = StubClient({**pages_for("גולמי"), 100: OSMError("HTTP 504", status=504)})
    monkeypatch.setattr(D, "client", lambda: stub)

    with pytest.raises(OSMError):
        D.raw_search_items("גולמי")
