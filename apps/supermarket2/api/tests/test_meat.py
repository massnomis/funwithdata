from __future__ import annotations

import pandas as pd
import pytest
from app.bridge import meat_cheese as MC
from app.routers import meat as meat_router


def _aisle(setattr_, mod, monkeypatch, fail):
    searched = []

    def prices(code):
        if code in fail:
            raise fail[code]
        return object()

    setattr_(mod, "raw_search_items", lambda term: searched.append(term) or [])
    setattr_(mod, "product_prices", prices)
    setattr_(
        MC,
        "AISLES",
        {"beef": {"label": "Beef", "search": ("a", "b", "c"), "match": (), "exclude": ()}},
    )
    setattr_(MC, "MIN_PRODUCTS", 5)
    setattr_(MC, "find_products", lambda *a: {1: 1.0, 2: 1.0})
    setattr_(MC, "load", lambda aisle: (pd.DataFrame(), pd.DataFrame()))
    meat_router.KEEPER.clear()
    return searched


def test_meat_prefetches_every_search_word_and_marks_prices_that_failed(client, fake, monkeypatch):
    from osm_client import OSMError  # the stub's class

    setattr_, mod = fake
    searched = _aisle(setattr_, mod, monkeypatch, {2: OSMError("timeout")})
    body = client.get("/api/meat", params={"aisle": "beef"}).json()
    assert sorted(searched) == ["a", "b", "c"]
    assert body["partial"] is True and body["banners"] == [] and body["generated_at"]
    assert client.get("/api/meat", params={"aisle": "fish"}).status_code == 400
    meat_router.KEEPER.clear()


def test_a_barcode_the_upstream_does_not_have_is_not_a_failure(client, fake, monkeypatch):
    from osm_client import OSMNotFound

    setattr_, mod = fake
    _aisle(setattr_, mod, monkeypatch, {2: OSMNotFound("Not found")})
    assert client.get("/api/meat", params={"aisle": "beef"}).json()["partial"] is False
    meat_router.KEEPER.clear()


def test_the_last_complete_meat_answer_outlives_a_day_of_upstream_failures():
    keeper = meat_router.KEEPER
    now = [1_000_000.0]
    old_clock, old_dir = keeper._clock, keeper._dir
    keeper._clock, keeper._dir = lambda: now[0], None
    try:
        keeper.clear()
        keeper._entries["beef"] = {"value": {}, "partial": False, "built": now[0], "due": now[0]}
        now[0] += 48 * 3600
        assert keeper._usable("beef") is not None  # still shown, with its date
        now[0] += 25 * 3600
        assert keeper._usable("beef") is None  # past three days it is too old to show
    finally:
        keeper._clock, keeper._dir = old_clock, old_dir
        keeper.clear()


@pytest.mark.parametrize("lost, partial", [(5, False), (50, True)])
def test_search_rows_that_could_not_be_read_make_the_answer_partial_past_a_tenth(
    client, fake, monkeypatch, lost, partial
):
    setattr_, mod = fake
    _aisle(setattr_, mod, monkeypatch, {})

    def search(term):
        return [{}] * 100

    search.lost = lambda term: lost
    setattr_(mod, "raw_search_items", search)
    assert client.get("/api/meat", params={"aisle": "beef"}).json()["partial"] is partial
    meat_router.KEEPER.clear()
