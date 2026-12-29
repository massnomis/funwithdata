"""In season and Exotic fruit date their shelf prices by when the produce
price file was built, and Exotic dates its wholesale side by the survey.
An unknown build time is reported as unknown, never as now."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from types import SimpleNamespace

import pandas as pd
import pytest


def _summary() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "key": "mango",
                "item": "Mango",
                "he": "מנגו",
                "emoji": "🥭",
                "kind": "fruit",
                "basis": "kg",
                "typical": 24.9,
                "cheapest_brand": "A",
                "cheapest_brand_price": 19.9,
                "stores": 40,
                "net_move": -5.0,
                "cuts_21d": 2,
                "rises_21d": 0,
                "in_season": True,
                "year_round": False,
                "months": [6, 7, 8],
            }
        ]
    )


@pytest.fixture
def produce(monkeypatch):
    """Stub the produce/exotic/wholesale modules the two routers read."""
    from app.routers import exotic as exotic_router
    from app.routers import season as season_router

    monkeypatch.setattr(
        season_router.D, "now_il", lambda: datetime(2026, 12, 29, tzinfo=UTC), raising=False
    )
    for router in (season_router, exotic_router):
        monkeypatch.setattr(router.P, "summary", _summary, raising=False)
        monkeypatch.setattr(router.P, "built_age", lambda: 5.0, raising=False)
        monkeypatch.setattr(router.P, "is_building", lambda: False, raising=False)
    monkeypatch.setattr(
        season_router.P,
        "history",
        lambda: pd.DataFrame(
            [{"key": "mango", "date": "2026-12-28", "typical": 25.9, "cheapest_chain": "A", "stores": 40}]
        ),
        raising=False,
    )
    monkeypatch.setattr(
        season_router.P,
        "brand_matrix",
        lambda: pd.DataFrame(
            [{"key": "mango", "brand": "A", "price": 19.9, "stores": 12, "typical": 24.9, "vs_typical": -20.0}]
        ),
        raising=False,
    )
    monkeypatch.setattr(season_router.P, "varieties", lambda key: pd.DataFrame(), raising=False)
    monkeypatch.setattr(season_router.P, "standard", lambda: pd.DataFrame(), raising=False)
    monkeypatch.setattr(season_router.P, "main_basis", lambda df: df, raising=False)

    prices = pd.DataFrame([{"key": "mango", "store_id": "1"}])
    monkeypatch.setattr(exotic_router.P, "prices", lambda: prices, raising=False)
    monkeypatch.setattr(exotic_router.P, "standard", lambda: pd.DataFrame(), raising=False)
    monkeypatch.setattr(exotic_router.P, "main_basis", lambda df: df, raising=False)
    monkeypatch.setattr(
        exotic_router.E,
        "lineup",
        lambda summ: summ.assign(priced=True),
        raising=False,
    )
    monkeypatch.setattr(exotic_router.E, "MARKETS", {1: "Tzrifin"}, raising=False)
    monkeypatch.setattr(exotic_router.E, "EXOTIC_KEYS", ("mango",), raising=False)
    monkeypatch.setattr(exotic_router.E, "market_prices", lambda latest: pd.DataFrame(), raising=False)
    monkeypatch.setattr(exotic_router.E, "shelf_floor", lambda prices: pd.DataFrame(), raising=False)
    monkeypatch.setattr(
        exotic_router.E,
        "markups",
        lambda market, shelf: pd.DataFrame(
            [{"key": "mango", "site": 1, "market": "Tzrifin", "basis": "kg", "wholesale": 12.0, "shelf": 24.9, "markup": 107.5, "stores": 40}]
        ),
        raising=False,
    )
    monkeypatch.setattr(exotic_router.E, "carriers", lambda prices: pd.DataFrame(), raising=False)
    monkeypatch.setattr(
        exotic_router.E,
        "chain_profile",
        lambda carriers: pd.DataFrame(
            [{"brand": "A", "fruits": 1, "avg_share": 0.5, "of": 2}]
        ),
        raising=False,
    )
    monkeypatch.setattr(
        exotic_router.E,
        "chain_prices",
        lambda std, key: pd.DataFrame(
            [{"brand": "A", "stores": 12, "min": 19.9, "median": 24.9, "max": 29.9, "store": "S1", "banner": "A", "city": "X", "vs": 0.0}]
        ),
        raising=False,
    )
    monkeypatch.setattr(exotic_router.E, "store_prices", lambda std, key: pd.DataFrame(), raising=False)
    monkeypatch.setattr(exotic_router.W, "latest", lambda site: pd.DataFrame(), raising=False)
    monkeypatch.setattr(
        exotic_router.W, "survey_date", lambda site: pd.Timestamp("2026-12-28"), raising=False
    )
    return SimpleNamespace(season=season_router, exotic=exotic_router)


def _assert_about_five_hours_old(iso: str) -> None:
    at = datetime.fromisoformat(iso)
    age = datetime.now(UTC) - at
    assert timedelta(hours=4, minutes=55) < age < timedelta(hours=5, minutes=5)


def test_season_prices_are_dated_by_the_produce_file_build(client, produce):
    body = client.get("/api/season", params={"kind": "fruit"}).json()
    assert body["ready"] is True
    _assert_about_five_hours_old(body["prices_as_of"])


def test_season_item_prices_are_dated_too(client, produce):
    body = client.get("/api/season/mango").json()
    _assert_about_five_hours_old(body["prices_as_of"])


def test_exotic_dates_shelf_and_wholesale_separately(client, produce):
    body = client.get("/api/exotic").json()
    assert body["ready"] is True
    # Shelf prices: the produce file build, five hours ago in this stub.
    _assert_about_five_hours_old(body["prices_as_of"])
    # Wholesale prices: the Tzrifin survey date, a different clock.
    assert body["wholesale_as_of"] == "2026-12-28"


def test_exotic_item_prices_are_dated(client, produce):
    body = client.get("/api/exotic/mango").json()
    _assert_about_five_hours_old(body["prices_as_of"])


def test_unknown_produce_build_time_is_unknown_not_now(client, produce, monkeypatch):
    for router in (produce.season, produce.exotic):
        monkeypatch.setattr(router.P, "built_age", lambda: None, raising=False)
    assert client.get("/api/season").json()["prices_as_of"] is None
    assert client.get("/api/exotic").json()["prices_as_of"] is None


def test_broken_produce_age_never_breaks_the_page(client, produce, monkeypatch):
    def boom():
        raise RuntimeError("no price file")

    for router in (produce.season, produce.exotic):
        monkeypatch.setattr(router.P, "built_age", boom, raising=False)
    assert client.get("/api/season").json()["prices_as_of"] is None
    assert client.get("/api/exotic").json()["prices_as_of"] is None
