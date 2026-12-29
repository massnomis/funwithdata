"""Who-sells-what price levels are dated by the catalogue build, like the
other price pages; an unknown build time stays null, never invented."""

from __future__ import annotations

from types import SimpleNamespace

import pandas as pd


def _fake_assortment():
    banners = pd.DataFrame(
        [
            {
                "banner": "A", "brand": "A", "stores": 5, "sold": 10,
                "breadth": 0.5, "level": -5.0, "tier": "Discount",
                "range": 1.0, "strong": "", "thin": "", "cheap_aisles": "",
                "dear_aisles": "", "ranked": True, "summary": "",
            }
        ]
    )
    return SimpleNamespace(
        empty=False,
        banners=banners,
        aisles=pd.DataFrame(columns=["banner", "aisle", "order", "level"]),
        stores=pd.DataFrame(
            columns=["store_id", "banner", "store_name", "city_en", "level",
                     "vs_banner", "tier", "summary"]
        ),
        inputs=SimpleNamespace(items=pd.DataFrame({"item_id": [1, 2]})),
        has_store_prices=True,
    )


def test_assortment_dates_its_price_levels(client, monkeypatch):
    from app.routers import assortment as router

    monkeypatch.setattr(router.A, "load", _fake_assortment, raising=False)
    monkeypatch.setattr(router.A, "TIERS", ("Discount", "Mid-priced", "Premium"), raising=False)
    monkeypatch.setattr(router.A, "MIN_PROFILE_STORES", 3, raising=False)
    monkeypatch.setattr(router.A, "DISCOUNT_AT", -4.0, raising=False)
    monkeypatch.setattr(router.A, "PREMIUM_AT", 4.0, raising=False)
    monkeypatch.setattr(router.A, "differences", lambda b, a, s: [], raising=False)
    monkeypatch.setattr(
        router.D,
        "stores_df",
        lambda: pd.DataFrame(columns=["store_id", "lat", "lon", "dot_lat", "dot_lon"]),
        raising=False,
    )
    monkeypatch.setattr(
        router, "_catalogue_as_of", lambda: "2026-12-29T06:00:00+00:00", raising=False
    )
    body = client.get("/api/assortment").json()
    assert body["ready"] is True
    assert body["prices_as_of"] == "2026-12-29T06:00:00+00:00"


def test_assortment_unknown_catalogue_age_stays_null(client, monkeypatch):
    from app.routers import assortment as router

    monkeypatch.setattr(router.A, "load", _fake_assortment, raising=False)
    monkeypatch.setattr(router.A, "TIERS", ("Discount", "Mid-priced", "Premium"), raising=False)
    monkeypatch.setattr(router.A, "MIN_PROFILE_STORES", 3, raising=False)
    monkeypatch.setattr(router.A, "DISCOUNT_AT", -4.0, raising=False)
    monkeypatch.setattr(router.A, "PREMIUM_AT", 4.0, raising=False)
    monkeypatch.setattr(router.A, "differences", lambda b, a, s: [], raising=False)
    monkeypatch.setattr(
        router.D,
        "stores_df",
        lambda: pd.DataFrame(columns=["store_id", "lat", "lon", "dot_lat", "dot_lon"]),
        raising=False,
    )
    monkeypatch.setattr(router, "_catalogue_as_of", lambda: None, raising=False)
    body = client.get("/api/assortment").json()
    assert body["ready"] is True
    assert body["prices_as_of"] is None
