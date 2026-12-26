"""A store listing little of the basket cannot headline as cheapest (P05-A14-01)."""

from __future__ import annotations

import pandas as pd
from app.bridge import data as D
from app.logic import towns


def _stores(rows):
    base = {"banner": "X", "city_en": "Alpha", "area_id": "1", "hood": 7}
    return pd.DataFrame([{**base, **r} for r in rows])


def test_one_of_twenty_store_cannot_be_area_or_hood_cheapest():
    stores = _stores(
        [
            {"store_id": "thin", "store_name": "Thin", "est_total": 50.0, "carried": 1},
            {"store_id": "full", "store_name": "Full", "est_total": 60.0, "carried": 19},
            {"store_id": "full2", "store_name": "Full2", "est_total": 62.0, "carried": 18},
            {"store_id": "full3", "store_name": "Full3", "est_total": 64.0, "carried": 20},
        ]
    )
    area = towns.area_summary(stores, n_items=20)
    assert area.iloc[0]["store_name"] == "Full"
    hood = towns.hood_summary(stores, "1", {7: {"name": "Old"}}, n_items=20)
    assert hood.iloc[0]["store_name"] == "Full"
    listed = towns.area_stores(stores, "1", n_items=20)
    assert listed.iloc[0]["store_id"] == "full"
    assert "thin" not in list(listed["store_id"])


def test_floor_steps_down_to_half_when_few_stores_carry_three_quarters():
    stores = _stores(
        [
            {"store_id": "a", "store_name": "A", "est_total": 50.0, "carried": 12},
            {"store_id": "b", "store_name": "B", "est_total": 55.0, "carried": 11},
            {"store_id": "c", "store_name": "C", "est_total": 60.0, "carried": 10},
            {"store_id": "thin", "store_name": "Thin", "est_total": 40.0, "carried": 2},
        ]
    )
    area = towns.area_summary(stores, n_items=20)
    assert area.iloc[0]["store_name"] == "A"


def test_area_with_no_eligible_store_still_shows_its_best_carrying_store():
    stores = _stores(
        [
            {"store_id": "a", "store_name": "A", "est_total": 50.0, "carried": 3},
            {"store_id": "b", "store_name": "B", "est_total": 40.0, "carried": 1},
        ]
    )
    area = towns.area_summary(stores, n_items=20)
    assert area.iloc[0]["store_name"] == "A"  # most carried wins, town does not vanish
    assert area.iloc[0]["stores"] == 2


def test_ranked_stores_puts_eligible_first_for_the_headline():
    stores = _stores(
        [
            {"store_id": "thin", "store_name": "Thin", "est_total": 10.0, "carried": 1},
            {"store_id": "full", "store_name": "Full", "est_total": 90.0, "carried": 20},
        ]
    )
    ranked = towns.ranked_stores(stores, n_items=20)
    assert ranked.iloc[0]["store_id"] == "full"


def test_banner_cheapest_uses_eligible_pool():
    stores = _stores(
        [
            {"store_id": "thin", "store_name": "Thin", "brand": "X", "est_total": 50.0, "carried": 1},
            {"store_id": "full", "store_name": "Full", "brand": "X", "est_total": 60.0, "carried": 19},
            {"store_id": "full2", "store_name": "Full2", "brand": "X", "est_total": 62.0, "carried": 18},
            {"store_id": "full3", "store_name": "Full3", "brand": "X", "est_total": 64.0, "carried": 20},
        ]
    )
    ranked = towns.ranked_stores(stores, n_items=20)
    banners = D.banner_baskets(ranked, typical_total=100.0)
    assert banners.iloc[0]["min"] == 60.0
