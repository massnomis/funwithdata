"""Area (town) views of a basket, on plain frames (no data layer needed)."""

from __future__ import annotations

import pandas as pd
from app.logic import towns


def _stores() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "store_id": "a",
                "banner": "X",
                "store_name": "A",
                "city_en": "Alpha",
                "est_total": 30.0,
                "carried": 5,
                "area_id": "1",
            },
            {
                "store_id": "b",
                "banner": "Y",
                "store_name": "B",
                "city_en": "Alpha",
                "est_total": 25.0,
                "carried": 5,
                "area_id": "1",
            },
            {
                "store_id": "c",
                "banner": "X",
                "store_name": "C",
                "city_en": "Beta",
                "est_total": 40.0,
                "carried": 4,
                "area_id": "2",
            },
            {
                "store_id": "d",
                "banner": "Z",
                "store_name": "D",
                "city_en": "",
                "est_total": 10.0,
                "carried": 5,
                "area_id": None,
            },
        ]
    )


def test_area_summary_keeps_cheapest_store_per_area_and_counts_stores():
    out = towns.area_summary(_stores()).set_index("area_id")
    assert list(out.index) == ["1", "2"]  # store with no area is left out; cheapest area first
    assert out.loc["1", "est_total"] == 25.0
    assert out.loc["1", "banner"] == "Y"
    assert out.loc["1", "stores"] == 2
    assert out.loc["2", "stores"] == 1


def test_area_stores_lists_one_area_cheapest_first():
    picked = towns.area_stores(_stores(), "1")
    assert list(picked["store_id"]) == ["b", "a"]


def test_unknown_or_empty_inputs_give_empty_results():
    assert towns.area_stores(_stores(), "99").empty
    assert towns.area_summary(pd.DataFrame()).empty
    assert towns.area_stores(pd.DataFrame(), "1").empty


def _hood_stores() -> pd.DataFrame:
    df = _stores()
    df["hood"] = [7, 7, 9, None]  # a and b share a neighbourhood in area 1; c is in area 2
    return df


def test_hood_summary_lists_neighbourhoods_of_one_area_with_names():
    out = towns.hood_summary(_hood_stores(), "1", {7: {"name": "Old Town"}})
    assert list(out["hood"]) == [7]
    assert out.loc[0, "hood_name"] == "Old Town"
    assert out.loc[0, "stores"] == 2
    assert out.loc[0, "est_total"] == 25.0


def test_hood_stores_lists_one_neighbourhood_cheapest_first():
    picked = towns.hood_stores(_hood_stores(), "1", 7)
    assert list(picked["store_id"]) == ["b", "a"]


def test_hood_helpers_handle_missing_hood_column():
    assert towns.hood_summary(_stores(), "1", {}).empty
    assert towns.hood_stores(_stores(), "1", 7).empty


def test_hood_summary_for_the_whole_country_when_no_area_is_given():
    out = towns.hood_summary(_hood_stores(), None, {7: {"name": "Old Town"}, 9: {"name": "New"}})
    assert sorted(out["hood"]) == [7, 9]
    assert set(out.columns) >= {"hood", "area_id", "est_total", "stores", "hood_name"}
