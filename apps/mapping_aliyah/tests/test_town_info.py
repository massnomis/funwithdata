"""CBS town info: join, colour measures, card, and the shape guard."""

import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tools"))

import build_town_info
import mapdata


def _localities(n=1001):
    return [
        {
            "סמל יישוב": 4000 + i,
            "שם מחוז": "חיפה",
            "שם נפה": "חיפה",
            "שם מעמד מונציפאלי": "עירייה",
            "גובה ממוצע עודכון בתאריך 12/02/2025": 96,
            "סך הכל אוכלוסייה 2023 - ארעי": 1000,
            "יהודים ואחרים - ארעי": 900,
            "ערבים - ארעי": 100,
        }
        for i in range(n)
    ]


def _census(n=801):
    rows = [
        {
            "LocNameHeb": "כלל ארצי",
            "LocalityCode": None,
            "StatArea": None,
            "age_median": 30,
            "size_avg": 3,
        }
    ]
    rows += [
        {
            "LocNameHeb": "חיפה",
            "LocalityCode": str(4000 + i),
            "StatArea": None,
            "age_median": "37",
            "age0_19_pcnt": 25.8,
            "age65_pcnt": "20.4",
            "size_avg": 2.4,
            "AcadmCert_pcnt": 36.1,
            "employeesAnnual_medWage": 105100,
            "own_pcnt": 55.7,
            "rent_pcnt": 38,
            "change_pcnt": 5,
            "hh0_5_pcnt": 20,
            "ChldBorn_avg": 2.2,
            "WrkY_pcnt": 60,
            "WrkOutLoc_pcnt": 30,
            "Vehicle0_pcnt": 25,
        }
        for i in range(n)
    ]
    # A statistical area must never become a town.
    rows.append({"LocalityCode": "4000", "StatArea": "1", "age_median": 99})
    return rows


def test_town_info_join_and_national():
    data = build_town_info.town_info(_localities(), _census())
    haifa = data["towns"]["4000"]
    assert haifa["district_he"] == "חיפה"
    assert haifa["elevation_m"] == 96
    assert "pop_2023" not in haifa  # group split is not collected
    assert haifa["census_2022"]["age_median"] == 37  # locality total, not stat area
    assert data["meta"]["national_census_2022"]["age_median"] == 30


def test_town_info_shape_guard_refuses_collapsed_source():
    with pytest.raises(SystemExit):
        build_town_info.town_info(_localities(10), _census(10))


def test_attach_leaves_osm_places_blank():
    collection = {
        "features": [
            {"properties": {"key": "cbs-4000", "name": "Haifa"}},
            {"properties": {"key": "osm-node-1", "name": "Rafat"}},
        ]
    }
    info = {"towns": {"4000": {"district_he": "חיפה", "census_2022": {"age_median": 37}}}}
    mapdata._attach_town_info(collection, info)
    assert collection["features"][0]["properties"]["district"] == "Haifa"
    assert collection["features"][0]["properties"]["age_median"] == 37
    assert "age_median" not in collection["features"][1]["properties"]


def test_measure_colour_and_card():
    df = pd.DataFrame({"age_median": [20, 30, 40, None]})
    scale = mapdata.measure_scale(df, "age_median")
    assert mapdata.measure_colour(None, scale) == [138, 138, 138]  # solid grey
    assert mapdata.measure_colour(40, scale) != mapdata.measure_colour(20, scale)
    # Valence: higher wage green, higher arnona red; neutral stays blue.
    assert mapdata.measure_colour(40, scale, "wage") == [15, 122, 69]
    assert mapdata.measure_colour(40, scale, "arnona_avg") == [214, 59, 59]
    assert mapdata.measure_colour(40, scale, "age_median")[2] > 200  # blue
    assert "foreigners" not in mapdata.MEASURES  # card/compare only, never coloured
    # ...but still on the card (grouped_card_rows) and in compare
    # (which iterates CARD_GROUPS), not deleted outright.
    card_cols = {col for rows in mapdata.CARD_GROUPS.values() for _, col, _ in rows}
    assert "foreigners_pcnt" in card_cols
    grouped = mapdata.grouped_card_rows({"foreigners_pcnt": 4.2}, {})
    assert any(label == "Foreign residents" for rows in grouped.values() for label, _, _ in rows)
    rows = mapdata.town_card_rows(
        {"age_median": 37, "own_home_pcnt": 55.7},
        {"age_median": 30, "own_home_pcnt": 59.3},
    )
    assert ("Median age", "37", "30") in rows
    assert ("Households who own their home", "55.7%", "59.3%") in rows


def test_built_town_info_covers_map():
    info = mapdata.load_town_info()
    assert info["meta"]["towns"] >= 1400
    assert info["meta"]["census_towns"] >= 1100
    assert info["towns"]["4000"]["census_2022"]["age_median"] == 37


def test_shape_guard_refuses_field_loss():
    census = _census()
    for row in census:
        row.pop("employeesAnnual_medWage", None)  # renamed source field
    with pytest.raises(SystemExit):
        build_town_info.town_info(_localities(), census)


def test_osm_place_card_has_no_nan_district():
    lines = mapdata.tooltip_lines(
        {"name": "Rafat", "district": float("nan"), "subdistrict": float("nan")}
    )
    assert all("nan" not in v for v in lines.values())


def test_wrong_shape_town_info_falls_back(tmp_path):
    bad = tmp_path / "bad.json"
    for payload in ("[]", '{"towns": {"4000": "x"}}', '{"meta": []}'):
        bad.write_text(payload)
        info = mapdata.load_town_info(bad)
        assert isinstance(info["towns"], dict) and isinstance(info["meta"], dict)


def test_frame_has_measure_columns_without_town_info():
    collection = {"features": [{"properties": {
        "key": "osm-1", "founded": None, "population": 10, "socio_cluster": None,
    }}]}
    df = mapdata.frame(collection)
    for col in ("district", "elevation_m", "age_median", "own_home_pcnt"):
        assert col in df.columns
