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
    assert haifa["pop_2023"]["arabs"] == 100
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
    assert mapdata.measure_colour(None, scale) == mapdata.rgb(mapdata.NO_DATA)
    assert mapdata.measure_colour(40, scale) != mapdata.measure_colour(20, scale)
    rows = mapdata.town_card_rows(
        {"age_median": 37, "own_home_pcnt": 55.7},
        {"age_median": 30, "own_home_pcnt": 59.3},
    )
    assert ("Median age", "37", "30") in rows
    assert ("Own their home", "55.7%", "59.3%") in rows


def test_built_town_info_covers_map():
    info = mapdata.load_town_info()
    assert info["meta"]["towns"] >= 1400
    assert info["meta"]["census_towns"] >= 1100
    assert info["towns"]["4000"]["census_2022"]["age_median"] == 37
