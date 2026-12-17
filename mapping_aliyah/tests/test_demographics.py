import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import demographics  # noqa: E402
import mapdata  # noqa: E402


def test_number_parses_cbs_cells():
    assert demographics.number("8,657") == 8657
    assert demographics.number(12) == 12
    assert demographics.number("..") is None
    assert demographics.number(None) is None


def test_population_groups_and_share():
    rows = [
        {"סמל יישוב": 7000, "ערבים - ארעי": 75, "יהודים ואחרים - ארעי": 25, "זרים - ארעי": 9},
        {"סמל יישוב": 7, "ערבים - ארעי": None, "יהודים ואחרים - ארעי": 716, "זרים - ארעי": 96},
        {"סמל יישוב": 99, "ערבים - ארעי": None, "יהודים ואחרים - ארעי": None, "זרים - ארעי": None},
    ]
    g = demographics.cbs_population_groups(rows)
    assert g["7000"]["arab_share"] == 75.0 and g["7000"]["foreign_pop"] == 9
    assert g["7"]["arab_share"] == 0.0
    assert "99" not in g


def test_census_rows_keep_locality_rows_only():
    rows = [
        {"LocalityCode": "472", "StatArea": None, "religion": 2, "age_median": 28, "AcadmCert_pcnt": "16"},
        {"LocalityCode": "472", "StatArea": 11, "religion": 2, "age_median": 99},
        {"LocalityCode": None, "StatArea": None, "religion": 1},
    ]
    c = demographics.census_rows(rows)
    assert list(c) == ["472"]
    assert c["472"] == {"census_religion": "Muslim", "median_age": 28.0, "academic_degree_pct": 16.0}


@pytest.mark.parametrize(
    ("props", "census", "bedouin", "expected"),
    [
        ({"religion": "Bedouin tribe"}, "Muslim", set(), "Bedouin"),
        ({"wikidata": "Q2576600"}, "Muslim", set(), "Circassian"),
        ({"wikidata": "Q1"}, "Muslim", {"Q1"}, "Bedouin"),
        ({}, "Muslim", set(), "Muslim Arab"),
        ({}, "Druze", set(), "Druze"),
        ({}, "Christian", set(), "Christian Arab"),
        ({"religion": "Jewish"}, None, set(), "Jewish"),
        ({"religion": ""}, None, set(), None),  # Palestinian towns: no open data, no guess
    ],
)
def test_community_for(props, census, bedouin, expected):
    found = demographics.community_for(props, census, bedouin)
    assert (found[0] if found else None) == expected
    if found:
        assert found[1] and found[2] in demographics.SOURCES


def test_enrich_writes_provenance_and_counts():
    fc = {
        "features": [
            {"properties": {"key": "cbs-1", "religion": "Non-Jewish"}},
            {"properties": {"key": "osm-5", "religion": ""}},
        ]
    }
    counts = demographics.enrich(
        fc,
        {"1": {"arab_pop": 9, "jewish_other_pop": 1, "foreign_pop": 0, "arab_share": 90.0}},
        {"1": {"census_religion": "Druze", "median_age": 30.0}},
        set(),
    )
    p = fc["features"][0]["properties"]
    assert p["community"] == "Druze" and p["community_url"].startswith("https://")
    assert p["groups_source"] and p["census_source"]
    assert "community" not in fc["features"][1]["properties"]
    assert counts["community"] == 1 and counts["places"] == 2
    assert set(fc["sources"]) == set(demographics.SOURCES)


def _df():
    return mapdata.frame(
        {
            "features": [
                {"properties": dict(key=k, founded=1950, family="x", region="Israel", era="x",
                                    colour=[1, 2, 3], population=pop, socio_cluster=None, **extra)}
                for k, pop, extra in [
                    ("a", 100, dict(community="Druze", arab_pop=90, jewish_other_pop=10, arab_share=90.0)),
                    ("b", 200, dict(community="Jewish", arab_pop=20, jewish_other_pop=180, arab_share=10.0)),
                    ("c", 50, {}),
                ]
            ]
        }
    )


def test_mask_filters_by_community_and_arab_share():
    df = _df()
    yrs = (mapdata.FIRST_YEAR, 2000)
    assert df.loc[mapdata.mask(df, yrs, True, communities=["Druze"]), "key"].tolist() == ["a"]
    assert df.loc[mapdata.mask(df, yrs, True, communities=[mapdata.NO_COMMUNITY]), "key"].tolist() == ["c"]
    assert df.loc[mapdata.mask(df, yrs, True, arab_share=(50, 100)), "key"].tolist() == ["a"]
    # the full range keeps places with no figure
    assert mapdata.mask(df, yrs, True, arab_share=(0, 100)).all()


def test_community_table_and_arab_stats():
    df = _df()
    table = mapdata.community_table(df).set_index("community")
    assert table.loc["Druze", "population"] == 100
    assert table.loc[mapdata.NO_COMMUNITY, "places"] == 1
    s = mapdata.arab_stats(df)
    assert s["with_share"] == 2 and s["arab_majority"] == 1 and s["arab_pop"] == 110
    assert s["arab_share_of_residents"] == 36.7


def test_tooltip_and_colours_for_new_fields():
    p = {"community": "Druze", "community_basis": "Census 2022", "arab_share": 90.0,
         "arab_pop": 900, "median_age": 27.0, "academic_degree_pct": 22.0}
    lines = mapdata.tooltip_lines(p)
    text = " ".join(lines.values())
    assert "Community: Druze (Census 2022)" in text
    assert "90% of residents (900 people)" in text and "Median age: 27" in text
    assert mapdata.community_colour("Druze") != mapdata.community_colour(None)
    assert mapdata.arab_colour(None) == mapdata.arab_colour(float("nan"))
    assert mapdata.arab_colour(100) != mapdata.arab_colour(0)


def test_built_data_has_provenance_and_sane_values():
    df = mapdata.frame(mapdata.load())
    assert df["community"].ne("").sum() > 1000
    assert df["arab_share"].dropna().between(0, 100).all()
    known = set(mapdata.COMMUNITY_COLOURS)
    assert set(df["community"]) - {""} <= known
    has = df["community"] != ""
    assert (df.loc[has, "community_basis"] != "").all()
    assert df.loc[has, "community_url"].str.startswith("https://").all()
    # Palestinian places carry no invented community
    assert (df.loc[df["key"].str.startswith("osm-"), "community"] == "").all()
