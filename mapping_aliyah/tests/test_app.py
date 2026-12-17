import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import mapdata  # noqa: E402


def _collection():
    def feature(key, founded, family="Kibbutz", region="Israel", socio=None):
        return {
            "type": "Feature",
            "geometry": {"type": "Point", "coordinates": [35, 32]},
            "properties": {
                "key": key,
                "founded": founded,
                "family": family,
                "region": region,
                "era": "x",
                "colour": [1, 2, 3],
                "population": None,
                "socio_cluster": socio,
            },
        }

    return {
        "type": "FeatureCollection",
        "features": [
            feature("old", 1700),
            feature("first", 1885, socio=3),
            feature("new", 1990, family="Moshav"),
            feature("undated", None, region="West Bank"),
        ],
    }


def test_matches_name_in_english_hebrew_and_arabic():
    df = pd.DataFrame(
        {
            "name": ["Haifa", "Tel Aviv - Yafo", "Telfit"],
            "name_he": ["חיפה", "תל אביב -יפו", "תלפית"],
            "name_ar": ["", "", "تلفيت"],
        }
    )
    assert mapdata.matches_name(df, "").tolist() == [True, True, True]
    assert mapdata.matches_name(df, "haifa").tolist() == [True, False, False]
    assert mapdata.matches_name(df, "חיפה").tolist() == [True, False, False]
    assert mapdata.matches_name(df, "تلفيت").tolist() == [False, False, True]
    assert mapdata.matches_name(df, "tel").tolist() == [False, True, True]


def test_mask_filters_by_year_kind_and_area():
    df = mapdata.frame(_collection())
    keep = mapdata.mask(df, (1800, 1900), include_undated=False)
    assert df[keep]["key"].tolist() == ["old", "first"]  # 1700 counts as 1800
    keep = mapdata.mask(df, (1950, 2000), include_undated=True)
    assert df[keep]["key"].tolist() == ["new", "undated"]
    keep = mapdata.mask(df, (1800, 2000), True, families=["Kibbutz"], regions=["Israel"])
    assert df[keep]["key"].tolist() == ["old", "first"]


def test_subset_sets_fill_by_colouring():
    collection = _collection()
    keep = pd.Series([False, True, False, True])
    by_era = mapdata.subset(collection, keep, "era")
    assert [f["properties"]["fill"] for f in by_era["features"]] == [[1, 2, 3], [1, 2, 3]]
    by_socio = mapdata.subset(collection, keep, "socio")
    fills = [f["properties"]["fill"] for f in by_socio["features"]]
    assert fills[0] == mapdata.socio_colour(3) and fills[1] == mapdata.socio_colour(None)
    assert "fill" not in collection["features"][1]["properties"]  # input untouched


def _over_frame():
    rows = [
        ("a", "K", "עד 1919", 1),
        ("b", "B", "1948 - 1967", 3),
        ("c", "", "", None),
        ("d", "A", "2006 - 2022", 12),
    ]
    coll = _collection()
    coll["features"] = []
    for key, code, period, mosques in rows:
        f = _collection()["features"][0]
        f["properties"].update(key=key, industry_main_code=code, founding_period=period, mosques=mosques)
        coll["features"].append(f)
    return coll, mapdata.frame(coll)


def test_palettes_cover_every_period_and_industry_section():
    assert len(mapdata.PERIODS) == len(mapdata.PERIOD_RAMP) == 6
    assert len(set(mapdata.PERIOD_RAMP)) == 6
    for p in mapdata.PERIODS:
        assert mapdata.period_colour(p) != mapdata.rgb(mapdata.NO_DATA)
    lightness = [sum(mapdata.rgb(h)) for h in mapdata.PERIOD_RAMP]
    assert lightness == sorted(lightness)  # newer = lighter
    assert set(mapdata.INDUSTRY_COLOURS) == set(mapdata.INDUSTRY_SHORT) == set("ABCDEFGHIJKLMNO")
    assert len(set(mapdata.INDUSTRY_COLOURS.values())) == 15
    from overdata import SECTIONS

    assert set(SECTIONS) == set(mapdata.INDUSTRY_COLOURS)
    assert mapdata.PERIOD_LABELS["עד 1919"] == "Up to 1919"


def test_new_colour_functions_and_grey_fallbacks():
    grey = mapdata.rgb(mapdata.NO_DATA)
    assert mapdata.industry_colour("K") == mapdata.rgb(mapdata.INDUSTRY_COLOURS["K"])
    assert mapdata.industry_colour("") == grey and mapdata.industry_colour(None) == grey
    assert mapdata.period_colour("") == grey and mapdata.period_colour(None) == grey
    assert mapdata.period_colour("1948 - 1967") == mapdata.rgb(mapdata.PERIOD_RAMP[2])
    bins = [mapdata.mosque_bin(n) for n in (None, float("nan"), 0, 1, 2, 3, 4, 5, 12)]
    assert bins == [None, None, None, 0, 1, 2, 2, 3, 3]
    assert mapdata.mosque_colour(None) == grey
    assert mapdata.mosque_colour(12) == mapdata.rgb(mapdata.MOSQUE_RAMP[3])


def test_subset_fills_for_industry_period_and_mosques():
    coll, df = _over_frame()
    keep = pd.Series([True] * 4)
    for mode, fn, col in (
        ("industry", mapdata.industry_colour, "industry_main_code"),
        ("period", mapdata.period_colour, "founding_period"),
    ):
        out = mapdata.subset(coll, keep, mode)
        assert [f["properties"]["fill"] for f in out["features"]] == [fn(v) for v in df[col]]
    out = mapdata.subset(coll, keep, "mosques")
    assert out["features"][2]["properties"]["fill"] == mapdata.rgb(mapdata.NO_DATA)
    assert out["features"][3]["properties"]["fill"] == mapdata.rgb(mapdata.MOSQUE_RAMP[3])


def test_mask_industry_period_and_mosque_filters():
    _, df = _over_frame()
    base = (1800, 2000)
    # default (all, blanks included) and no filters are the same
    allp = [*mapdata.PERIODS, mapdata.NO_PERIOD]
    alli = [*mapdata.INDUSTRY_SHORT, mapdata.NO_INDUSTRY]
    assert mapdata.mask(df, base, True, industries=alli, periods=allp, min_mosques=0).all()
    k = mapdata.mask(df, base, True, industries=["K", "A"])
    assert df[k]["key"].tolist() == ["a", "d"]  # blank dropped when "No data" is unticked
    k = mapdata.mask(df, base, True, industries=["B", mapdata.NO_INDUSTRY])
    assert df[k]["key"].tolist() == ["b", "c"]
    k = mapdata.mask(df, base, True, periods=["עד 1919", mapdata.NO_PERIOD])
    assert df[k]["key"].tolist() == ["a", "c"]
    k = mapdata.mask(df, base, True, periods=["1948 - 1967"])
    assert df[k]["key"].tolist() == ["b"]
    assert df[mapdata.mask(df, base, True, min_mosques=1)]["key"].tolist() == ["a", "b", "d"]
    assert df[mapdata.mask(df, base, True, min_mosques=3)]["key"].tolist() == ["b", "d"]


def _origin_frame():
    coll = _collection()
    coll["features"] = []
    for key, main in (("a", "Israel"), ("b", "Europe"), ("c", ""), ("d", "Israel")):
        f = _collection()["features"][0]
        f["properties"].update(key=key, jewish_origin_main=main)
        coll["features"].append(f)
    return coll, mapdata.frame(coll)


def test_origin_colours_subset_filter_and_legend():
    coll, df = _origin_frame()
    grey = mapdata.rgb(mapdata.NO_DATA)
    assert len(set(mapdata.ORIGIN_COLOURS.values())) == 5 and set(mapdata.ORIGIN_COLOURS) == {g for _, g in __import__("overdata").ORIGIN_GROUPS}
    assert mapdata.origin_colour("") == grey and mapdata.origin_colour(None) == grey
    out = mapdata.subset(coll, pd.Series([True] * 4), "origin")
    assert [f["properties"]["fill"] for f in out["features"]] == [mapdata.origin_colour(v) for v in df["jewish_origin_main"]]
    base = (1800, 2100)
    alli = [*mapdata.ORIGIN_COLOURS, mapdata.NO_ORIGIN]
    assert mapdata.mask(df, base, True, origins=alli).all()
    assert df[mapdata.mask(df, base, True, origins=["Europe", "Asia"])]["key"].tolist() == ["b"]
    assert df[mapdata.mask(df, base, True, origins=[mapdata.NO_ORIGIN])]["key"].tolist() == ["c"]
    counts = mapdata.origin_counts(df)
    assert [r[2] for r in counts] == [2, 0, 0, 1, 0, 1] and counts[-1][:2] == ("No data", mapdata.NO_DATA)
    assert len(counts) == 6


def test_legend_counts_for_new_modes():
    _, df = _over_frame()
    ind = mapdata.industry_counts(df)
    assert {r[0]: r[2] for r in ind}["K · Education"] == 1 and ind[-1] == ("No data", mapdata.NO_DATA, 1)
    assert len(ind) == 4  # only sections present, plus no data
    per = mapdata.period_counts(df)
    assert [r[0] for r in per][:2] == ["Up to 1919", "1920 - 1947"] and len(per) == 7
    assert [r[2] for r in per] == [1, 0, 1, 0, 0, 1, 1]
    mo = mapdata.mosque_counts(df)
    assert [r[2] for r in mo] == [1, 0, 1, 1, 1] and mo[-1][0] == "None listed"


@pytest.mark.skipif(not mapdata.DATA.exists(), reason="data not built")
def test_year_stats_count_undated_and_bce_outside_the_chart():
    df = mapdata.frame(_collection())
    # the fixture's 1700 is before 1800 and is not BCE; add the two cases the chart must not swallow
    df.loc[df["key"].eq("old"), "founded"] = -4000
    stats = mapdata.year_stats(df)
    assert stats["shown"] == 4
    assert stats["undated"] == 1
    assert stats["bce"] == 1
    assert stats["before_chart"] == 1
    assert stats["on_chart"] == 2  # 1885 and 1990
    assert stats["median_on_chart"] == 1937  # median of 1885 and 1990, rounded by int()
    assert stats["undated"] + stats["before_chart"] + stats["on_chart"] == stats["shown"]


def test_built_data_is_well_formed():
    collection = mapdata.load()
    df = mapdata.frame(collection)
    assert len(df) > 1000
    assert df["key"].is_unique
    assert df["founded"].notna().sum() > 1000
    assert set(df["era"]) <= set(mapdata.era_counts(df)["era"])


@pytest.mark.skipif(not mapdata.DATA.exists(), reason="data not built")
def test_app_renders():
    from streamlit.testing.v1 import AppTest

    at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=60).run()
    assert not at.exception
    assert at.title[0].value == "Mapping Aliyah"
    at.segmented_control[0].set_value("socio").run()
    assert not at.exception
    at.segmented_control[0].set_value("community").run()
    assert not at.exception
    at.segmented_control[0].set_value("arab").run()
    assert not at.exception
    for mode in ("industry", "origin", "period", "mosques"):
        at.segmented_control[0].set_value(mode).run()
        assert not at.exception, mode
    assert any(s.value == "Communities" for s in at.subheader)
