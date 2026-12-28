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
    next(s for s in at.selectbox if s.label == "Measure group").set_value(
        "Money & work"
    ).run()
    colour = next(s for s in at.selectbox if s.label == "Colour by")
    colour.set_value("socio").run()
    assert not at.exception
    next(s for s in at.selectbox if s.label == "Measure group").set_value(
        "People"
    ).run()
    colour = next(s for s in at.selectbox if s.label == "Colour by")
    colour.set_value("age_median").run()  # a Census 2022 measure
    assert not at.exception


@pytest.mark.skipif(not mapdata.DATA.exists(), reason="data not built")
def test_data_date_survives_a_fresh_checkout(tmp_path):
    copy = tmp_path / "copy.gz"
    copy.write_bytes(mapdata.DATA.read_bytes())  # new mtime, same contents
    assert mapdata.built_at(copy) == mapdata.built_at()


@pytest.mark.skipif(not mapdata.DATA.exists(), reason="data not built")
def test_app_has_keyboard_place_details_and_chart_table():
    """Map hover is not the only route: a labelled select gives the same card,
    and the chart's values are available as a table."""
    from streamlit.testing.v1 import AppTest

    at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=60).run()
    assert not at.exception
    labels = [s.label for s in at.selectbox]
    assert any("Place details" in label for label in labels), labels
    assert len(at.dataframe) >= 2  # places table + foundings-per-year table


@pytest.mark.skipif(not mapdata.DATA.exists(), reason="data not built")
def test_place_details_reaches_every_place_including_shared_names():
    """13 places share a name (three Rafats). The keyboard place picker must
    offer every shown place, disambiguated, not one per name."""
    from streamlit.testing.v1 import AppTest

    at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=60).run()
    assert not at.exception
    picker = next(s for s in at.selectbox if "Place details" in s.label)
    df = mapdata.frame(mapdata.load())
    assert len(picker.options) == len(df) + 1  # + the empty "choose" entry
    rafat = [o for o in picker.options if o.startswith("Rafat")]
    assert len(rafat) == 3 and len(set(rafat)) == 3, rafat
    # Socioeconomic legend carries counts, and the outline honesty line shows.
    next(s for s in at.selectbox if s.label == "Measure group").set_value(
        "Money & work"
    ).run()
    next(s for s in at.selectbox if s.label == "Colour by").set_value("socio").run()
    assert not at.exception
    captions = " ".join(c.value for c in at.caption)
    assert "approximate circles" in captions
