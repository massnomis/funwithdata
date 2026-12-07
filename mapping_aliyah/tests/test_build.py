import sys
from pathlib import Path

import pytest
from shapely.geometry import Point, box

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import build  # noqa: E402
from eras import ERAS, UNDATED, era_for  # noqa: E402


def cbs_record(**overrides):
    record = {
        "שם יישוב": "שחר",
        "סמל יישוב": 7,
        "תעתיק": "SHAHAR",
        "שם מחוז": "הדרום",
        "שם נפה": "אשקלון",
        "שם מעמד מונציפאלי": "מועצה אזורית לכיש",
        "דת יישוב": 1,
        "סך הכל אוכלוסייה 2023 - ארעי": 812,
        "שנת ייסוד": "1955.0",
        "צורת יישוב שוטפת - ארעי": 310,
        "השתייכות ארגונית": 1,
        "קואורדינטות": 174014614251,
        "שם יישוב באנגלית": "Shahar",
    }
    record.update(overrides)
    return record


@pytest.mark.parametrize(
    ("year", "label"),
    [
        (1870, "Before 1882 (Old Yishuv)"),
        (1882, "1882–1903 First Aliyah"),
        (1909, "1904–1918 Second Aliyah and WWI"),
        (1948, "1948–1951 Statehood and mass immigration"),
        (1967, "1967 onward"),
        (2024, "1967 onward"),
        (-1000, "Before 1882 (Old Yishuv)"),
    ],
)
def test_era_for(year, label):
    assert era_for(year).label == label


def test_eras_cover_every_year_without_gaps():
    for a, b in zip(ERAS, ERAS[1:], strict=False):
        assert b.first == a.last + 1
    assert era_for(None) is UNDATED


def test_parse_itm_splits_east_and_north():
    assert build.parse_itm(174014614251) == (174014, 614251)
    assert build.parse_itm("174014614251.0") == (174014, 614251)
    assert build.parse_itm(None) is None
    assert build.parse_itm(12345) is None


def test_parse_year():
    assert build.parse_year("1955.0") == 1955
    assert build.parse_year(None) is None
    assert build.parse_year("") is None
    assert build.parse_year("0") is None


def test_normalize_name_folds_spelling_variants():
    assert build.normalize_name('ניר ח"ן') == build.normalize_name("ניר חן")
    assert build.normalize_name("קריית שמונה") == build.normalize_name("קרית-שמונה")
    assert build.normalize_name("Kfar Sava") == build.normalize_name("kfar-sava")
    assert build.normalize_name(None) == ""


def test_cbs_localities_maps_codes_to_labels():
    [loc] = build.cbs_localities([cbs_record()])
    assert loc.key == "cbs-7"
    assert (loc.east, loc.north) == (174014, 614251)
    assert loc.founded == 1955 and loc.year_source == "CBS"
    assert loc.type_label == "Moshav" and loc.family == "Moshav"
    assert loc.movement == "Moshav Movement (תנועת המושבים)"
    assert loc.religion == "Jewish"
    assert loc.population == 812
    assert loc.region == "Israel"


def test_cbs_localities_skips_non_places_and_flags_regions():
    rows = build.cbs_localities(
        [
            cbs_record(**{"צורת יישוב שוטפת - ארעי": 530}),  # collective code
            cbs_record(**{"צורת יישוב שוטפת - ארעי": 520}),  # employment centre
            cbs_record(**{"קואורדינטות": None}),
            cbs_record(**{"שם מחוז": "אזור יהודה ושומרון"}),
            cbs_record(**{"שם נפה": "גולן", "שנת ייסוד": None}),
        ]
    )
    assert [r.region for r in rows] == ["West Bank (Israeli locality)", "Golan Heights"]
    assert rows[1].founded is None and rows[1].year_source == ""


def test_attach_socioeconomic_prefers_locality_then_authority_by_latest_year():
    village = build.cbs_localities([cbs_record()])[0]
    town = build.cbs_localities(
        [cbs_record(**{"סמל יישוב": 2600, "שם יישוב": "אילת", "שם מעמד מונציפאלי": "עירייה"})]
    )[0]
    nothing = build.cbs_localities([cbs_record(**{"סמל יישוב": 99})])[0]
    build.attach_socioeconomic(
        [village, town, nothing],
        [{"LOCALITY SYMBOL": 7, "ESHKOL 2019": 4}],
        [
            {"שנה": "2018", "שם רשות": "אילת", "אשכול חברתי כלכלי": "5"},
            {"שנה": "2019", "שם רשות": "אילת", "אשכול חברתי כלכלי": "6"},
        ],
    )
    assert (village.socio_cluster, village.socio_source) == (4, "CBS 2019, locality")
    assert (town.socio_cluster, town.socio_source) == (6, "CBS 2019, local authority")
    assert nothing.socio_cluster is None


def _loc(key, x, y, names=(), population=None):
    return build.Locality(
        key=key,
        name_en=key,
        name_he="",
        name_ar="",
        east=x,
        north=y,
        region="Israel",
        population=population,
        names=build.names_of(*names),
    )


def test_assign_outlines_prefers_named_match_and_never_shares_a_shape():
    a = _loc("a", 0, 0, names=["Alpha"])
    b = _loc("b", 50, 0)
    c = _loc("c", 5000, 5000)
    areas = [
        build.Outline("way/1", "residential", frozenset(), box(-100, -100, 100, 100)),
        build.Outline("way/2", "place", build.names_of("Alpha"), box(-300, -300, 300, 300)),
    ]
    taken = build.assign_outlines([a, b, c], areas)
    assert a.outline_source == "OSM place outline"
    assert b.outline_source == "OSM residential area"
    assert c.geometry is None
    assert taken == {0, 1}

    build.fill_missing_outlines([c])
    assert c.outline_source.startswith("Approximate")
    assert c.geometry.contains(Point(5000, 5000))


def test_approximate_radius_grows_with_population_within_bounds():
    assert build.approximate_radius_m(None) == 400
    assert build.approximate_radius_m(10) == 150
    assert build.approximate_radius_m(10_000) == pytest.approx(1200)
    assert build.approximate_radius_m(10_000_000) == 2500


def test_element_geometry_builds_ways_and_multipolygons():
    ring = [{"lon": 0, "lat": 0}, {"lon": 1, "lat": 0}, {"lon": 1, "lat": 1}, {"lon": 0, "lat": 0}]
    assert build.element_geometry({"type": "way", "geometry": ring}).area == pytest.approx(0.5)
    assert build.element_geometry({"type": "way", "geometry": ring[:3]}) is None

    def way(coords, role):
        return {
            "type": "way",
            "role": role,
            "geometry": [{"lon": x, "lat": y} for x, y in coords],
        }

    relation = {
        "type": "relation",
        "members": [
            way([(0, 0), (4, 0), (4, 4)], "outer"),
            way([(4, 4), (0, 4), (0, 0)], "outer"),
            way([(1, 1), (2, 1), (2, 2), (1, 2), (1, 1)], "inner"),
        ],
    }
    assert build.element_geometry(relation).area == pytest.approx(15)


def test_palestinian_localities_skip_places_cbs_already_has():
    settlement = _loc("cbs-1", 1000, 1000, names=["Ariel"])
    settlement.geometry = Point(1000, 1000).buffer(1000)

    def node(i, x, tags):
        return {"id": i, "lon": x, "lat": 0, "tags": tags}

    nodes = [
        node(1, 1000, {"name": "Ariel", "place": "town"}),  # same as the CBS one
        node(2, 1700, {"name": "Somewhere", "place": "village"}),  # inside its outline
        node(
            3, 9000, {"name": "قرية", "name:en": "Qarya", "place": "village", "population": "1,200"}
        ),
        node(4, 9500, {"name": "مخيم", "name:en": "Al Camp", "place": "village"}),
    ]
    out = build.palestinian_localities(nodes, [settlement], lambda lon, lat: (lon, 1000))
    assert [p.name_en for p in out] == ["Qarya", "Al Camp"]
    assert out[0].population == 1200 and out[0].type_label == "Village"
    assert out[1].type_label == "Refugee camp"
    assert out[0].region == "West Bank"  # x stands in for a longitude, east of 34.6


def test_wikidata_year_and_founders():
    entity = {
        "claims": {
            "P571": [
                {"mainsnak": {"datavalue": {"value": {"time": "+1910-00-00T00:00:00Z"}}}},
                {"mainsnak": {"datavalue": {"value": {"time": "+1909-10-28T00:00:00Z"}}}},
            ],
            "P112": [{"mainsnak": {"datavalue": {"value": {"id": "Q1"}}}}],
        }
    }
    assert build.wikidata_year(entity) == 1909
    assert build.wikidata_founders(entity) == ["Q1"]
    ancient = {
        "claims": {
            "P571": [{"mainsnak": {"datavalue": {"value": {"time": "-0500-00-00T00:00:00Z"}}}}]
        }
    }
    assert build.wikidata_year(ancient) == -500
    assert build.format_year(-500) == "500 BCE"


def test_attach_wikidata_keeps_the_cbs_year():
    loc = _loc("a", 0, 0)
    loc.founded, loc.year_source, loc.wikidata = 1950, "CBS", "Q9"
    undated = _loc("b", 0, 0)
    undated.wikidata = "Q8"
    entities = {
        "Q9": {
            "claims": {
                "P571": [{"mainsnak": {"datavalue": {"value": {"time": "+1949-01-01T00:00:00Z"}}}}]
            }
        },
        "Q8": {
            "claims": {
                "P571": [{"mainsnak": {"datavalue": {"value": {"time": "+1700-01-01T00:00:00Z"}}}}],
                "P112": [{"mainsnak": {"datavalue": {"value": {"id": "Q7"}}}}],
            }
        },
        "Q7": {"labels": {"en": {"value": "Someone"}}},
    }
    build.attach_wikidata([loc, undated], entities)
    assert (loc.founded, loc.year_source) == (1950, "CBS")
    assert (undated.founded, undated.year_source, undated.founded_by) == (
        1700,
        "Wikidata",
        "Someone",
    )
