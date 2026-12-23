"""Town outlines on the map (spelling variants, village areas) and the map hover text."""

import json

import build_boundaries
import geo
import hoods
import longrun
import pandas as pd
import present as pr


def _square(x, y, d=0.01):
    ring = [[x, y], [x + d, y], [x + d, y + d], [x, y + d], [x, y]]
    return {"type": "Polygon", "coordinates": [ring]}


def _boundaries(*names):
    features = [
        {"type": "Feature", "properties": {"name": n}, "geometry": _square(35 + i, 32)}
        for i, n in enumerate(names)
    ]
    for f in features:
        f["properties"]["key"] = geo.normalize(f["properties"]["name"])
    return {"type": "FeatureCollection", "features": features}


def _towns(*names):
    return pd.DataFrame(
        {"id": range(len(names)), "label": names, "settlement_name": names, "price": 1.0}
    )


def test_spelling_variants_get_their_outline():
    towns = _towns("תל אביב -יפו", "הרצלייה", "נצרת עילית")
    b = _boundaries("תל אביב–יפו", "הרצליה", "נוף הגליל")
    assert geo.coverage(towns, b).tolist() == [True, True, True]
    fc = geo.choropleth(towns, towns["price"], b, False, str)
    assert [f["properties"]["label"] for f in fc["features"]] == towns["label"].tolist()


def test_exact_spelling_wins_over_the_loose_one():
    # two places that differ only by a vowel letter keep their own polygons
    towns = _towns("גבעת", "גיבעות", "גבעות")
    b = _boundaries("גבעות", "גבעת")
    fc = geo.choropleth(towns, towns["price"], b, False, str)
    assert [f["properties"]["label"] for f in fc["features"]] == ["גבעות", "גבעת"]
    assert geo.coverage(towns, b).tolist() == [True, False, True]


def test_village_areas_fill_in_where_there_is_no_municipal_boundary(tmp_path):
    def feat(name, x, **extra):
        return {
            "type": "Feature",
            "properties": {"name:he": name, **extra},
            "geometry": _square(x, 32),
        }

    src = tmp_path / "src.geojson"
    src.write_text(
        json.dumps(
            {
                "type": "FeatureCollection",
                "features": [
                    feat("הרצליה", 34.0),
                    feat("הרצלייה", 34.005, place="town"),  # same spot: already has a boundary
                    feat("עתלית", 35.0, place="village"),
                ],
            }
        ),
        encoding="utf-8",
    )
    out = tmp_path / "o.geojson"
    assert build_boundaries.build(src, out) == 2
    features = {f["properties"]["name"]: f for f in geo.load(out)["features"]}
    assert set(features) == {"הרצליה", "עתלית"}
    assert features["הרצליה"]["geometry"]["coordinates"][0][0][0] < 34.5


def _assert_plain(text):
    assert "<" not in text and "&" not in text


def test_neighbourhood_hover_is_plain_text_fields():
    props = hoods.tooltip_props(
        {"hood": 'כרם התימנים "א"', "town": "תל אביב", "med": 74346.0, "n": 1234, "chg": 3.2}
    )
    _assert_plain("".join(props.values()))
    assert props["title"].strip("\u2068\u2069") == 'כרם התימנים "א"'
    assert props["sub"] == f"Tel Aviv - Yafo · {pr.iso('תל אביב')}"
    assert (props["hk"], props["hv"]) == ("Median per m²:", "74,346 ₪")
    assert (props["k0"], props["v0"]) == ("Sales in the period:", "1,234")
    assert (props["k1"], props["v1"]) == ("Change on the period before:", "+3%")


def test_locality_hover_is_plain_text_fields():
    props = longrun.tooltip_props(
        {"name": "עתלית", "district": "חיפה", "median_ppm_nis": 20000, "clean_sales": 12}
    )
    _assert_plain("".join(props.values()))
    assert props["title"] == f"Atlit · {pr.iso('עתלית')}"
    assert props["sub"] == f"Haifa · {pr.iso('חיפה')}"
    assert (props["hk"], props["hv"]) == ("Median per m²:", "20,000 ₪")
    assert (props["k0"], props["v0"]) == ("Median price:", "not enough sales")
    assert (props["k1"], props["v1"]) == ("Clean home sales:", "12")


def test_loose_spelling_does_not_reach_a_far_away_place():
    towns = _towns("נהורה").assign(lat=31.5, lon=34.7)
    b = _boundaries("נהריה")  # same loose key, but at 35.0, 32.0
    assert geo.coverage(towns, b).tolist() == [False]


def test_village_is_kept_when_only_a_far_boundary_has_the_same_loose_name(tmp_path):
    src = tmp_path / "src.geojson"
    features = [
        {"type": "Feature", "properties": {"name:he": "נהריה"}, "geometry": _square(35.0, 33.0)},
        {
            "type": "Feature",
            "properties": {"name:he": "נהורה", "place": "village"},
            "geometry": _square(34.7, 31.5),
        },
    ]
    src.write_text(
        json.dumps({"type": "FeatureCollection", "features": features}), encoding="utf-8"
    )
    assert build_boundaries.build(src, tmp_path / "o.geojson") == 2


# --- residential areas as a last-resort outline -------------------------------------------------


def _sq(lon, lat, d=0.004):
    return build_boundaries.shape(_square(lon, lat, d))


def test_residential_area_named_like_the_town_is_taken():
    town = {"באר אורה": (29.7, 34.99)}
    near = _sq(34.988, 29.698)
    far = _sq(36.0, 30.5)  # same name, but nowhere near
    got = build_boundaries.residential_shapes([("באר אורה", near), ("באר אורה", far)], town)
    assert got == {"באר אורה": [near]}


def test_town_name_inside_a_longer_area_name():
    towns = {"טנא": (31.37, 34.95)}
    area = _sq(34.948, 31.368)
    other = _sq(34.948, 31.368)
    got = build_boundaries.residential_shapes([("טנא עומרים", area), ("טנא עומרים", other)], towns)
    assert len(got["טנא"]) == 2  # both areas, merged later
    assert build_boundaries.residential_shapes([("עומרים", area)], towns) == {}


def test_unnamed_area_by_proximity_and_other_names_left_alone():
    towns = {"חמד": (32.018, 34.842)}
    holds = _sq(34.84, 32.016)
    named_elsewhere = _sq(34.84, 32.016)
    assert build_boundaries.residential_shapes([("שכונה אחרת", named_elsewhere)], towns) == {}
    got = build_boundaries.residential_shapes([("", holds)], towns)
    assert got == {"חמד": [holds]}


def test_big_unnamed_blob_and_far_area_do_not_steal_a_shape():
    towns = {"חמד": (32.018, 34.842)}
    blob = _sq(34.8, 31.97, d=0.2)  # holds the point but is ~400 km²
    far = _sq(34.9, 32.1)
    assert build_boundaries.residential_shapes([("", blob), ("", far)], towns) == {}


def test_each_area_goes_to_one_town_the_closer_one():
    area = _sq(34.84, 32.016)
    towns = {"א": (32.0185, 34.8425), "ב": (32.0200, 34.8440)}
    got = build_boundaries.residential_shapes([("", area)], towns)
    assert got == {"א": [area]}


def test_build_uses_residential_last_and_outlines_win(tmp_path):
    def feat(name, geom, **props):
        return {"type": "Feature", "properties": {"name:he": name, **props}, "geometry": geom}

    sq = lambda lon, lat: _square(lon, lat, 0.004)  # noqa: E731
    doc = {
        "type": "FeatureCollection",
        "features": [
            feat("עיר", sq(35.0, 32.0)),  # admin outline
            feat("עיר", sq(35.0, 32.0), landuse="residential"),  # must not replace it
            feat("כפר", sq(34.0, 31.0), landuse="residential"),
            feat("", sq(36.0, 30.0), landuse="residential"),
        ],
    }
    src, out = tmp_path / "osm.geojson", tmp_path / "m.geojson"
    src.write_text(json.dumps(doc), encoding="utf-8")
    towns = {"עיר": (32.002, 35.002), "כפר": (31.002, 34.002), "אחווה": (30.5, 36.5)}
    build_boundaries.build(src, out, towns=towns)
    feats = {
        f["properties"]["name"]: f["properties"] for f in json.loads(out.read_text())["features"]
    }
    assert feats["עיר"] == {"name": "עיר"}
    assert feats["כפר"] == {"name": "כפר", "source": "residential"}
    assert "אחווה" not in feats  # nothing near it: stays a dot


def test_loose_spelling_neighbour_does_not_hide_a_missing_town(tmp_path):
    # אחיה and אחווה share a loose key; אחיה is far away so אחווה still has no outline
    doc = {
        "type": "FeatureCollection",
        "features": [
            {"type": "Feature", "properties": {"name:he": "אחיה"}, "geometry": _square(35.3, 32.0)},
            {
                "type": "Feature",
                "properties": {"name:he": "", "landuse": "residential"},
                "geometry": _square(34.76, 31.74, 0.004),
            },
        ],
    }
    src, out = tmp_path / "osm.geojson", tmp_path / "m.geojson"
    src.write_text(json.dumps(doc), encoding="utf-8")
    build_boundaries.build(src, out, towns={"אחווה": (31.742, 34.762)})
    names = [f["properties"]["name"] for f in json.loads(out.read_text())["features"]]
    assert "אחווה" in names
