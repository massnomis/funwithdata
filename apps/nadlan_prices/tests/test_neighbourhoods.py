"""Neighbourhood polygons: build, match to nadlan neighbourhoods, colour."""

import json
import sys
from pathlib import Path

import pandas as pd
from shapely.geometry import Point

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import build_neighbourhoods  # noqa: E402
import geo  # noqa: E402


def _square(x, y):
    return {
        "type": "MultiPolygon",
        "coordinates": [[[[x, y], [x + 0.01, y], [x + 0.01, y + 0.01], [x, y + 0.01], [x, y]]]],
    }


def _source(tmp_path):
    doc = {
        "type": "FeatureCollection",
        "features": [
            {
                "type": "Feature",
                "properties": {"setl_name": "מנחמיה", "fname": "בנה ביתך", "warning_note": "x"},
                "geometry": _square(35.0, 32.0),
            },
            {
                "type": "Feature",
                "properties": {"setl_name": "אופקים", "fname": "הארזים"},
                "geometry": _square(34.5, 31.3),
            },
        ],
    }
    path = tmp_path / "raw.geojson"
    path.write_text(json.dumps(doc, ensure_ascii=False), encoding="utf-8")
    return path


def test_build_keeps_names_and_drops_warning(tmp_path):
    out = tmp_path / "out.geojson"
    n = build_neighbourhoods.build(_source(tmp_path), out)
    assert n == 2
    feats = json.loads(out.read_text(encoding="utf-8"))["features"]
    props = feats[0]["properties"]
    assert props["settlement"] == "מנחמיה" and props["name"] == "בנה ביתך"
    assert props["id"].startswith("מנחמיה|בנה ביתך|")
    assert feats[0]["geometry"]["type"] in ("Polygon", "MultiPolygon")


def test_match_and_colour(tmp_path):
    out = tmp_path / "out.geojson"
    build_neighbourhoods.build(_source(tmp_path), out)
    bnd = geo.load_neighbourhoods(out)
    places = pd.DataFrame(
        {
            "settlement_name": ["מנחמיה", "אופקים", "אופקים"],
            "name": ["בנה ביתך", "הארזים", "לא קיים"],
        }
    )
    covered = geo.neighbourhood_coverage(places, bnd)
    assert covered.tolist() == [True, True, False]
    values = pd.Series([3.0, -2.0, 1.0])
    fc = geo.neighbourhood_choropleth(
        places[covered], values[covered], bnd, True, lambda v: f"{v:+.1f}%"
    )
    assert len(fc["features"]) == 2
    texts = {f["properties"]["value_text"] for f in fc["features"]}
    assert texts == {"+3.0%", "-2.0%"}
    fills = {f["properties"]["value_text"]: f["properties"]["fill"] for f in fc["features"]}
    # blue (falling) -> rust (rising)
    assert fills["+3.0%"][0] > fills["-2.0%"][0]
    assert fills["-2.0%"][2] > fills["+3.0%"][2]


def test_real_file_loads():
    bnd = geo.load_neighbourhoods()
    assert len(bnd["features"]) > 2900
    assert all("key" in f["properties"] for f in bnd["features"][:50])


def test_point_inside_polygon_matches_when_name_differs(tmp_path):
    out = tmp_path / "out.geojson"
    build_neighbourhoods.build(_source(tmp_path), out)
    bnd = geo.load_neighbourhoods(out)
    # the point sits inside the 'בנה ביתך' square (35.0-35.01, 32.0-32.01) but has another name
    places = pd.DataFrame(
        {
            "settlement_name": ["מנחמיה"],
            "name": ["שם אחר"],
            "lat": [32.005],
            "lon": [35.005],
        },
        index=[7],
    )
    matches = geo.neighbourhood_matches(places, bnd)
    assert list(matches.values()) == [7]
    assert geo.neighbourhood_coverage(places, bnd).tolist() == [True]


def test_two_rows_in_one_polygon_share_it(tmp_path):
    out = tmp_path / "out.geojson"
    build_neighbourhoods.build(_source(tmp_path), out)
    bnd = geo.load_neighbourhoods(out)
    # two rows with the same name inside one polygon: it is split between them, not given to one
    places = pd.DataFrame(
        {
            "settlement_name": ["מנחמיה", "מנחמיה"],
            "name": ["בנה ביתך", "בנה ביתך"],
            "lat": [32.002, 32.008],
            "lon": [35.002, 35.008],
        },
        index=[1, 2],
    )
    shapes = geo.neighbourhood_shapes(places, bnd)
    assert sorted(s.row for s in shapes) == [1, 2]
    assert {s.how for s in shapes} == {"split"}
    assert geo.neighbourhood_matches(places, bnd) == {}
    assert geo.neighbourhood_coverage(places, bnd).tolist() == [True, True]


def _layer(tmp_path, polys):
    """A Mapping Center layer from (town, name, x, y, size) squares, loaded as the app loads it."""
    doc = {
        "type": "FeatureCollection",
        "features": [
            {
                "type": "Feature",
                "properties": {"setl_name": t, "fname": n},
                "geometry": {
                    "type": "Polygon",
                    "coordinates": [[[x, y], [x + d, y], [x + d, y + d], [x, y + d], [x, y]]],
                },
            }
            for t, n, x, y, d in polys
        ],
    }
    raw = tmp_path / "raw.geojson"
    raw.write_text(json.dumps(doc, ensure_ascii=False), encoding="utf-8")
    out = tmp_path / "out.geojson"
    build_neighbourhoods.build(raw, out)
    return geo.load_neighbourhoods(out)


def _how(places, bnd):
    return {s.row: (s.how, s.polygon) for s in geo.neighbourhood_shapes(places, bnd)}


def test_town_spellings_and_renames(tmp_path):
    bnd = _layer(
        tmp_path,
        [
            ("זיכרון יעקב", "רמת צבי", 34.95, 32.57, 0.01),
            ("נוף הגליל", "הר יונה", 35.32, 32.71, 0.01),
            ("מודיעין-מכבים-רעות", "מורייה", 35.0, 31.9, 0.01),
        ],
    )
    places = pd.DataFrame(
        {
            "settlement_name": ["זכרון יעקב", "נצרת עילית", "מודיעין-מכבים-רע"],
            "name": ["רמת צבי", "הר יונה", "מוריה"],
        }
    )
    got = _how(places, bnd)
    assert got[0] == ("name", "רמת צבי")
    assert got[1] == ("name", "הר יונה")
    assert got[2] == ("loose name", "מורייה")


def test_loose_names(tmp_path):
    bnd = _layer(
        tmp_path,
        [
            ("באר שבע", "שכונה א'", 34.79, 31.25, 0.01),
            ("קיסריה", "שכונה 5", 34.90, 32.50, 0.01),
            ("קיסריה", "שכונה 7א'", 34.92, 32.50, 0.01),
            ("יוקנעם עילית", "אזור תעשייה מורדות הכרמל", 35.10, 32.65, 0.01),
        ],
    )
    places = pd.DataFrame(
        {
            "settlement_name": ["באר שבע", "קיסריה", "קיסריה", "יקנעם עילית"],
            "name": ["א", "5 - הפרחים", "7", "אזור תעשיה מורדות ה"],
        }
    )
    got = _how(places, bnd)
    assert got[0] == ("loose name", "שכונה א'")
    assert got[1] == ("loose name", "שכונה 5")
    assert 2 not in got  # "7" is not "7א'"
    assert got[3] == ("loose name", "אזור תעשייה מורדות הכרמל")


def test_ambiguous_loose_name_is_left_alone(tmp_path):
    bnd = _layer(tmp_path, [("באר שבע", "שכונה ב'", 34.79, 31.25, 0.01)])
    places = pd.DataFrame({"settlement_name": ["באר שבע", "באר שבע"], "name": ["ב", "שכ' ב"]})
    assert _how(places, bnd) == {}


def test_point_just_outside_counts_as_inside(tmp_path):
    bnd = _layer(tmp_path, [("רמת גן", "נווה יהושע", 34.82, 32.07, 0.01)])
    # about 20 m east of the square's edge
    places = pd.DataFrame(
        {"settlement_name": ["רמת גן"], "name": ["שם אחר"], "lat": [32.075], "lon": [34.8302]}
    )
    assert _how(places, bnd) == {0: ("point", "נווה יהושע")}


def test_polygon_holding_several_neighbourhoods_is_split(tmp_path):
    bnd = _layer(tmp_path, [("כפר יונה", "המרכז הוותיק", 34.93, 32.31, 0.02)])
    places = pd.DataFrame(
        {
            "settlement_name": ["כפר יונה"] * 4,
            "name": ["המרכז הוותיק", "שיכון א", "שיכון ב", "הצבאית"],
            "lat": [32.315, 32.325, 32.315, 32.325],
            "lon": [34.935, 34.935, 34.945, 34.945],
        }
    )
    shapes = geo.neighbourhood_shapes(places, bnd)
    assert sorted(s.row for s in shapes) == [0, 1, 2, 3]
    assert {s.how for s in shapes} == {"split"}
    total = sum(s.geometry.area for s in shapes)
    assert abs(total - 0.02 * 0.02) < 1e-9
    for a in shapes:
        pt = Point(places.loc[a.row, "lon"], places.loc[a.row, "lat"])
        assert a.geometry.contains(pt)
        for b in shapes:
            if a is not b:
                assert a.geometry.intersection(b.geometry).area < 1e-12
    fc = geo.neighbourhood_choropleth(
        places,
        pd.Series([1.0, 2.0, 3.0, 4.0]),
        bnd,
        False,
        str,
        tips={i: {"foot": "Prices: x."} for i in range(4)},
        shapes=shapes,
    )
    feet = {f["properties"]["foot"] for f in fc["features"]}
    assert feet == {"Prices: x. Outline approximate: part of the map's 'המרכז הוותיק' area."}


def test_row_without_point_keeps_its_polygon(tmp_path):
    bnd = _layer(tmp_path, [("אשקלון", "שמשון", 34.55, 31.66, 0.02)])
    places = pd.DataFrame(
        {
            "settlement_name": ["אשקלון", "אשקלון"],
            "name": ["שמשון", "גולדה"],
            "lat": [None, 31.665],
            "lon": [None, 34.555],
        }
    )
    # the owner has no point, so the polygon cannot be split: it stays the owner's
    assert _how(places, bnd) == {0: ("name", "שמשון")}


def test_audit_counts(tmp_path):
    from pipeline import hood_audit

    bnd = _layer(
        tmp_path,
        [
            ("כפר יונה", "המרכז הוותיק", 34.93, 32.31, 0.02),
            ("זיכרון יעקב", "רמת צבי", 34.95, 32.57, 0.01),
        ],
    )
    places = pd.DataFrame(
        {
            "settlement_name": ["כפר יונה", "כפר יונה", "זכרון יעקב", "עיר אחרת"],
            "name": ["המרכז הוותיק", "שיכון א", "רמת צבי", "מרכז"],
            "lat": [32.315, 32.325, None, 31.0],
            "lon": [34.935, 34.945, None, 34.0],
            "price": [1.0, None, 2.0, 3.0],
        }
    )
    res = hood_audit.audit(places, bnd)
    s = res["summary"]
    assert s["by_how"] == {"split": 2, "name": 1, "none": 1}
    assert s["dot_reasons"] == {"town not in polygon layer": 1}
    assert s["polygons_split"] == 1
    assert s["priced_with_outline"] == 2


def test_duplicate_names_get_distinct_stable_ids(tmp_path):
    # two distinct areas, one settlement+name (the Tarabin case), plus a
    # blank-settlement polygon and one carrying an upstream id
    doc = {
        "type": "FeatureCollection",
        "features": [
            {"type": "Feature",
             "properties": {"setl_name": "תראבין", "fname": "שכונה ג"},
             "geometry": _square(34.6, 31.2)},
            {"type": "Feature",
             "properties": {"setl_name": "תראבין", "fname": "שכונה ג"},
             "geometry": _square(34.62, 31.2)},
            {"type": "Feature",
             "properties": {"setl_name": "", "fname": "הר חמד"},
             "geometry": _square(35.2, 31.9)},
            {"type": "Feature",
             "properties": {"setl_name": "חיפה", "fname": "הדר", "objectid": 12345},
             "geometry": _square(35.0, 32.8)},
        ],
    }
    raw = tmp_path / "raw.geojson"
    raw.write_text(json.dumps(doc, ensure_ascii=False), encoding="utf-8")
    out = tmp_path / "out.geojson"
    build_neighbourhoods.build(raw, out)
    feats = json.loads(out.read_text(encoding="utf-8"))["features"]
    ids = [f["properties"]["id"] for f in feats]
    assert len(set(ids)) == 4
    assert ids[0] != ids[1]  # same name, distinct areas, distinct ids
    assert feats[2]["properties"]["settlement_unknown"] is True
    assert ids[2].startswith("unknown-settlement|הר חמד|")
    assert ids[3] == "imc:12345"  # upstream id preserved
    # rebuild with features shuffled: derived ids are order-independent
    doc["features"] = doc["features"][::-1]
    raw.write_text(json.dumps(doc, ensure_ascii=False), encoding="utf-8")
    build_neighbourhoods.build(raw, out)
    again = {f["properties"]["id"] for f in json.loads(out.read_text(encoding="utf-8"))["features"]}
    assert again == set(ids)
    # geo keying keeps the pair distinct; legacy key still shared
    bnd = geo.load_neighbourhoods(out)
    by_id = geo.neighbourhoods_by_id(bnd)
    assert len(by_id) == 4
    keys = [f["properties"]["key"] for f in bnd["features"]]
    assert len(set(keys)) == 3


def test_real_file_ids_unique():
    bnd = geo.load_neighbourhoods()
    ids = [f["properties"]["id"] for f in bnd["features"]]
    assert len(ids) == len(set(ids)) > 2900
    unknown = [f for f in bnd["features"] if f["properties"].get("settlement_unknown")]
    assert {f["properties"]["name"] for f in unknown} == {"הר חמד", "אזור תעשייה שער הנגב"}
