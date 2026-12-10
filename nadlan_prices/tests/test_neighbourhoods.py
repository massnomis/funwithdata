"""Neighbourhood polygons: build, match to nadlan neighbourhoods, colour."""

import json
import sys
from pathlib import Path

import pandas as pd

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
    assert feats[0]["properties"] == {"settlement": "מנחמיה", "name": "בנה ביתך"}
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
    # diverging: the rising value is greener (higher green channel) than the falling one
    assert fills["+3.0%"][1] > fills["-2.0%"][1]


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


def test_each_row_used_once(tmp_path):
    out = tmp_path / "out.geojson"
    build_neighbourhoods.build(_source(tmp_path), out)
    bnd = geo.load_neighbourhoods(out)
    # two rows with the same name inside one polygon: only one may claim it
    places = pd.DataFrame(
        {
            "settlement_name": ["מנחמיה", "מנחמיה"],
            "name": ["בנה ביתך", "בנה ביתך"],
            "lat": [32.005, 32.006],
            "lon": [35.005, 35.006],
        },
        index=[1, 2],
    )
    matches = geo.neighbourhood_matches(places, bnd)
    assert len(matches) == 1
    assert len(set(matches.values())) == 1
