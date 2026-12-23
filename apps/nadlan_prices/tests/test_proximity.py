import json

import pandas as pd
import proximity
import pytest


def _amenities():
    return pd.DataFrame(
        [
            {
                "category": "school",
                "name": "A",
                "lat": 32.001,
                "lon": 34.8,
                "osm_id": "n1",
                "area_m2": "",
            },
            {
                "category": "school",
                "name": "B",
                "lat": 32.02,
                "lon": 34.8,
                "osm_id": "n2",
                "area_m2": "",
            },
            {
                "category": "kindergarten",
                "name": "K",
                "lat": 32.005,
                "lon": 34.8,
                "osm_id": "n3",
                "area_m2": "",
            },
            {
                "category": "park",
                "name": "P",
                "lat": 32.004,
                "lon": 34.8,
                "osm_id": "n4",
                "area_m2": "2000",
            },
            {
                "category": "viewpoint",
                "name": "V",
                "lat": 32.012,
                "lon": 34.8,
                "osm_id": "n5",
                "area_m2": "",
            },
        ]
    )


def test_distance_is_in_metres():
    d = proximity.distances_m(0, 0, [1], [0])[0]
    assert d == pytest.approx(111_195, rel=0.01)


def test_summary_counts_within_radius_and_nearest():
    s = proximity.summary(_amenities(), 32.0, 34.8)
    assert s["school"]["count"] == 1
    assert s["school"]["nearest_m"] == pytest.approx(111, abs=2)
    assert s["school"]["nearest_name"] == "A"
    assert s["kindergarten"]["count"] == 1
    assert s["park"]["count"] == 1
    assert s["viewpoint"]["count"] == 1
    assert s["viewpoint"]["nearest_m"] == pytest.approx(1334, abs=3)


def test_summary_empty_categories_return_zero():
    s = proximity.summary(pd.DataFrame(columns=proximity.COLUMNS), 32.0, 34.8)
    assert s["school"]["count"] == 0
    assert s["school"]["nearest_m"] is None


def test_neighbourhoods_matches_town_and_uses_inside_point(tmp_path):
    doc = {
        "type": "FeatureCollection",
        "features": [
            {
                "type": "Feature",
                "properties": {"settlement": "Testville", "name": "Center"},
                "geometry": {
                    "type": "Polygon",
                    "coordinates": [
                        [
                            [34.79, 31.99],
                            [34.81, 31.99],
                            [34.81, 32.01],
                            [34.79, 32.01],
                            [34.79, 31.99],
                        ]
                    ],
                },
            },
            {
                "type": "Feature",
                "properties": {"settlement": "Other", "name": "Elsewhere"},
                "geometry": {
                    "type": "Polygon",
                    "coordinates": [
                        [[34.9, 31.9], [34.91, 31.9], [34.91, 31.91], [34.9, 31.91], [34.9, 31.9]]
                    ],
                },
            },
        ],
    }
    path = tmp_path / "hoods.geojson"
    path.write_text(json.dumps(doc), encoding="utf-8")
    hoods = proximity.neighbourhoods("Testville", path)
    assert [h["name"] for h in hoods] == ["Center"]
    assert hoods[0]["lat"] == pytest.approx(32.0, abs=1e-6)
    assert hoods[0]["lon"] == pytest.approx(34.8, abs=1e-6)
