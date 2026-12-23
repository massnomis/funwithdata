"""Neighbourhood lookups: the store points and polygons the geocoding step writes."""

from __future__ import annotations

import json

import hoods


def _write(tmp_path, monkeypatch):
    points = tmp_path / "store_points.json"
    polys = tmp_path / "neighbourhoods.geojson"
    points.write_text(
        json.dumps({"s1": [32.1, 34.8, 4], "s2": [32.2, 34.9, None]}), encoding="utf-8"
    )
    polys.write_text(
        json.dumps(
            {
                "type": "FeatureCollection",
                "features": [
                    {
                        "type": "Feature",
                        "properties": {"id": 4, "name": "Old Town", "settlement": "Rehovot"},
                        "geometry": {
                            "type": "Polygon",
                            "coordinates": [
                                [
                                    [34.8, 32.1],
                                    [34.9, 32.1],
                                    [34.9, 32.2],
                                    [34.8, 32.2],
                                    [34.8, 32.1],
                                ]
                            ],
                        },
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setattr(hoods, "POINTS_FILE", str(points))
    monkeypatch.setattr(hoods, "HOODS_FILE", str(polys))
    hoods.store_hoods.cache_clear()
    hoods.polygons.cache_clear()


def test_store_hoods_keeps_only_placed_stores(tmp_path, monkeypatch):
    _write(tmp_path, monkeypatch)
    assert hoods.store_hoods() == {"s1": 4}


def test_polygons_carry_name_settlement_and_bounds(tmp_path, monkeypatch):
    _write(tmp_path, monkeypatch)
    row = hoods.polygons().iloc[0]
    assert (row["hood"], row["name"], row["settlement"]) == (4, "Old Town", "Rehovot")
    assert (row["lat0"], row["lat1"], row["lon0"], row["lon1"]) == (32.1, 32.2, 34.8, 34.9)


def test_missing_files_mean_no_neighbourhoods(tmp_path, monkeypatch):
    monkeypatch.setattr(hoods, "POINTS_FILE", str(tmp_path / "none.json"))
    monkeypatch.setattr(hoods, "HOODS_FILE", str(tmp_path / "none.geojson"))
    hoods.store_hoods.cache_clear()
    hoods.polygons.cache_clear()
    assert hoods.store_hoods() == {}
    assert hoods.polygons().empty
