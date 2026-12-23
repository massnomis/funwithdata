import json
import sqlite3

import pytest

from shared import build_geo_store as build
from shared.geostore import GeoStore, layer_table

POLY_A = {
    "type": "Polygon",
    "coordinates": [[[34.0, 31.0], [34.2, 31.0], [34.2, 31.2], [34.0, 31.2], [34.0, 31.0]]],
}
POLY_B = {
    "type": "Polygon",
    "coordinates": [[[35.0, 32.0], [35.1, 32.0], [35.1, 32.1], [35.0, 32.1], [35.0, 32.0]]],
}


@pytest.fixture()
def store(tmp_path):
    src = tmp_path / "towns.geojson"
    doc = {
        "type": "FeatureCollection",
        "crs": {"type": "name"},
        "features": [
            {
                "type": "Feature",
                "properties": {"name_he": "תל אביב-יפו", "n": 1},
                "geometry": POLY_A,
            },
            {"type": "Feature", "properties": {"name_he": "קריית גת", "n": 2}, "geometry": POLY_B},
        ],
    }
    src.write_text(json.dumps(doc, ensure_ascii=False), encoding="utf-8")
    out = tmp_path / "geo.sqlite"
    db = sqlite3.connect(out)
    db.executescript(
        """
        CREATE TABLE layers (name TEXT PRIMARY KEY, source TEXT NOT NULL, sha256 TEXT NOT NULL,
            features INTEGER NOT NULL, geom_types TEXT NOT NULL, meta TEXT NOT NULL, built_at TEXT NOT NULL);
        CREATE TABLE names (layer TEXT NOT NULL, feature_id TEXT NOT NULL, key TEXT NOT NULL, name TEXT NOT NULL);
        """
    )
    layer = build.Layer("towns", lambda: [src], name_fields=("name_he",))
    build._insert_layer(db, layer, [src])
    db.commit()
    db.close()
    return GeoStore(out), doc


def test_layer_round_trips_the_source_features_and_top_level_keys(store):
    geo, doc = store
    got = geo.layer("towns")
    assert got["features"] == doc["features"]
    assert got["crs"] == {"type": "name"}


def test_bbox_filter_keeps_only_touching_features(store):
    geo, _ = store
    got = geo.layer("towns", bbox=(34.1, 31.1, 34.3, 31.3))
    assert [f["properties"]["n"] for f in got["features"]] == [1]


def test_feature_by_id_and_unknown_layer(store):
    geo, _ = store
    one = geo.feature("towns", "1")
    assert one["properties"]["n"] == 2 and one["id"] == "1"
    assert geo.layer("nope") is None
    assert geo.feature("towns", "99") is None


def test_lookup_finds_the_covering_polygon(store):
    geo, _ = store
    hits = geo.lookup(31.1, 34.1, ["towns"])
    assert [h["properties"]["n"] for h in hits] == [1]
    assert geo.lookup(0.0, 0.0) == []


def test_names_match_folded_then_prefix(store):
    geo, _ = store
    assert [m["id"] for m in geo.names("תל אביב יפו")] == ["0"]
    assert [m["id"] for m in geo.names("קרית")] == ["1"]  # prefix, after folding
    assert geo.names("אין כזה") == []


def test_layer_table_rejects_bad_names():
    assert layer_table("nadlan_parcels") == "layer_nadlan_parcels"
    with pytest.raises(ValueError):
        layer_table("x; DROP TABLE layers")
