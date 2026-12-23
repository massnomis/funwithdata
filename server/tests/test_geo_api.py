import json
import sqlite3

import pytest
from fastapi.testclient import TestClient

from server.app import create_app
from shared import build_geo_store as build

POLY_A = {
    "type": "Polygon",
    "coordinates": [[[34.0, 31.0], [34.2, 31.0], [34.2, 31.2], [34.0, 31.2], [34.0, 31.0]]],
}
POLY_B = {
    "type": "Polygon",
    "coordinates": [[[35.0, 32.0], [35.1, 32.0], [35.1, 32.1], [35.0, 32.1], [35.0, 32.0]]],
}
FEATURES = [
    {"type": "Feature", "properties": {"name_he": "תל אביב-יפו", "n": 1}, "geometry": POLY_A},
    {"type": "Feature", "properties": {"name_he": "קריית גת", "n": 2}, "geometry": POLY_B},
]


@pytest.fixture()
def client(tmp_path):
    src = tmp_path / "towns.geojson"
    src.write_text(
        json.dumps({"type": "FeatureCollection", "features": FEATURES}, ensure_ascii=False),
        encoding="utf-8",
    )
    out = tmp_path / "geo.sqlite"
    db = sqlite3.connect(out)
    db.executescript(
        """
        CREATE TABLE layers (name TEXT PRIMARY KEY, source TEXT NOT NULL, sha256 TEXT NOT NULL,
            features INTEGER NOT NULL, geom_types TEXT NOT NULL, meta TEXT NOT NULL, built_at TEXT NOT NULL);
        CREATE TABLE names (layer TEXT NOT NULL, feature_id TEXT NOT NULL, key TEXT NOT NULL, name TEXT NOT NULL);
        """
    )
    build._insert_layer(db, build.Layer("towns", lambda: [src], name_fields=("name_he",)), [src])
    db.commit()
    db.close()
    with TestClient(create_app(out)) as c:
        yield c


def test_health_and_service_health(client):
    assert client.get("/health").json()["service"] == "funwithdata-shared"
    body = client.get("/geo/health").json()
    assert body["ok"] is True and body["layers"] == 1


def test_layer_returns_the_source_features(client):
    doc = client.get("/geo/layer", params={"name": "towns"}).json()
    assert doc["features"] == FEATURES
    assert (
        client.get("/geo/layer", params={"name": "towns"})
        .headers["cache-control"]
        .startswith("public")
    )


def test_layer_bbox_and_unknown_layer(client):
    doc = client.get(
        "/geo/layer",
        params={"name": "towns", "minx": 34.1, "miny": 31.1, "maxx": 34.3, "maxy": 31.3},
    ).json()
    assert [f["properties"]["n"] for f in doc["features"]] == [1]
    assert client.get("/geo/layer", params={"name": "nope"}).status_code == 404
    assert client.get("/geo/layer", params={"name": "bad;name"}).status_code == 400


def test_feature_by_id(client):
    one = client.get("/geo/feature", params={"layer": "towns", "id": "1"}).json()
    assert one["properties"]["n"] == 2 and one["id"] == "1"
    assert client.get("/geo/feature", params={"layer": "towns", "id": "9"}).status_code == 404


def test_lookup_point_inside_and_outside(client):
    hits = client.get("/geo/lookup", params={"lat": 31.1, "lon": 34.1}).json()["hits"]
    assert [h["properties"]["n"] for h in hits] == [1]
    assert client.get("/geo/lookup", params={"lat": 0, "lon": 0}).json()["hits"] == []
    assert client.get("/geo/lookup", params={"lat": 99, "lon": 0}).status_code == 422


def test_names_fold_and_match(client):
    got = client.get("/geo/names", params={"q": "תל אביב יפו"}).json()["matches"]
    assert [m["id"] for m in got] == ["0"]
    assert client.get("/geo/names", params={"q": "אין כזה"}).json()["matches"] == []


def test_layer_refuses_a_caller_with_a_different_file(client, tmp_path):
    from shared.geostore import source_digest

    now = source_digest([tmp_path / "towns.geojson"])
    ok = client.get("/geo/layer", params={"name": "towns", "sha256": now})
    old = client.get("/geo/layer", params={"name": "towns", "sha256": "0" * 64})
    assert (ok.status_code, old.status_code) == (200, 409)
