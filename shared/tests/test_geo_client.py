import json
import socket
import sqlite3
from pathlib import Path

import pytest

from shared import build_geo_store as build
from shared import geo_client


@pytest.fixture()
def store_file(tmp_path):
    src = tmp_path / "towns.geojson"
    doc = {
        "type": "FeatureCollection",
        "features": [
            {
                "type": "Feature",
                "properties": {"name_he": "חיפה", "n": 7},
                "geometry": {"type": "Point", "coordinates": [35.0, 32.8]},
            }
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
    build._insert_layer(db, build.Layer("towns", lambda: [src], name_fields=("name_he",)), [src])
    db.commit()
    db.close()
    return out


@pytest.fixture()
def no_server(monkeypatch):
    """A server URL nothing listens on, so the client must fall through."""
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    monkeypatch.setattr(geo_client, "SERVER_URL", f"http://127.0.0.1:{port}")
    monkeypatch.setattr(geo_client, "_server_down_until", 0.0)


def test_server_down_uses_sqlite(no_server, store_file, monkeypatch):
    monkeypatch.setattr(geo_client, "STORE_PATH", store_file)
    doc = geo_client.layer("towns", fallback=lambda: pytest.fail("file must not be read"))
    assert doc["features"][0]["properties"]["n"] == 7
    assert geo_client.served_by("towns") == "sqlite"
    assert geo_client._server_down_until > 0  # the dead server is skipped for a while


def test_no_server_no_store_uses_the_site_file(no_server, tmp_path, monkeypatch):
    monkeypatch.setattr(geo_client, "STORE_PATH", tmp_path / "absent.sqlite")
    sentinel = {"type": "FeatureCollection", "features": []}
    assert geo_client.layer("towns", fallback=lambda: sentinel) is sentinel
    assert geo_client.served_by("towns") == "file"


def test_a_store_built_from_an_older_file_is_not_used(no_server, store_file, monkeypatch):
    monkeypatch.setattr(geo_client, "STORE_PATH", store_file)
    src = store_file.parent / "towns.geojson"
    same = geo_client.layer("towns", fallback=lambda: pytest.fail("same file"), source=src)
    assert same["features"][0]["properties"]["n"] == 7
    src.write_text(src.read_text(encoding="utf-8").replace('"n": 7', '"n": 8'), encoding="utf-8")
    new = geo_client.layer("towns", fallback=lambda: json.loads(src.read_text("utf-8")), source=src)
    assert new["features"][0]["properties"]["n"] == 8
    assert geo_client.served_by("towns") == "file"


def test_no_source_and_no_file_raises(no_server, tmp_path, monkeypatch):
    monkeypatch.setattr(geo_client, "STORE_PATH", tmp_path / "absent.sqlite")
    with pytest.raises(LookupError):
        geo_client.layer("towns")


def test_names_is_empty_when_nothing_answers(no_server, tmp_path, monkeypatch):
    monkeypatch.setattr(geo_client, "STORE_PATH", tmp_path / "absent.sqlite")
    assert geo_client.names("חיפה") == []


def test_store_path_default_is_the_funwithdata_data_folder():
    assert Path(geo_client.STORE_PATH).name == "geo.sqlite"
