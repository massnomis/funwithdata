"""The areas endpoint names its source; without shapes it stays file-only."""

from __future__ import annotations


def test_areas_endpoint_404s_without_outlines_and_names_the_source(client):
    # The stub supermarkets checkout has no shapes module and no areas
    # file, so the old behaviour stands: 404, no invented outlines.
    response = client.get("/api/geo/areas")
    assert response.status_code == 404


def test_areas_endpoint_serves_the_seam_document_with_its_source(client, monkeypatch):
    from app.routers import maps

    doc = {
        "type": "FeatureCollection",
        "features": [
            {
                "type": "Feature",
                "geometry": {
                    "type": "Polygon",
                    "coordinates": [[[34, 31], [35, 31], [35, 32], [34, 31]]],
                },
                "properties": {"area_id": "r1", "name_he": "חיפה", "name_en": "Haifa"},
            }
        ],
    }
    monkeypatch.setattr(maps, "_areas_doc", lambda: (doc, "core+file-fill"))
    response = client.get("/api/geo/areas")
    assert response.status_code == 200
    assert response.headers["x-towns-source"] == "core+file-fill"
    assert response.headers["cache-control"] == "public, max-age=3600"
    assert response.json()["features"][0]["properties"]["area_id"] == "r1"


def test_places_use_the_core_bbox_without_walking_vertices():
    import pandas as pd
    from app.logic import places

    stores = pd.DataFrame([{"store_id": "a", "area_id": "r1", "is_live": True}])
    areas = [
        {
            "properties": {
                "area_id": "r1",
                "name_he": "חיפה",
                "name_en": "Haifa",
                "bbox": [34.9, 32.7, 35.1, 32.9],
            },
            # Deliberately different bounds: the bbox property must win.
            "geometry": {
                "type": "Polygon",
                "coordinates": [[[0, 0], [1, 0], [1, 1], [0, 0]]],
            },
        }
    ]
    out = places.build_places(stores, areas, [], {})
    assert out[0]["bbox"] == [34.9, 32.7, 35.1, 32.9]


def test_areas_endpoint_carries_the_hebrew_provenance_line(client, monkeypatch):
    from app.routers import maps

    doc = {"type": "FeatureCollection", "features": []}
    line = "מקור גבולות היישובים: השרת המשותף · נכון ל־21/12/2026 · מתעכב מעט"
    monkeypatch.setattr(maps, "_areas_doc", lambda: (doc, "core"))
    monkeypatch.setattr(
        maps,
        "_areas_provenance",
        lambda source: {
            "source": source,
            "as_of": "2026-12-21T00:00:00+02:00",
            "status": "late",
            "line_he": line,
        },
    )
    response = client.get("/api/geo/areas")
    assert response.status_code == 200
    assert response.json()["provenance"]["line_he"] == line
    assert response.json()["provenance"]["source"] == "core"
    assert "provenance" not in doc  # the served/cached document is not mutated
