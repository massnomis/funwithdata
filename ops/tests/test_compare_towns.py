"""ops/compare_towns.py against a fake core client; no network, no token."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
spec = importlib.util.spec_from_file_location("compare_towns", ROOT / "ops" / "compare_towns.py")
compare_towns = importlib.util.module_from_spec(spec)
spec.loader.exec_module(compare_towns)


def square():
    return {
        "type": "Polygon",
        "coordinates": [[[34.0, 31.0], [34.1, 31.0], [34.1, 31.1], [34.0, 31.1], [34.0, 31.0]]],
    }


class FakeClient:
    def __init__(self, skip=()):
        self.skip = skip

    def towns(self, limit=None):
        rows = [
            {
                "osm_id": i,
                "name": f"עיר {i}",
                "name_he": f"עיר {i}",
                "name_en": f"Town {i}",
                "centroid": {"lat": 31.05, "lon": 34.05},
                "bbox": [34.0, 31.0, 34.1, 31.1],
            }
            for i in range(1, 21)
            if i not in self.skip
        ]
        return {
            "towns": rows,
            "count": len(rows),
            "total": len(rows),
            "truncated": False,
            "meta": {"status": "fresh"},
        }

    def geojson(self, layer):
        features = [
            {"type": "Feature", "id": i, "geometry": square(), "properties": {}}
            for i in range(1, 21)
            if i not in self.skip
        ]
        return {
            "type": "FeatureCollection",
            "truncated": False,
            "features": features,
            "meta": {"status": "fresh"},
        }


def _files(tmp_path):
    areas = tmp_path / "areas.geojson"
    areas.write_text(
        json.dumps(
            {
                "type": "FeatureCollection",
                "features": [
                    {
                        "type": "Feature",
                        "geometry": square(),
                        "properties": {
                            "area_id": f"r{i}",
                            "name_he": f"עיר {i}",
                            "full_he": f"עיר {i}",
                            "name_en": f"Town {i}",
                            "regional": False,
                            "lat": 31.05,
                            "lon": 34.05,
                        },
                    }
                    for i in range(1, 21)
                ],
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    town_areas = tmp_path / "town_areas.json"
    town_areas.write_text(json.dumps({f"town{i}": f"r{i}" for i in range(1, 21)}), encoding="utf-8")
    return areas, town_areas


def test_compare_reports_a_clean_core(tmp_path):
    areas, town_areas = _files(tmp_path)
    summary = compare_towns.compare(FakeClient(), areas, town_areas, None)
    assert summary["missing_from_core"] == []
    assert summary["served"]["from_core"] == 20
    assert summary["bytes"]["core_served"][0] > 0


def test_compare_names_the_missing_area(tmp_path):
    areas, town_areas = _files(tmp_path)
    summary = compare_towns.compare(FakeClient(skip={7}), areas, town_areas, None)
    assert summary["missing_from_core"] == ["r7"]
    assert summary["served"]["filled_from_file"] == ["r7"]


def test_env_file_reads_only_the_core_keys(tmp_path):
    env = tmp_path / "core.env"
    env.write_text(
        "ZION_API_TOKEN=sekrit\nDATABASE_URL=postgres://nope\nZIONDATA_CORE_URL=http://x:1\n",
        encoding="utf-8",
    )
    found = compare_towns.read_env_file(env)
    assert found == {"ZION_API_TOKEN": "sekrit", "ZIONDATA_CORE_URL": "http://x:1"}
