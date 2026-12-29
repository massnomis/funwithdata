"""The towns adapter: file by default, shadow compares, core validates.

Core answers are faked at the client seam (towns()/geojson() returning
payload dicts); no network, no token. The shapes mirror core's real
answers: /v1/towns {towns, count, total, truncated, data, meta} and
/v1/osm/geojson/cities {type, truncated, features, data, meta}.
"""

from __future__ import annotations

import copy

import pytest

from shared import towns as T


def square(x=34.0, y=31.0):
    return {
        "type": "Polygon",
        "coordinates": [[[x, y], [x + 0.1, y], [x + 0.1, y + 0.1], [x, y + 0.1], [x, y]]],
    }


def town(osm_id, name_he, name_en="Town", lat=31.05, lon=34.05):
    return {
        "osm_id": osm_id,
        "name": name_he,
        "name_he": name_he,
        "name_en": name_en,
        "centroid": {"lat": lat, "lon": lon},
        "bbox": [lon - 0.05, lat - 0.05, lon + 0.05, lat + 0.05],
    }


def towns_payload(rows, **over):
    payload = {
        "towns": rows,
        "count": len(rows),
        "total": len(rows),
        "truncated": False,
        "data": rows,
        "meta": {"status": "fresh", "reason": None},
    }
    payload.update(over)
    return payload


def geo_payload(rows, **over):
    features = [
        {
            "type": "Feature",
            "id": osm_id,
            "geometry": square(34.0 + osm_id / 1000, 31.0),
            "properties": {"name": he, "name_he": he, "name_en": en},
        }
        for osm_id, he, en in rows
    ]
    payload = {
        "type": "FeatureCollection",
        "truncated": False,
        "features": features,
        "data": features,
        "meta": {"status": "fresh", "reason": None},
    }
    payload.update(over)
    return payload


def file_feature(area_id, name_he="חיפה", full_he=None, name_en="Haifa", regional=False):
    return {
        "type": "Feature",
        "properties": {
            "area_id": area_id,
            "name_he": name_he,
            "full_he": full_he or name_he,
            "name_en": name_en,
            "regional": regional,
            "lat": 32.8,
            "lon": 35.0,
        },
        "geometry": square(34.9, 32.7),
    }


def file_doc(*features):
    return {"type": "FeatureCollection", "features": list(features)}


class FakeClient:
    def __init__(self, towns=None, geo=None, error=None):
        self._towns, self._geo, self._error = towns, geo, error
        self.calls = []

    def towns(self, limit=None):
        self.calls.append(("towns", limit))
        if self._error:
            raise self._error
        return copy.deepcopy(self._towns)

    def geojson(self, layer):
        self.calls.append(("geojson", layer))
        if self._error:
            raise self._error
        return copy.deepcopy(self._geo)


def adapter(client, mode="core", clock=None):
    return T.TownsAdapter(
        client,
        environ={"ZIONDATA_TOWNS_SOURCE": mode},
        clock=clock or (lambda: 1000.0),
    )


# 20 referenced areas, so one missing is 95% coverage (the Shomron case).
IDS = [f"r{i}" for i in range(1, 21)]
FILE = file_doc(*[file_feature(a) for a in IDS])


def core_rows(ids=IDS, skip=()):
    rows = [(int(a[1:]), f"עיר {a[1:]}", f"Town {a[1:]}") for a in ids if a not in skip]
    return (
        towns_payload([town(i, he, en) for i, he, en in rows]),
        geo_payload(rows),
    )


def test_file_mode_never_calls_core():
    client = FakeClient(error=AssertionError("core must not be called"))
    doc, source = adapter(client, "file").areas(lambda: FILE, IDS)
    assert doc is FILE and source == "file" and client.calls == []


def test_unknown_mode_serves_the_file():
    client = FakeClient(error=AssertionError("core must not be called"))
    doc, source = adapter(client, "banana").areas(lambda: FILE, IDS)
    assert doc is FILE and source == "file"


def test_no_referenced_ids_serves_the_file_even_in_core_mode():
    client = FakeClient(error=AssertionError("core must not be called"))
    doc, source = adapter(client).areas(lambda: FILE, set())
    assert doc is FILE and source == "file"


def test_core_mode_transforms_names_regional_and_centroid():
    rows = [
        town(1, "מועצה אזורית גולן", "Golan Regional Council", 33.01056, 35.74953),
        town(2, "חיפה", "Haifa", 32.79404, 34.98957),
        town(3, "עיריית עכו", "Akko"),
        town(99, "עזה", "Gaza"),  # in core, not referenced: filtered out
    ]
    geo = geo_payload([(t["osm_id"], t["name_he"], t["name_en"]) for t in rows])
    doc, report = T.transform_areas(towns_payload(rows), geo, {"r1", "r2", "r3"}, file_doc())
    props = {f["properties"]["area_id"]: f["properties"] for f in doc["features"]}
    assert set(props) == {"r1", "r2", "r3"}
    assert props["r1"] == {
        "area_id": "r1",
        "name_he": "גולן",
        "full_he": "מועצה אזורית גולן",
        "name_en": "Golan Regional Council",
        "regional": True,
        "lat": 33.01056,
        "lon": 35.74953,
        "bbox": [35.69953, 32.96056, 35.79953, 33.06056],
    }
    assert props["r2"]["regional"] is False and props["r2"]["name_he"] == "חיפה"
    assert props["r3"]["name_he"] == "עכו" and props["r3"]["regional"] is False
    assert report["extra_in_core"] == ["r99"] and report["filled_from_file"] == []


def test_core_mode_fills_one_missing_referenced_area_from_the_file():
    towns_p, geo_p = core_rows(skip={"r7"})
    client = FakeClient(towns_p, geo_p)
    doc, source = adapter(client).areas(lambda: copy.deepcopy(FILE), IDS)
    assert source == "core+file-fill"
    assert [f["properties"]["area_id"] for f in doc["features"]] == IDS  # file order
    filled = doc["features"][6]
    assert filled == FILE["features"][6]  # the file feature, untouched


def test_core_covering_too_little_is_rejected_for_the_file():
    towns_p, geo_p = core_rows(skip={"r7", "r8", "r9"})  # 85% coverage
    client = FakeClient(towns_p, geo_p)
    doc, source = adapter(client).areas(lambda: FILE, IDS)
    assert doc is FILE and source == "file"


def test_missing_area_the_file_cannot_fill_is_rejected():
    towns_p, geo_p = core_rows(skip={"r7"})
    thin_file = file_doc(*[file_feature(a) for a in IDS if a != "r7"])
    client = FakeClient(towns_p, geo_p)
    doc, source = adapter(client).areas(lambda: thin_file, IDS)
    assert doc is thin_file and source == "file"


@pytest.mark.parametrize(
    "mutate",
    [
        lambda t, g: t.update(towns=[], count=0, total=0),
        lambda t, g: t.update(truncated=True),
        lambda t, g: t.update(count=1, total=278),
        lambda t, g: g.update(features=[]),
        lambda t, g: g.update(truncated=True),
        lambda t, g: t["meta"].update(status="failed"),
        lambda t, g: g["meta"].update(status="partial"),
        lambda t, g: t["towns"].append(dict(t["towns"][0])),  # duplicate id
        lambda t, g: g["features"].append(dict(g["features"][0])),
        lambda t, g: t["towns"][0].update(osm_id="1"),
        lambda t, g: t["towns"][0].update(osm_id=True),
    ],
)
def test_unusable_core_answers_fall_back_to_the_file(mutate):
    towns_p, geo_p = core_rows()
    mutate(towns_p, geo_p)
    client = FakeClient(towns_p, geo_p)
    doc, source = adapter(client).areas(lambda: FILE, IDS)
    assert doc is FILE and source == "file"


def test_invalid_feature_is_filled_not_served():
    towns_p, geo_p = core_rows()
    geo_p["features"][0]["geometry"] = {"type": "Point", "coordinates": [34.0, 31.0]}
    doc, report = T.transform_areas(towns_p, geo_p, IDS, FILE)
    assert report["filled_from_file"] == ["r1"] and report["from_core"] == 19
    assert doc["features"][0] == FILE["features"][0]


def test_core_down_serves_the_file_and_throttles_retries():
    now = [1000.0]
    client = FakeClient(error=ConnectionError("core down"))
    ad = adapter(client, clock=lambda: now[0])
    assert ad.areas(lambda: FILE, IDS)[1] == "file"
    assert ad.areas(lambda: FILE, IDS)[1] == "file"
    assert len(client.calls) == 1  # second call did not wait on core again
    now[0] += 61
    assert ad.areas(lambda: FILE, IDS)[1] == "file"
    assert len(client.calls) == 2


def test_last_good_core_document_survives_a_later_outage():
    now = [1000.0]
    towns_p, geo_p = core_rows()
    client = FakeClient(towns_p, geo_p)
    ad = T.TownsAdapter(
        client,
        environ={"ZIONDATA_TOWNS_SOURCE": "core", "ZIONDATA_TOWNS_TTL_S": "10"},
        clock=lambda: now[0],
    )
    doc, source = ad.areas(lambda: FILE, IDS)
    assert source == "core" and len(doc["features"]) == 20
    # Within the TTL the cached document is served without a core call,
    # and mutating the returned copy does not poison the cache.
    doc["features"].clear()
    again, source = ad.areas(lambda: pytest.fail("fallback must not load"), IDS)
    assert source == "core" and len(again["features"]) == 20
    assert len(client.calls) == 2
    # Past the TTL, core down: the last good document, named as such.
    now[0] += 11
    client._error = ConnectionError("core down")
    doc, source = ad.areas(lambda: FILE, IDS)
    assert source == "last-good" and len(doc["features"]) == 20


def test_core_mode_without_a_file_still_serves_a_complete_core():
    towns_p, geo_p = core_rows()
    client = FakeClient(towns_p, geo_p)

    def no_file():
        raise OSError("areas.geojson missing")

    doc, source = adapter(client).areas(no_file, IDS)
    assert source == "core" and len(doc["features"]) == 20


def test_shadow_serves_the_file_and_compares_once_per_ttl():
    towns_p, geo_p = core_rows(skip={"r7"})
    client = FakeClient(towns_p, geo_p)
    ad = adapter(client, "shadow")
    doc, source = ad.areas(lambda: FILE, IDS)
    assert doc is FILE and source == "shadow-file"
    assert len(client.calls) == 2
    ad.areas(lambda: FILE, IDS)
    assert len(client.calls) == 2  # throttled


def test_shadow_core_failure_still_serves_the_file():
    client = FakeClient(error=ConnectionError("core down"))
    doc, source = adapter(client, "shadow").areas(lambda: FILE, IDS)
    assert doc is FILE and source == "shadow-file"


def test_compare_areas_reports_missing_extra_and_name_diffs():
    towns_p, geo_p = core_rows(skip={"r7"})
    towns_p["towns"].append(town(99, "עזה", "Gaza"))
    geo_p["features"].append({"type": "Feature", "id": 99, "geometry": square(), "properties": {}})
    summary = T.compare_areas(FILE, IDS, towns_p, geo_p)
    assert summary["missing_from_core"] == ["r7"]
    assert summary["extra_in_core"] == ["r99"]
    assert summary["file_features"] == 20 and summary["core_towns"] == 20
    # File names are all Haifa; core names differ, and that is reported.
    assert len(summary["name_diffs"]["name_he"]) == 19
    assert summary["centroid_km"]["max"] is not None
    assert summary["vertices"]["core_filtered"] > 0


def _locality(key, name, name_he):
    return {
        "type": "Feature",
        "geometry": square(),
        "properties": {"key": key, "name": name, "name_he": name_he},
    }


def test_mapping_shadow_matches_by_name_and_never_serves_core():
    collection = {
        "type": "FeatureCollection",
        "features": [
            _locality("cbs-4000", "Haifa", "חיפה"),
            _locality("cbs-1", "Rafat", "רפאת"),
            _locality("cbs-2", "Rafat", "רפאת"),
        ],
    }
    rows = [town(2, "חיפה", "Haifa"), town(5, "רפאת", "Rafat"), town(9, "עזה", "Gaza")]
    client = FakeClient(towns_payload(rows), geo_payload([]))
    for mode in ("shadow", "core"):
        summary = adapter(client, mode).mapping_shadow(collection)
        assert summary["matched"] == 1
        assert len(summary["ambiguous"]) == 1
        assert [u["osm_id"] for u in summary["unmatched"]] == [9]
    # File mode: no core call at all.
    client.calls.clear()
    assert adapter(client, "file").mapping_shadow(collection) is None
    assert client.calls == []


def test_mapping_shadow_failure_is_swallowed():
    client = FakeClient(error=ConnectionError("core down"))
    collection = {"type": "FeatureCollection", "features": []}
    assert adapter(client, "shadow").mapping_shadow(collection) is None


def test_required_ids_from_town_areas(tmp_path):
    path = tmp_path / "town_areas.json"
    path.write_text('{"חיפה": "r2", "עכו": "r3", "nowhere": ""}', encoding="utf-8")
    assert T.required_ids_from_town_areas(path) == {"r2", "r3"}
    assert T.required_ids_from_town_areas(tmp_path / "absent.json") == set()
    path.write_text("not json", encoding="utf-8")
    assert T.required_ids_from_town_areas(path) == set()


def test_provenance_records_core_meta_oldest_and_worst():
    rows = [town(i, f"עיר{i}") for i in range(1, 21)]
    towns = towns_payload(
        rows,
        meta={"status": "fresh", "source_time": "2026-12-28T00:00:00+02:00"},
    )
    geo = geo_payload(
        [(i, f"עיר{i}", "Town") for i in range(1, 21)],
        meta={"status": "late", "source_time": "2026-12-21T00:00:00+02:00"},
    )
    ad = adapter(FakeClient(towns, geo))
    assert ad.provenance() == {
        "source": None, "as_of": None, "status": None, "version": None
    }
    _doc, source = ad.areas(lambda: copy.deepcopy(FILE), IDS)
    assert source == "core"
    # Only as new/fresh as the oldest, least fresh input.
    assert ad.provenance() == {
        "source": "core",
        "as_of": "2026-12-21T00:00:00+02:00",
        "status": "late",
        "version": None,
    }


def test_provenance_file_and_last_good_are_named_honestly():
    ad = adapter(FakeClient(error=ConnectionError("core down")), mode="file")
    ad.areas(lambda: copy.deepcopy(FILE), IDS)
    assert ad.provenance() == {
        "source": "file", "as_of": None, "status": None, "version": None
    }

    rows = [town(i, f"עיר{i}") for i in range(1, 21)]
    meta = {"status": "fresh", "source_time": "2026-12-21T00:00:00+02:00"}
    client = FakeClient(
        towns_payload(rows, meta=meta),
        geo_payload([(i, f"עיר{i}", "Town") for i in range(1, 21)], meta=meta),
    )
    clock = [1000.0]
    ad = adapter(client, clock=lambda: clock[0])
    ad.areas(lambda: copy.deepcopy(FILE), IDS)
    assert ad.provenance()["status"] == "fresh"
    # Core dies after the cache expires: last-good, and never fresh again.
    client._error = ConnectionError("core down")
    clock[0] += 7200.0
    _doc, source = ad.areas(lambda: copy.deepcopy(FILE), IDS)
    assert source == "last-good"
    assert ad.provenance() == {
        "source": "last-good",
        "as_of": "2026-12-21T00:00:00+02:00",
        "status": "stale",
        "version": None,
    }


def test_provenance_version_from_meta_and_differing_versions_named():
    rows = [town(i, f"עיר{i}") for i in range(1, 21)]
    towns = towns_payload(
        rows,
        meta={"status": "fresh", "source_time": "2026-12-28", "version": "t3"},
    )
    geo = geo_payload(
        [(i, f"עיר{i}", "Town") for i in range(1, 21)],
        meta={"status": "fresh", "source_time": "2026-12-28", "version": "g9"},
    )
    ad = adapter(FakeClient(towns, geo))
    ad.areas(lambda: copy.deepcopy(FILE), IDS)
    # Differing input versions are named as differing, never merged away.
    assert ad.provenance()["version"] == "t3 + g9"
