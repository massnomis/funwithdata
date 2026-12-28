"""Street geometry: the stdlib GTFS shapes store reader and the
geometry contract every endpoint serves. No network, no numpy: the
store fixture is written as raw .npy bytes, exactly the layout
apps/buses/gtfs_feed.py produces."""

from __future__ import annotations

import json
import struct
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import server  # noqa: E402
import street_shapes  # noqa: E402

# One route, line_ref 101: north up lon 34.780, then east along lat
# 32.090 — an L, so a street slice is visibly not the straight diagonal
# between its end stops. Stops: A(32.080,34.780) B(32.090,34.780)
# C(32.090,34.790).
PATH = [[34.780, 32.080], [34.780, 32.085], [34.780, 32.090],
        [34.785, 32.090], [34.790, 32.090]]
A, B, C = PATH[0], PATH[2], PATH[4]


def write_npy(path: Path, descr: str, shape: tuple, values: list) -> None:
    fmt = {"<i8": "q", "<i4": "i", "<f4": "f"}[descr]
    header = f"{{'descr': '{descr}', 'fortran_order': False, 'shape': {shape!r}, }}"
    # numpy pads the header so the data starts on a 64-byte boundary.
    total = 10 + len(header) + 1
    header += " " * (-total % 64) + "\n"
    path.write_bytes(b"\x93NUMPY\x01\x00" + struct.pack("<H", len(header))
                     + header.encode("latin1")
                     + struct.pack(f"<{len(values)}{fmt}", *values))


def dists(path):
    out, walked = [0.0], 0.0
    for a, b in zip(path, path[1:], strict=False):
        walked += server._metres(a[1], a[0], b[1], b[0])
        out.append(walked)
    return out


@pytest.fixture
def store_dir(tmp_path):
    write_npy(tmp_path / "route_ids.npy", "<i8", (2,), [101, 202])
    write_npy(tmp_path / "route_shape.npy", "<i4", (2,), [0, 1])
    write_npy(tmp_path / "shape_offsets.npy", "<i8", (3,), [0, len(PATH), len(PATH) + 2])
    coords = [v for pt in PATH for v in pt] + [34.700, 32.000, 34.710, 32.000]
    write_npy(tmp_path / "coords.npy", "<f4", (len(coords) // 2, 2), coords)
    write_npy(tmp_path / "dist.npy", "<f4", (len(coords) // 2,),
              dists(PATH) + [0.0, 900.0])
    (tmp_path / "meta.json").write_text(json.dumps(
        {"version": "test-feed", "routes": 2, "shapes": 2, "points": 7}))
    return tmp_path


@pytest.fixture
def store(store_dir):
    loaded = street_shapes.StreetShapes.load(store_dir)
    assert loaded is not None
    return loaded


def test_store_loads_without_numpy_and_keys_by_line_ref(store):
    assert store.routes == 2 and store.version == "test-feed"
    assert store.has(101) and store.has("202") and not store.has(999)
    path = store.path(101)
    assert len(path) == len(PATH)
    assert path[0] == pytest.approx(A, abs=1e-5)
    assert path[-1] == pytest.approx(C, abs=1e-5)
    assert store.path(999) is None
    assert store.length_m(101) == pytest.approx(dists(PATH)[-1], rel=0.01)


def test_between_slices_along_streets_not_the_diagonal(store):
    sliced = store.between(101, (A[1], A[0]), (C[1], C[0]))
    assert sliced is not None
    # The corner B is on the slice; the straight A->C diagonal never
    # goes near it.
    assert any(abs(p[0] - B[0]) < 1e-5 and abs(p[1] - B[1]) < 1e-5 for p in sliced)
    part = store.between(101, (32.085, 34.780), (32.090, 34.785))
    assert part[0] == pytest.approx([34.780, 32.085], abs=1e-5)
    assert part[-1] == pytest.approx([34.785, 32.090], abs=1e-5)


def test_between_refuses_points_off_the_route(store):
    # ~2 km east of the L: not on this route, so no invented geometry.
    assert store.between(101, (32.080, 34.800), (C[1], C[0])) is None
    # Backwards along the route is not a slice either.
    assert store.between(101, (C[1], C[0]), (A[1], A[0])) is None


def test_missing_or_broken_store_is_none_not_geometry(tmp_path):
    assert street_shapes.StreetShapes.load(tmp_path) is None
    (tmp_path / "route_ids.npy").write_bytes(b"not npy")
    assert street_shapes.StreetShapes.load(tmp_path) is None


def test_env_dir_is_found_and_cached(store_dir, monkeypatch):
    monkeypatch.setenv("GTFS_SHAPES_DIR", str(store_dir))
    street_shapes.reset_cache()
    try:
        found = street_shapes.street_shapes()
        assert found is not None and found.routes == 2
        assert street_shapes.street_shapes() is found  # cached
    finally:
        street_shapes.reset_cache()


def stop(stop_id, name, coord):
    return {"id": stop_id, "seq": stop_id, "name": name, "city": "",
            "coordinates": coord}


SHAPE = {"ride_id": 1, "path": [A, B, C],
         "stops": [stop(1, "A", A), stop(2, "B", B), stop(3, "C", C)]}


def test_enrich_shape_street_or_missing_never_stop_to_stop(store):
    enriched = server.enrich_shape(dict(SHAPE), 101, store=store)
    assert enriched["geometry"] == "gtfs_shape"
    assert len(enriched["path"]) >= len(PATH) - 1  # street points, not 3 stops
    assert enriched["stop_path"] == [A, B, C]
    missing = server.enrich_shape(dict(SHAPE), 999, store=store)
    assert missing["geometry"] == "missing" and missing["path"] == []
    assert "no line drawn" in missing["geometry_label"]
    no_store = server.enrich_shape(dict(SHAPE), 101, store=None)
    # store=None means "look on disk"; in the test env there is no
    # store beside the server, so this is missing too — but if a dev
    # machine has one, gtfs_shape is equally honest. Never stop lines.
    assert no_store["geometry"] in ("gtfs_shape", "missing")
    if no_store["geometry"] == "missing":
        assert no_store["path"] == []


def test_leg_geometry_slices_between_stops(store):
    direction = server.leg_geometry(101, A, C, store=store)
    assert direction["geometry"] == "gtfs_shape"
    assert direction["polyline"] and direction["arrows"]
    assert any(abs(p[1] - B[1]) < 1e-4 for p in direction["polyline"])
    missing = server.leg_geometry(999, A, C, store=store)
    assert missing == {"geometry": "missing",
                       "geometry_label": server.GEOMETRY_LABELS["missing"],
                       "polyline": [], "arrows": []}


def test_slice_path_pure_counterpart():
    sliced = server.slice_path(PATH, A, C)
    assert sliced[0] == A and sliced[-1] == C and B in sliced
    assert server.slice_path(PATH, [34.800, 32.080], C) is None


def test_simplify_keeps_corners_and_caps_points():
    import math as _math
    bent = [[34.78 + 0.02 * _math.sin(i / 199 * _math.pi / 2),
             32.08 + 0.02 * (1 - _math.cos(i / 199 * _math.pi / 2))]
            for i in range(200)]  # a quarter-circle arc: corners everywhere
    thinned = server.simplify_path(bent, max_points=40)
    assert 2 < len(thinned) <= 40
    assert thinned[0] == bent[0] and thinned[-1] == bent[-1]
    straight = [[34.78, 32.08 + i * 0.001] for i in range(100)]
    assert server.simplify_path(straight) == [straight[0], straight[-1]]


def test_planner_legs_carry_street_direction(store):
    from datetime import UTC, datetime, timedelta

    now = datetime(2026, 12, 28, 10, 0, tzinfo=UTC)

    def row(stop_id, coord, seq, minute):
        return {"gtfs_ride_id": 7, "gtfs_stop_id": stop_id, "stop_sequence": seq,
                "gtfs_stop__lat": coord[1], "gtfs_stop__lon": coord[0],
                "gtfs_stop__name": f"S{stop_id}",
                "gtfs_ride__gtfs_route_id": 55, "gtfs_route__line_ref": 101,
                "gtfs_route__route_short_name": "5",
                "gtfs_route__agency_name": "Dan", "gtfs_route__operator_ref": 3,
                "departure_time": (now + timedelta(minutes=minute)).isoformat(),
                "arrival_time": (now + timedelta(minutes=minute)).isoformat()}

    trips = server.plan_direct_trips([row(1, A, 1, 10)], [row(3, C, 3, 40)],
                                     now, store=store)
    assert len(trips) == 1
    assert trips[0]["direction"]["geometry"] == "gtfs_shape"
    assert trips[0]["board"]["coordinates"] == A
    assert trips[0]["alight"]["coordinates"] == C
    unknown = [dict(row(1, A, 1, 10), gtfs_route__line_ref=999)]
    missing = server.plan_direct_trips(unknown, [row(3, C, 3, 40)],
                                       now, store=store)
    assert missing[0]["direction"]["geometry"] == "missing"
    assert missing[0]["direction"]["polyline"] == []


def test_status_reports_store_coverage(store, monkeypatch):
    monkeypatch.setattr(server, "street_store", lambda: store)
    status = server._street_store_status()
    assert status == {"available": True, "routes": 2,
                      "version": "test-feed", "geometry": "gtfs_shape"}
    monkeypatch.setattr(server, "street_store", lambda: None)
    assert server._street_store_status()["available"] is False


def test_page_labels_street_and_missing_geometry():
    page = (Path(server.__file__).parent / "public" / "index.html").read_text(
        encoding="utf-8")
    assert "stop_to_stop" not in page and "straight_segment_estimate" not in page
    for needle in ("gtfs_shape", "race_geometry_street", "race_geometry_missing",
                   "route_geometry_missing", "showTripRoute"):
        assert needle in page, needle
    assert page.count("race_geometry_street:") == 3  # en, he, ar
    assert page.count("route_geometry_missing:") == 3
