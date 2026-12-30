"""B5 buses adapter: contract shaping, stale/empty rejection, shadow log."""

from datetime import UTC, datetime, timedelta
from types import SimpleNamespace

import pytest

from shared import buses

NOW = datetime(2026, 12, 28, 9, 0, tzinfo=UTC)


@pytest.fixture(autouse=True)
def _reset():
    buses._reset_state()
    yield
    buses._reset_state()


def _row(age_s=60, vehicle="v1", lat=32.08, lon=34.78, line_ref=123, speed=21):
    return {
        "vehicle_id": vehicle,
        "lat": lat,
        "lon": lon,
        "recorded_at": (NOW - timedelta(seconds=age_s)).isoformat(),
        "line_ref": line_ref,
        "operator_ref": 3,
        "speed": speed,
    }


def _payload(rows, status="fresh", source_age_s=30, truncated=False):
    return {
        "data": rows,
        "meta": {
            "status": status,
            "source": "stride-siri",
            "source_time": (NOW - timedelta(seconds=source_age_s)).isoformat(),
            "fetched_at": NOW.isoformat(),
            "published_at": NOW.isoformat(),
            "reason": None if status == "fresh" else "collector behind",
            "coverage": {
                "median_age_s": 90,
                "newest_age_s": 30,
                "active_5m": len(rows),
                "truncated": truncated,
            },
        },
    }


class FakeClient:
    def __init__(self, payload=None, exc=None, from_cache=False):
        self.payload = payload
        self.exc = exc
        self.from_cache = from_cache
        self.calls = []

    def get(self, path, params=None, **kwargs):
        self.calls.append((path, params, kwargs))
        if self.exc is not None:
            raise self.exc
        payload = self.payload(params) if callable(self.payload) else self.payload
        return SimpleNamespace(
            payload=payload,
            meta=payload.get("meta", {}),
            data=payload.get("data"),
            from_cache=self.from_cache,
        )


def test_source_mode_defaults_to_stride_and_rejects_unknown():
    assert buses.source_mode({}) == "stride"
    assert buses.source_mode({"ZIONDATA_BUSES_SOURCE": " CORE "}) == "core"
    assert buses.source_mode({"ZIONDATA_BUSES_SOURCE": "shadow"}) == "shadow"
    assert buses.source_mode({"ZIONDATA_BUSES_SOURCE": "banana"}) == "stride"


def test_core_rows_are_shaped_for_sanitize_siri():
    client = FakeClient(_payload([_row(60, "v1"), _row(180, "v2")], truncated=True))
    out = buses.fetch_positions(10, (32.0, 32.2, 34.7, 34.9), client=client, now=NOW, environ={})
    path, params, kwargs = client.calls[0]
    assert path == "/v1/buses/positions"
    # Core contract: four separate box params, all four, no bbox= string.
    assert params == {
        "lookback_min": 10,
        "min_lat": 32.0,
        "max_lat": 32.2,
        "min_lon": 34.7,
        "max_lon": 34.9,
    }
    assert "bbox" not in params
    assert kwargs["use_cache"] is False  # cached positions never serve
    assert out.truncated is True
    assert out.vehicle_count == 2
    assert out.median_age_s == 120  # median of latest-per-vehicle ages
    assert out.newest_age_s == 60
    record = out.records[0]
    assert record["siri_ride__vehicle_ref"] == "v1"
    assert record["siri_route__line_ref"] == 123
    assert record["siri_route__operator_ref"] == 3
    assert record["velocity"] == 21
    assert record["recorded_at_time"] == (NOW - timedelta(seconds=60)).isoformat()


def test_line_refs_are_one_request_each_and_merged():
    def payload(params):
        return _payload([_row(60, f"v{params['line_ref']}", line_ref=params["line_ref"])])

    client = FakeClient(payload)
    out = buses.fetch_positions(10, None, (123, 456), client=client, now=NOW, environ={})
    # line_ref is singular per request; no box -> none of the four
    # min_lat/max_lat/min_lon/max_lon params (and never a bbox= string).
    assert [c[1] for c in client.calls] == [
        {"lookback_min": 10, "line_ref": 123},
        {"lookback_min": 10, "line_ref": 456},
    ]
    assert {r["siri_route__line_ref"] for r in out.records} == {123, 456}


@pytest.mark.parametrize("status", ["stale", "failed", "partial"])
def test_stale_failed_partial_meta_is_rejected(status):
    client = FakeClient(_payload([_row()], status=status))
    with pytest.raises(buses.BusesValidationError):
        buses.fetch_positions(10, client=client, now=NOW, environ={})


def test_partial_truncated_is_rejected_with_status_and_truncated():
    # Core marks a capped answer partial + coverage.truncated; the app
    # rejects it (Stride fallback) but the error must carry both facts
    # so the shadow log can show them.
    client = FakeClient(_payload([_row()], status="partial", truncated=True))
    with pytest.raises(buses.BusesValidationError, match="partial") as caught:
        buses.fetch_positions(10, client=client, now=NOW, environ={})
    assert caught.value.status == "partial"
    assert caught.value.truncated is True


def test_truncated_read_from_top_level_coverage():
    payload = _payload([_row()])
    payload["coverage"] = payload["meta"].pop("coverage")
    payload["coverage"]["truncated"] = True
    out = buses.fetch_positions(10, client=FakeClient(payload), now=NOW, environ={})
    assert out.truncated is True


def test_late_meta_serves_with_honest_recorded_ages():
    client = FakeClient(_payload([_row(420)], status="late", source_age_s=400))
    out = buses.fetch_positions(10, client=client, now=NOW, environ={})
    assert out.newest_age_s == 420  # aged from recorded_at, not fetched_at


def test_source_time_behind_the_window_is_rejected():
    client = FakeClient(_payload([_row(60)], status="late", source_age_s=20 * 60))
    with pytest.raises(buses.BusesValidationError, match="behind"):
        buses.fetch_positions(10, client=client, now=NOW, environ={})


def test_empty_and_cached_answers_are_rejected():
    with pytest.raises(buses.BusesValidationError, match="empty"):
        buses.fetch_positions(10, client=FakeClient(_payload([])), now=NOW, environ={})
    buses._reset_state()
    cached = FakeClient(_payload([_row()]), from_cache=True)
    with pytest.raises(buses.BusesValidationError, match="cache"):
        buses.fetch_positions(10, client=cached, now=NOW, environ={})


def test_rows_outside_window_box_or_line_are_dropped():
    rows = [
        _row(60, "ok"),
        _row(30 * 60, "old"),  # outside the 10-minute window
        _row(60, "far", lat=31.0, lon=35.0),  # outside the box
        _row(-600, "future"),  # stamped ahead of the clock
        {"vehicle_id": "junk", "lat": "x", "lon": None, "recorded_at": "nope"},
    ]
    client = FakeClient(_payload(rows))
    out = buses.fetch_positions(10, (32.0, 32.2, 34.7, 34.9), client=client, now=NOW, environ={})
    assert [r["siri_ride__vehicle_ref"] for r in out.records] == ["ok"]


def test_failure_backoff_skips_core_until_it_recovers():
    client = FakeClient(exc=ConnectionError("core down"))
    with pytest.raises(ConnectionError):
        buses.fetch_positions(10, client=client, now=NOW, environ={})
    with pytest.raises(buses.BusesValidationError, match="backoff"):
        buses.fetch_positions(10, client=client, now=NOW, environ={})
    assert len(client.calls) == 1  # one timeout, not one per refresh
    # Shadow probes force past the backoff on their own cadence.
    with pytest.raises(ConnectionError):
        buses.fetch_positions(10, client=client, now=NOW, environ={}, force=True)


def test_shadow_compare_logs_counts_and_median_age_diff(caplog):
    client = FakeClient(_payload([_row(60, "v1"), _row(180, "v2")]))
    with caplog.at_level("INFO", logger="shared.buses"):
        buses.shadow_compare(
            10,
            (32.0, 32.2, 34.7, 34.9),
            stride_count=3,
            stride_vehicles=3,
            stride_median_age_s=90,
            client=client,
            now=NOW,
            environ={"ZIONDATA_BUSES_SHADOW_INTERVAL_S": "0"},
        )
    assert "stride rows=3 vehicles=3 median_age_s=90" in caplog.text
    assert "core rows=2 vehicles=2 median_age_s=120" in caplog.text
    assert "diff rows=-1 vehicles=-1 median_age_s=+30" in caplog.text


def test_shadow_compare_shows_partial_truncated(caplog):
    # A capped core answer is rejected for serving, but shadow must
    # log status=partial truncated=True, not a bare "unavailable".
    client = FakeClient(_payload([_row()], status="partial", truncated=True))
    with caplog.at_level("INFO", logger="shared.buses"):
        buses.shadow_compare(
            10,
            (32.0, 32.2, 34.7, 34.9),
            stride_count=5,
            stride_vehicles=5,
            stride_median_age_s=90,
            client=client,
            now=NOW,
            environ={"ZIONDATA_BUSES_SHADOW_INTERVAL_S": "0"},
        )
    assert "status=partial" in caplog.text
    assert "truncated=True" in caplog.text
    assert "stride served" in caplog.text
    # The shadow probe itself used the four-param box, no bbox= string.
    _path, params, _kwargs = client.calls[0]
    assert params == {
        "lookback_min": 10,
        "min_lat": 32.0,
        "max_lat": 32.2,
        "min_lon": 34.7,
        "max_lon": 34.9,
    }


def test_shadow_compare_is_throttled_and_never_raises(caplog):
    client = FakeClient(exc=ConnectionError("core down"))
    for _ in range(3):
        buses.shadow_compare(
            10,
            stride_count=1,
            stride_vehicles=1,
            stride_median_age_s=60,
            client=client,
            now=NOW,
            environ={},  # default 60s interval
        )
    assert len(client.calls) == 1


def test_core_eta_inputs_pass_through():
    row = _row(60, "v1")
    row["distance_from_journey_start_m"] = 4321.5
    row["scheduled_start_time"] = "2026-12-28T08:30:00+00:00"
    record = buses._stride_record(row)
    assert record["distance_from_journey_start"] == 4321.5
    assert record["siri_ride__scheduled_start_time"] == "2026-12-28T08:30:00+00:00"
    bare = buses._stride_record(_row(60, "v2"))
    assert bare["distance_from_journey_start"] is None
    assert bare["siri_ride__scheduled_start_time"] is None


def test_vehicle_fields_pass_through_from_core():
    row = _row(60, "v1")
    row.update(
        vehicle_plate="12-345-67",
        vehicle_year=2021,
        vehicle_country="סין",
        vehicle_flag="🇨🇳",
        vehicle_propulsion="electric",
        vehicle_seats=45,
        vehicle_accessible=True,
        vehicle_urban=False,
    )
    out = buses.fetch_positions(
        10, client=FakeClient(_payload([row])), now=NOW, environ={}
    )
    record = out.records[0]
    assert record["vehicle_plate"] == "12-345-67"
    assert record["vehicle_year"] == 2021
    assert record["vehicle_country"] == "סין"
    assert record["vehicle_flag"] == "🇨🇳"
    assert record["vehicle_propulsion"] == "electric"
    assert record["vehicle_seats"] == 45
    assert record["vehicle_accessible"] is True
    assert record["vehicle_urban"] is False


def test_vehicle_fields_missing_are_null():
    record = buses._stride_record(_row(60, "v1"))
    for field in buses.VEHICLE_FIELDS:
        assert record[field] is None, field


def test_bad_vehicle_fields_become_null_and_bus_is_kept():
    row = _row(60, "v1")
    row.update(
        vehicle_plate={"plate": 1},
        vehicle_year="banana",
        vehicle_country=12,
        vehicle_flag="",
        vehicle_propulsion="   ",
        vehicle_seats=0,
        vehicle_accessible="yes",
        vehicle_urban=1,
    )
    out = buses.fetch_positions(
        10, client=FakeClient(_payload([row])), now=NOW, environ={}
    )
    assert len(out.records) == 1
    for field in buses.VEHICLE_FIELDS:
        assert out.records[0][field] is None, field


def test_vehicle_propulsion_raw_and_case_normalised():
    assert buses.vehicle_fields({"vehicle_propulsion": " Electric "})[
        "vehicle_propulsion"
    ] == "electric"
    assert buses.vehicle_fields({"vehicle_propulsion": "DIESEL"})[
        "vehicle_propulsion"
    ] == "diesel"
    assert buses.vehicle_fields({"vehicle_propulsion": "hybrid"})[
        "vehicle_propulsion"
    ] == "hybrid"
    assert buses.vehicle_fields({"vehicle_year": "2020"})["vehicle_year"] == 2020
    assert buses.vehicle_fields({"vehicle_year": 1800})["vehicle_year"] is None
