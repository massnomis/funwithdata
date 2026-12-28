"""B6 aircraft adapter: contract shaping, stale/partial rejection, shadow log."""

import logging
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace

import pytest

from shared import aircraft

NOW = datetime(2026, 12, 28, 9, 40, tzinfo=UTC)


@pytest.fixture(autouse=True)
def _reset():
    aircraft._reset_state()
    yield
    aircraft._reset_state()


def _row(hex_id="abc123", lat=31.9, lon=34.9, **kw):
    row = {
        "hex": hex_id,
        "flight": "ELY1",
        "reg": "4X-AAA",
        "type": "B738",
        "lat": lat,
        "lon": lon,
        "alt_ft": 10000,
        "on_ground": False,
        "gs_kt": 250.0,
        "track_deg": 90.0,
        "baro_rate_fpm": -500.0,
        "squawk": "1234",
        "seen_pos_s": 1.5,
        "emergency": False,
        "israeli": True,
        "israeli_airline": True,
    }
    row.update(kw)
    return row


def _payload(
    rows, status="fresh", source_age_s=60, truncated=False, centre=(31.5, 34.9), radius=250
):
    return {
        "data": rows,
        "meta": {
            "status": status,
            "source": "adsb.lol (community ADS-B feed)",
            "source_time": (NOW - timedelta(seconds=source_age_s)).isoformat(),
            "fetched_at": NOW.isoformat(),
            "published_at": NOW.isoformat(),
            "reason": None if status == "fresh" else "collector behind",
            "coverage": {
                "returned": len(rows),
                "matched": len(rows),
                "truncated": truncated,
                "center": list(centre),
                "radius_nm": radius,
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
        payload = self.payload(path, params) if callable(self.payload) else self.payload
        return SimpleNamespace(
            payload=payload,
            meta=payload.get("meta", {}),
            data=payload.get("data"),
            from_cache=self.from_cache,
        )


def test_source_mode_defaults_to_file_and_rejects_unknown():
    assert aircraft.source_mode({}) == "file"
    assert aircraft.source_mode({"ZIONDATA_AIRCRAFT_SOURCE": " CORE "}) == "core"
    assert aircraft.source_mode({"ZIONDATA_AIRCRAFT_SOURCE": "shadow"}) == "shadow"
    assert aircraft.source_mode({"ZIONDATA_AIRCRAFT_SOURCE": "banana"}) == "file"


def test_core_rows_are_shaped_for_the_apps():
    client = FakeClient(
        _payload([_row(), _row("def456", on_ground=True, alt_ft=None, emergency=True)])
    )
    core = aircraft.fetch_live(31.5, 34.9, 250, client=client, now=NOW)
    path, params, kwargs = client.calls[0]
    assert path == "/v1/aircraft/live"
    assert set(params) == {"min_lat", "max_lat", "min_lon", "max_lon"}  # no bbox= string
    assert kwargs["use_cache"] is False
    rec = core.records[0]
    assert rec["r"] == "4X-AAA" and rec["t"] == "B738"
    assert rec["alt_baro"] == 10000 and rec["gs"] == 250.0 and rec["track"] == 90.0
    assert rec["seen_pos"] == 1.5 and rec["emergency"] == "none"
    ground = core.records[1]
    assert ground["alt_baro"] == "ground" and ground["emergency"] == "general"
    assert core.source_time == (NOW - timedelta(seconds=60)).timestamp()


def test_planes_centre_offset_is_served_but_wide_disc_is_rejected():
    client = FakeClient(_payload([_row()]))
    core = aircraft.fetch_live(31.6, 34.9, 250, client=client, now=NOW)  # planes centre
    assert len(core.records) == 1
    with pytest.raises(aircraft.AircraftValidationError, match="exceeds core snapshot"):
        aircraft.fetch_live(31.5, 34.9, 500, client=client, now=NOW, force=True)
    with pytest.raises(aircraft.AircraftValidationError, match="exceeds core snapshot"):
        # even 260 NM: the tolerance is centre offset only, not extra radius
        aircraft.fetch_live(31.5, 34.9, 260, client=client, now=NOW, force=True)


@pytest.mark.parametrize("status", ["stale", "failed", "partial"])
def test_bad_meta_status_is_rejected_with_status_carried(status):
    client = FakeClient(_payload([_row()], status=status))
    with pytest.raises(aircraft.AircraftValidationError) as err:
        aircraft.fetch_live(31.5, 34.9, 250, client=client, now=NOW)
    assert err.value.status == status


def test_truncated_and_cached_and_empty_and_old_are_rejected():
    with pytest.raises(aircraft.AircraftValidationError, match="truncated"):
        aircraft.fetch_live(
            31.5, 34.9, 250, client=FakeClient(_payload([_row()], truncated=True)), now=NOW
        )
    aircraft._reset_state()
    with pytest.raises(aircraft.AircraftValidationError, match="last-good cache"):
        aircraft.fetch_live(
            31.5, 34.9, 250, client=FakeClient(_payload([_row()]), from_cache=True), now=NOW
        )
    aircraft._reset_state()
    with pytest.raises(aircraft.AircraftValidationError, match="empty"):
        aircraft.fetch_live(31.5, 34.9, 250, client=FakeClient(_payload([])), now=NOW)
    aircraft._reset_state()
    # late may serve while young; older than 300 s may not, whatever meta says
    core = aircraft.fetch_live(
        31.5,
        34.9,
        250,
        client=FakeClient(_payload([_row()], status="late", source_age_s=240)),
        now=NOW,
    )
    assert core.records
    with pytest.raises(aircraft.AircraftValidationError, match="over the 300s limit"):
        aircraft.fetch_live(
            31.5,
            34.9,
            250,
            client=FakeClient(_payload([_row()], status="fresh", source_age_s=900)),
            now=NOW,
            force=True,
        )


def test_rows_outside_disc_and_duplicates_are_filtered():
    rows = [
        _row("aaa", lat=40.0),  # outside the disc
        _row("bbb", seen_pos_s=30.0),
        _row("bbb", lat=31.8, seen_pos_s=2.0),  # newest position wins
        _row("", lat=31.9),  # no hex
        {"hex": "ccc", "lat": "north", "lon": 34.9},
    ]
    core = aircraft.fetch_live(31.5, 34.9, 250, client=FakeClient(_payload(rows)), now=NOW)
    assert [r["hex"] for r in core.records] == ["bbb"]
    assert core.records[0]["lat"] == 31.8


def test_failure_backoff_skips_core():
    client = FakeClient(exc=ConnectionError("down"))
    with pytest.raises(ConnectionError):
        aircraft.fetch_live(31.5, 34.9, 250, client=client, now=NOW)
    with pytest.raises(aircraft.AircraftValidationError, match="backoff"):
        aircraft.fetch_live(31.5, 34.9, 250, client=client, now=NOW)
    assert len(client.calls) == 1


def test_world_metadata_only_partial_is_rejected():
    payload = _payload([], status="partial")
    payload["meta"]["source"] = "OpenSky Network (metadata only; rows not published by core)"
    payload["meta"]["coverage"] = {"rows_published": 0, "world_aircraft_count": 6362}
    with pytest.raises(aircraft.AircraftValidationError) as err:
        aircraft.fetch_world(client=FakeClient(payload), now=NOW)
    assert err.value.status == "partial"
    assert not aircraft.world_cache_fresh()


def test_world_rows_become_the_snapshot_document():
    rows = [
        {
            "hex": f"{i:06x}",
            "flight": "ELY1",
            "lat": 31.9,
            "lon": 34.9,
            "alt_ft": 10000,
            "on_ground": False,
            "gs_kt": 250,
            "track_deg": 90,
            "country": "Israel",
        }
        for i in range(1200)
    ]
    world = aircraft.fetch_world(client=FakeClient(_payload(rows)), now=NOW)
    assert world.doc["source"] == "OpenSky Network"
    assert world.doc["fields"] == aircraft.WORLD_FIELDS
    assert world.doc["aircraft"][0][:4] == ["000000", "ELY1", 31.9, 34.9]
    assert world.records[0]["alt_baro"] == 10000
    assert aircraft.world_cache_fresh()
    # cached: a second call does not hit the client again
    client = FakeClient(exc=AssertionError("must not be called"))
    assert aircraft.fetch_world(client=client, now=NOW).fetched_at == world.fetched_at


def test_shadow_compare_logs_and_never_raises(caplog):
    legacy = [{"hex": "abc123"}, {"hex": "onlylegacy"}]
    client = FakeClient(_payload([_row(), _row("onlycore")]))
    with caplog.at_level(logging.INFO, logger="shared.aircraft"):
        aircraft.shadow_compare_live(31.5, 34.9, 250, legacy, client=client, now=NOW, environ={})
        aircraft.shadow_compare_live(31.5, 34.9, 250, legacy, client=client, now=NOW, environ={})
    lines = [r.message for r in caplog.records if "aircraft shadow:" in r.message]
    assert len(lines) == 1  # throttled
    assert "legacy rows=2" in lines[0] and "core rows=2" in lines[0]
    assert "only_legacy=1" in lines[0] and "only_core=1" in lines[0]


def test_shadow_world_partial_logs_file_served(caplog):
    payload = _payload([], status="partial")
    with caplog.at_level(logging.INFO, logger="shared.aircraft"):
        aircraft.shadow_compare_world(
            [{"hex": "a"}],
            "2026-12-28T09:24:39+00:00",
            client=FakeClient(payload),
            now=NOW,
            environ={},
        )
    lines = [r.message for r in caplog.records if "world shadow:" in r.message]
    assert len(lines) == 1 and "status=partial" in lines[0] and "file served" in lines[0]
