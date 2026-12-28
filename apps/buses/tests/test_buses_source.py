"""B5 source switch in ui_components: stride default, shadow, core+fallback.

Core records arrive in Stride shape from shared/buses.py, so these tests
fake that seam and the Stride client and check which one served, that
freshness is published from the newest ping's recorded_at, and that the
PR93 adaptive look-back still widens on a stale core answer.
"""

from types import SimpleNamespace

import pandas as pd
import pytest


def _now():
    return pd.Timestamp.now(tz="Asia/Jerusalem").floor("s")


def _stride_row(age_s, vehicle="stride-1", line_ref=123):
    return {
        "lat": 32.08,
        "lon": 34.78,
        "bearing": 0,
        "velocity": 10,
        "recorded_at_time": (_now() - pd.Timedelta(seconds=age_s)).isoformat(),
        "siri_ride__vehicle_ref": vehicle,
        "siri_route__line_ref": line_ref,
        "siri_route__operator_ref": 3,
    }


def _core_result(age_s=60, vehicle="core-1", truncated=False):
    row = _stride_row(age_s, vehicle=vehicle)
    return SimpleNamespace(records=[row], truncated=truncated)


class FakeStride:
    def __init__(self, rows):
        self.rows = rows
        self.calls = []

    def get(self, path, params):
        self.calls.append((path, dict(params)))
        return list(self.rows)


class FakeCore:
    def __init__(self, mode, result=None, exc=None):
        self.mode = mode
        self.result = result
        self.exc = exc
        self.fetch_calls = []
        self.shadow_calls = []

    def source_mode(self, environ=None):
        return self.mode

    def fetch_positions(self, lookback_min, bbox=None, line_refs=(), now=None):
        self.fetch_calls.append((lookback_min, bbox, tuple(line_refs)))
        if self.exc is not None:
            raise self.exc
        return self.result

    def shadow_compare(self, lookback_min, bbox, line_refs, **kwargs):
        self.shadow_calls.append((lookback_min, bbox, tuple(line_refs), kwargs))


@pytest.fixture()
def ui(monkeypatch):
    import ui_components

    monkeypatch.setattr(ui_components, "get_routes", lambda: pd.DataFrame())
    published = []
    monkeypatch.setattr(ui_components, "publish", lambda *a: published.append(a))
    ui_components.fetch_line_pings.clear()
    ui_components._published = published
    return ui_components


def _box(ui):
    from data_processor import haversine_bbox

    return haversine_bbox(32.0853, 34.7818, 4.0)


def test_stride_is_default_and_core_is_never_called(ui, monkeypatch):
    core = FakeCore("stride", result=_core_result())
    stride = FakeStride([_stride_row(60)])
    monkeypatch.setattr(ui, "buses_core", core)
    monkeypatch.setattr(ui, "get_client", lambda: stride)
    pings, _fetched, truncated = ui._fetch_live(_box(ui), 10)
    assert list(pings["vehicle"]) == ["stride-1"]
    assert core.fetch_calls == [] and core.shadow_calls == []
    assert len(stride.calls) == 1 and not truncated


def test_core_serves_and_freshness_ages_from_recorded_at(ui, monkeypatch):
    core = FakeCore("core", result=_core_result(age_s=420, truncated=True))
    stride = FakeStride([_stride_row(30)])
    monkeypatch.setattr(ui, "buses_core", core)
    monkeypatch.setattr(ui, "get_client", lambda: stride)
    pings, fetched_at, truncated = ui._fetch_live(_box(ui), 10)
    assert list(pings["vehicle"]) == ["core-1"]
    assert stride.calls == []  # Stride not touched when core answers
    assert truncated is True  # coverage.truncated propagated
    lookback, bbox, line_refs = core.fetch_calls[0]
    assert lookback == 10 and line_refs == ()
    assert bbox[0] < 32.0853 < bbox[1] and bbox[2] < 34.7818 < bbox[3]
    # Hub freshness is the ping's recorded_at (7 min old), not fetched_at.
    published_at, note, _stale = ui._published[0]
    assert abs((fetched_at.to_pydatetime() - published_at).total_seconds() - 420) < 5
    assert "ziondata-core" in note


@pytest.mark.parametrize(
    "exc",
    [
        ConnectionError("core down"),
        ValueError("core meta status is stale"),
        ValueError("core answer is empty"),
    ],
)
def test_core_failure_falls_back_to_stride(ui, monkeypatch, exc):
    core = FakeCore("core", exc=exc)
    stride = FakeStride([_stride_row(45)])
    monkeypatch.setattr(ui, "buses_core", core)
    monkeypatch.setattr(ui, "get_client", lambda: stride)
    pings, _fetched, _truncated = ui._fetch_live(_box(ui), 10)
    assert list(pings["vehicle"]) == ["stride-1"]
    assert len(stride.calls) == 1


def test_shadow_serves_stride_and_compares(ui, monkeypatch):
    core = FakeCore("shadow", result=_core_result())
    stride = FakeStride([_stride_row(60), _stride_row(180, vehicle="stride-2")])
    monkeypatch.setattr(ui, "buses_core", core)
    monkeypatch.setattr(ui, "get_client", lambda: stride)
    pings, _fetched, _truncated = ui._fetch_live(_box(ui), 10)
    assert set(pings["vehicle"]) == {"stride-1", "stride-2"}  # Stride served
    assert core.fetch_calls == []  # compare goes through shadow_compare
    assert len(core.shadow_calls) == 1
    _lookback, _bbox, _refs, kwargs = core.shadow_calls[0]
    assert kwargs["stride_count"] == 2
    assert kwargs["stride_vehicles"] == 2
    assert kwargs["stride_median_age_s"] == pytest.approx(120, abs=5)


def test_line_pings_core_and_fallback(ui, monkeypatch):
    core = FakeCore("core", result=_core_result())
    stride = FakeStride([_stride_row(45)])
    monkeypatch.setattr(ui, "buses_core", core)
    monkeypatch.setattr(ui, "get_client", lambda: stride)
    pings = ui.fetch_line_pings((123,), 10)
    assert list(pings["vehicle"]) == ["core-1"]
    assert core.fetch_calls[0][2] == (123,)
    assert stride.calls == []

    ui.fetch_line_pings.clear()
    core.exc = ValueError("core meta status is stale")
    pings = ui.fetch_line_pings((123,), 10)
    assert list(pings["vehicle"]) == ["stride-1"]
    assert len(stride.calls) == 1


def test_adaptive_lookback_still_widens_on_stale_core_answer(ui, monkeypatch):
    """PR93: newest ping stale at 10 min -> widen to 20, whoever served."""
    answers = {
        10: _core_result(age_s=18 * 60),
        20: _core_result(age_s=18 * 60),
        30: _core_result(age_s=18 * 60),
    }

    class WideningCore(FakeCore):
        def fetch_positions(self, lookback_min, bbox=None, line_refs=(), now=None):
            self.fetch_calls.append((lookback_min, bbox, tuple(line_refs)))
            return answers[lookback_min]

    core = WideningCore("core")
    monkeypatch.setattr(ui, "buses_core", core)
    monkeypatch.setattr(ui, "get_client", lambda: FakeStride([]))
    _pings, used, age_s = ui.fetch_line_pings_adaptive((123,), 10)
    assert [c[0] for c in core.fetch_calls] == [10, 20, 30]
    assert used == 30
    assert age_s == pytest.approx(18 * 60, abs=10)
