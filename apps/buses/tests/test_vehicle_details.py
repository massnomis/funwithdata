"""Vehicle details: pass-through shape, line wording, AND filters."""

import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from data_processor import (  # noqa: E402
    VEHICLE_FIELDS,
    bus_tooltip_fields,
    sanitize_siri,
    vehicle_filter_mask,
    vehicle_info_lines,
    vehicle_line,
    vehicle_matches,
)

NOW = pd.Timestamp("2026-12-30T10:00:00Z")
FULL = {
    "vehicle_plate": "12-345-67",
    "vehicle_year": 2021,
    "vehicle_country": "סין",
    "vehicle_flag": "🇨🇳",
    "vehicle_propulsion": "electric",
    "vehicle_seats": 45,
    "vehicle_accessible": True,
    "vehicle_urban": True,
}


def _ping(vehicle="1", **extra):
    return {
        "lat": 32.07,
        "lon": 34.78,
        "bearing": 90,
        "velocity": 20,
        "recorded_at_time": "2026-12-30T09:59:00Z",
        "siri_ride__vehicle_ref": vehicle,
        "siri_route__line_ref": 123,
        "siri_route__operator_ref": 3,
        **extra,
    }


def test_stride_records_get_null_vehicle_fields():
    out = sanitize_siri([_ping()], now=NOW)
    for field in VEHICLE_FIELDS:
        assert field in out.columns
        assert out[field].iloc[0] is None


def test_core_vehicle_fields_survive_sanitize_and_bad_values_become_null():
    out = sanitize_siri(
        [
            _ping("good", **FULL),
            _ping(
                "bad",
                vehicle_plate={"x": 1},
                vehicle_year="banana",
                vehicle_country=12,
                vehicle_flag="",
                vehicle_propulsion="  ",
                vehicle_seats=0,
                vehicle_accessible="yes",
                vehicle_urban=1,
            ),
        ],
        now=NOW,
    )
    assert len(out) == 2  # a junk detail never drops the bus
    good = out[out["vehicle"] == "good"].iloc[0]
    assert good["vehicle_plate"] == "12-345-67"
    assert good["vehicle_year"] == 2021
    assert good["vehicle_accessible"] is True
    bad = out[out["vehicle"] == "bad"].iloc[0]
    for field in VEHICLE_FIELDS:
        assert bad[field] is None, field


def test_vehicle_line_english_hebrew_and_partial():
    line = vehicle_line(FULL, "en")
    assert "12-345-67" in line and "2021" in line
    assert "🇨🇳" in line and "סין" in line
    assert "♿ Accessible" in line and "⚡ Electric" in line and "45 seats" in line
    he = vehicle_line(FULL, "he")
    assert "♿ נגיש" in he and "⚡ חשמלי" in he and "45 מושבים" in he
    assert vehicle_line({"vehicle_propulsion": "diesel"}, "en") == "Diesel"
    assert vehicle_line({"vehicle_propulsion": "hybrid"}, "en") == "hybrid"
    assert vehicle_line({}, "en") == ""
    assert vehicle_line({"vehicle_accessible": None}, "en") == ""


def test_vehicle_filters_and_unknown_excluded():
    assert vehicle_matches(FULL, accessible_only=True, electric_only=True)
    assert not vehicle_matches({}, accessible_only=True)
    assert not vehicle_matches({}, electric_only=True)
    assert not vehicle_matches(
        {"vehicle_accessible": True, "vehicle_propulsion": "diesel"},
        accessible_only=True,
        electric_only=True,
    )
    assert vehicle_matches({})
    df = pd.DataFrame([FULL, {}, {"vehicle_accessible": True}])
    mask = vehicle_filter_mask(df, accessible_only=True, electric_only=True)
    assert mask.tolist() == [True, False, False]
    assert vehicle_filter_mask(df).tolist() == [True, True, True]
    assert vehicle_filter_mask(pd.DataFrame(), accessible_only=True).empty


def test_tooltip_shows_hides_and_marks_kept_vehicle():
    buses = sanitize_siri([_ping("1", **FULL)], now=NOW)
    buses["line_name"] = "Line 5"
    buses["operator"] = "Dan"
    buses["to_label"] = "Reading"
    buses["to_label_he"] = ""
    shown = bus_tooltip_fields(buses, NOW, buses, 10)
    assert "12-345-67" in shown["info"].iloc[0]
    hidden = bus_tooltip_fields(buses, NOW, buses, 10, show_vehicle=False)
    assert "12-345-67" not in hidden["info"].iloc[0]
    kept = bus_tooltip_fields(buses, NOW, buses, 10, outside_filter_ids={"1"})
    assert "Kept visible: outside the vehicle filters" in kept["info"].iloc[0]


def test_vehicle_info_lines_for_tracked_bus():
    lines = vehicle_info_lines(
        {"vehicle_propulsion": "diesel"},
        show=True,
        electric_only=True,
    )
    assert lines == ["Diesel", "Kept visible: outside the vehicle filters"]
    assert vehicle_info_lines(FULL, show=False) == []


def test_vehicle_prefs_seed_from_query_params_and_sync_back():
    from streamlit.testing.v1 import AppTest

    script = """
import sys
sys.path.insert(0, {app!r})
import streamlit as st
from ui_components import vehicle_prefs, vehicle_toggles
prefs = vehicle_toggles(st, "en")
st.write(str(prefs))
"""
    app_dir = str(Path(__file__).resolve().parents[1])
    at = AppTest.from_string(script.format(app=app_dir))
    at.query_params["accessible"] = "1"
    at.query_params["veh"] = "0"
    at.run()
    assert not at.exception
    assert at.session_state["vehicle_accessible_only"] is True
    assert at.session_state["vehicle_details"] is False
    assert at.session_state["vehicle_electric_only"] is False
    # Turning electric on writes it to the URL; defaults leave no param.
    at.toggle[2].set_value(True).run()
    assert at.query_params["electric"] == "1"
    at.toggle[0].set_value(True).run()
    assert "veh" not in at.query_params


def _live_script():
    from config import PLACES
    from modes import live_traffic

    live_traffic._live_body(PLACES["Tel Aviv-Yafo"], 15)


def _live_app(monkeypatch, pings):
    from modes import live_traffic
    from streamlit.testing.v1 import AppTest

    fetched = pd.Timestamp.now(tz="Asia/Jerusalem")
    monkeypatch.setattr(live_traffic, "fetch_live_pings", lambda *a: (pings, fetched, False))
    monkeypatch.setattr(
        live_traffic,
        "line_catalog",
        lambda: pd.DataFrame(
            [
                {"key": "10005", "kind": "Bus", "night": False},
                {"key": "10009", "kind": "Bus", "night": False},
            ]
        ),
    )
    monkeypatch.setattr(live_traffic, "street_shapes", lambda: None)
    return AppTest.from_function(_live_script, default_timeout=30)


def _live_pings():
    from data_processor import attach_route_info

    now = pd.Timestamp.now(tz="UTC")
    rows = [
        _ping(
            "elec",
            recorded_at_time=(now - pd.Timedelta(seconds=60)).isoformat(),
            **FULL,
        ),
        _ping(
            "diesel",
            recorded_at_time=(now - pd.Timedelta(seconds=60)).isoformat(),
            siri_route__line_ref=456,
            vehicle_propulsion="diesel",
        ),
    ]
    routes = pd.DataFrame(
        [
            {
                "id": 1, "line_ref": 123, "route_short_name": "5", "operator": "Dan",
                "to_label": "Reading", "from_label": "Central", "to_label_he": "",
                "route_long_name": "Central<->Reading", "route_mkt": "10005",
                "route_direction": 1, "service": "Bus", "line_name": "Line 5",
            },
            {
                "id": 2, "line_ref": 456, "route_short_name": "9", "operator": "Dan",
                "to_label": "Port", "from_label": "Central", "to_label_he": "",
                "route_long_name": "Central<->Port", "route_mkt": "10009",
                "route_direction": 1, "service": "Bus", "line_name": "Line 9",
            },
        ]
    )
    return attach_route_info(sanitize_siri(rows, now=now), routes)


def test_live_map_filters_counts_and_keeps_followed_line(monkeypatch):
    at = _live_app(monkeypatch, _live_pings())
    at.session_state["vehicle_accessible_only"] = True
    at.session_state["follow"] = "10009"  # the diesel line, outside the filter
    at.run()
    assert not at.exception
    assert len(at.get("deck_gl_json_chart")) == 1
    captions = " ".join(c.value for c in at.caption)
    assert "kept visible" in captions
    # Headline counts only matching buses on the followed line: none.
    assert any("0" in m.value for m in at.markdown)


def test_live_map_plain_empty_state_when_filters_hide_everything(monkeypatch):
    pings = _live_pings()
    pings["vehicle_propulsion"] = ["diesel", "diesel"]
    at = _live_app(monkeypatch, pings)
    at.session_state["vehicle_electric_only"] = True
    at.run()
    assert not at.exception
    assert any("No buses match the vehicle filters" in i.value for i in at.info)
    assert len(at.get("deck_gl_json_chart")) == 1
