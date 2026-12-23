"""The live map is drawn even when no bus has reported."""

import pandas as pd
import pytest
from modes import live_traffic
from streamlit.testing.v1 import AppTest


def _script():
    from config import NEAR_ME, PLACES, Place
    from modes import live_traffic

    name = __import__("streamlit").session_state["test_area"]
    place = (
        Place(NEAR_ME, 32.08, 34.78, zoom=14, radius_km=1.5) if name == NEAR_ME else PLACES[name]
    )
    live_traffic._live_body(place, 15)


@pytest.mark.parametrize("area", ["Near me", "Tel Aviv-Yafo"])
def test_map_is_drawn_with_no_buses(monkeypatch, area):
    empty = (pd.DataFrame(), pd.Timestamp.now(tz="Asia/Jerusalem"), False)
    monkeypatch.setattr(live_traffic, "fetch_live_pings", lambda *a: empty)
    monkeypatch.setattr(live_traffic, "fetch_live_pings_near", lambda *a: empty)
    monkeypatch.setattr(live_traffic, "my_location", lambda: {"lat": 32.08, "lon": 34.78})
    monkeypatch.setattr(live_traffic, "_nearby_board", lambda *a: None)

    at = AppTest.from_function(_script, default_timeout=30)
    at.session_state["test_area"] = area
    at.run()

    assert not at.exception
    assert any("No buses have reported" in i.value for i in at.info)
    assert len(at.get("deck_gl_json_chart")) == 1
