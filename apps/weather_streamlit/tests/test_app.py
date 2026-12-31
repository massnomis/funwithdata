"""Streamlit weather app: helpers, and one run per language with the sources faked."""

from __future__ import annotations

import io
import json
import sys
import urllib.parse
from datetime import UTC, datetime, timedelta
from pathlib import Path
from unittest import mock

import pytest

APP = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(APP), str(APP.parent / "weather")]

pytest.importorskip("streamlit")

import app  # noqa: E402
import weather_core as core  # noqa: E402
from streamlit.testing.v1 import AppTest  # noqa: E402


def fake_open(req, timeout=None):
    url = req.full_url
    query = urllib.parse.parse_qs(urllib.parse.urlsplit(url).query)
    count = len(query.get("latitude", [""])[0].split(","))
    today = datetime.now(UTC).date()
    if url.startswith(core.MARINE_URL):
        doc = [{"current": {"wave_height": 0.5}}] * count
    elif url.startswith(core.HEBCAL_URL):
        doc = {"items": [{"category": "candles", "date": f"{today}T16:14:00+02:00",
                          "title": "Candle lighting", "hebrew": "הדלקת נרות"}]}
    elif "hourly" in query:
        tomorrow = today + timedelta(days=1)
        doc = {
            "utc_offset_seconds": 0,
            "current": {"temperature_2m": 14.2, "weather_code": 3},
            "hourly": {"time": [f"{tomorrow}T10:00"], "temperature_2m": [12]},
            "daily": {"time": [str(tomorrow)], "temperature_2m_max": [16]},
        }
    else:
        row = {"current": {"temperature_2m": 11}, "daily": {"temperature_2m_max": [15]}}
        doc = [row] * count if count > 1 else row
    return io.BytesIO(json.dumps(doc).encode())


def failing_open(req, timeout=None):
    raise TimeoutError


@pytest.fixture(autouse=True)
def one_core(monkeypatch):
    """The page must import the same weather_core that the tests patch.

    Run from the repo root, the root conftest.py drops other projects' modules
    before each test, and weather_core lives in apps/weather. Without this the
    page imports a fresh copy and calls the real sources.
    """
    monkeypatch.setitem(sys.modules, "weather_core", core)


def run(opener, lang="en"):
    with mock.patch.object(core, "UPSTREAM", core.Upstream(opener=opener)):
        at = AppTest.from_file(str(APP / "app.py"), default_timeout=60)
        at.query_params["lang"] = lang
        at.run()
    return at


def test_colours_run_green_to_red_and_missing_is_grey():
    span = app.scale([10, 30])
    assert app.colour(10, span)[:3] == [27, 138, 78]
    assert app.colour(30, span)[:3] == [196, 39, 31]
    assert app.colour(None, span) == app.NO_DATA
    assert app.scale([20, 21]) == (16.5, 24.5)
    assert app.scale([]) is None


def test_missing_values_are_dashes():
    assert app.deg(None) == app.whole(None) == "—"
    assert app.sky(None, "en") == "—"
    assert app.sky(65, "he") == "גשם"
    assert app.day_label("2027-01-02", "en") == "Sat 2.1"
    assert app.day_label("2027-01-02", "he") == "שבת 2.1"


def test_both_languages_have_the_same_strings():
    assert set(app.TEXT["en"]) == set(app.TEXT["he"])


@pytest.mark.parametrize(("lang", "title"), [("en", "Israel Weather"), ("he", "מזג האוויר בישראל")])
def test_page_runs(lang, title):
    at = run(fake_open, lang)
    assert not at.exception
    assert not at.error
    assert at.title[0].value == title
    assert at.metric[0].value == "14°"


def test_sources_down_shows_errors_not_numbers():
    at = run(failing_open)
    assert not at.exception
    assert len(at.error) == 4  # forecast, map, Shabbat, sea
    assert not at.metric
