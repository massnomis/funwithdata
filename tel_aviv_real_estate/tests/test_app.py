import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import deals  # noqa: E402

STREETS = ROOT / "data" / "street_coordinates.csv"


@pytest.fixture(autouse=True)
def fresh_caches():
    """The page caches deals; each test must see its own fake data."""
    import streamlit as st

    st.cache_data.clear()
    yield
    st.cache_data.clear()


def _record(i, street, amount, year="2020-06-01T00:00:00", kind="דירה בבית קומות"):
    return {
        "_id": i,
        "dealdatetime": year,
        "dealamount": amount,
        "street": street,
        "dealnaturedescription": kind,
        "dealnature": "70",
        "floorno": "קומה 1",
        "buildingyear": "1960",
    }


@pytest.fixture
def fake_city(monkeypatch):
    rows = [
        _record(1, "דיזנגוף", "3,000,000"),
        _record(2, "דיזנגוף", "2,000,000", year="2016-01-01T00:00:00"),
        _record(3, "אלנבי", "4,500,000"),
        _record(4, "רחוב בלי קואורדינטות", "1,000,000"),
        _record(5, "אלנבי", "900,000", kind="משרד"),
    ]
    monkeypatch.setattr(deals, "fetch_city_deals", lambda *a, **k: rows)
    return rows


@pytest.mark.skipif(not STREETS.exists(), reason="run scripts/geocode_streets.py first")
def test_page_renders_with_deals_on_the_map(fake_city):
    from streamlit.testing.v1 import AppTest

    at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=60).run()
    assert not at.exception
    assert at.title[0].value == "Tel Aviv–Yafo real-estate deals"
    metrics = {m.label: m.value for m in at.metric}
    assert metrics["Deals"] == "3"  # two homes in the default year range, one office hidden
    assert "not on the map" in " ".join(c.value for c in at.caption)


def test_page_reports_a_failed_fetch(monkeypatch):
    if not STREETS.exists():
        pytest.skip("run scripts/geocode_streets.py first")
    from streamlit.testing.v1 import AppTest

    def broken(*a, **k):
        raise deals.DealsError("odata.org.il answered HTTP 503.")

    monkeypatch.setattr(deals, "fetch_city_deals", broken)
    at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=60).run()
    assert not at.exception
    assert "HTTP 503" in at.error[0].value
