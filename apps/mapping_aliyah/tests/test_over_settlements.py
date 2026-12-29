import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))

import mapdata  # noqa: E402
import over_settlements as O  # noqa: E402


def test_enrich_updates_population_and_adds_authority_for_cbs_places_only():
    collection = {
        "features": [
            {
                "properties": {
                    "key": "cbs-4000",
                    "name_he": "חיפה",
                    "population": 1,
                    "population_source": "CBS 2023",
                }
            },
            {
                "properties": {
                    "key": "cbs-1234",
                    "name_he": "גבעת עוז",
                    "population": 500,
                    "population_source": "CBS 2023",
                }
            },
            {"properties": {"key": "osm-9", "name_he": "x", "population": 7}},
        ]
    }
    settlements = [
        {"code": 4000, "population": 300000, "year": 2024, "local_authority": "חיפה"},
        {"code": 1234, "population": None, "local_authority": "מגידו"},
        {"code": 9, "population": 99, "local_authority": "y"},
    ]
    counts = O.enrich(collection, settlements)
    haifa, moshav, osm = (f["properties"] for f in collection["features"])
    assert (haifa["population"], haifa["population_source"]) == (300000, "CBS 2024")
    assert "local_authority" not in haifa  # the city is its own authority
    assert (moshav["population"], moshav["local_authority"]) == (500, "מגידו")
    assert osm["population"] == 7
    assert counts == {"matched": 2, "population_2024": 1, "local_authority": 1}


def test_tooltip_shows_the_local_authority_row():
    lines = mapdata.tooltip_lines({"name_he": "גבעת עוז", "local_authority": "מגידו"})
    assert "Local authority: מגידו" in lines.values()
    # TOOLTIP_ROWS lines plus tt_names and its tt_name_he/tt_name_ar split.
    assert len(lines) == len(mapdata.TOOLTIP_ROWS) + 3


class FakeSession:
    def __init__(self, total):
        self.total = total

    def get(self, url, params, headers, timeout):
        start = params["offset"]
        rows = [{"code": i} for i in range(start, min(start + params["limit"], self.total))]

        class R:
            def raise_for_status(self):
                pass

            def json(self):
                return {"settlements": rows}

        return R()


def test_fetch_all_pages_until_a_short_page():
    assert len(O.fetch_all(FakeSession(2500))) == 2500


class ByCodeSession:
    """over.org.il as it is: the list ignores offset and stops at 200; places by code."""

    def __init__(self):
        self.asked = []

    def get(self, url, params=None, headers=None, timeout=None):
        code = url.rsplit("/", 1)[-1]
        self.asked.append(code)

        class R:
            status_code = 404 if code == "9999" else 200
            headers = {}

            def raise_for_status(self):
                pass

            def json(self):
                return {"code": int(code), "population": 1000 + int(code), "year": 2024}

        return R()


def test_places_left_out_of_the_list_are_asked_for_by_code(monkeypatch):
    monkeypatch.setattr(O.time, "sleep", lambda s: None)
    have = [{"code": 1, "population": 5}]
    session = ByCodeSession()
    rows = O.fetch_missing(have, ["1", "2", "3", "9999"], session)
    assert session.asked == ["2", "3", "9999"]
    assert sorted(r["code"] for r in rows) == [1, 2, 3]
