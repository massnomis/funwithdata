"""Shelters, airport noise, zoning and police cases around an address, with over.org.il faked."""

import sys
from pathlib import Path

import surroundings as around

# pytest runs with --import-mode=importlib, which doesn't put tests/ on the path, and the
# over.org.il fakes live in the sibling test_over_tabs.py.
sys.path.insert(0, str(Path(__file__).resolve().parent))
import test_over_tabs as T  # noqa: E402

HERE = {"lat": 32.08, "lon": 34.77}


def test_distance_is_in_metres():
    assert round(around.distance_m(32.08, 34.77, 32.081, 34.77)) == 111
    assert around.distance_m(32.08, 34.77, 32.08, 34.77) == 0


def test_shelters_dedupes_across_layers_and_keeps_the_radius():
    near = around.shelters(T.fake_fetch, HERE)
    assert [round(s["m"]) for s in near["items"]] == [111, 300]
    assert near["capped"] is False


def test_shelters_says_when_the_layer_was_cut_short():
    def capped(path, params=()):
        return {**T.SHELTERS, "exceededTransferLimit": True}

    assert around.shelters(capped, HERE)["capped"] is True


def test_no_point_means_nothing_is_asked():
    def never(path, params=()):
        raise AssertionError(path)

    assert around.shelters(never, None)["items"] == []
    assert around.airport_noise(never, {"lat": None, "lon": None}) == []
    assert around.zoning(never, None).empty


def test_airport_noise_keeps_only_the_contour_the_point_is_in():
    assert around.airport_noise(T.fake_fetch, HERE) == [{"airfield": "תל-אביב", "ldn": "60-65"}]


def test_zoning_drops_rejected_plans_and_plans_that_do_not_apply():
    plans = around.zoning(T.fake_fetch, HERE)
    assert plans["Plan"].tolist() == ["507-1", "507-2"]  # approved first
    assert plans["Land use"].tolist() == ["Homes B", "As in another approved plan"]
    assert plans["Status"].tolist() == ["Approved", "Open for objections"]
    assert plans["Plan on mavat"].str.startswith("https://mavat.iplan.gov.il/").all()


def test_zoning_hides_links_that_are_not_mavat():
    bad = T.plan("507-9", "מגורים", "10")
    bad["properties"]["קישור לתוכנית"] = "https://example.com/x"
    plans = around.zoning(lambda path, params=(): {"features": [bad]}, HERE)
    assert plans["Plan on mavat"].isna().all()


def test_crime_counts_the_2011_statistical_area():
    cases = around.crime(T.fake_fetch, T.LOOKUP["data"][0]["stat_area"], "5000")
    assert cases["level"] == "area" and cases["area"] == "הצפון הישן (21)"
    newest = cases["years"][0]
    assert newest["year"] == 2025 and newest["total"] == 5 and newest["town_total"] == 40
    assert newest["groups"] == {"Property": 3, "Against the body": 1, "קבוצה חדשה": 1}
    frame = around.crime_frame(cases)
    assert frame["Offence group"].tolist()[-1] == "All cases"
    assert frame["2025"].tolist() == [3, 1, 1, 5]


def test_crime_pages_through_a_busy_area():
    asked = []

    def busy(path, params=()):
        p = dict(params)
        asked.append(p["offset"])
        if '"YeshuvKod"' in p["filters"]:
            return {"result": {"records": [{}], "total": 9999}}
        rows = [{"StatisticGroupKod": "700"}] * 1200
        return {"result": {"records": rows[p["offset"] : p["offset"] + p["limit"]]}}

    cases = around.crime(busy, {"socio": {"yishuv_stat": 1}}, "5000")
    assert cases["years"][0]["total"] == 1200
    assert [o for o in asked if o][:2] == [500, 1000]


def test_crime_falls_back_to_the_town_without_a_statistical_area():
    cases = around.crime(T.fake_fetch, {}, "5000")
    assert cases["level"] == "town"
    newest, older = cases["years"]
    assert newest["total"] == 40
    assert newest["groups"] == {"Property": 25, "Other": 10, "Public order": 5}
    assert older["groups"] == {}  # split by group for the newest year only
    frame = around.crime_frame(cases)
    assert frame["2024"].isna().tolist() == [True, True, True, False]
    assert str(frame["2025"].dtype) == "Int64"
    assert frame["2024"].tolist()[-1] == 40


def test_crime_without_a_town_code_returns_no_years():
    assert around.crime(T.fake_fetch, {}, "")["years"] == []


def test_lookup_page_shows_the_rest_when_one_source_fails():
    """A zoning error hides the zoning part only."""
    from pathlib import Path

    from streamlit.testing.v1 import AppTest

    root = Path(__file__).resolve().parents[1]
    script = (
        f"import sys; sys.path.insert(0, {str(root)!r}); sys.path.insert(0, {str(root / 'tests')!r})\n"
        "import requests, lookup, surroundings, test_over_tabs as T\n"
        "def fake(path, params=()):\n"
        "    if path == surroundings.ZONING_LAYER:\n"
        "        raise requests.HTTPError('500')\n"
        "    return T.fake_fetch(path, params)\n"
        "lookup.fetch = fake\n"
        "lookup.render()"
    )
    at = AppTest.from_string(script, default_timeout=60).run()
    at.text_input(key="lk_city").input("תל אביב יפו")
    at.text_input(key="lk_street").input("דיזנגוף")
    at.text_input(key="lk_number").input("50").run()
    assert not at.exception
    assert any("Zoning: over.org.il did not answer" in c.value for c in at.caption)
    assert any("Police cases in" in m.value for m in at.markdown)
    assert not at.warning
