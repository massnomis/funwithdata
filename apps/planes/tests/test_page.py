"""The ownership chart must not plot foreign aircraft under an Israeli title."""

from pathlib import Path


def test_doughnut_counts_israeli_aircraft_only():
    html = (Path(__file__).resolve().parents[1] / "web" / "index.html").read_text(encoding="utf-8")
    start = html.index("const donutData")
    snippet = html[start : html.index(";", start)]
    assert "s.foreign" not in snippet
    assert "s.el_al" in snippet and "s.other_israeli" in snippet
    assert "Israeli aircraft" in html
    assert "Ownership" not in html


def _html():
    return (Path(__file__).resolve().parents[1] / "web" / "index.html").read_text(encoding="utf-8")


def test_phone_answer_strip_and_follow():
    html = _html()
    assert ".kpi:nth-child(3)" in html and ".kpi:nth-child(7){display:none}" in html  # total/Israeli/inbound, then map
    assert "data-follow" in html and "stopFollow" in html
    assert "counting zones, not official airspace" in html
    assert "40 * 1852" in html and "6 * 1852" in html  # inbound + low-descent zones


def test_hollow_fleets_and_world_snapshot_are_honest():
    html = _html()
    assert "Owners are mostly missing" in html
    assert "Worldwide snapshot, not live" in html
    assert "older than usual" in html
    assert "OpenSky Network" in html
    assert "Pause updates" in html
