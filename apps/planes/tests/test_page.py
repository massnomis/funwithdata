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


def test_category_menu_covers_the_dashboard():
    html = _html()
    for label, anchor in [
        ("Live map", "sec-live"),
        ("Ben Gurion", "sec-tlv"),
        ("Fleets &amp; all aircraft", "sec-fleets"),
        ("What the numbers mean", "sec-help"),
    ]:
        assert label in html
        assert f'href="#{anchor}"' in html
        assert f'id="{anchor}"' in html
    assert 'aria-label="Page categories"' in html
    assert 'aria-current="true"' in html
    # Every pre-existing control is still there.
    for control in ["pause-btn", "find", "view-sort", "fleet-kind", "fleet-sort",
                    "all-sort", "all-israeli", "all-military"]:
        assert f'id="{control}"' in html
