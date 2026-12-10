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
