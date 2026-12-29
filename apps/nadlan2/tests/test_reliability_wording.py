"""Reliability wording: "reliable" is a 30+ sales claim, small samples
stay visible but flagged, spread shown, partial year flagged."""

from pathlib import Path

SITE = Path(__file__).resolve().parents[1]
APP = (SITE / "assets" / "app.js").read_text(encoding="utf-8")
INDEX = (SITE / "index.html").read_text(encoding="utf-8")


def test_reliable_only_at_30_sales():
    assert "const RELIABLE_MIN_SALES = 30;" in APP
    assert '"sample.care": "based on only {n} sales — treat with care' in APP
    assert '"sample.reliable": "reliable figure ({n} clean sales)"' in APP


def test_no_5_sale_reliable_claim_anywhere():
    for bad in [
        "reliable figure (at least 5",
        "marked reliable when it has at least 5",
        "towns with a reliable figure",
        "Towns with a reliable figure",
    ]:
        assert bad not in APP and bad not in INDEX, bad


def test_town_trust_line_shows_spread():
    assert '"town.spread": " The middle half of sales fell between {lo} and {hi} per m²."' in APP


def test_benchmarks_flag_small_sample():
    assert "only a few, treat with care" in APP
    assert "including small-sample towns (5-29 sales)" in APP


def test_partial_year_flagged_on_chart_and_table():
    assert "is a partial year (records to {date})" in APP
    assert '"partial year"' in APP


def test_names_kept():
    assert "Hot streets" in APP and "Sexy Neighbourhoods" in APP
