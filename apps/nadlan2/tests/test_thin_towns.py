"""Thin towns (under 10 clean sales): badged, muted, shown as a range and
left out of price orderings; towns with 10+ sales are unchanged.
Static and data-level checks only: no browser, no network."""

import json
from pathlib import Path

SITE = Path(__file__).resolve().parents[1]
APP = (SITE / "assets" / "app.js").read_text(encoding="utf-8")
CSS = (SITE / "assets" / "site.css").read_text(encoding="utf-8")


def _json(name):
    return json.loads((SITE / "data" / name).read_text(encoding="utf-8"))


def _function(name):
    start = APP.index(f"function {name}(")
    return APP[start : APP.index("\n  function ", start + 1)]


def _current_towns():
    year = _json("meta.json")["latest_full_year"]
    return [t for t in _json("towns.json") if t["reliable"] and t["ppm_year"] == year]


def test_threshold_is_under_ten_sales():
    assert "const THIN_BELOW_SALES = 10;" in APP
    assert "const isThinCount = (n) => (n || 0) < THIN_BELOW_SALES;" in APP


def test_five_to_nine_towns_exist_and_carry_a_range():
    thin = [t for t in _current_towns() if t["clean_sales"] < 10]
    assert thin, "no current 5-9 town left to exercise the thin path"
    for t in thin:
        assert 5 <= t["clean_sales"], t["code"]
        assert t["p25_ppm"] <= t["ppm"] <= t["p75_ppm"], t["code"]


def test_badge_is_words_in_both_languages_and_not_colour_alone():
    assert '"thin.badge": "few sales"' in APP
    assert '"thin.badge": "מעט עסקאות"' in APP
    assert "border: 1px dashed" in CSS[CSS.index(".thin-badge") :]
    assert '"line-dasharray": [2, 2]' in APP  # map outline, not colour alone


def test_town_page_headlines_range_and_count_for_thin():
    body = _function("answerHTML")
    assert "const range = isThin(t) ? rangeText(t) : null;" in body
    assert "town.answerThin" in body and "thinBadge()" in body
    assert "salesWord(t.clean_sales)" in body
    assert 'tr("town.answer", { name, ppm: ppmFmt(t.ppm)' in body  # 10+ unchanged
    assert 'tr("town.statRange"' in _function("townPage")


def test_thin_towns_are_not_in_any_price_order():
    assert "!t.large_homes && !isThin(t)" in _function("homePage")
    rankings = _function("rankingsPage")
    assert "current.filter((t) => !isThin(t)).sort(" in rankings
    assert "current.filter(isThin).sort((a, b) => plainName(a)" in rankings
    assert "inView.filter((x) => !x.thin).sort(" in APP  # map top list


def test_ten_or_more_keeps_the_plain_median():
    assert "if (!isThin(t)) return ils(t.ppm);" in APP
    ranked = [t for t in _current_towns() if t["clean_sales"] >= 10]
    assert len(ranked) + sum(t["clean_sales"] < 10 for t in _current_towns()) == len(
        _current_towns()
    )
    assert len(ranked) > 100


def test_figures_carry_the_records_to_date():
    for name in ("rankingsPage", "comparePage", "homePage"):
        assert "S.meta.deals_through" in _function(name), name
    assert '"exp.topHint": "{label}, {year}, records to {date}.' in APP
