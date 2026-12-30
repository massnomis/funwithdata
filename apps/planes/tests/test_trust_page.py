"""Slice E1: Sky over Israel trust strip, Hebrew labels, About, link-out, presets, noscript."""

import re
from pathlib import Path

HTML = (Path(__file__).resolve().parents[1] / "web" / "index.html").read_text(encoding="utf-8")


def test_live_trust_strip_has_source_age_coverage_caveat():
    for label in ("Source", "Updated/data as of", "Coverage", "Caveat"):
        assert re.search(rf'<b data-he="[^"]+">{label}:</b>', HTML), label
    assert 'id="trust-at"' in HTML and "adsb.lol" in HTML and "not for navigation" in HTML


def test_data_age_and_honest_stale_state_are_plain_text():
    assert "function updateTrust" in HTML
    assert "STALE: the feed is unavailable" in HTML and "STALE: the feed has not answered" in HTML
    assert "el.className = stale ? 'stale' : ''" in HTML  # the word does the work, not the colour
    assert "updateTrust(d);" in HTML


def test_hebrew_headline_and_key_labels_beside_english():
    assert 'class="he-h" dir="rtl" lang="he"' in HTML and "השמיים מעל ישראל" in HTML
    assert HTML.count('class="he-l" dir="rtl" lang="he"') >= 7
    for word in ("מטוסים בשדה הראייה", "בדרך לנתב״ג", "על הקרקע"):
        assert word in HTML
    assert "<h1>Sky over Israel" in HTML  # English stays


def test_about_this_data_card_names_every_part():
    start = HTML.index('id="sec-about"')
    card = HTML[start : start + 4000]
    for word in ("<dt>Source</dt>", "<dt>Vintage</dt>", "<dt>Coverage</dt>", "<dt>Unit</dt>",
                 "<dt>Caveats</dt>", "<dt>Citation</dt>", "<dt>What this can&#x27;t tell you</dt>".replace("&#x27;", "'")):
        assert word in card
    assert "About this data" in HTML and 'href="#sec-about"' in HTML


def test_iaa_board_link_out_on_both_tables():
    assert HTML.count("data.gov.il/dataset/3dfc6b2a-bc1d-4770-8d5f-457ce50a73b3") >= 2
    assert "Airports Authority table on data.gov.il" in HTML
    assert "לוח הטיסות המלא של רשות שדות התעופה" in HTML


def test_shareable_preset_url_and_local_preset_saving():
    assert 'id="preset-save"' in HTML and 'id="preset-share"' in HTML
    assert "localStorage" in HTML and "PRESET_KEY" in HTML
    assert "navigator.clipboard.writeText(location.href)" in HTML
    assert "This browser did not allow saving." in HTML


def test_noscript_summary_is_static_and_honest():
    start = HTML.index("<noscript>")
    block = HTML[start : HTML.index("</noscript>", start)]
    assert "without JavaScript" in block
    assert "adsb.lol" in block and "OpenSky Network" in block and "data.gov.il" in block
    assert "not live" in block and "not for navigation" in block
