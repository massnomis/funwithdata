"""Hebrew/RTL toggle: English stays the default, Hebrew is one tap away,
every catalog listing has Hebrew card copy, and status is never colour alone."""

from __future__ import annotations

import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CATALOG = json.loads((ROOT / "sites.json").read_text(encoding="utf-8"))
PAGE = (ROOT / "index.html").read_text(encoding="utf-8")
HEBREW = re.compile(r"[\u0590-\u05ff]")


def _he_sites_block() -> str:
    start = PAGE.index("const HE_SITES = {")
    return PAGE[start:PAGE.index("};", start)]


def test_english_is_the_default_and_nojs_page_is_unchanged():
    assert '<html lang="en" dir="ltr">' in PAGE
    assert "get('lang') === 'he' ? 'he' : 'en'" in PAGE
    pre_script = PAGE[:PAGE.index("<script>")]
    assert "Open-data projects about Israel" in pre_script
    assert "What is ziondata.link?" in pre_script


def test_toggle_is_a_real_button_with_pressed_state_and_url_param():
    assert 'id="lang-toggle"' in PAGE
    assert 'type="button"' in PAGE[PAGE.index('id="lang-toggle"') - 80:PAGE.index('id="lang-toggle"') + 200]
    assert "aria-pressed" in PAGE
    assert "Switch to Hebrew" in PAGE
    assert "searchParams.set('lang', 'he')" in PAGE
    assert "searchParams.delete('lang')" in PAGE
    # Focus stays on the toggle: it is outside the rebuilt <main>.
    assert PAGE.index('id="lang-toggle"') < PAGE.index('<main id="main">')


def test_switching_sets_lang_and_dir_rtl():
    assert "document.documentElement.lang = lang" in PAGE
    assert "document.documentElement.dir = lang === 'he' ? 'rtl' : 'ltr'" in PAGE
    assert "inset-inline-start" in PAGE  # logical, mirrors under RTL


def test_every_catalog_listing_has_hebrew_name_desc_and_source():
    block = _he_sites_block()
    for site in CATALOG["sites"]:
        m = re.search(rf"\b{re.escape(site['id'])}:\{{name:'([^']+)', desc:'([^']+)', source:'([^']+)'\}}", block)
        assert m, f"{site['id']} has no Hebrew card copy"
        for field in m.groups():
            assert HEBREW.search(field), f"{site['id']} Hebrew field has no Hebrew: {field!r}"


def test_hebrew_hero_nav_and_status_strings_exist():
    for needle in ("פרויקטי נתונים פתוחים על ישראל", "אוטובוסים", "קניות",
                   "מתחילים כאן", "חוקר מעמיק", "גיל הנתונים לא ידוע",
                   "לא מגיב", "עודכן", "רענון", "דלגו לאתרים"):
        assert needle in PAGE, needle
    # English status contract is untouched.
    assert "redirect:'Redirecting'" in PAGE
    assert "Age unknown" in PAGE


def test_status_is_never_colour_alone():
    assert "const STATE_ICON" in PAGE
    for glyph in ("'✓'", "'✕'", "'!'", "'?'"):
        assert glyph in PAGE
    assert 'class="state-icon" aria-hidden="true"' in PAGE
    assert "stateIcon(ageUnknown(site) ? 'age-unknown' : st)" in PAGE


def test_bidi_isolation_for_names_and_sources():
    assert "<bdi>${esc(siteName(site))}</bdi>" in PAGE
    assert "<bdi>${esc(siteSource(site))}</bdi>" in PAGE


def _he_note_patterns() -> list:
    start = PAGE.index("const HE_NOTES = [")
    block = PAGE[start:PAGE.index("\n  ];", start)]
    return [re.compile(p) for p in re.findall(r"\[/(\^.*?\$)/, ", block)]


def test_every_fixed_server_label_and_note_segment_has_hebrew():
    patterns = _he_note_patterns()
    for text in (
        "feed ok", "feed running late", "few or no buses reporting", "upstream not answering",
        "health check failed", "health check did not answer", "reports ~2 min old",
        "unreadable", "freshness not published", "live bus feed ok",
        "live bus feed running late since 2026-12-23T13:00:00+00:00",
        "live bus feed unhealthy since 2026-12-23T13:00:00+00:00", "median bus report 78s old",
        "pipeline healthy", "pipeline unknown", "30 of 33 chain feeds fresh",
        "age is of the newest file", "deal archive snapshot", "deals through 2026-08-01",
        "66 of 78 chain feeds fresh, 8 no data, 2 stale", "age is median chain feed",
        "deals-through date unreadable", "deals-through date is in the future",
        "deals-through date is 143 days old (limit 120)", "live feed delayed", "live feed down",
    ):
        assert any(p.search(text) for p in patterns), text


def test_server_notes_and_section_labels_are_translated_client_side():
    assert PAGE.count("serverText(info") == 4
    assert "if (lang !== 'he' || !text) return text || '';" in PAGE
    assert "מקורות הנתונים במבט מהיר" in PAGE and "מה זה האתר הזה" in PAGE


def test_fallback_is_explicit_for_untranslated_listings():
    assert "HE_SITES[site.id]?.name) || site.name" in PAGE
    assert "HE_SITES[site.id]?.desc) || site.desc" in PAGE
    assert "HE_SITES[site.id]?.source) || site.source" in PAGE
