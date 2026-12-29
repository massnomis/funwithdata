"""Hebrew Phase 1 i18n checks: dictionary parity, core Hebrew pins,
toggle/banner/lang-param logic. Static, no network."""

import re
from pathlib import Path

SITE = Path(__file__).resolve().parents[1]
APP = (SITE / "assets" / "app.js").read_text(encoding="utf-8")
INDEX = (SITE / "index.html").read_text(encoding="utf-8")
CSS = (SITE / "assets" / "site.css").read_text(encoding="utf-8")


def _dict_keys(lang):
    start = APP.index(f"\n    {lang}: {{")
    end = APP.index("\n    },", start) if lang == "en" else APP.index("\n    },\n  };", start)
    return re.findall(r'"([a-zA-Z0-9_.]+)":', APP[start:end])


def test_dictionary_key_parity():
    en, he = _dict_keys("en"), _dict_keys("he")
    assert len(en) == len(set(en)), "duplicate en keys"
    assert set(en) == set(he), set(en) ^ set(he)
    assert len(en) > 150


def test_hebrew_core_pins():
    for needle in (
        '"nav.streets": "רחובות חמים"',
        '"streets.sexyH": "שכונות מבוקשות · {name}"',
        '"home.hotTitle": "רחובות חמים ושכונות מבוקשות"',
        '"home.h1": "בכמה נמכרו דירות בישראל"',
        '"sample.care": "מבוסס על {n} עסקאות בלבד',
        '"trust.source": "רשומות עסקאות של רשות המסים',
        '"gate.failed": "הנתונים האלה לא נטענו.',
        '"englishOnly.note": "העמוד הזה באנגלית בינתיים."',
        '"nav.analyst": "ניתוח השקעות (באנגלית)"',
    ):
        assert needle in APP, needle
    # English names untouched in English UI.
    assert '"nav.streets": "Hot streets"' in APP
    assert "Sexy Neighbourhoods" in APP


def test_toggle_banner_and_lang_param():
    assert 'id="lang-toggle"' in INDEX
    assert 'id="lang-banner"' in INDEX and "hidden" in INDEX
    assert 'hreflang="he"' in INDEX and "?lang=he" in INDEX
    # ?lang wins, then storage, else English; banner never auto-switches.
    assert 'new URLSearchParams(location.search).get("lang")' in APP
    assert 'localStorage.getItem("nadlan-lang")' in APP
    assert 'localStorage.setItem("nadlan-lang", LANG)' in APP
    assert 'localStorage.getItem("nadlan-lang-banner") === "dismissed"' in APP
    assert "/^he\\b/i.test(navigator.language" in APP
    assert 'document.documentElement.dir = isHe() ? "rtl" : "ltr"' in APP
    assert 'document.documentElement.lang = LANG' in APP
    # Shell strings swap via data-i18n; route re-renders on switch.
    assert 'querySelectorAll("[data-i18n]")' in APP
    assert "if (rerender && S.meta) route();" in APP
    for key in ("nav.streets", "nav.compare", "nav.findTown", "footer.figures"):
        assert f'data-i18n="{key}"' in INDEX or f'data-i18n-aria="{key}"' in INDEX \
            or f'data-i18n-ph="{key}"' in INDEX, key


def test_plural_and_number_forms():
    assert '"עסקה אחת"' in APP and '"שתי עסקאות"' in APP
    assert "const salesWord = (n) =>" in APP
    assert "const daysWord = (n) =>" in APP
    # Hebrew shekel placement flips and is bidi-isolated.
    assert "\\u2066" in APP and " ₪\\u2069" in APP
    assert 'isHe() ? " למ\\"ר" : "/m²"' in APP


def test_english_only_surfaces_labelled():
    assert 'ENGLISH_ONLY_HEADS = new Set(["estimate", "analyst", "parcel", "saved", "about"])' in APP
    assert 'tr("englishOnly.note")' in APP


def test_rtl_css_audit():
    # Physical left/right only where centred (legend card).
    assert "margin-left" not in CSS and "margin-right" not in CSS
    assert "inset-inline-start: 12px" in CSS  # explorer controls mirror
    assert "inset-inline-end: 12px" in CSS  # explorer panel mirrors
    assert '[dir="rtl"] .chart { direction: ltr; }' in CSS  # time stays LTR
    assert "scaleX(-1)" in CSS  # ramps flip with their labels
