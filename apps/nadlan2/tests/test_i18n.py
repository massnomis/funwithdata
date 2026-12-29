"""Hebrew i18n checks (Phase 1 core + Phase 2 estimate/parcel/About
summary): dictionary parity, Hebrew pins, toggle/banner/lang-param
logic, English-only labelling. Static, no network."""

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
    # Phase 2: estimate/parcel are Hebrew; analyst/watchlist stay
    # English with the Hebrew note. About gets a Hebrew summary plus
    # the full English text labelled as English (nav label kept,
    # since most of the page is still English).
    assert 'ENGLISH_ONLY_HEADS = new Set(["analyst", "saved"])' in APP
    assert 'tr("englishOnly.note")' in APP
    assert '"nav.estimate": "הערכת מחיר דירה"' in APP
    assert '"nav.parcel": "מכירות בחלקה אחת"' in APP
    assert "הערכת מחיר דירה (באנגלית)" not in APP
    assert "מכירות בחלקה אחת (באנגלית)" not in APP
    assert '"nav.analyst": "ניתוח השקעות (באנגלית)"' in APP
    assert '"nav.about": "על הנתונים (באנגלית)"' in APP


def test_hebrew_phase2_pins():
    for needle in (
        # estimate + monthly payment + comparable sales
        '"est.title": "הערכת מחיר דירה"',
        '"est.lede": "נתון גס מחציון המחיר למ״ר',
        '"pay.title": "תשלום חודשי"',
        '"est.compsH": "עסקאות דומות"',
        '"est.confHighNote": "10 עסקאות דומות ומעלה"',
        '"est.weakGuide": "פחות מחמש עסקאות דומות',
        '"sale.colPpm": "₪ למ״ר"',
        # parcel
        '"pcl.title": "מכירות בחלקה אחת"',
        '"pcl.lede": "ראו את הדירות שנמכרו בחלקה אחת.',
        '"pcl.unitCol": "יחידה (תת־חלקה)"',
        '"pcl.foot": "רשומות העסקאות מזהות את היחידה',
        '"pcl.liveH": "כל המכירות בחלקה הזאת"',
        # About Hebrew summary
        '"aboutSum.h": "תקציר בעברית"',
        '"aboutSum.source": "כל מכירה היא רשומת עסקה שפרסמה רשות המסים',
        '"aboutSum.closed": "עסקאות שנסגרו בלבד: מחירי מכירה מוצהרים, לא מחירי ביקוש.',
        '"aboutSum.counted": "דירות ובתים בלבד',
        '"aboutSum.reliable": "נתון ליישוב מתפרסם מ־5 עסקאות תקינות',
        '"aboutSum.englishH": "ההסבר המלא, באנגלית"',
    ):
        assert needle in APP, needle
    # English strings verbatim in the dictionary (English UI unchanged).
    for needle in (
        '"est.title": "Estimate a home price"',
        '"est.button": "Estimate"',
        '"pay.title": "Monthly payment"',
        '"est.compsH": "Comparable sales"',
        '"pcl.title": "Sales on one plot"',
        '"pcl.lookup": "Look up"',
        '"pcl.recentH": "Most recent sales"',
        '"about.h1": "About the data"',
    ):
        assert needle in APP, needle
    # Surfaces render through the dictionary, not inline English.
    for needle in ('tr("est.title")', 'tr("est.lede"', 'tr("pay.onLoan"',
                   'tr("est.compsSummary"', 'tr("pcl.lede")',
                   'tr("pcl.matchSummary"', 'tr("pcl.liveSummary"',
                   'tr("aboutSum.what")', 'tr("aboutSum.reliable"'):
        assert needle in APP, needle
    # Full English About kept, wrapped/labelled only in Hebrew UI;
    # licence text not translated.
    assert "<h2>Licence and attribution</h2>" in APP
    assert '<div lang="en" dir="ltr">' in APP
    assert "const summary = isHe() ?" in APP


def test_phase2_plural_and_bidi_forms():
    for needle in ('"שתי חלקות"', '"חלקה אחת"', '"שני מבנים"',
                   '"שנה אחת"', '"שנתיים"',
                   "const parcelsWord = (n) =>",
                   "const buildingsPhrase = (n) =>",
                   "const yearsWord = (n) =>",
                   "salesWord(p.n)", "salesWord(comps.length)",
                   "salesWord(d.count)", "parcelsWord(hits.length)"):
        assert needle in APP, needle
    # Bidi-isolated factors/percentages and Hebrew m² in sale tables.
    assert "const isoNum = (v) =>" in APP
    assert "isoNum(areaF.toFixed(2))" in APP
    assert "const sqm = (n) =>" in APP and "sqm(r[2])" in APP and "sqm(s[2])" in APP


def test_rtl_css_audit():
    # Physical left/right only where centred (legend card).
    assert "margin-left" not in CSS and "margin-right" not in CSS
    assert "inset-inline-start: 12px" in CSS  # explorer controls mirror
    assert "inset-inline-end: 12px" in CSS  # explorer panel mirrors
    assert '[dir="rtl"] .chart { direction: ltr; }' in CSS  # time stays LTR
    assert "scaleX(-1)" in CSS  # ramps flip with their labels
