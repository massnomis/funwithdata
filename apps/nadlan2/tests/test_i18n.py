"""Hebrew i18n checks (Phase 1 core + Phase 2 estimate/parcel/About
summary + Phase 3 analyst/watchlist/saved): dictionary parity,
Hebrew pins, toggle/banner/lang-param logic, English-only
labelling (About only). Static, no network."""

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
        '"nav.analyst": "ניתוח השקעות"',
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


def test_trust_strip_screen_reader_label_is_translated():
    assert 'aria-label="Data trust summary" data-i18n-aria="trust.label"' in INDEX
    assert '"trust.label": "Data trust summary"' in APP
    assert '"trust.label": "תקציר אמינות הנתונים"' in APP


def test_plural_and_number_forms():
    assert '"עסקה אחת"' in APP and '"שתי עסקאות"' in APP
    assert "const salesWord = (n) =>" in APP
    assert "const daysWord = (n) =>" in APP
    # Hebrew shekel placement flips and is bidi-isolated.
    assert "\\u2066" in APP and " ₪\\u2069" in APP
    assert 'isHe() ? " למ\\"ר" : "/m²"' in APP


def test_english_only_surfaces_labelled():
    # Phase 3: analyst/watchlist/saved are Hebrew too, so the generic
    # English-only note is gone everywhere. About keeps its Hebrew
    # summary plus the full English text labelled as English (nav
    # label kept, since most of the page is still English).
    assert "ENGLISH_ONLY_HEADS" not in APP
    assert "englishOnly.note" not in APP
    assert "העמוד הזה באנגלית בינתיים" not in APP
    assert '"nav.estimate": "הערכת מחיר דירה"' in APP
    assert '"nav.parcel": "מכירות בחלקה אחת"' in APP
    assert '"nav.analyst": "ניתוח השקעות"' in APP
    assert "ניתוח השקעות (באנגלית)" not in APP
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


def test_hebrew_phase3_pins():
    for needle in (
        # analyst shell, tabs, calculator, deal stats
        '"an.tabAnalyse": "ניתוח"',
        '"an.tabWatch": "רשימת מעקב"',
        '"an.calcH": "מחשבון עסקה"',
        '"an.f.equity": "הון עצמי, %"',
        '"an.f.rate": "ריבית משכנתה, % לשנה"',
        '"an.capRate": "תשואה נטו (Cap rate)"',
        '"an.monthlyCFSub": "אחרי החזר משכנתה חודשי של {pay}"',
        '"an.verdictPos": "המסקנה לפי הנתונים שהזנתם: תזרים חיובי',
        '"an.sensH": "רגישות: תשואה על ההון, שנה ראשונה"',
        # comps, yield, momentum, risk
        '"an.compsH": "עסקאות סגורות דומות"',
        '"an.yieldH": "תשואה לפי יישוב"',
        '"an.yieldNote": "תשואת שכירות ברוטו לפי יישוב',
        '"an.momNote": "שינוי בחציון ₪ למ״ר ב{town}',
        '"an.riskH": "כרטיס סיכון"',
        '"an.riskArnona": "ארנונה (מס עירוני)"',
        # buy-vs-rent, scenarios, watchlist, saved
        '"an.bvrH": "לקנות מול לשכור ולהשקיע"',
        '"an.propsH": "השוואת 2–4 נכסים"',
        '"an.exampleProp": "נכס לדוגמה B (להמחשה — ערכו או מחקו)"',
        '"an.watchH": "רשימת מעקב (במכשיר הזה בלבד)"',
        '"an.watchEmpty": "עדיין לא נשמר כלום.',
        '"sv.title": "חיפוש שמור"',
        '"sv.checkBtn": "בדקו עסקאות חדשות"',
        '"sv.noNew": "אין עסקאות חדשות מאז {date}."',
    ):
        assert needle in APP, needle
    # English values verbatim, Hebrew glosses included, so the
    # English analyst/watchlist/saved UI renders unchanged.
    for needle in (
        '"an.tabAnalyse": "Analyse · <bdi lang=\\"he\\" dir=\\"rtl\\">ניתוח</bdi>"',
        '"an.calcH": "Deal calculator · <span lang=\\"he\\" dir=\\"rtl\\">מחשבון עסקה</span>"',
        '"an.f.price": "Price, ₪ <span class=\\"an-he\\" lang=\\"he\\" dir=\\"rtl\\">מחיר</span>"',
        '"an.defaultsNote": "Defaults are illustrative examples (Dec 2026)',
        '"an.watchH": "Watchlist (this device only)',
        '"an.exampleProp": "Example property B (illustrative — edit or clear)"',
        '"sv.title": "Saved search"',
        '"sv.checkBtn": "Check for new sales"',
    ):
        assert needle in APP, needle
    # Surfaces render through the dictionary, not inline English.
    for needle in ('tr("an.lede")', 'tr("an.prefill"', 'tr("an.verdictPos"',
                   'tr("an.yieldNote"', 'tr("an.momNote"', 'tr("an.riskNote")',
                   'tr("an.compsSummary"', 'tr("an.bvrFraming")',
                   'tr("an.propsNote")', 'tr("an.watchFoot"',
                   'tr("sv.h1"', 'tr("sv.newSince"', 'defaultsNote()'):
        assert needle in APP, needle
    # CSV exports keep English headers/labels for compatibility.
    for needle in ('"town", "town_he", "code", "median_ils_per_m2"',
                   '"date", "price_ils", "area_m2"',
                   '["field", "value", "note"]',
                   '"Purchase tax + fees, % of price (your assumption)"'):
        assert needle in APP, needle


def test_phase3_plural_and_bidi_forms():
    for needle in ('"עסקה דומה אחת"', '"שתי עסקאות דומות"',
                   '"עסקה סגורה אחת"', '"שתי עסקאות סגורות"',
                   '"עסקה חדשה אחת"', '"שתי עסקאות חדשות"',
                   '"יישוב אחד"', '"שני יישובים"',
                   "const compsWord = (n) =>",
                   "const closedWord = (n) =>",
                   "const newSalesWord = (n) =>",
                   "const townsWord = (n) =>",
                   "compsWord(d.total)", "closedWord(stats.n)",
                   "newSalesWord(c.new_sales)", "townsWord(below)",
                   "yearsWord(m.span)", "yearsWord(bvr.holdYears)"):
        assert needle in APP, needle
    # Percent/number bidi isolation on analyst surfaces; quarter
    # labels Hebrew with the year kept LTR-readable.
    assert "const pctIso = (v) => isoNum(pct(v));" in APP
    assert "isoNum(`${v.toFixed(2)}%`)" in APP
    assert "רבעון ${m[2]} ${m[1]}" in APP
    # Yield ramp flips with its labels in RTL.
    assert '[dir="rtl"] .yield-ramp' in CSS
