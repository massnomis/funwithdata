"""Hebrew/RTL chrome: string coverage, lang/dir selection, freshness wording.

English is the default and its freshness wording is pinned byte-for-byte, so
the toggle changes nothing for existing visitors until they choose עברית.
"""

import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import i18n  # noqa: E402
from modes import live_traffic  # noqa: E402

HEBREW = range(0x590, 0x600)


def _has_hebrew(text: str) -> bool:
    return any(ord(ch) in HEBREW for ch in text)


def test_every_english_string_has_a_hebrew_twin():
    assert set(i18n.STRINGS["en"]) == set(i18n.STRINGS["he"])
    for key, hebrew in i18n.STRINGS["he"].items():
        assert hebrew.strip(), key
        # Source names/URLs stay Latin inside the footer and banner, but the
        # sentence around them is Hebrew.
        assert _has_hebrew(hebrew), key


def test_format_placeholders_match_between_languages():
    import string

    fields = lambda s: {name for _, name, _, _ in string.Formatter().parse(s) if name}  # noqa: E731
    for key in i18n.STRINGS["en"]:
        assert fields(i18n.STRINGS["en"][key]) == fields(i18n.STRINGS["he"][key]), key


def test_lang_and_dir_selection_defaults_to_english_ltr():
    assert i18n.DEFAULT_LANG == "en"
    assert i18n.normalize_lang(None) == "en"
    assert i18n.normalize_lang("fr") == "en"
    assert i18n.normalize_lang("he") == "he"
    assert (i18n.html_lang("en"), i18n.dir_for("en")) == ("en", "ltr")
    assert (i18n.html_lang("he"), i18n.dir_for("he")) == ("he", "rtl")
    assert (i18n.html_lang("junk"), i18n.dir_for("junk")) == ("en", "ltr")


def test_lookup_falls_back_to_english():
    assert i18n.t("headline", "he") != i18n.t("headline", "en")
    assert i18n.t("headline", "junk") == i18n.t("headline", "en")
    assert i18n.t("minutes_short", "he", m=10).startswith("10")


def test_page_and_section_titles_translate_and_pass_through():
    assert i18n.page_title("Live map", "he") == "מפה חיה"
    assert i18n.page_title("Live map", "en") == "Live map"
    assert i18n.page_title("Some future page", "he") == "Some future page"
    assert i18n.section_title("Plan a trip", "he") != "Plan a trip"
    assert i18n.section_title("", "he") == ""


def _freshness(lang: str, **over) -> str:
    fetched = pd.Timestamp("2026-12-29 08:00:00", tz="Asia/Jerusalem")
    newest = fetched - pd.Timedelta(seconds=45)
    kwargs = dict(lookback_min=10, paused=False, lang=lang)
    kwargs.update(over)
    return live_traffic.freshness_line(fetched, newest, **kwargs)


def test_english_freshness_wording_is_unchanged():
    assert _freshness("en") == (
        "Positions reported up to 07:59:15 Israel time (45 s ago) · checked "
        "08:00:00 · last 10 min · updates automatically every 15 seconds"
    )
    assert _freshness("en", tail_n=24, older_n=3, paused=True) == (
        "Positions reported up to 07:59:15 Israel time (45 s ago) · +24 not "
        "heard from in 5–10 min · +3 not heard from in over 10 min · checked "
        "08:00:00 · last 10 min · auto-updates paused"
    )


def test_hebrew_freshness_line_is_hebrew_with_isolated_times():
    line = _freshness("he", tail_n=24, typical_age_s=180)
    assert _has_hebrew(line)
    assert "07:59:15" in line and "08:00:00" in line
    # Times/counts are bidi-isolated so they read left-to-right in the RTL line.
    assert "\u206607:59:15\u2069" in line
    assert "Positions reported" not in line
    assert "not heard" not in line


def test_future_dated_report_is_flagged_in_both_languages():
    fetched = pd.Timestamp("2026-12-29 08:00:00", tz="Asia/Jerusalem")
    newest = fetched + pd.Timedelta(seconds=90)
    en = live_traffic.freshness_line(fetched, newest, 10, paused=False)
    he = live_traffic.freshness_line(fetched, newest, 10, paused=False, lang="he")
    assert "in the future - feed clock ahead" in en
    assert _has_hebrew(he) and "0 s ago" not in he


def test_age_text_rounding_matches_english():
    assert i18n.age_text(45, "en") == "45 s ago"
    assert i18n.age_text(150, "en") == "2 min ago"
    assert _has_hebrew(i18n.age_text(45, "he"))
    assert _has_hebrew(i18n.age_text(150, "he"))


def test_footer_follows_selected_language():
    from ui_components import footer_html

    en = footer_html("en")
    assert "Live positions run a minute or two behind" in en
    assert "All projects" in en
    assert not _has_hebrew(en)
    # Default and junk values are English, never Hebrew.
    assert footer_html() == en
    assert footer_html("junk") == en
    he = footer_html("he")
    assert _has_hebrew(he)
    assert "Live positions" not in he
    assert "Open Bus Stride API" in he  # source name stays Latin


def test_feed_state_messages_follow_language():
    from api_client import StrideTimeoutError

    at = pd.Timestamp("2026-12-29 09:15:30", tz="Asia/Jerusalem")
    error = StrideTimeoutError("x")
    for text in (
        live_traffic.stale_banner_text(18 * 60, at, 30, lang="he"),
        live_traffic.empty_feed_text(30, at, "he"),
        live_traffic.feed_failed_text(error, at, at, lang="he"),
        live_traffic.feed_failed_text(error, at, lang="he"),
    ):
        assert _has_hebrew(text)
        assert "\u206609:15:30\u2069" in text
        assert "vehicle" not in text
    assert live_traffic.empty_feed_text(30, at, "junk") == live_traffic.empty_feed_text(30, at)


def test_translated_titles_keep_explicit_addresses():
    # A page without url_path would take its address from the title, which now
    # changes with the language.
    import ast

    source = (Path(__file__).resolve().parents[1] / "app.py").read_text(encoding="utf-8")
    pages = [
        node
        for node in ast.walk(ast.parse(source))
        if isinstance(node, ast.Call) and getattr(node.func, "attr", "") == "Page"
    ]
    assert len(pages) >= 11
    for node in pages:
        assert "url_path" in {kw.arg for kw in node.keywords}


def test_app_footer_uses_the_toggles_language_not_session_state():
    # Regression pin: footer(current_lang()) re-read session state after
    # nav.run() and a stale Hebrew footer survived in English mode live.
    # The footer must take the same `lang` the banner/brand/menu use.
    from pathlib import Path

    source = (Path(__file__).resolve().parents[1] / "app.py").read_text(encoding="utf-8")
    assert "footer(lang)" in source
    assert "footer(current_lang())" not in source
