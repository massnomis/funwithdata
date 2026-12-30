"""Shared EN/HE core: defaults, fallback, direction, isolates and copy drift."""

import string
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from shared import i18n_core as core  # noqa: E402

COPIES = [ROOT / "apps" / "buses" / "i18n_core.py"]


def _fields(text: str) -> set:
    return {name for _, name, _, _ in string.Formatter().parse(text) if name}


def test_english_is_the_default():
    assert core.DEFAULT_LANG == "en"
    assert core.LANGS == ("en", "he")
    for junk in (None, "", "fr", "HE", 1, ["he"]):
        assert core.normalize_lang(junk) == "en"
    assert core.normalize_lang("he") == "he"


def test_dir_and_html_lang():
    assert (core.html_lang("he"), core.dir_for("he")) == ("he", "rtl")
    assert (core.html_lang("en"), core.dir_for("en")) == ("en", "ltr")
    assert (core.html_lang("junk"), core.dir_for("junk")) == ("en", "ltr")


def test_resolve_order_is_query_then_stored_then_english():
    assert core.resolve_lang("he", "en") == "he"
    assert core.resolve_lang("en", "he") == "en"
    assert core.resolve_lang(None, "he") == "he"
    assert core.resolve_lang("junk", "he") == "he"
    assert core.resolve_lang(None, None) == "en"
    assert core.resolve_lang("", "junk") == "en"


def test_common_table_has_key_and_placeholder_parity():
    en, he = core.COMMON["en"], core.COMMON["he"]
    assert set(en) == set(he)
    for key in ("language", "menu", "you_are_here", "loading", "retry", "source",
                "updated", "search", "close", "back", "home"):
        assert key in en, key
    for key in en:
        assert _fields(en[key]) == _fields(he[key]), key
        assert any("\u0590" <= ch <= "\u05ff" for ch in he[key]), key


def test_lookup_formats_and_falls_back_to_english():
    table = {"en": {"a": "{n} min", "b": "only English"}, "he": {"a": "{n} דק׳"}}
    assert core.lookup(table, "a", "he", n=3) == "3 דק׳"
    assert core.lookup(table, "a", "junk", n=3) == "3 min"
    assert core.lookup(table, "b", "he") == "only English"


def test_isolates():
    assert core.isolate("Egged") == "\u2068Egged\u2069"
    assert core.ltr("08:00") == "\u206608:00\u2069"
    assert core.ltr(15) == "\u206615\u2069"


def test_per_app_copies_have_not_drifted():
    source = Path(core.__file__).read_bytes()
    for copy in COPIES:
        assert copy.read_bytes() == source, f"{copy} drifted from shared/i18n_core.py"
