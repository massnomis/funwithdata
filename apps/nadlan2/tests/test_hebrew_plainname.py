"""Hebrew fallback (34 towns with no English name) must be marked.

HTML contexts wrap it via nameEn() in <bdi lang="he" dir="rtl">;
text-only contexts (title, aria-label, option text, SVG title,
plain-text messages) use plainNameIso() bidi isolates. Datalist
values, CSV rows, editable scenario names and sort/search keys stay
plain on purpose: isolates there would break matching or pollute data.
"""
import json
import re
from pathlib import Path

SITE = Path(__file__).resolve().parents[1]
APP = (SITE / "assets" / "app.js").read_text(encoding="utf-8")
SHELL = (SITE / "index.html").read_text(encoding="utf-8")


def test_some_towns_really_have_no_english_name():
    towns = json.loads((SITE / "data" / "towns.json").read_text(encoding="utf-8"))
    rows = towns["towns"] if isinstance(towns, dict) else towns
    assert sum(1 for t in rows if not t.get("en")) == 34


def test_name_en_wraps_hebrew_fallback():
    assert 'const nameEn = (t) => (isHe()' in APP
    assert '(t.en ? esc(t.en) : `<bdi lang="he" dir="rtl">${esc(t.he)}</bdi>`)' in APP


def test_no_unwrapped_plain_name_in_html_contexts():
    for line in APP.splitlines():
        if "esc(plainName(" in line:
            # Only the datalist line may keep it: goToTown matches values exactly.
            assert "<option value=" in line and "town-list" not in line, line
            assert 'value="${esc(plainName(t))}"' in line, line


def test_text_only_contexts_use_bidi_isolates():
    assert r"const plainNameIso = (t) => (isHe() ? `\u2067${t.he}\u2069` : (t.en || `\u2067${t.he}\u2069`));" in APP
    for needle in (
        "setTitle(plainNameIso(t))",
        'tr("town.hoodMapLabel", { name: esc(plainNameIso(t)) })',
        'tr("streets.noneTown", { name: plainNameIso(town)',
        'tr("streets.noneWindow", { name: plainNameIso(town) })',
        "name: plainNameIso(t)",
        "esc(plainNameIso(t))",
    ):
        assert needle in APP, needle


def test_csv_and_editable_names_stay_plain():
    # Isolates in downloads / user-editable fields would pollute the data.
    assert '["Town prefill", plainName(town),' in APP
    # Editable scenario name: plain town name, no bidi isolates.
    assert '{ name: tr("an.propMedianName", { town: isHe() ? town.he : plainName(town) }),' in APP
    assert "return [plainName(t), t.he," in APP


def test_search_inputs_align_typed_hebrew():
    for needle in ('id="find-input"', 'id="hero-input"', 'id="exp-search"', 'id="pcl-addr"'):
        line = next(l for l in (SHELL + APP).splitlines() if needle in l)
        assert 'dir="auto"' in line, line


def test_hot_streets_name_kept():
    assert "Hot streets" in SHELL and "Sexy Neighbourhoods" in APP
