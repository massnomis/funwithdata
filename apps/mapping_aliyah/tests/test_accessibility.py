"""Accessibility markup: language tags, legend semantics, real headings.

The interface language itself is unchanged; these tests pin the markup
that lets screen readers and bidi ordering treat Hebrew/Arabic place
names correctly, and the text routes around the hover-only map.
"""

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import mapdata  # noqa: E402


def test_tooltip_lines_split_hebrew_and_arabic_names():
    lines = mapdata.tooltip_lines({"name_he": "חיפה", "name_ar": "حيفا"})
    assert lines["tt_name_he"] == "חיפה"
    assert lines["tt_name_ar"] == "حيفا"
    # The combined plain-text line other callers use is unchanged.
    assert lines["tt_names"] == "חיפה · حيفا"
    only_he = mapdata.tooltip_lines({"name_he": "גבעת עוז"})
    assert only_he["tt_name_he"] == "גבעת עוז"
    assert only_he["tt_name_ar"] == ""
    neither = mapdata.tooltip_lines({})
    assert neither["tt_name_he"] == "" and neither["tt_name_ar"] == ""


@pytest.mark.skipif(not mapdata.DATA.exists(), reason="data not built")
def test_rendered_page_carries_language_and_legend_markup():
    from streamlit.testing.v1 import AppTest

    at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=60).run()
    assert not at.exception
    markdown = "\n".join(m.value for m in at.markdown)
    # Legend: labelled list, decorative swatches hidden from readers,
    # meaning carried by the text labels (already present) beside them.
    assert "aria-label='Map legend'" in markdown
    assert "aria-hidden='true'" in markdown
    # A visible focus outline is part of the page style.
    assert ":focus-visible" in markdown
    # Text route around the hover-only map, beside the map itself.
    captions = "\n".join(c.value for c in at.caption)
    assert "Place details picker under the map" in captions
    # The foundings chart carries a text description for readers.
    chart_specs = [str(e.spec) for e in at.get("vega_lite_chart")]
    assert any("places founded per year" in spec for spec in chart_specs), chart_specs


@pytest.mark.skipif(not mapdata.DATA.exists(), reason="data not built")
def test_place_card_names_carry_language_tags_and_real_headings():
    from streamlit.testing.v1 import AppTest

    df = mapdata.frame(mapdata.load())
    match = df[mapdata.matches_name(df, "Haifa")]
    if len(match) != 1:
        pytest.skip("Haifa is no longer a single search match")
    row = match.iloc[0]

    at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=60).run()
    search = next(t for t in at.text_input if t.label == "Find a place")
    search.set_value("Haifa").run()
    assert not at.exception
    markdown = "\n".join(m.value for m in at.markdown)
    if row["name_he"]:
        assert f'<span lang="he" dir="rtl">{row["name_he"]}</span>' in markdown
    if row["name_ar"]:
        assert f'<span lang="ar" dir="rtl">{row["name_ar"]}</span>' in markdown
    # Card sections are headings a reader can navigate by, not bold text.
    assert "### Place profile" in markdown
    assert "**Place profile" not in markdown


@pytest.mark.skipif(not mapdata.DATA.exists(), reason="data not built")
def test_print_table_has_caption_and_header_scope():
    from streamlit.testing.v1 import AppTest

    df = mapdata.frame(mapdata.load())
    keys = [str(k) for k in df["key"].head(2)]
    at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=60).run()
    tray = next(m for m in at.multiselect if m.label.startswith("Compare tray"))
    tray.select(keys[0]).run()
    tray = next(m for m in at.multiselect if m.label.startswith("Compare tray"))
    tray.select(keys[1]).run()
    print_toggle = next(t for t in at.toggle if t.label.startswith("Print view"))
    print_toggle.set_value(True).run()
    assert not at.exception
    markdown = "\n".join(m.value for m in at.markdown)
    assert "<caption>Compare places</caption>" in markdown
    assert "scope='col'" in markdown
    assert "scope='row'" in markdown
