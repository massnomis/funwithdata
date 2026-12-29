"""Hebrew is announced as Hebrew; decoration stays out of assistive tech."""

import ui


def test_hebrew_wrappers_carry_lang():
    assert "lang='he'" in str(ui.rtl("חלב"))
    assert "dir='rtl'" in str(ui.rtl("חלב"))
    assert "lang='he'" in str(ui.bdi("דימונה"))
    assert "lang='he'" in str(ui.bilingual("Dimona", "דימונה"))
    assert "lang='he'" in str(ui.place("Shufersal", "שופרסל דימונה", "דימונה", "Dimona"))


def test_breakdown_tags_only_hebrew():
    html = str(ui.breakdown_table([
        {"item": "חלב 3%", "qty": 1, "unit": "", "line": 7.35,
         "typical_line": 7.9, "status": "מבצע"},
        {"item": "Milk 3%", "qty": 2, "unit": "", "line": 14.7,
         "typical_line": None, "status": "shelf price"},
    ]))
    assert html.count("lang='he'") == 2
    assert html.count("dir='auto'") == 2


def test_decoration_hidden_from_assistive_tech():
    assert "aria-hidden='true'" in str(ui.chip("Open now", "#0f7a45"))
    assert "Open now" in str(ui.chip("Open now", "#0f7a45"))


def test_focus_visible_css_present():
    css = ui._CSS if hasattr(ui, "_CSS") else open(ui.__file__).read()
    assert ":focus-visible" in css
