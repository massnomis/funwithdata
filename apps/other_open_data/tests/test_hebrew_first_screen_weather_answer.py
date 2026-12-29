"""other_open_data: Hebrew first screen, named-city weather answer, a11y CSS.

The first screen was English-only for an Israeli audience, and the
Weather tab showed a map/table with no answer for a named city. The
Overview now opens with a language-tagged RTL Hebrew purpose line,
Weather lets you pick your city by name and read its forecast first,
and tappable controls get 44px targets, visible focus and
reduced-motion respect.
"""

from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
APP = (ROOT / "app.py").read_text(encoding="utf-8")


def test_overview_opens_with_rtl_hebrew_purpose_line():
    overview = APP[APP.index("def tab_overview()"):APP.index("def tab_datagov")]
    intro = overview[:overview.index('st.subheader("Pick a topic")')]
    assert 'lang="he" dir="rtl"' in intro
    assert "נתונים פתוחים חיים מישראל" in intro
    assert "בחרו נושא למטה" in intro
    # Hebrew comes before the English explanation, both before the picker.
    assert intro.index('lang="he"') < intro.index("Unlike the dedicated")
    # Sibling difference and the mark-your-shortlist job survive, shorter.
    assert "do not have their own site yet" in intro
    assert "Pick a topic below" in intro


def test_hebrew_line_has_rtl_css():
    assert ".he-purpose {direction: rtl; text-align: right;" in APP


def test_weather_answers_for_a_named_city_before_map_and_table():
    weather = APP[APP.index("def tab_weather()"):APP.index("KNESSET_SETS")]
    assert 'st.selectbox("Your city / העיר שלכם"' in weather
    assert '"Jerusalem" in cities' in weather  # sensible default, else first
    assert '"Max °C"' in weather and '"Min °C"' in weather
    assert '"not provided"' in weather  # missing value said plainly, not guessed
    # The named-city answer is read before the map and the full table.
    assert weather.index("Your city") < weather.index("st.map(")
    assert weather.index("Your city") < weather.index("st.dataframe(display")
    # No extra source call for the answer: same fetched frame is reused.
    assert weather.count("safe(fetch_text") == 1


def test_picker_captions_ask_the_named_place_question():
    assert "What's the forecast in your city? Pick it by name" in APP
    assert "What is arnona per m² in your town?" in APP


def test_accessibility_css_targets_focus_and_motion():
    assert "button, [role=\"radio\"], [role=\"tab\"] {min-height: 44px;}" in APP
    assert ":focus-visible {outline: 3px solid currentColor" in APP
    assert "prefers-reduced-motion: reduce" in APP


def test_overview_renders_hebrew_and_picker_without_network():
    # Overview makes no source calls, so AppTest is offline-safe here.
    streamlit_testing = __import__("importlib").import_module(
        "streamlit.testing.v1")
    at = streamlit_testing.AppTest.from_file(
        str(ROOT / "app.py"), default_timeout=30).run()
    assert not at.exception, at.exception
    markdown = "\n".join(str(m.value) for m in at.markdown)
    assert 'lang="he" dir="rtl"' in markdown
    assert "נתונים פתוחים" in markdown
    labels = [b.label for b in at.button]
    assert any("Weather" in label for label in labels)
    assert any("Arnona" in label for label in labels)
