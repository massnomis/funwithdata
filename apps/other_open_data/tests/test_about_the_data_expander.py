"""other_open_data: provenance/caveats collapse under 'About the data'.

The trust strip and Overview used to spend the phone first screen on
long provenance text before any data or topic was reachable. A one-line
summary stays visible; the full text lives in collapsed expanders.
"""

from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _app() -> str:
    return (ROOT / "app.py").read_text(encoding="utf-8")


def test_trust_strip_is_one_line_summary_plus_expander():
    app = _app()
    strip = app[app.index("def trust_strip()"):app.index("def source_line")]
    # Summary keeps the Checked honesty on the first screen...
    assert "**Checked** is when" in strip
    assert "not the source’s publication date" in strip
    # ...and the full provenance is inside a collapsed expander.
    assert 'st.expander(' in strip
    assert '"About the data — source, checked time, coverage and caveats"' in strip
    for field in ("**Source:**", "**Data as of:**", "**Coverage:**", "**Caveat:**"):
        assert strip.index(field) > strip.index("st.expander(")


def test_overview_picker_comes_before_about_the_data():
    app = _app()
    overview = app[app.index("def tab_overview()"):app.index("def tab_datagov")]
    assert overview.index('st.subheader("Pick a topic")') < overview.index(
        '"About the data — honest-data rules, sources, licences and caveats"')
    # The honest-data info box no longer sits above the picker...
    assert "st.info(" not in overview
    # ...but its rules survive inside the expander, with the index credit.
    assert "**Honest-data rules:** nothing here is faked" in overview
    assert "Israel-Open-Data-Resources" in overview
    assert 'st.subheader("About this data")' not in app


def test_overview_intro_is_short_and_says_how_this_differs():
    app = _app()
    overview = app[app.index("def tab_overview()"):app.index("def tab_datagov")]
    intro = overview[:overview.index('st.subheader("Pick a topic")')]
    assert "Unlike the dedicated ziondata.link sites" in intro
    assert "do not have their own site yet" in intro
    assert "Pick a topic below" in intro
