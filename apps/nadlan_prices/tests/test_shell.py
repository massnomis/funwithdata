"""The static first-screen shell: what the page says before JavaScript runs."""

from __future__ import annotations

import ast
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import site_polish  # noqa: E402

APP = ROOT / "app.py"


def _shell_text() -> str:
    tree = ast.parse(APP.read_text(encoding="utf-8"))
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(
            isinstance(t, ast.Name) and t.id == "SHELL_TEXT" for t in node.targets
        ):
            return ast.literal_eval(node.value)
    raise AssertionError("SHELL_TEXT not defined in app.py")


def test_shell_names_what_it_does_sources_and_licences():
    text = _shell_text()
    for needle in (
        "What homes in Israel really sold for",
        "average sale prices and rents by town and neighbourhood",
        "history since 1998",
        "declared closed sale prices and reported rents",
        "Israel Tax Authority (nadlan.gov.il)",
        "republished by over.org.il",
        "OpenStreetMap contributors (ODbL)",
        "mitar.co.il (CC BY 4.0)",
        "Central Bureau of Statistics",
        "Nadlan 2",
        "nadlan2.ziondata.link",
        "medians instead of averages",
    ):
        assert needle in text, needle


def test_shell_dates_figures_honestly_without_a_hardcoded_date_or_count():
    text = _shell_text()
    assert "Asking prices are not closing prices" in text
    assert "an average is not an appraisal" in text
    assert "too few sales are shown without a figure, never guessed" in text
    assert "refreshes its figures about once a month" in text
    assert "shows the release and data-as-of dates when it loads" in text
    # A static shell cannot know today's release date or coverage count; it
    # must not hardcode one (or a current-era year) that silently rots.
    assert not re.search(r"\b20\d\d\b", text)
    assert not re.search(r"\b\d{1,3},\d{3}\b", text)


def test_app_passes_shell_and_page_carries_retry_and_noscript():
    source = APP.read_text(encoding="utf-8")
    assert "shell=SHELL_TEXT" in source
    preview = site_polish.Preview(
        title="Israel Property Prices",
        description="Home prices across Israel.",
        url="https://nadlan.ziondata.link",
        shell=_shell_text(),
    )
    page = site_polish.inject(
        '<!doctype html><html><head><title>Streamlit</title></head>'
        '<body><div id="root"></div></body></html>',
        preview,
    )
    assert "ziondata-shell" in page
    assert "Israel Tax Authority" in page
    assert "try again" in page
    assert "<noscript>" in page
