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
PREVIEW = ROOT / "preview.py"


def _shell_text() -> str:
    tree = ast.parse(PREVIEW.read_text(encoding="utf-8"))
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(
            isinstance(t, ast.Name) and t.id == "SHELL_TEXT" for t in node.targets
        ):
            return ast.literal_eval(node.value)
    raise AssertionError("SHELL_TEXT not defined in preview.py")


def test_shell_names_what_it_does_sources_and_scope():
    text = _shell_text()
    for needle in (
        "When each locality in Israel, the Golan Heights, the West Bank and the "
        "Gaza Strip was founded",
        "who lives there now",
        "Jewish, Arab, Druze, Bedouin and Palestinian towns, kibbutzim and moshavim",
        "CBS localities file via data.gov.il",
        "Wikidata (CC0)",
        "OpenStreetMap",
        "\u00a9 OpenStreetMap contributors, ODbL",
    ):
        assert needle in text, needle


def test_shell_dates_figures_honestly_without_a_hardcoded_date_or_count():
    text = _shell_text()
    assert "CBS gives a year, not a date" in text
    assert "no recorded founding year" in text
    assert "dates its localities file when it loads" in text
    assert "every figure carries its own source vintage" in text
    assert "not published for that place, never zero" in text
    # A static shell cannot know today's build date or locality count; it
    # must not hardcode one (or a year) that silently rots.
    assert not re.search(r"\b20\d\d\b", text)
    assert not re.search(r"\b\d{1,3},\d{3}\b", text)


def test_app_passes_shell_and_page_carries_retry_and_noscript():
    source = APP.read_text(encoding="utf-8")
    assert "site_polish.apply(preview.PREVIEW)" in source
    assert "shell=SHELL_TEXT" in PREVIEW.read_text(encoding="utf-8")
    preview = site_polish.Preview(
        title="Mapping Aliyah",
        description="When each locality was founded.",
        url="https://mappingaliya.ziondata.link",
        shell=_shell_text(),
    )
    page = site_polish.inject(
        '<!doctype html><html><head><title>Streamlit</title></head>'
        '<body><div id="root"></div></body></html>',
        preview,
    )
    assert "ziondata-shell" in page
    assert "CBS localities file" in page
    assert "try again" in page
    assert "<noscript>" in page
