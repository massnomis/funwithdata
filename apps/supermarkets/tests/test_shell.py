"""The static first-screen shell: what the page says before JavaScript runs."""

from __future__ import annotations

import ast
import re
from pathlib import Path

import site_polish

APP = Path(__file__).resolve().parents[1] / "app.py"


def _shell_text() -> str:
    tree = ast.parse(APP.read_text(encoding="utf-8"))
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(
            isinstance(t, ast.Name) and t.id == "SHELL_TEXT" for t in node.targets
        ):
            return ast.literal_eval(node.value)
    raise AssertionError("SHELL_TEXT not defined in app.py")


def test_shell_names_what_it_does_source_and_scope():
    text = _shell_text()
    for needle in (
        "Israel's grocery prices, in the open",
        "every Israeli chain and store",
        "price a whole basket",
        "files every Israeli food chain must publish daily",
        "Open Israeli Supermarkets API",
        "shelf prices, before club and coupon discounts",
        "Basket Map",
        "supermarket2.ziondata.link",
    ):
        assert needle in text, needle


def test_shell_dates_prices_honestly_without_a_hardcoded_date():
    text = _shell_text()
    assert "dates its prices by when the chain feed was published" in text
    assert "feeds that go silent are left out" in text
    assert "can still be out of date" in text
    # A static shell cannot know today's collection date; it must not
    # hardcode one (or a year) that silently rots.
    assert not re.search(r"\b20\d\d\b", text)


def test_app_passes_shell_and_page_carries_retry_and_noscript():
    source = APP.read_text(encoding="utf-8")
    assert "shell=SHELL_TEXT" in source
    preview = site_polish.Preview(
        title="Supermarket Explorer · Israel's grocery prices",
        description="Grocery prices, stores and promotions from every Israeli chain, "
        "by product, town and season.",
        url="https://supermarkets.ziondata.link",
        shell=_shell_text(),
    )
    page = site_polish.inject(
        '<!doctype html><html><head><title>Streamlit</title></head>'
        '<body><div id="root"></div></body></html>',
        preview,
    )
    assert "ziondata-shell" in page
    assert "Open Israeli Supermarkets API" in page
    assert "try again" in page
    assert "<noscript>" in page
