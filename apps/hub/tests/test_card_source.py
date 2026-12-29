"""Every hub card names its source, so a visitor can tell where a
project's numbers come from without opening it — and the two grocery
siblings, which share one feed, say which one to use for what."""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CATALOG = json.loads((ROOT / "sites.json").read_text(encoding="utf-8"))
PAGE = (ROOT / "index.html").read_text(encoding="utf-8")
SITES = {s["id"]: s for s in CATALOG["sites"]}


def test_every_card_has_a_source_line():
    assert SITES, "catalog must not be empty"
    for site in CATALOG["sites"]:
        source = (site.get("source") or "").strip()
        assert len(source) >= 20, f"{site['id']} card has no real source line"
        assert "http" not in source, f"{site['id']} source should be plain words"


def test_grocery_siblings_are_distinguished_on_the_card():
    basket = SITES["supermarket2"]["source"]
    explorer = SITES["supermarkets"]["source"]
    assert basket != explorer
    # Same feed, different job: the line must say which to use.
    assert "whole basket" in basket
    assert "browse by product" in explorer
    for line in (basket, explorer):
        assert "food chains" in line


def test_card_renders_source_escaped_under_description():
    assert 'class="site-src">${esc(t(\'source\'))}: <bdi>${esc(siteSource(site))}</bdi>' in PAGE
    assert ".site-src{" in PAGE
    # Description still renders, source line comes after it.
    assert PAGE.index('class="site-d"') < PAGE.index('class="site-src"')
