"""Instant catalogue matches behind the typed search (no upstream call)."""

from __future__ import annotations

import catalog as C
import pandas as pd
import pytest


@pytest.fixture
def catalogue(monkeypatch):
    df = pd.DataFrame(
        {
            "barcode": [1, 2, 3, 4],
            "name": ["שוקולד חלב", "חלב טרי 3%", "חלב סויה", "לחם אחיד"],
            "category": ["sweets", "dairy", "dairy", "bread"],
            "stores": [900, 1200, 300, 800],
            "typical": [5.0, 7.35, 9.9, 6.0],
        }
    )
    monkeypatch.setattr(C, "products", lambda: df)
    return df


def test_names_starting_with_term_come_first(catalogue):
    got = C.search_catalogue("חלב")
    # "חלב טרי" and "חלב סויה" start with the term; chocolate merely
    # contains it, so it ranks last despite selling in more stores.
    assert got["barcode"].tolist() == [2, 3, 1]


def test_no_match_and_blank_term_are_empty(catalogue):
    assert C.search_catalogue("במבה").empty
    assert C.search_catalogue("  ").empty


def test_limit_and_missing_catalogue(catalogue, monkeypatch):
    assert len(C.search_catalogue("חלב", limit=2)) == 2
    monkeypatch.setattr(C, "products", lambda: pd.DataFrame())
    assert C.search_catalogue("חלב").empty
