"""Headline/deal labels and licence terms sit beside the figures they describe."""

from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
APP = (ROOT / "app.py").read_text(encoding="utf-8")
README = (ROOT / "README.md").read_text(encoding="utf-8")


def test_national_headline_carries_period_source_release_and_sample_basis():
    for needle in (
        "published average, last 12 months",
        "Israel Tax Authority (nadlan.gov.il) · ",
        "Averages from the {RELEASE} release, gathered",
        "{pr.day(cover['last_fetched'])}; the source does not publish",
        "sales behind this average. Asking prices are not closing prices.",
        "Data as of {NEWEST}",
    ):
        assert needle in APP, needle


def test_town_card_carries_source_release_date_and_recorded_count():
    for needle in (
        "Israel Tax Authority release {RELEASE} · data as of {NEWEST}",
        "sales count behind the average not published",
        "recorded sales{where} ",
        "in a year{size}",
        "Recorded sales count not available",
    ):
        assert needle in APP, needle


def test_deal_lists_state_different_sales_with_count_and_median():
    # Place explorer "Latest sales" and Resale deals > Sales list.
    assert APP.count("cover different ") == 2
    assert "recorded deals in the last 12 months " in APP
    assert "all apartment sizes){median}" in APP
    assert "recorded deals in the last {period} months" in APP


def test_about_states_licence_or_unknown_for_each_source():
    for needle in (
        "no licence is claimed for these figures",
        "No open reuse licence was found on nadlan.gov.il",
        "over.org.il's docs say use is open for any",
        "no named\n      licence is stated there",
        "© OpenStreetMap contributors (ODbL)",
        "require prior written consent to copy or publish it beyond",
        "CBS open licence",
        "CC BY 4.0",
        "Licence as\n      published on data.gov.il for that dataset",
        "Same over.org.il terms as the resale deals above",
        "The OpenStreetMap part is ODbL",
    ):
        assert needle in APP, needle


def test_readme_licence_table_covers_named_sources():
    assert "## Sources, licence and reuse" in README
    for needle in (
        "Israel Tax Authority, nadlan.gov.il",
        "over.org.il",
        "GovMap deal layer",
        "ODbL, © OpenStreetMap contributors",
        "Israel Mapping Center",
        "CC BY 4.0",
        "Licence as published on data.gov.il",
        "Central Bureau of Statistics",
        "No open reuse licence found on nadlan.gov.il",
        "CBS open licence (version 2.1, 3 Jan 2016)",
        "prior written consent",
        "no sales count behind the published average",
    ):
        assert needle in README, needle


def test_banner_hebrew_is_wrapped_rtl():
    assert (
        "<p class='he-under' lang='he' dir='rtl'>שני אתרי נדל״ן" in APP
    )
