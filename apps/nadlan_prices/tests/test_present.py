import sqlite3
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import deals
import geo
import present as pr
from over_deals import SCHEMA


def test_money_counts_and_missing():
    assert pr.money(5_782_200) == "₪5.78M"
    assert pr.money(782_345) == "₪782K"
    assert pr.money(7500, rent=True) == "₪7,500"
    assert pr.money(None) == pr.money(float("nan")) == "–"
    assert pr.count(78345) == "78,345" and pr.count(None) == "–"
    assert pr.pct(2.66) == "+2.7%" and pr.pct(float("nan")) == "–"
    assert pr.ratio(1.331) == "×1.33"


def test_one_date_format():
    assert pr.day("2026-09-17") == "17 Sep 2026"
    assert pr.day("20-08-2026") == "20 Aug 2026"  # the source's own format
    assert pr.day(pd.Timestamp("2026-12-07T22:41:45Z")) == "7 Dec 2026"
    assert pr.day("2026-12-08T09:59:12+00:00") == "8 Dec 2026"
    assert pr.day(None) == "–" and pr.day(pd.NaT) == "–"
    assert pr.month("2026-03") == "Mar 2026"


def test_all_sizes_note_labels_published_and_recorded_deal_figures():
    note = pr.all_sizes_note(3_531_200, 3_825_400, 0.26, 4_934_469, 4_091_809)
    assert "₪3.53M" in note and "₪3.83M" in note
    assert "₪4.93M" in note and "₪4.09M" in note
    assert "26%" in note and "median" in note
    ordinary = pr.all_sizes_note(2_000_000, 1_600_000, 0.1, 2_100_000, 1_950_000)
    assert "can move differently from each size" in ordinary


def test_hebrew_is_isolated_so_numbers_keep_their_place():
    line = f"₪5.78M — {pr.town('קיסריה')}"
    assert line.startswith("₪5.78M")
    assert pr.FSI + "קיסריה" + pr.PDI in line
    assert pr.iso("Haifa") == "Haifa"  # nothing to isolate
    assert pr.iso("") == ""


def test_english_names_with_hebrew_second():
    assert pr.english("תל אביב -יפו") == "Tel Aviv - Yafo"
    assert pr.english("תל אביב - יפו") == "Tel Aviv - Yafo"  # spelling variants meet
    assert pr.town("ירושלים").startswith("Jerusalem · ")
    assert pr.town("יישוב שאין לו שם") == pr.LRM + pr.iso(
        "יישוב שאין לו שם"
    )  # no English: Hebrew only, LTR line
    assert pr.neighbourhood("צהלה", "תל אביב -יפו") == (
        f"{pr.LRM}Zahala · {pr.iso('צהלה')}, {pr.town('תל אביב -יפו')}"
    )
    assert pr.district("חיפה") == f"Haifa · {pr.iso('חיפה')}"
    assert pr.district("Israel") == f"Israel · {pr.iso('ישראל')}"


def test_tooltip_is_plain_text_with_every_field_set():
    props = pr.tooltip("Haifa · חיפה", [("Deals", "3,402")], ("Price", "₪2.1M"), "footer", "sub")
    assert props["title"] == "Haifa · חיפה" and props["hv"] == "₪2.1M" and props["hk"] == "Price:"
    assert (
        props["k0"] == "Deals:"
        and props["v0"] == "3,402"
        and props["k1"] == ""
        and props["v9"] == ""
    )
    assert all(f"{{{k}}}" in pr.TIP_HTML for k in props)  # the template uses each property
    assert "<" not in "".join(props.values())  # values are text, never markup


def test_default_picks_prefer_big_towns_that_have_data():
    f = pd.DataFrame(
        {
            "name": ["אבו גוש", "אבו סנאן", "חיפה", "ירושלים", "תל אביב -יפו", "עומר"],
            "price": [None, None, 1.0, 2.0, 3.0, 4.0],
            "deals_n": [0, 0, 10, 20, 30, 5],
        }
    )
    chosen = pr.default_picks(f, "settlement", 3)
    assert [f.loc[i, "name"] for i in chosen] == ["תל אביב -יפו", "ירושלים", "חיפה"]
    f2 = f.drop(index=[2, 3, 4])  # none of the big three: falls back to places with a price
    assert [f2.loc[i, "name"] for i in pr.default_picks(f2, "settlement", 3)] == ["עומר"]
    assert pr.default_picks(f.iloc[:2], "settlement", 3) == []


def _conn():
    conn = sqlite3.connect(":memory:")
    conn.executescript(SCHEMA)
    rows = []
    for k in range(40):
        rows.append(
            (
                f"2026-09-{1 + k % 17:02d}",
                2e6,
                2e6,
                "דירה בבית קומות",
                90,
                3.0 + k % 2,
                2000,
                1,
                2e4,
                "קיסריה",
                "1",
                "1",
                "1",
                "000",
                "x",
            )
        )
    for _ in range(3):
        rows.append(
            (
                "2026-08-01",
                2e6,
                2e6,
                "דירה",
                90,
                4.0,
                2000,
                1,
                2e4,
                "*נופית*",
                "1",
                "1",
                "1",
                "000",
                "x",
            )
        )
    rows.append(
        ("2024-01-01", 2e6, 2e6, "דירה", 90, 4.0, 2000, 1, 2e4, "קיסריה", "1", "1", "1", "000", "x")
    )
    conn.executemany("INSERT INTO deals VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)", rows)
    return conn


def test_deal_counts_cover_the_last_twelve_months_only():
    counts, newest = deals.counts_last_year(_conn())
    assert newest == "2026-09-17"
    assert counts[("קיסריה", "all")] == 40  # the 2024 deal is outside the window
    assert counts[("נופית", "all")] == 3  # asterisks in the source name do not split a town
    assert deals.deal_count(counts, "קיסריה", "3") == 20
    assert deals.deal_count(counts, "קיסריה", "5") == 0
    assert deals.deal_count(counts, "עירשאיןלהדילים", "all") is None  # unknown town, not zero
    assert deals.MIN_DEALS["all"] > counts[("נופית", "all")]  # a 3-deal place is too small to rank


def test_partial_shares_are_left_out_of_counts_and_medians():
    conn = _conn()
    conn.execute(
        "INSERT INTO deals VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
        (
            "2026-09-10",
            200_000,
            200_000,
            "דירה",
            100,
            4.0,
            2000,
            0.1,
            20_000,
            "קיסריה",
            "1",
            "1",
            "1",
            "000",
            "share",
        ),
    )
    counts, _ = deals.counts_last_year(conn)
    assert counts[("קיסריה", "all")] == 40  # the 10% share is not a sale of the flat
    loaded = deals.load(conn, __import__("datetime").date(2026, 9, 1))
    assert "share" not in set(loaded["addresses"].fillna(""))
    assert (loaded["amount"] == 200_000).sum() == 0


def test_deal_count_accepts_a_name_the_tax_authority_cut_short():
    counts = {("מודיעיןמכביםרעות", "all"): 80}
    assert deals.deal_count(counts, "מודיעיןמכביםרע", "all") == 80


def test_choropleth_carries_tooltip_properties():
    bnd = {
        "type": "FeatureCollection",
        "features": [
            {
                "type": "Feature",
                "properties": {"key": "חיפה", "name": "חיפה"},
                "geometry": {"type": "Point", "coordinates": [0, 0]},
            }
        ],
    }
    towns = pd.DataFrame({"settlement_name": ["חיפה"], "label": ["חיפה"], "id": [1]}, index=[7])
    fc = geo.choropleth(
        towns, pd.Series([1.0], index=[7]), bnd, False, str, tips={7: {"title": "Haifa"}}
    )
    assert fc["features"][0]["properties"]["title"] == "Haifa"
