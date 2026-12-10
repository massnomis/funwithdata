"""Hebrew isolation, confirmed bargains, banner names and map tooltips."""

from __future__ import annotations

import catalog as C
import data as D
import pandas as pd
import pytest
import ui


def test_bilingual_isolates_hebrew():
    out = str(ui.bilingual("Oranges", "תפוזים"))
    assert out.startswith("Oranges · <bdi")
    assert "תפוזים" in out
    assert str(ui.bilingual("", "תפוזים")).startswith("<bdi")
    assert str(ui.bilingual("Dimona", "Dimona")) == "Dimona"
    assert ui.plain_bilingual("Dimona", "דימונה") == "Dimona · ⁨דימונה⁩"


def test_place_does_not_repeat_the_town():
    html = str(ui.place("Super-Pharm", "סופר-פארם דימונה", "דימונה", "Dimona"))
    assert html.count("Dimona") == 1
    assert html.count("דימונה") == 1  # only inside the Hebrew store name
    # no English town: the Hebrew town is added only when the store name lacks it
    assert str(ui.place("X", "סופר-פארם דימונה", "דימונה", "")).count("דימונה") == 1
    assert str(ui.place("X", "תלפיות", "ירושלים", "")).count("ירושלים") == 1
    # NaN city (as in a pandas row) must not print "nan"
    assert "nan" not in str(ui.place("X", "תלפיות", float("nan"), float("nan")))


def test_agreeing_stores_counts_stores_near_the_same_price():
    df = pd.DataFrame(
        {
            "barcode": [1, 1, 1, 1, 2],
            "price": [5.0, 9.0, 9.4, 9.9, 3.0],
        }
    )
    got = C._agreeing_stores(df).tolist()
    assert got[0] == 1  # the lone 5.00 is not backed
    assert got[1] == 3 and got[2] == 3 and got[3] == 3  # 9.0 / 9.4 / 9.9 are within 10%
    assert got[4] == 1


def test_banner_names_are_short_and_whole():
    assert D._banner_name(7290027600007, 5, "", "")[1] == "Shufersal Be"
    sapir = D._banner_name(7290058156016, 8, "", "")[1]
    assert sapir == "Super Sapir franchise"
    assert len(D._banner_name(7290058156016, 12, "", "")[1]) < 20


def test_map_tooltip_slots_hide_empty_rows():
    f = ui.tip_fields("Title", [("Price", "₪5.00"), ("Town", "")], sub="")
    assert f["_t"] == "Title" and f["_sd"] == "none"
    assert f["_k0"] == "Price" and f["_d0"] == "block"
    assert f["_d1"] == "none"  # the empty Town row is hidden
    assert all(f[f"_d{i}"] == "none" for i in range(2, ui.TIP_ROWS))


def test_store_tip_has_names_price_and_freshness():
    row = {
        "store_name": "סופר-פארם דימונה",
        "store_en": "Super-Pharm, Dimona",
        "banner": "Super-Pharm",
        "brand": "Super-Pharm",
        "city": "דימונה",
        "city_en": "Dimona",
        "address": "הרצל 1",
        "feed_at": pd.Timestamp.now(tz="UTC") - pd.Timedelta(hours=3),
        "products": 12000.0,
    }
    f = ui.store_tip(row, price=6.0, median=5.0, date=pd.Timestamp("2026-12-01"))
    text = " ".join(str(v) for v in f.values())
    for needle in (
        "Super-Pharm, Dimona",
        "סופר-פארם דימונה",
        "₪6.00",
        "+20.0%",
        "1 Dec 2026",
        "3 h ago",
        "12,000",
    ):
        assert needle in text, needle


@pytest.mark.parametrize("name", ["שופרסל", "תפוזים"])
def test_has_english_is_false_for_hebrew_only(name):
    assert not ui.has_english(name)
    assert ui.has_english("CLIF חטיף")
