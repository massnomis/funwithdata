import numpy as np
import pandas as pd
import pytest
import street_ranks as sr

NEWEST = pd.Timestamp("2026-10-01")


def _sale(
    town="A", street="הרצל", ppm=100.0, months_ago=1, helka="1", code="1", amount=3_000_000.0
):
    return {
        "settlement": town,
        "settlement_code": code,
        "date": NEWEST - pd.DateOffset(months=months_ago),
        "ppm": ppm,
        "addresses": f"{street}; other" if street else None,
        "amount": amount,
        "gush": "10",
        "helka": helka,
        "area_sqm": 60.0,
        "rooms": 3.0,
    }


def _deals(rows):
    df = pd.DataFrame(rows)
    if df.empty:
        return df
    df["date"] = pd.to_datetime(df["date"])
    return df.reset_index(drop=True)


def _no_hood(group, code, town):
    return pd.Series([None] * len(group), index=group.index, dtype=object)


def _hood_by_helka(mapping):
    def fn(group, code, town):
        return group["helka"].map(lambda h: mapping.get(h))

    return fn


# -- names -----------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "raw, expected",
    [
        ("שד' בן גוריון", "שד בן גוריון"),
        ("שדרות בן גוריון", "שד בן גוריון"),
        ("שד בן גוריון", "שד בן גוריון"),
        ("שד׳ בן גוריון", "שד בן גוריון"),
        ("שד. בן גוריון", "שד בן גוריון"),
        ("שדרת בן גוריון", "שד בן גוריון"),
        ("רח׳  הרצל ", "רח הרצל"),
        ("רחוב הרצל", "רח הרצל"),
        ("ככר  רבין", "כיכר רבין"),
        ("כיכר רבין", "כיכר רבין"),
        ("הרב קוק", "הרב קוק"),
        ("שד'", "שד"),
    ],
)
def test_normalize_street_spellings(raw, expected):
    assert sr.normalize_street(raw) == expected


@pytest.mark.parametrize("raw", [None, "", "   ", float("nan")])
def test_normalize_street_empty(raw):
    assert sr.normalize_street(raw) is None


def test_with_street_drops_house_number_and_normalises():
    df = pd.DataFrame({"addresses": ["שדרות בן גוריון 12; הרצל 4", None, "  "]})
    out = sr.with_street(df)
    assert out["street"].tolist()[0] == "שד בן גוריון"
    assert pd.isna(out["street"].tolist()[1])
    assert pd.isna(out["street"].tolist()[2])


# -- maths -----------------------------------------------------------------------------------


def test_premium_pct():
    assert sr.premium_pct(110, 100) == pytest.approx(10.0)
    assert sr.premium_pct(80, 100) == pytest.approx(-20.0)
    assert np.isnan(sr.premium_pct(np.nan, 100))
    assert np.isnan(sr.premium_pct(100, np.nan))
    assert np.isnan(sr.premium_pct(100, 0))


def test_median_and_quartiles_for_a_street():
    rows = [
        _sale(street="הרצל", ppm=p, helka=str(i))
        for i, p in enumerate([10, 20, 30, 40, 50, 60, 70, 80])
    ]
    t = sr.street_table(_deals(rows), 24, newest=NEWEST, hood_fn=_no_hood)
    row = t.iloc[0]
    assert row["sales"] == 8
    assert row["median_ppm"] == pytest.approx(45.0)
    assert row["q25_ppm"] == pytest.approx(27.5)
    assert row["q75_ppm"] == pytest.approx(62.5)


def test_town_median_uses_all_priced_sales_not_only_addressed_ones():
    rows = [_sale(street="הרצל", ppm=100, helka=str(i)) for i in range(4)]
    rows += [_sale(street=None, ppm=200, helka=f"x{i}") for i in range(4)]
    t = sr.street_table(_deals(rows), 24, newest=NEWEST, hood_fn=_no_hood)
    row = t[t["street"].eq("הרצל")].iloc[0]
    assert row["town_median_ppm"] == pytest.approx(150.0)
    assert row["premium_town_pct"] == pytest.approx((100 / 150 - 1) * 100)


def test_unpriced_sales_are_not_counted():
    rows = [_sale(ppm=100, helka=str(i)) for i in range(3)] + [_sale(ppm=np.nan, helka="z")]
    t = sr.street_table(_deals(rows), 24, newest=NEWEST, hood_fn=_no_hood)
    assert t.iloc[0]["sales"] == 3


def test_window_excludes_older_sales():
    rows = [_sale(ppm=100, months_ago=5, helka=str(i)) for i in range(3)]
    rows += [_sale(ppm=100, months_ago=20, helka=f"o{i}") for i in range(2)]
    rows += [_sale(ppm=100, months_ago=30, helka=f"p{i}") for i in range(4)]
    d = _deals(rows)
    assert sr.street_table(d, 12, newest=NEWEST, hood_fn=_no_hood).iloc[0]["sales"] == 3
    assert sr.street_table(d, 24, newest=NEWEST, hood_fn=_no_hood).iloc[0]["sales"] == 5
    assert sr.street_table(d, 36, newest=NEWEST, hood_fn=_no_hood).iloc[0]["sales"] == 9


def test_invalid_window_is_refused():
    with pytest.raises(ValueError):
        sr.street_table(_deals([_sale()]), 18, newest=NEWEST, hood_fn=_no_hood)


def test_neighbourhood_is_where_most_of_the_street_sales_fall():
    rows = [
        _sale(street="הרצל", ppm=100, helka="h1"),
        _sale(street="הרצל", ppm=110, helka="h2"),
        _sale(street="הרצל", ppm=120, helka="h3"),
        _sale(street="הרצל", ppm=90, helka="h9"),
        _sale(street="אחר", ppm=400, helka="h1"),  # another street, same neighbourhood
    ]
    hoods = {"h1": "צפון", "h2": "צפון", "h3": "דרום", "h9": None}
    t = sr.street_table(_deals(rows), 24, newest=NEWEST, hood_fn=_hood_by_helka(hoods))
    row = t[t["street"].eq("הרצל")].iloc[0]
    assert row["neighbourhood"] == "צפון"
    # hood_sales is the hood's true total (2 on this street + 1 on אחר),
    # the population the hood median rests on -- not this street's count.
    assert row["hood_sales"] == 3


def test_hood_premium_uses_all_town_sales_in_that_neighbourhood():
    rows = [_sale(street="הרצל", ppm=100, helka=f"a{i}") for i in range(8)]
    rows += [_sale(street="אחר", ppm=200, helka=f"b{i}") for i in range(4)]
    hoods = {**{f"a{i}": "N" for i in range(8)}, **{f"b{i}": "N" for i in range(4)}}
    t = sr.street_table(_deals(rows), 24, newest=NEWEST, hood_fn=_hood_by_helka(hoods))
    row = t[t["street"].eq("הרצל")].iloc[0]
    # neighbourhood median over the 12 sales (8 x 100, 4 x 200) is 100
    assert row["hood_median_ppm"] == pytest.approx(100.0)
    assert row["premium_hood_pct"] == pytest.approx(0.0)


def test_neighbourhood_tie_breaks_by_name():
    rows = [_sale(street="הרצל", ppm=100, helka="p"), _sale(street="הרצל", ppm=100, helka="q")]
    t = sr.street_table(
        _deals(rows), 24, newest=NEWEST, hood_fn=_hood_by_helka({"p": "ב", "q": "א"})
    )
    assert t.iloc[0]["neighbourhood"] == "א"


def test_street_with_no_neighbourhood_has_no_hood_premium():
    rows = [_sale(street="הרצל", ppm=100, helka=str(i)) for i in range(3)]
    t = sr.street_table(_deals(rows), 24, newest=NEWEST, hood_fn=_no_hood)
    row = t.iloc[0]
    assert row["neighbourhood"] is None or pd.isna(row["neighbourhood"])
    assert np.isnan(row["premium_hood_pct"])


def test_spellings_merge_into_one_street():
    rows = [
        _sale(street="שד' בן גוריון", ppm=100, helka="1"),
        _sale(street="שדרות בן גוריון", ppm=200, helka="2"),
    ]
    t = sr.street_table(_deals(rows), 24, newest=NEWEST, hood_fn=_no_hood)
    assert len(t) == 1
    assert t.iloc[0]["street"] == "שד בן גוריון"
    assert t.iloc[0]["sales"] == 2


# -- minimum sample rule ---------------------------------------------------------------------


def _street_with(n, name="הרצל", town="A"):
    return [_sale(town=town, street=name, ppm=100 + i, helka=f"{name}{i}") for i in range(n)]


def test_minimum_sales_default_is_eight():
    rows = _street_with(7, "שבע") + _street_with(8, "שמונה")
    t = sr.street_table(_deals(rows), 24, newest=NEWEST, hood_fn=_no_hood)
    kept = sr.meets_minimum(t, sr.DEFAULT_MIN_SALES)
    assert sorted(kept["street"]) == ["שמונה"]


@pytest.mark.parametrize("requested, expected_kept", [(3, 5), (5, 5), (30, 30), (45, 30)])
def test_minimum_sales_is_clamped_to_five_to_thirty(requested, expected_kept):
    assert sr.clamp_min_sales(requested) == expected_kept


def test_minimum_below_range_still_applies_the_floor():
    rows = _street_with(4, "ארבע") + _street_with(5, "חמש")
    t = sr.street_table(_deals(rows), 24, newest=NEWEST, hood_fn=_no_hood)
    kept = sr.meets_minimum(t, 1)  # clamped to 5
    assert sorted(kept["street"]) == ["חמש"]


def test_town_streets_ranks_only_qualifying_streets_highest_first():
    rows = []
    for i in range(8):
        rows.append(_sale(street="יקר", ppm=300, helka=f"y{i}"))
        rows.append(_sale(street="זול", ppm=50, helka=f"z{i}"))
    rows += [_sale(street="קטן", ppm=900, helka=f"k{i}") for i in range(3)]
    t = sr.street_table(_deals(rows), 24, newest=NEWEST, hood_fn=_no_hood)
    ts = sr.town_streets(t, "A", 8)
    assert ts["street"].tolist() == ["יקר", "זול"]
    assert ts["rank"].tolist() == [1, 2]


def test_top_streets_spans_towns_and_limits_to_n():
    rows = []
    for town, price in [("A", 100), ("B", 300), ("C", 200)]:
        rows += [_sale(town=town, street="מסילה", ppm=price, helka=f"{town}{i}") for i in range(8)]
    t = sr.street_table(_deals(rows), 24, newest=NEWEST, hood_fn=_no_hood)
    top = sr.top_streets(t, 8, n=2)
    assert top["settlement"].tolist() == ["B", "C"]
    assert top["rank"].tolist() == [1, 2]


# -- recent sales ----------------------------------------------------------------------------


def test_sales_on_lists_one_street_newest_first_within_window():
    rows = [
        _sale(street="הרצל", ppm=100, months_ago=1, helka="a"),
        _sale(street="בן יהודה", ppm=100, months_ago=2, helka="b"),
        _sale(street="הרצל", ppm=120, months_ago=3, helka="c"),
        _sale(street="הרצל", ppm=130, months_ago=30, helka="d"),
        _sale(town="B", street="הרצל", ppm=999, months_ago=1, helka="e"),
    ]
    out = sr.sales_on(sr.window_sales(_deals(rows), 24), "A", "הרצל")
    assert out["ppm"].tolist() == [100, 120]
    assert out["date"].is_monotonic_decreasing


def test_sales_on_respects_the_limit():
    rows = [_sale(ppm=100 + i, months_ago=1, helka=str(i)) for i in range(10)]
    assert len(sr.sales_on(sr.window_sales(_deals(rows), 24), "A", "הרצל", limit=4)) == 4


# -- empty cases -----------------------------------------------------------------------------


def test_empty_deals_give_an_empty_table_with_the_columns():
    t = sr.street_table(pd.DataFrame(), 24, hood_fn=_no_hood)
    assert t.empty
    assert list(t.columns) == sr.STREET_COLUMNS


def test_all_sales_without_address_give_no_streets():
    rows = [_sale(street=None, ppm=100, helka=str(i)) for i in range(10)]
    t = sr.street_table(_deals(rows), 24, newest=NEWEST, hood_fn=_no_hood)
    assert t.empty
    assert sr.empty_message(t, 8) == "No sales with a street address in this window yet."


def test_missing_town_and_too_high_minimum_say_why():
    rows = _street_with(9)
    t = sr.street_table(_deals(rows), 24, newest=NEWEST, hood_fn=_no_hood)
    assert sr.town_streets(t, "Nowhere", 8).empty
    assert sr.empty_message(t, 8, "Nowhere") is not None
    assert sr.town_streets(t, "A", 30).empty
    assert "Lower the minimum" in sr.empty_message(t, 30, "A")
    assert sr.empty_message(t, 8, "A") is None


def test_top_streets_empty_table_is_empty():
    assert sr.top_streets(pd.DataFrame(columns=sr.STREET_COLUMNS), 8).empty


def test_sales_on_empty_deals_is_empty():
    assert sr.sales_on(sr.window_sales(pd.DataFrame(), 24), "A", "הרצל").empty


def test_dear_streets_are_red_and_cheap_ones_green_solid():
    frame = pd.DataFrame({"p": [-40.0, 0.0, 40.0]})
    styles = sr._style_premium(frame, "p")["p"]
    rgb = [[int(v) for v in style.split("(")[1].split(")")[0].split(",")] for style in styles]
    assert rgb[0][1] > rgb[0][0] and rgb[2][0] > rgb[2][1]  # cheap green, dear red
    assert all("rgba" not in style for style in styles)  # solid, no tint wash


def test_sexy_neighbourhoods_ranked_hottest_first_with_min_sales():
    # hood_sales is the hood total repeated on every street row in it:
    # H1's 7 appears twice and must count once (not 14); H3's true total
    # is 2, repeated three times, so summing (6) would wrongly pass the
    # >=5 gate -- the gate is on the true total, so H3 stays out.
    table = pd.DataFrame(
        {
            "settlement": ["T", "T", "T", "T", "T", "T", "X"],
            "neighbourhood": ["H1", "H1", "H2", "H3", "H3", "H3", "H9"],
            "hood_median_ppm": [30000.0, 30000.0, 50000.0, 20000.0, 20000.0, 20000.0, 90000.0],
            "hood_sales": [7, 7, 6, 2, 2, 2, 99],
        }
    )
    out = sr.sexy_neighbourhoods(table, "T")
    assert out["neighbourhood"].tolist() == ["H2", "H1"]  # dearest first, H3 <5 true sales out
    assert out["hood_sales"].tolist() == [6, 7]
    html = sr._sexy_hoods_html(out, "T")
    assert "Sexy Neighbourhoods" in html and "50,000" in html and "rgb(" in html


# -- one name, several streets ---------------------------------------------------------------


def _line(helkas, lon, step=0.004):
    """Parcels in a row, ``step`` degrees (about 380 m) apart."""
    return {(10, h): (lon + i * step, 32.0) for i, h in enumerate(helkas)}


def _split(rows, spots, hoods=None):
    hood_fn = _hood_by_helka(hoods) if hoods else _no_hood
    return sr.window_sales(_deals(rows), 24, NEWEST, hood_fn, lambda code: spots)


def test_two_streets_with_one_name_are_separate_rows():
    rows = [_sale(ppm=100.0, helka="1")] * 5 + [_sale(ppm=300.0, helka="2")] * 3
    spots = {(10, 1): (35.0, 32.0), (10, 2): (35.05, 32.0)}  # 4.7 km apart
    t = sr.summarise(_split(rows, spots, {"1": "East", "2": "West"}))
    assert dict(zip(t["street"], t["median_ppm"], strict=True)) == {
        "הרצל": 100.0,
        "הרצל (West)": 300.0,
    }
    assert t["town_median_ppm"].eq(100.0).all()  # the town's baseline does not move


def test_a_long_street_with_sales_along_it_stays_whole():
    helkas = [str(i) for i in range(1, 12)]
    d = _split([_sale(helka=h) for h in helkas], _line([int(h) for h in helkas], 35.0))
    assert d["street"].unique().tolist() == ["הרצל"]


def test_split_groups_without_a_neighbourhood_or_with_the_same_one_get_a_number():
    rows = [_sale(helka="1")] * 4 + [_sale(helka="2")] * 3 + [_sale(helka="3")] * 2
    spots = _line([1, 2, 3], 35.0, step=0.05)
    assert set(_split(rows, spots)["street"]) == {"הרצל", "הרצל (2)", "הרצל (3)"}
    named = _split(rows, spots, {"1": "East", "2": "West", "3": "West"})
    assert set(named["street"]) == {"הרצל", "הרצל (West)", "הרצל (West, 3)"}


def test_a_sale_without_a_position_stays_with_the_main_street():
    rows = [_sale(helka="1")] * 3 + [_sale(helka="2")] + [_sale(helka="99")]
    d = _split(rows, {(10, 1): (35.0, 32.0), (10, 2): (35.05, 32.0)})
    assert d.loc[d["helka"].eq("99"), "street"].tolist() == ["הרצל"]


def test_same_name_in_two_towns_is_not_a_split():
    rows = [_sale(town="A", helka="1"), _sale(town="B", helka="2")]
    d = _split(rows, {(10, 1): (35.0, 32.0), (10, 2): (35.5, 32.0)})
    assert d["street"].tolist() == ["הרצל", "הרצל"]


def test_zoom_options_are_the_mapped_streets_with_their_towns():
    # Nation scope: the picker must offer the top streets themselves
    # (town, street), so a pick can zoom the nationwide map; town scope
    # offers that town's streets the same way.
    frame = pd.DataFrame(
        {"settlement": ["A", "B", "A"], "street": ["הרצל", "הרצל", "אחר"]}
    )
    assert sr._zoom_options(frame) == [None, ("A", "הרצל"), ("B", "הרצל"), ("A", "אחר")]
    assert sr._zoom_label(None, nationwide=True) == "(none)"
    assert sr._zoom_label(("B", "הרצל"), nationwide=False) == "הרצל"
    assert "הרצל" in sr._zoom_label(("B", "הרצל"), nationwide=True)
