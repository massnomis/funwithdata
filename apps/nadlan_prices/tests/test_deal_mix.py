"""Deal kinds: what Pro prices, and what it leaves out (partial shares, parking, storage, ...)."""

import deal_mix
import deals as dealmod
import pandas as pd


def test_home_kinds_match_what_pro_prices():
    assert deal_mix.category("דירה בבית קומות", whole=True) == "priced"
    assert deal_mix.category("מגורים", whole=True) == "priced"
    assert deal_mix.category("קוטג' חד משפחתי", whole=True) == "priced"
    # A detached house that deals.apartments() does not keep is not priced either.
    assert deal_mix.category("בית בודד", whole=True) == "other"


def test_parking_storage_business_land_are_separate():
    assert deal_mix.category("חניה", whole=True) == "parking"
    assert deal_mix.category("מחסנים", whole=True) == "storage"
    assert deal_mix.category("משרד", whole=True) == "business"
    assert deal_mix.category("קרקע", whole=True) == "land"
    assert deal_mix.category("בניין", whole=True) == "building"
    assert deal_mix.category("משהו אחר", whole=True) == "other"


def test_partial_share_wins_over_nature():
    assert deal_mix.category("דירה בבית קומות", whole=False) == "partial"
    assert deal_mix.category("חניה", whole=False) == "partial"


def test_mix_table_counts_and_medians():
    raw = pd.DataFrame(
        {
            "date": ["2026-01-01"] * 5,
            "amount": [2_000_000, 2_200_000, 300_000, 500_000, 1_000_000],
            "nature": ["דירה בבית קומות", "מגורים", "חניה", "מחסנים", "דירה בבית קומות"],
            "area_sqm": [90, 100, 12, 20, 80],
            "portion_fraction": [1.0, 1.0, 1.0, 1.0, 0.5],
        }
    )
    table = deal_mix.mix_table(raw).set_index("Kind")
    priced = table.loc["Homes priced in Pro"]
    assert priced["Deals"] == 2
    assert priced["Median sale ₪"] == 2_100_000
    assert priced["Used in Pro"] == "Yes"
    assert table.loc["Parking", "Deals"] == 1
    assert table.loc["Storage", "Deals"] == 1
    assert table.loc["Partial share of a home", "Deals"] == 1
    assert table.loc["Parking", "Used in Pro"] == "No"


def test_mix_table_agrees_with_pro_home_filter():
    """Every home kind Pro's own filter keeps is counted as priced here."""
    natures = ["דירה", "דירת גן", "דופלקס", "פנטהאוז", "דירה בבניין", "קוטג' טורי", "מגורים"]
    frame = pd.DataFrame({"nature": natures})
    kept = set(dealmod.apartments(frame)["nature"])
    priced = {n for n in natures if deal_mix.category(n, whole=True) == "priced"}
    assert priced == kept


def test_empty_frame_gives_an_empty_table():
    table = deal_mix.mix_table(
        pd.DataFrame(columns=["date", "amount", "nature", "area_sqm", "portion_fraction"])
    )
    assert list(table["Deals"]) == [] or table["Deals"].sum() == 0
