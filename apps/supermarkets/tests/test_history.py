import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import data as D  # noqa: E402
import produce  # noqa: E402
import wholesale as W  # noqa: E402

TODAY = pd.Timestamp("2026-12-10 14:00")


def _rec(store, chain, updated, shelf, *, current=False, key="tomato", name="עגבניה"):
    """One raw price record as the pricing run collects it (current_only=false)."""
    return {
        "key": key,
        "barcode": 7290000000001 if chain == "A" else 7290000000002,
        "name": name,
        "basis": "kg",
        "amount": 1.0,
        "chain_id": chain,
        "store_id": store,
        "shelf": shelf,
        "current": current,
        "updated": updated,
    }


def _raw():
    """Four stores. Store 1 cut its price on 1 Dec; store 4's first record is on 5 Dec."""
    rows = [
        _rec("a1", "A", "2026-11-01T08:00:00Z", 8.0),
        _rec("a1", "A", "2026-12-01T08:00:00Z", 6.0, current=True),
        _rec("a2", "A", "2026-11-02T08:00:00Z", 7.0, current=True),
        _rec("b1", "B", "2026-11-03T08:00:00Z", 5.0, current=True),
        _rec("b2", "B", "2026-12-05T08:00:00Z", 9.0, current=True),
    ]
    return pd.DataFrame(rows)


def test_summarise_rows_is_unchanged_by_the_split():
    df = produce._summarise_rows(_raw())
    a1 = df[df["store_id"] == "a1"].iloc[0]
    assert a1["price"] == 6.0
    assert a1["prev_price"] == 8.0
    assert len(df) == 4


def test_rebuild_days_carries_each_store_price_forward():
    clean = produce._clean_rows(_raw())
    df = produce._summarise_clean(clean)
    out = produce._rebuild_days(clean, df, TODAY, days=60)
    # 30 Nov: a1 still at 8, a2 at 7, b1 at 5 (b2 not yet on record). 3 of 4 stores.
    nov30 = out["2026-11-30"]["tomato|kg"]
    assert nov30["typical"] == 7.0 and nov30["cheapest_chain"] == 5.0
    assert nov30["stores"] == 3 and nov30["rebuilt"] is True
    assert set(nov30["chains"].values()) == {5.0, 7.5}
    # 2 Dec: a1 has cut to 6.
    assert out["2026-12-02"]["tomato|kg"]["typical"] == 6.0
    # 6 Dec: all four stores.
    assert out["2026-12-06"]["tomato|kg"]["stores"] == 4
    # Today is the live snapshot's, never rebuilt.
    assert "2026-12-10" not in out
    assert "2026-12-09" in out


def test_rebuild_days_skips_days_with_too_few_stores():
    clean = produce._clean_rows(_raw())
    df = produce._summarise_clean(clean)
    out = produce._rebuild_days(clean, df, TODAY, days=60)
    # Before 3 Nov only one or two of today's four stores had a price: not a fair median.
    assert "2026-11-01" not in out
    assert "2026-11-02" not in out
    assert "2026-11-03" in out


def test_rebuild_days_respects_the_window():
    clean = produce._clean_rows(_raw())
    df = produce._summarise_clean(clean)
    out = produce._rebuild_days(clean, df, TODAY, days=5)
    assert min(out) == "2026-12-05"


def test_merge_history_never_replaces_a_recorded_day():
    hist = {
        "2026-12-08": {"tomato|kg": {"typical": 7.5, "cheapest_chain": 5.5, "stores": 4}},
        "2026-12-07": {
            "tomato|kg": {"typical": 1.0, "cheapest_chain": 1.0, "stores": 1, "rebuilt": True}
        },
    }
    rebuilt = {
        "2026-12-08": {
            "tomato|kg": {"typical": 9.0, "cheapest_chain": 9.0, "stores": 3, "rebuilt": True}
        },
        "2026-12-07": {
            "tomato|kg": {"typical": 7.0, "cheapest_chain": 5.0, "stores": 3, "rebuilt": True}
        },
        "2026-12-06": {
            "tomato|kg": {"typical": 7.0, "cheapest_chain": 5.0, "stores": 3, "rebuilt": True}
        },
        "2026-12-10": {
            "tomato|kg": {"typical": 0.0, "cheapest_chain": 0.0, "stores": 3, "rebuilt": True}
        },
    }
    today = {"tomato|kg": {"typical": 6.5, "cheapest_chain": 5.0, "stores": 4}}
    out = produce._merge_history(hist, "2026-12-10", today, rebuilt)
    assert out["2026-12-08"]["tomato|kg"]["typical"] == 7.5  # recorded day kept
    assert out["2026-12-07"]["tomato|kg"]["typical"] == 7.0  # older rebuild refreshed
    assert out["2026-12-06"]["tomato|kg"]["rebuilt"] is True  # gap filled
    assert out["2026-12-10"] == today  # today is the live snapshot


def test_merge_history_keeps_the_newest_days():
    hist = {f"2026-01-{d:02d}": {} for d in range(1, 11)}
    out = produce._merge_history(hist, "2026-02-01", {}, {}, keep_days=3)
    assert sorted(out) == ["2026-01-09", "2026-01-10", "2026-02-01"]


def _daily(rows):
    df = pd.DataFrame(rows, columns=["date", "product_id", "name", "price_a", "price_m"])
    df["date"] = pd.to_datetime(df["date"])
    df["site"] = 1
    return df


def test_item_history_is_the_median_of_the_varieties_per_day():
    df = _daily(
        [
            ("2026-01-05", 1, "עגבניה", 3.0, None),
            ("2026-01-05", 2, "עגבניה אשכולות", 5.0, None),
            ("2026-01-05", 3, "עגבניות שרי", 12.0, None),  # cherry: left out
            ("2026-01-05", 4, "מלפפון", 2.0, None),  # another item
            ("2026-01-06", 1, "עגבניה", 4.0, None),
        ]
    )
    out = W.item_history("tomato", "kg", df=df)
    assert list(out["wholesale"]) == [4.0, 4.0]
    assert list(out["date"].dt.day) == [5, 6]


def test_item_history_is_empty_for_items_that_dont_compare():
    df = _daily([("2026-01-05", 1, "אננס", 9.0, None)])
    assert W.item_history("pineapple", "kg", df=df).empty
    assert W.item_history("not_an_item", "kg", df=df).empty


def test_long_price_history_only_starts_once_enough_stores_are_on_record():
    stores = pd.DataFrame(
        {
            "store_id": ["a", "b", "c", "d"],
            "price": [10.0, 12.0, 14.0, 16.0],
            "last_changed": pd.to_datetime(
                ["2024-01-15", "2024-06-10", "2025-03-05", "2025-09-20"], utc=True
            ),
        }
    )
    out = D.long_price_history(
        stores, today=pd.Timestamp("2025-10-15"), min_stores=2, min_share=0.0
    )
    assert out["date"].dt.strftime("%Y-%m").tolist()[0] == "2024-06"
    assert out.iloc[0]["stores"] == 2
    assert out.iloc[0]["typical"] == 11.0
    assert out.iloc[-1]["date"] == pd.Timestamp("2025-10-15")
    assert out.iloc[-1]["stores"] == 4
    assert out.iloc[-1]["typical"] == 13.0


def test_long_price_history_needs_the_minimum_share_of_todays_stores():
    stores = pd.DataFrame(
        {
            "store_id": ["a", "b", "c"],
            "price": [10.0, 20.0, 30.0],
            "last_changed": pd.to_datetime(["2025-01-05", "2025-02-05", "2025-03-05"], utc=True),
        }
    )
    out = D.long_price_history(
        stores, today=pd.Timestamp("2025-04-01"), min_stores=1, min_share=0.6
    )
    # Need ceil(3 * 0.6) = 2 stores: February is the first month with two.
    assert out["date"].dt.strftime("%Y-%m").tolist()[0] == "2025-02"
    assert out.iloc[0]["typical"] == 15.0


def test_long_price_history_can_start_in_2020_and_marks_low_coverage():
    old = pd.DataFrame(
        {
            "store_id": [f"old-{i}" for i in range(31)],
            "price": [6.9] * 31,
            "last_changed": pd.to_datetime(["2019-01-15"] * 31, utc=True),
        }
    )
    recent = pd.DataFrame(
        {
            "store_id": [f"new-{i}" for i in range(300)],
            "price": [6.5] * 300,
            "last_changed": pd.to_datetime(["2025-06-01"] * 300, utc=True),
        }
    )
    stores = pd.concat([old, recent], ignore_index=True)
    out = D.long_price_history(
        stores,
        today=pd.Timestamp("2025-07-15"),
        min_stores=31,
        min_share=0.02,
        start=pd.Timestamp("2020-01-01"),
    )
    first = out.iloc[0]
    assert first["date"].strftime("%Y-%m") == "2020-01"
    assert first["stores"] == 31
    assert bool(first["low_coverage"]) is True
    assert bool(out.iloc[-1]["low_coverage"]) is False


def test_yearly_history_asks_the_ministry_for_period_four(monkeypatch):
    seen = []

    def fake_post(path, params=None, body=None):
        seen.append(body)
        return {
            "prices": [
                {"date": "2024-12-31", "priceA": "19", "priceM": None},
                {"date": "2025-12-31", "priceA": "20", "priceM": "18"},
            ]
        }

    monkeypatch.setattr(W, "_post", fake_post)
    out = W.yearly_history(7)
    assert seen[0]["period"] == 4
    assert (seen[0]["productId"], seen[0]["siteId"]) == (7, 1)
    assert out["date"].dt.year.tolist() == [2024, 2025]
    assert out["price_a"].tolist() == [19.0, 20.0]
    assert pd.isna(out.loc[0, "price_m"])
