import pandas as pd
from pipeline import aggregate as A


def frame(rows):
    base = {
        "settlement_code": "70",
        "deal_amount": 0.0,
        "asset_area": 100.0,
        "is_home": True,
        "is_clean": True,
        "ppm": 10_000.0,
        "deal_year": 2025,
        "deal_date": pd.Timestamp("2025-06-01"),
    }
    return pd.DataFrame([{**base, **r} for r in rows])


def test_latest_full_year_waits_for_december():
    partial = frame([{"deal_date": pd.Timestamp("2026-09-17")}])
    full = frame([{"deal_date": pd.Timestamp("2026-12-30")}])
    assert A.latest_full_year(partial) == 2025
    assert A.latest_full_year(full) == 2026


def test_median_is_only_reliable_at_threshold():
    rows = [{"ppm": 10_000.0 + i, "deal_amount": 1_000_000.0 + i} for i in range(A.MIN_CLEAN - 1)]
    small = A.locality_year(frame(rows))
    assert not small["reliable"].iloc[0]
    rows.append({"ppm": 20_000.0, "deal_amount": 2_000_000.0})
    big = A.locality_year(frame(rows))
    assert big["reliable"].iloc[0]
    assert big["clean_sales"].iloc[0] == A.MIN_CLEAN


def test_counts_include_excluded_rows():
    rows = [{}, {"is_clean": False, "ppm": float("nan"), "deal_amount": 1.0}]
    out = A.locality_year(frame(rows))
    assert out["all_deals"].iloc[0] == 2
    assert out["clean_sales"].iloc[0] == 1
