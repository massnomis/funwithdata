"""Unit boundaries for nadlan2's clean-sale, reliability and median maths.

The data-level checks in test_site_data.py prove the committed JSON obeys
the rules; these pin the rules themselves at their exact edges, on
invented rows only (no database, no network):

- clean sale: full_share keeps a whole unit (portion missing or within
  1% of 1) and apartments keeps dwellings only (nadlan_prices/deals.py,
  the same rules the nadlan2 build tools import);
- reliable: a median is marked reliable at exactly 5 clean sales, not 4
  (nadlan_prices/pipeline/aggregate.py MIN_CLEAN), and the median/quartile
  values are the plain middle values, outlier-resistant;
- comparable: the five-year headline gate needs both years reliable with
  at least 20 clean sales, typical area at most 250 m2, and the area
  ratio inside [0.7, 1.43] (tools/build_data.py comparable).
"""

import importlib.util
import math
import sys
from pathlib import Path
from types import SimpleNamespace

import pandas as pd

SITE = Path(__file__).resolve().parents[1]
PRICES = SITE.parent / "nadlan_prices"
sys.path.insert(0, str(PRICES))

from deals import apartments, full_share  # noqa: E402
from pipeline import aggregate  # noqa: E402

_spec = importlib.util.spec_from_file_location(
    "build_data", SITE / "tools" / "build_data.py"
)
build_data = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(build_data)


def row(clean_sales=20, area=100.0, reliable=True):
    return SimpleNamespace(
        clean_sales=clean_sales, median_area_m2=area, reliable=reliable
    )


def test_full_share_boundaries():
    portion = pd.Series([0.99, 1.01, 0.989, 1.011, 1.0, 0.5, None, "1.0"])
    assert full_share(portion).tolist() == [
        True, True, False, False, True, False, True, True,
    ]
    # Unreadable portion coerces to missing, and missing is kept.
    assert full_share(pd.Series(["bad"])).tolist() == [True]


def test_apartments_keeps_dwellings_only():
    df = pd.DataFrame(
        {"nature": ["דירה בבית קומות", "דירת גן", "קוטג' דו משפחתי",
                    "קרקע", "משרד", None]}
    )
    assert apartments(df)["nature"].tolist() == [
        "דירה בבית קומות", "דירת גן", "קוטג' דו משפחתי",
    ]


def _deals(ppms, clean=True):
    return pd.DataFrame(
        {
            "settlement_code": "70",
            "deal_amount": [p * 100.0 for p in ppms],
            "asset_area": 100.0,
            "is_home": True,
            "is_clean": clean,
            "ppm": [float(p) for p in ppms],
            "deal_year": 2025,
            "deal_date": pd.Timestamp("2025-06-01"),
        }
    )


def test_median_values_and_reliable_at_exactly_five():
    out = aggregate.locality_year(_deals([10000, 12000, 14000, 16000, 100000]))
    r = out.iloc[0]
    assert r["clean_sales"] == 5 and bool(r["reliable"]) is True
    # Plain median: the 100,000 outlier moves nothing.
    assert r["median_ppm_nis"] == 14000
    assert r["p25_ppm_nis"] == 12000 and r["p75_ppm_nis"] == 16000
    assert r["median_price_nis"] == 1_400_000


def test_four_clean_sales_not_reliable_and_even_median():
    out = aggregate.locality_year(_deals([10000, 12000, 14000, 16000]))
    r = out.iloc[0]
    assert r["clean_sales"] == 4 and bool(r["reliable"]) is False
    assert r["median_ppm_nis"] == 13000  # mean of the two middle values


def test_unclean_rows_count_but_never_price():
    df = pd.concat([_deals([10000] * 5), _deals([999999], clean=False)])
    r = aggregate.locality_year(df).iloc[0]
    assert r["all_deals"] == 6 and r["clean_sales"] == 5
    assert r["median_ppm_nis"] == 10000


def test_comparable_needs_twenty_clean_sales_both_years():
    assert build_data.comparable(row(20), row(20)) is True
    assert build_data.comparable(row(19), row(20)) is False
    assert build_data.comparable(row(20), row(19)) is False
    assert build_data.comparable(row(100), row(100)) is True


def test_comparable_needs_both_years_reliable():
    assert build_data.comparable(row(reliable=False), row()) is False
    assert build_data.comparable(row(), row(reliable=False)) is False


def test_comparable_area_cap_and_ratio_edges():
    assert build_data.comparable(row(area=250.0), row(area=250.0)) is True
    assert build_data.comparable(row(area=250.1), row(area=250.0)) is False
    assert build_data.comparable(row(area=70.0), row(area=100.0)) is True
    assert build_data.comparable(row(area=69.9), row(area=100.0)) is False
    assert build_data.comparable(row(area=143.0), row(area=100.0)) is True
    assert build_data.comparable(row(area=143.1), row(area=100.0)) is False


def test_comparable_missing_values_never_comparable():
    assert build_data.comparable(None, row()) is False
    assert build_data.comparable(row(), None) is False
    assert build_data.comparable(row(clean_sales=None), row()) is False
    assert build_data.comparable(row(area=float("nan")), row()) is False
    assert build_data.comparable(row(), row(area=None)) is False


def test_pct_change_maths_and_missing_sides():
    assert build_data.pct_change(11000, 10000) == 10.0
    assert build_data.pct_change(9000, 10000) == -10.0
    assert build_data.pct_change(10000, 10000) == 0.0
    assert build_data.pct_change(None, 10000) is None
    assert build_data.pct_change(11000, None) is None
    assert build_data.pct_change(0, 10000) is None
    assert build_data.pct_change(11000, 0) is None


def test_clean_rounding_and_nan():
    assert build_data.clean(None) is None
    assert build_data.clean(float("nan")) is None
    assert build_data.clean(123.456) == 123.5
    assert build_data.clean(1234.56) == 1235
    assert build_data.clean(20) == 20
    assert math.isnan(float("nan"))  # sanity: the NaN above is real
