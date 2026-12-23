"""The Sales near you table: a merged chain deal shows its lowest price as 'from ₪X' (or a
dash), never None or nan. Built from real Sale rows; no network."""

import math
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import alerts as A  # noqa: E402
from views import basket as V  # noqa: E402


def _deal(item, barcode, price, was, off=20.0):
    return A.Sale(
        rule="deal",
        key=f"deal|c1|{barcode}",
        item=item,
        barcode=barcode,
        aisle="dairy",
        store="Rami Levy",
        city="Tel Aviv",
        price=price,
        was=was,
        off=off,
        text=f"{item} on promotion",
        chain="c1",
        towns=("Tel Aviv",),
    )


def _cells(row):
    return [str(v) for v in row.values()]


def test_merged_chain_deal_shows_lowest_price_as_from():
    merged = A._merge_chain_deals(
        [_deal("Milk", 1, 12.0, 15.0, off=20.0), _deal("Cheese", 2, 11.5, 14.0, off=18.0)]
    )
    assert len(merged) == 1
    row = V._sales_rows(merged)[0]
    assert row["why"] == "Chain deal (2 items)"
    assert row["price"] == "from ₪11.50"
    assert row["usual"] == "from ₪14.00"


def test_no_cell_of_a_merged_row_shows_none_or_nan():
    merged = A._merge_chain_deals([_deal("Milk", 1, 12.0, 15.0), _deal("Cheese", 2, 11.5, 14.0)])
    for row in V._sales_rows(merged):
        for cell in _cells(row):
            assert "None" not in cell
            assert "nan" not in cell.lower()


def test_merged_row_without_any_price_shows_a_dash():
    nan = float("nan")
    merged = A._merge_chain_deals([_deal("Milk", 1, nan, nan), _deal("Cheese", 2, nan, nan)])
    row = V._sales_rows(merged)[0]
    assert row["price"] == "—"
    assert row["usual"] == "—"
    assert not any("None" in c or "nan" in c.lower() for c in _cells(row))


def test_merged_row_with_one_priced_item_uses_that_price():
    merged = A._merge_chain_deals(
        [_deal("Milk", 1, 12.0, 15.0), _deal("Cheese", 2, math.nan, 14.0)]
    )
    row = V._sales_rows(merged)[0]
    assert row["price"] == "from ₪12.00"
    assert row["usual"] == "from ₪14.00"


def test_single_item_row_keeps_plain_shekel_format():
    row = V._sales_rows([_deal("Milk", 1, 12.0, 15.0)])[0]
    assert row["why"] == "Promotion"
    assert row["price"] == "₪12.00"
    assert row["usual"] == "₪15.00"


@pytest.mark.parametrize("value", [float("nan"), None])
def test_price_text_never_prints_none_or_nan(value):
    assert V._price_text(value, merged=True) == "—"
    assert V._price_text(value, merged=False) == "—"
