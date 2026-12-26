import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import data as D  # noqa: E402
import over_prices as O  # noqa: E402


def test_price_answer_without_chain_comparison_is_a_failure():
    with pytest.raises(ValueError):
        D.prices_from_raw(123, {"productName": "x"})


def test_price_answer_with_rows_but_no_prices_is_a_failure():
    raw = {"chainComparison": [{"chainId": "a", "storePrices": [{"storeId": "1"}]}]}
    with pytest.raises(ValueError):
        D.prices_from_raw(123, raw)


def test_over_states_without_price_field_is_a_failure():
    with pytest.raises(O.OverError):
        O.current_by_chain([{"chain_name": "A", "last_seen_date": ""}])


def test_over_zero_prices_do_not_drag_the_median():
    states = [{"chain_name": "A", "item_price": 0, "last_seen_date": ""},
              {"chain_name": "A", "item_price": 10, "last_seen_date": ""}]
    out = O.current_by_chain(states)
    assert out.iloc[0]["median"] == 10
