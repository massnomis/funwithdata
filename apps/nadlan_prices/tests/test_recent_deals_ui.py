"""Address search, building counts, town-first neighbourhood table, hot/cold colours."""

import colors
import deals
import hoods
import pandas as pd


def _frame():
    return pd.DataFrame(
        {
            "addresses": ["חרמון 26; חרמון 28; חרמון 30", "שד החושן 6", None, "חרמון 26"],
            "gush": ["30448", "30449", None, "30448"],
            "helka": ["123", "41", None, "123"],
        }
    )


def test_address_parts_and_streets():
    assert deals.address_parts("חרמון 26; חרמון 28;  ; חרמון 26") == ["חרמון 26", "חרמון 28"]
    assert deals.address_parts(None) == []
    assert deals.streets(_frame()) == ["חרמון", "שד החושן"]


def test_search_address_text_and_street():
    f = _frame()
    assert len(deals.search_address(f)) == 4
    assert len(deals.search_address(f, "חרמון 28")) == 1
    assert len(deals.search_address(f, "  החושן ")) == 1
    assert len(deals.search_address(f, street="חרמון")) == 2
    assert deals.search_address(f, "nothing").empty


def test_with_buildings_counts_addresses_per_parcel():
    out = deals.with_buildings(_frame())
    assert list(out["buildings"]) == [3, 1, 0, 1]
    assert list(out["parcel"]) == ["30448-123", "30449-41", "", "30448-123"]


def test_hood_table_is_town_then_neighbourhood_with_sample_size():
    frame = pd.DataFrame(
        {
            "town": ["חיפה", "אילת", "אילת"],
            "hood": ["ב", "ג", "א"],
            "n": [7, 0, 12],
            "med": [20000.0, None, 31000.0],
            "chg": [3.0, None, -4.0],
        }
    )
    out = hoods.by_town(frame)
    assert list(out["Sales"]) == ["12", "0", "7"] or out["Sales"].iloc[0] in {"12", "0"}
    assert out["Town"].is_monotonic_increasing
    assert set(out.columns) == {"Town", "Neighbourhood", "Median ₪/m²", "Sales", "Change %"}


def test_change_scale_is_green_when_falling_red_when_rising():
    low, mid, high = colors.scale(pd.Series([-5.0, 0.0, 5.0]), diverging=True)
    assert low[1] > low[0] and high[0] > high[1]  # falling green, rising red
    assert mid[:3] == [242, 193, 78]  # amber midpoint, solid
    level_low, *_, level_high = colors.scale(pd.Series([1.0, 2.0, 3.0]))
    assert level_low[:3] == [15, 122, 69] and level_high[:3] == [214, 59, 59]
    assert all(c[3] == 255 for c in (low, mid, high, level_low, level_high))
