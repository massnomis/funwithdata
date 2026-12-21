"""Deal-to-neighbourhood assignment: a sale's parcel centroid decides its neighbourhood."""

import pandas as pd
import pytest
from shapely.geometry import box, mapping

import hoods_deals
import pro


def _square(name: str, west: float, south: float, size: float = 0.01) -> dict:
    geom = box(west, south, west + size, south + size)
    return {
        "name": name,
        "geom": geom,
        "feat": {"type": "Feature", "geometry": mapping(geom), "properties": {"name": name}},
    }


@pytest.fixture
def town(monkeypatch):
    code, name = "test-hood-code", "Test Town"
    north = _square("North", 34.70, 32.00)
    south = _square("South", 34.72, 32.00)
    outlines = (
        (north["name"], north["geom"], north["feat"]),
        (south["name"], south["geom"], south["feat"]),
    )
    centroids = {
        (1, 10): (34.705, 32.005),  # inside North
        (1, 11): (34.725, 32.005),  # inside South
        (2, 20): (35.500, 33.000),  # inside no outline
    }
    monkeypatch.setattr(hoods_deals, "parcel_centroids", lambda c: centroids if c == code else {})
    monkeypatch.setattr(hoods_deals, "town_outlines", lambda t: outlines if t == name else ())
    hoods_deals.parcel_neighbourhoods.cache_clear()
    yield code, name
    hoods_deals.parcel_neighbourhoods.cache_clear()


def test_sale_takes_the_neighbourhood_of_its_parcel(town):
    code, name = town
    deals = pd.DataFrame(
        {"gush": ["00001", "1", "2"], "helka": ["10", "11", "20"]}
    )
    got = hoods_deals.assign(deals, code, name).tolist()
    assert got == ["North", "South", None]


def test_unknown_parcel_has_no_neighbourhood(town):
    code, name = town
    deals = pd.DataFrame({"gush": ["9"], "helka": ["99"]})
    assert hoods_deals.assign(deals, code, name).tolist() == [None]


def test_missing_parcel_keys_have_no_neighbourhood(town):
    code, name = town
    deals = pd.DataFrame({"gush": [None, "1"], "helka": ["10", ""]})
    assert hoods_deals.assign(deals, code, name).tolist() == [None, None]


def test_no_outlines_gives_no_neighbourhoods(monkeypatch):
    monkeypatch.setattr(hoods_deals, "town_outlines", lambda t: ())
    monkeypatch.setattr(hoods_deals, "parcel_centroids", lambda c: {(1, 1): (34.7, 32.0)})
    hoods_deals.parcel_neighbourhoods.cache_clear()
    deals = pd.DataFrame({"gush": ["1"], "helka": ["1"]})
    assert hoods_deals.assign(deals, "x", "Nowhere").tolist() == [None]
    hoods_deals.parcel_neighbourhoods.cache_clear()


def test_comparables_limited_to_one_neighbourhood(town):
    code, name = town
    base = pd.Timestamp("2026-06-01")
    rows = []
    for i in range(12):
        rows.append(
            {
                "settlement": name,
                "settlement_code": code,
                "date": base - pd.Timedelta(days=30 * i),
                "quarter": base.to_period("Q").start_time,
                "amount": 2_000_000.0 + i * 1000,
                "area_sqm": 90.0,
                "rooms": 4.0,
                "year_built": 2000.0,
                "deal_year": 2026,
                "ppm": 22_000.0,
                "gush": "1",
                "helka": "10" if i < 9 else "11",
            }
        )
    df = pd.DataFrame(rows)
    df["hood"] = hoods_deals.assign(df, code, name).values
    north = pro.valuation_comps(df, name, 4, 90, 2000, as_of=base, hood="North")
    south = pro.valuation_comps(df, name, 4, 90, 2000, as_of=base, hood="South")
    assert north["n"] == 9
    assert south["status"] != "ok"  # only 3 sales there, below the minimum
    assert set(north["comps"]["hood"]) == {"North"}
