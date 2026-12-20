"""Checks on the exported nadlan2 data. They read the committed JSON and the source CSVs,
so a bad rebuild fails here rather than on the live page."""
import json
from pathlib import Path

import pandas as pd
import pytest

SITE = Path(__file__).resolve().parents[1]
DATA = SITE / "data"
HIST = SITE.parent / "nadlan_prices" / "history_data"


@pytest.fixture(scope="module")
def towns():
    return json.loads((DATA / "towns.json").read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def meta():
    return json.loads((DATA / "meta.json").read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def hoods():
    return json.loads((DATA / "hoods.geojson").read_text(encoding="utf-8"))


def test_town_codes_are_unique_ints(towns):
    codes = [t["code"] for t in towns]
    assert len(codes) == len(set(codes)) > 900
    assert all(isinstance(c, int) for c in codes)


def test_reliable_means_at_least_five_clean_sales(towns):
    for t in towns:
        if t["reliable"]:
            assert t["clean_sales"] is not None and t["clean_sales"] >= 5, t["he"]


def test_headline_matches_locality_source(towns):
    ly = pd.read_csv(HIST / "locality_year.csv")
    row = ly[(ly.settlement_code == 5000) & (ly.year == 2025)].iloc[0]
    tel_aviv = next(t for t in towns if t["code"] == 5000)
    assert tel_aviv["ppm_year"] == 2025
    assert tel_aviv["ppm"] == round(row.median_ppm_nis)


def test_national_latest_full_year(meta):
    nat = json.loads((DATA / "national.json").read_text(encoding="utf-8"))["series"]
    last = next(r for r in nat if r["year"] == meta["latest_full_year"])
    assert last["median_ppm"] == 19578
    assert meta["towns_reliable_full_year"] >= 150


def test_series_sorted_and_unique(towns):
    series = json.loads((DATA / "series.json").read_text(encoding="utf-8"))
    for code, rows in series.items():
        years = [r[0] for r in rows]
        assert years == sorted(set(years)), code


def test_neighbourhoods_have_town_code_and_price(hoods):
    feats = hoods["features"]
    assert len(feats) > 1000
    for f in feats:
        p = f["properties"]
        assert isinstance(p["code"], int)
        assert p["ppm"] > 0
        assert f["geometry"]["type"] in ("Polygon", "MultiPolygon")


def test_english_names_cover_most_towns(towns):
    named = sum(1 for t in towns if t.get("en"))
    assert named / len(towns) > 0.9


def test_town_shapes_match_known_towns(towns):
    shapes = json.loads((DATA / "town_shapes.geojson").read_text(encoding="utf-8"))["features"]
    codes = {t["code"] for t in towns}
    assert len(shapes) > 800
    for f in shapes:
        assert f["properties"]["code"] in codes
        assert f["geometry"]["type"] in ("Polygon", "MultiPolygon")
