"""Checks on the exported nadlan2 data. They read the committed JSON and the source CSVs,
so a bad rebuild fails here rather than on the live page."""

import json
import os
from pathlib import Path

import pandas as pd
import pytest

SITE = Path(__file__).resolve().parents[1]
DATA = SITE / "data"
PRICES = Path(os.environ.get("NADLAN_PRICES", SITE.parent / "nadlan_prices"))
HIST = PRICES / "history_data"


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


@pytest.mark.skipif(
    not (HIST / "locality_year.csv").exists(),
    reason="pipeline sources not present; set NADLAN_PRICES",
)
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


PARCELS = DATA / "parcels"
needs_parcels = pytest.mark.skipif(
    not (PARCELS / "index.json").exists(),
    reason="parcel files not built; run tools/build_parcels.py",
)
NADLAN_DB = Path(os.environ.get("NADLAN_DB", PRICES / "data" / "nadlan.sqlite"))


@needs_parcels
def test_parcel_index_matches_files():
    idx = json.loads((PARCELS / "index.json").read_text(encoding="utf-8"))
    assert len(idx["settlements"]) > 1000
    for code, n in idx["settlements"].items():
        body = json.loads((PARCELS / f"{code}.json").read_text(encoding="utf-8"))
        assert len(body["parcels"]) == n


@needs_parcels
def test_parcel_sales_are_capped_and_newest_first():
    idx = json.loads((PARCELS / "index.json").read_text(encoding="utf-8"))
    body = json.loads((PARCELS / "3000.json").read_text(encoding="utf-8"))
    for p in body["parcels"].values():
        assert 1 <= len(p["s"]) <= min(p["n"], idx["recent_per_parcel"])
        dates = [s[0] for s in p["s"]]
        assert dates == sorted(dates, reverse=True)


@pytest.mark.skipif(not NADLAN_DB.exists(), reason="deal database not present; set NADLAN_DB")
@needs_parcels
def test_parcel_counts_match_database():
    import sqlite3
    import sys

    sys.path.insert(0, str(SITE.parent / "nadlan_prices"))
    from deals import apartments, full_share

    conn = sqlite3.connect(f"file:{NADLAN_DB}?mode=ro", uri=True)
    df = pd.read_sql_query(
        "SELECT date, amount, nature, portion_fraction, gush, helka, settlement_code, area_sqm FROM deals "
        "WHERE settlement_code = '3000' AND gush IS NOT NULL AND helka IS NOT NULL "
        "AND amount > 0 AND area_sqm > 0",
        conn,
    )
    conn.close()
    df = apartments(df[full_share(df["portion_fraction"])])
    df["gush"] = df["gush"].astype(str).str.strip()
    df["helka"] = df["helka"].astype(str).str.strip()
    expected = {f"{g}-{h}": n for (g, h), n in df.groupby(["gush", "helka"]).size().items()}
    body = json.loads((PARCELS / "3000.json").read_text(encoding="utf-8"))
    got = {k: p["n"] for k, p in body["parcels"].items()}
    assert got == expected


COMPS = DATA / "comps"
needs_comps = pytest.mark.skipif(
    not (COMPS / "index.json").exists(),
    reason="comparable-sales files not built; run tools/build_comps.py",
)


@needs_comps
def test_comps_index_matches_files():
    idx = json.loads((COMPS / "index.json").read_text(encoding="utf-8"))
    assert idx["towns"]
    for code, n in list(idx["towns"].items())[:200]:
        body = json.loads((COMPS / f"{code}.json").read_text(encoding="utf-8"))
        assert len(body["rows"]) == n
        assert all(r[0] >= idx["since"] for r in body["rows"])


@needs_comps
def test_comps_are_newest_first_and_have_area():
    body = json.loads((COMPS / "3000.json").read_text(encoding="utf-8"))
    dates = [r[0] for r in body["rows"]]
    assert dates == sorted(dates, reverse=True)
    assert all(r[2] and r[2] > 0 for r in body["rows"])


@needs_comps
@pytest.mark.skipif(not NADLAN_DB.exists(), reason="deal database not present; set NADLAN_DB")
def test_comps_counts_match_database():
    import sqlite3
    import sys

    sys.path.insert(0, str(SITE.parent / "nadlan_prices"))
    from deals import apartments, full_share

    idx = json.loads((COMPS / "index.json").read_text(encoding="utf-8"))
    conn = sqlite3.connect(f"file:{NADLAN_DB}?mode=ro", uri=True)
    df = pd.read_sql_query(
        "SELECT date, amount, nature, area_sqm, portion_fraction FROM deals "
        "WHERE settlement_code = '3000' AND date >= ? AND area_sqm > 0 AND amount > 0",
        conn,
        params=[idx["since"]],
    )
    conn.close()
    df = apartments(df[full_share(df["portion_fraction"])])
    assert len(df) == len(json.loads((COMPS / "3000.json").read_text(encoding="utf-8"))["rows"])


def test_amenity_counts_are_consistent(towns):
    body = json.loads((DATA / "amenities.json").read_text(encoding="utf-8"))
    codes = {str(t["code"]) for t in towns}
    assert set(body["towns"]) <= codes and len(body["towns"]) > 900
    for counts in body["towns"].values():
        assert set(counts) == set(body["categories"])
        for c1, c3 in counts.values():
            assert 0 <= c1 <= c3


@pytest.mark.skipif(
    not (PRICES / "sources" / "amenities.csv").exists(),
    reason="pipeline sources not present; set NADLAN_PRICES",
)
def test_amenity_counts_match_brute_force(towns):
    import math

    body = json.loads((DATA / "amenities.json").read_text(encoding="utf-8"))
    am = pd.read_csv(HIST.parent / "sources" / "amenities.csv").dropna(
        subset=["lat", "lon", "category"]
    )
    town = next(t for t in towns if str(t["code"]) == "3000")

    def km(lat1, lon1, lat2, lon2):
        p1, p2 = math.radians(lat1), math.radians(lat2)
        dp, dl = p2 - p1, math.radians(lon2 - lon1)
        a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
        return 2 * 6371.0 * math.asin(math.sqrt(a))

    for cat in body["categories"]:
        sub = am[am["category"] == cat]
        d = [
            km(town["lat"], town["lon"], la, lo)
            for la, lo in zip(sub["lat"], sub["lon"], strict=False)
        ]
        expect = [sum(x <= 1 for x in d), sum(x <= 3 for x in d)]
        assert body["towns"]["3000"][cat] == expect


def test_room_bands_are_reliable_and_match_database(towns):
    import sqlite3
    import sys

    body = json.loads((DATA / "rooms.json").read_text(encoding="utf-8"))
    assert len(body["bands"]) == 4
    for rows in body["towns"].values():
        assert all(n >= body["min_sales"] for _, n, *_ in rows)
    if not NADLAN_DB.exists():
        pytest.skip("deal database not present; set NADLAN_DB")
    sys.path.insert(0, str(SITE.parent / "nadlan_prices"))
    from deals import apartments, full_share

    conn = sqlite3.connect(f"file:{NADLAN_DB}?mode=ro", uri=True)
    df = pd.read_sql_query(
        "SELECT date, amount, nature, area_sqm, rooms, portion_fraction FROM deals "
        "WHERE settlement_code = '3000' AND date >= '2025-01-01' AND date < '2026-01-01' "
        "AND rooms > 0 AND area_sqm > 0 AND amount > 0",
        conn,
    )
    conn.close()
    df = apartments(df[full_share(df["portion_fraction"])])
    n4 = int(((df["rooms"] >= 4) & (df["rooms"] <= 4.5)).sum())
    got = {b: n for b, n, *_ in body["towns"]["3000"]}
    assert got[2] == n4


def test_quarters_are_reliable_and_ordered(towns):
    body = json.loads((DATA / "quarters.json").read_text(encoding="utf-8"))
    assert len(body["quarters"]) == 12
    for rows in body["towns"].values():
        assert all(n >= body["min_sales"] for _, n, _ in rows)
        idx = [i for i, *_ in rows]
        assert idx == sorted(idx) and all(0 <= i < 12 for i in idx)


def test_quarter_counts_match_database():
    import sqlite3
    import sys

    if not NADLAN_DB.exists():
        pytest.skip("deal database not present; set NADLAN_DB")
    body = json.loads((DATA / "quarters.json").read_text(encoding="utf-8"))
    sys.path.insert(0, str(SITE.parent / "nadlan_prices"))
    from deals import apartments, full_share

    conn = sqlite3.connect(f"file:{NADLAN_DB}?mode=ro", uri=True)
    df = pd.read_sql_query(
        "SELECT date, amount, nature, area_sqm, portion_fraction, price_per_sqm_normalized AS ppm FROM deals "
        "WHERE settlement_code = '3000' AND date >= '2026-07-01' AND area_sqm > 0 AND amount > 0",
        conn,
    )
    conn.close()
    df = apartments(df[full_share(df["portion_fraction"])])
    got = {i: n for i, n, _ in body["towns"]["3000"]}
    assert got[11] == len(df)


def test_rent_values_are_plausible(towns):
    body = json.loads((DATA / "rent.json").read_text(encoding="utf-8"))
    codes = {str(t["code"]) for t in towns}
    assert set(body["towns"]) <= codes and len(body["towns"]) > 150
    for code, r in body["towns"].items():
        if r["rent"] is not None:
            assert 1000 <= r["rent"] <= 40000, code
        if r["yield"] is not None:
            assert 0 < r["yield"] < 30, code
        assert set(r["rooms"]) <= {"3", "4", "5"}


@pytest.mark.skipif(not NADLAN_DB.exists(), reason="deal database not present; set NADLAN_DB")
def test_rent_matches_database():
    import sqlite3

    body = json.loads((DATA / "rent.json").read_text(encoding="utf-8"))
    conn = sqlite3.connect(f"file:{NADLAN_DB}?mode=ro", uri=True)
    row = conn.execute(
        "SELECT last_year_avg, change_pct FROM summary WHERE kind='settlement' AND market='rent' AND id=3000 AND rooms='all'"
    ).fetchone()
    conn.close()
    assert row is not None
    assert body["towns"]["3000"]["rent"] == round(row[0])
    assert body["towns"]["3000"]["rent_chg"] == round(row[1], 1)


def test_hood_extras_cover_every_polygon(hoods):
    body = json.loads((DATA / "hood_extra.json").read_text(encoding="utf-8"))
    ids = {str(f["properties"]["id"]) for f in hoods["features"]}
    assert set(body["hoods"]) == ids
    for h in body["hoods"].values():
        assert set(h["amen"]) == set(body["categories"])
        for c1, c3 in h["amen"].values():
            assert 0 <= c1 <= c3
        if "rent" in h:
            assert 1000 <= h["rent"] <= 40000


@pytest.mark.skipif(
    not (PRICES / "sources" / "amenities.csv").exists(), reason="amenity source not present"
)
def test_hood_amenity_counts_match_brute_force(hoods):
    import math

    from shapely.geometry import shape

    body = json.loads((DATA / "hood_extra.json").read_text(encoding="utf-8"))
    am = pd.read_csv(PRICES / "sources" / "amenities.csv").dropna(subset=["lat", "lon", "category"])
    feat = next(f for f in hoods["features"] if f["properties"]["code"] == 3000)
    c = shape(feat["geometry"]).representative_point()

    def km(lat1, lon1, lat2, lon2):
        p1, p2 = math.radians(lat1), math.radians(lat2)
        dp, dl = p2 - p1, math.radians(lon2 - lon1)
        a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
        return 2 * 6371.0 * math.asin(math.sqrt(a))

    got = body["hoods"][str(feat["properties"]["id"])]["amen"]
    for cat in body["categories"]:
        sub = am[am["category"] == cat]
        d = [km(c.y, c.x, la, lo) for la, lo in zip(sub["lat"], sub["lon"], strict=False)]
        assert got[cat] == [sum(x <= 1 for x in d), sum(x <= 3 for x in d)]


def test_socioeconomic_clusters_are_on_the_ten_point_scale(towns):
    body = json.loads((DATA / "socioeconomic.json").read_text(encoding="utf-8"))
    codes = {str(t["code"]) for t in towns}
    assert set(body["towns"]) <= codes and len(body["towns"]) > 750
    assert all(isinstance(v, int) and 1 <= v <= 10 for v in body["towns"].values())
    assert body["year"] == 2019
    # cities are not in the list, so the largest ones have no cluster here
    assert "3000" not in body["towns"]


def test_floor_parser_takes_single_floors_only():
    import importlib.util

    spec = importlib.util.spec_from_file_location(
        "build_floors", SITE / "tools" / "build_floors.py"
    )
    bf = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(bf)
    assert bf.floor_number("קרקע") == 0
    assert bf.floor_number("ראשונה") == 1
    assert bf.floor_number("שניה") == 2 and bf.floor_number("שנייה") == 2
    assert bf.floor_number("עשירית") == 10
    assert bf.floor_number("‎‏קומה ‎3‏") == 3
    for not_single in [
        "ראשונה ושניה",
        "ראשונה+שניה",
        "מרתף",
        "גג",
        "קרקע תחתונה",
        "קרקע ראשונה",
        None,
        "",
    ]:
        assert bf.floor_number(not_single) is None, not_single


def test_floor_output_is_consistent(towns):
    body = json.loads((DATA / "floors.json").read_text(encoding="utf-8"))
    codes = {str(t["code"]) for t in towns}
    assert set(body["towns"]) <= codes
    for code, t in body["towns"].items():
        assert t["rows"] >= 30, code
        assert len(t["bands"]) == 5
        for b in t["bands"]:
            if b["median_ppm"] is not None:
                assert b["n"] >= 30
            if b["premium_pct"] is not None:
                assert b["buildings"] >= 20 and -50 < b["premium_pct"] < 50


@needs_parcels
def test_parcel_sales_carry_unit_by_sub_parcel():
    """Each recent sale is [date, price, area, rooms, built, ppm, sub_parcel]; the unit is the
    registry sub-parcel (not an apartment number) and the file has no floor."""
    body = json.loads((PARCELS / "1015.json").read_text(encoding="utf-8"))
    sales = [s for p in body["parcels"].values() for s in p["s"]]
    assert sales and all(len(s) == 7 for s in sales)
    assert any(s[6] for s in sales)


def test_script_version_matches_the_script():
    """index.html asks for each asset as ?v=<hash>. A stale hash, or no hash at
    all, leaves visitors on an old cached copy after a deploy."""
    import hashlib
    import re

    site = Path(__file__).resolve().parents[1]
    html = (site / "index.html").read_text(encoding="utf-8")
    for name in ("app.js", "config.js", "site.css"):
        want = hashlib.sha256((site / "assets" / name).read_bytes()).hexdigest()[:10]
        got = re.search(r"assets/" + re.escape(name) + r"\?v=(\w+)", html)
        assert got and got.group(1) == want, name


def test_five_year_rise_comparability_gate(towns):
    """P10 A14-01/02: headline rises need both years solid and like-for-like size."""
    for t in towns:
        assert "chg_5y_comparable" in t, t["he"]
        assert "base_clean_sales" in t and "base_area" in t, t["he"]
        if t["chg_5y_comparable"]:
            assert t["reliable"] and t["base_reliable"]
            assert t["clean_sales"] >= 20 and t["base_clean_sales"] >= 20
            assert t["area"] <= 250 and t["base_area"] <= 250
            assert 0.7 <= t["area"] / t["base_area"] <= 1.43
    comparable = [t for t in towns if t["chg_5y_comparable"] and t["chg_5y"] is not None]
    assert len(comparable) >= 50
    # The known mix artefacts must not be headline-comparable.
    assert max(t["chg_5y"] for t in comparable) < 200


def test_large_home_towns_are_flagged(towns):
    for t in towns:
        assert t["large_homes"] == bool(t["area"] and t["area"] > 250), t["he"]


def test_home_risers_use_comparability_gate():
    js = (SITE / "assets" / "app.js").read_text(encoding="utf-8")
    assert "chg_5y_comparable" in js
    assert "large_homes" in js


# -- hot streets & sexy neighbourhoods ------------------------------------

CANONICAL_RAMP = ["#0f7a45", "#8cc63f", "#f2c14e", "#ef8a4c", "#d63b3b"]


def test_canonical_green_red_ramp_solid_no_data_grey():
    js = (SITE / "assets" / "app.js").read_text(encoding="utf-8")
    css = (SITE / "assets" / "site.css").read_text(encoding="utf-8")
    ramp = ", ".join(f'"{c}"' for c in CANONICAL_RAMP)
    assert f"const RAMP = [{ramp}]" in js
    assert 'const NO_DATA = "#8a8a8a"' in js
    assert "const SOLID_OPACITY = 1;" in js
    # Solid fills only: no half-shaded polygon opacity anywhere.
    assert '"fill-opacity": 0.88' not in js and '"fill-opacity": 0.86' not in js
    assert js.count('"fill-opacity": SOLID_OPACITY') >= 2
    assert ", ".join(CANONICAL_RAMP) in css  # legend ramp matches the map
    assert "#8a8a8a" in css  # grey swatch in legends


def test_colour_directions_are_labelled():
    js = (SITE / "assets" / "app.js").read_text(encoding="utf-8")
    # Cheaper green / dearer red; falling green / rising red (flipped DIV);
    # below-national green / above red; sales few red / many green.
    assert "Green = cheaper" in js and "Red = dearer" in js
    assert "Green = falling prices" in js and "Red = rising prices" in js
    assert "DIV_NEG = [15, 122, 69]" in js  # #0f7a45 for falling
    assert "DIV_POS = [214, 59, 59]" in js  # #d63b3b for rising
    assert "Green = below the national median" in js
    assert "more sales = greener" in js and "invert: true" in js
    assert "Grey = no figure / too few sales" in js
    assert "not colour alone" in js


def test_hot_streets_nav_first_in_explore_and_home_cta():
    html = (SITE / "index.html").read_text(encoding="utf-8")
    explore = html.split('aria-label="Explore"', 1)[1]
    assert explore.index('href="#/streets"') < explore.index('href="#/"')
    assert 'data-nav="streets"' in html and "Hot streets" in html
    js = (SITE / "assets" / "app.js").read_text(encoding="utf-8")
    assert 'class="hot-card" href="#/streets"' in js
    assert "Sexy Neighbourhoods" in js
    assert 'head === "streets"' in js and "function streetsPage" in js
    assert "being built" in js  # honest empty state when data is absent


STREETS = DATA / "streets"
needs_streets = pytest.mark.skipif(
    not (STREETS / "index.json").exists(),
    reason="street files not built; run tools/build_streets.py on the PC",
)


@needs_streets
def test_streets_index_and_town_files_match():
    idx = json.loads((STREETS / "index.json").read_text(encoding="utf-8"))
    assert idx["window_months"] == 24 and idx["min_sales"] == 8
    assert idx["deals_through"] and idx["caption"]["line"]
    nat = idx["nationwide"]
    assert nat["total"] == len(nat["streets"]) <= 50
    assert nat["placed"] == sum(1 for s in nat["streets"] if s["placed"])
    for code, info in idx["towns"].items():
        body = json.loads((STREETS / f"{code}.json").read_text(encoding="utf-8"))
        assert body["total"] == info["streets"] == len(body["streets"])
        assert body["placed"] == info["placed"]
        ppms = [s["median_ppm"] for s in body["streets"]]
        assert ppms == sorted(ppms, reverse=True)
        for s in body["streets"]:
            assert s["sales"] >= idx["min_sales"]
            assert len(s["recent"]) <= idx["recent_cap"]
            assert (s["badge"] is not None) == (s["rank"] <= 10 and s["placed"])
            for seg in s["segments"]:
                assert len(seg) >= 2 and all(len(pt) == 2 for pt in seg)
        assert all(h["deals"] >= 5 for h in body["hoods"])


def test_build_streets_emit_shape_with_synthetic_data():
    """The build tool's emit shape, on invented streets/sales (no real data)."""
    import importlib.util

    import pandas as pd

    spec = importlib.util.spec_from_file_location(
        "build_streets", SITE / "tools" / "build_streets.py"
    )
    bs = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(bs)

    table_rows, sales_rows, dot_rows = [], [], []
    # 12 qualifying streets in town A (dearest first), 1 below the minimum,
    # 1 qualifying street in town B with no placed parcels.
    for i in range(12):
        table_rows.append(
            dict(
                settlement="TownA", street=f"Street {i}", sales=20 - i,
                median_ppm=90000 - i * 1000, q25_ppm=80000, q75_ppm=100000,
                median_amount=3000000, town_median_ppm=50000,
                premium_town_pct=80.0 - i, neighbourhood="HoodA", hood_sales=30,
                hood_median_ppm=60000, premium_hood_pct=50.0 - i,
            )
        )
        for j in range(15):  # more than the recent cap
            sales_rows.append(
                dict(
                    date=pd.Timestamp("2026-01-01") + pd.Timedelta(days=j),
                    settlement="TownA", settlement_code=5000, street=f"Street {i}",
                    neighbourhood="HoodA", gush=1, helka=j, addresses=f"Street {i} {j}",
                    rooms=3.0, area_sqm=80.0, amount=3000000, ppm=90000 - i * 1000,
                )
            )
        dot_rows += [
            dict(settlement="TownA", street=f"Street {i}", lon=34.77 + k * 0.001,
                 lat=32.08, parcel_sales=2)
            for k in range(3)
        ]
    table_rows.append(
        dict(settlement="TownA", street="Quiet", sales=3, median_ppm=999999,
             q25_ppm=1, q75_ppm=2, median_amount=1, town_median_ppm=50000,
             premium_town_pct=1.0, neighbourhood=None, hood_sales=None,
             hood_median_ppm=None, premium_hood_pct=None)
    )
    table_rows.append(
        dict(settlement="TownB", street="Far", sales=9, median_ppm=40000,
             q25_ppm=35000, q75_ppm=45000, median_amount=1500000,
             town_median_ppm=30000, premium_town_pct=33.3, neighbourhood=None,
             hood_sales=None, hood_median_ppm=None, premium_hood_pct=None)
    )
    sales_rows.append(
        dict(date=pd.Timestamp("2026-06-01"), settlement="TownB", settlement_code=3000,
             street="Far", neighbourhood=None, gush=2, helka=1, addresses="Far 1",
             rooms=4.0, area_sqm=100.0, amount=1500000, ppm=40000)
    )
    hoods = [
        {"properties": {"id": "1", "code": 5000, "hood": "Dear", "ppm": 70000, "deals": 6}},
        {"properties": {"id": "2", "code": 5000, "hood": "Cheap", "ppm": 30000, "deals": 9}},
        {"properties": {"id": "3", "code": 5000, "hood": "Thin", "ppm": 999999, "deals": 2}},
    ]
    index, towns = bs.assemble(
        pd.DataFrame(table_rows), pd.DataFrame(sales_rows), pd.DataFrame(dot_rows),
        lambda pts: [[list(p) for p in pts]] if len(pts) >= 2 else [],
        hoods, "2026-09-17",
    )
    assert index["window_months"] == 24 and index["min_sales"] == 8
    assert index["deals_through"] == "2026-09-17"
    assert "not a surveyed street centreline" in index["caption"]["line"]
    assert set(towns) == {5000, 3000}
    a = towns[5000]
    assert a["total"] == 12 and a["placed"] == 12  # "Quiet" (3 sales) excluded
    assert [s["rank"] for s in a["streets"]] == list(range(1, 13))
    assert a["streets"][0]["median_ppm"] == 90000
    assert all(len(s["recent"]) == bs.RECENT_CAP for s in a["streets"])
    assert a["streets"][0]["recent"][0]["date"] > a["streets"][0]["recent"][-1]["date"]
    assert all(s["badge"] is not None for s in a["streets"][:10])
    assert all(s["badge"] is None for s in a["streets"][10:])
    assert a["streets"][0]["segments"] and len(a["streets"][0]["dots"]) == 3
    assert [h["hood"] for h in a["hoods"]] == ["Dear", "Cheap"]  # Thin: <5, no figure
    assert a["hoods_below_min"] == 1
    b = towns[3000]
    assert b["total"] == 1 and b["placed"] == 0 and b["streets"][0]["badge"] is None
    nat = index["nationwide"]
    assert nat["total"] == 13 and nat["placed"] == 12
    assert nat["streets"][0]["street"] == "Street 0" and nat["streets"][0]["code"] == 5000


def test_streets_page_guards_stale_town_loads_and_retries_failures():
    js = (SITE / "assets" / "app.js").read_text(encoding="utf-8")
    # Sequence guard: a slow town file cannot paint under a newer heading.
    assert "let streetsSeq = 0" in js
    assert "const seq = ++streetsSeq" in js
    assert js.count("if (!current()) return;") >= 4
    # A rejected town load is evicted so a later visit retries.
    assert "streetsTownCache.delete(code)" in js
    # Legend states the percentile scale and the clamping.
    assert "5th to the 95th percentile" in js
    assert "clamp to the end colour" in js


def test_explorer_legend_not_shifted_off_phone_screen():
    css = (SITE / "assets" / "site.css").read_text(encoding="utf-8")
    # Desktop centres the legend with translateX(-50%); the stacked
    # phone layout must drop that transform or the card sits half
    # its width off-screen left (x=-155 at 390px before the fix).
    phone = css.split("@media (max-width: 880px)", 1)[1]
    assert ".exp-legend-card { transform: none; }" in phone
    assert "width: min(300px, calc(100% - 24px))" in css


def test_trust_strip_and_honesty_labels(meta):
    page = (SITE / "index.html").read_text(encoding="utf-8")
    js = (SITE / "assets" / "app.js").read_text(encoding="utf-8")
    assert 'id="trust"' in page
    assert "nadlan.gov.il" in page
    for label in ("Source:", "Data as of:", "Coverage:", "Caveat:"):
        assert label in js
    assert "asking prices are not closing prices" in js
    assert 'lang="he"' in js


def test_noscript_headline_matches_data(meta, towns):
    page = (SITE / "index.html").read_text(encoding="utf-8")
    assert "<noscript>" in page
    block = page.split("<noscript>", 1)[1].split("</noscript>", 1)[0]
    nat = json.loads((DATA / "national.json").read_text(encoding="utf-8"))
    row = next(r for r in nat["series"] if r["year"] == meta["latest_full_year"])
    assert f"{row['median_ppm']:,}" in block
    assert f"{row['clean_sales']:,}" in block
    assert meta["deals_through"] in block
    assert "nadlan.gov.il" in block
    assert "asking prices" in block


def test_static_shell_summary_and_retry(meta):
    """Before JavaScript runs, <main> itself says what this shows, the
    source and the dates, with a way to retry — not bare "Loading…"."""
    page = (SITE / "index.html").read_text(encoding="utf-8")
    main = page.split('<main id="main"', 1)[1].split("</main>", 1)[0]
    nat = json.loads((DATA / "national.json").read_text(encoding="utf-8"))
    row = next(r for r in nat["series"] if r["year"] == meta["latest_full_year"])
    assert f"{row['median_ppm']:,}" in main
    assert str(meta["latest_full_year"]) in main
    assert f"{meta['towns_reliable_full_year']} towns" in main
    assert meta["deals_through"] in main
    assert "Tax Authority" in main
    assert "not asking prices" in main
    assert "try again" in main.lower()
    js = (SITE / "assets" / "app.js").read_text(encoding="utf-8")
    assert "Sale prices did not load" in js
    assert "Check your connection, then try again" in js
    # Retry is a real button wired in JS (no inline handler), and the
    # failure box is prepended so the shell summary stays on screen.
    assert 'id="load-retry"' in js
    assert 'addEventListener("click", () => location.reload())' in js
    assert 'onclick="location.reload()"' not in js


def test_size_bands_suppress_tiny_n(meta):
    r = json.loads((DATA / "rooms.json").read_text(encoding="utf-8"))
    sb = r["size_bands"]
    assert sb["min_sales"] >= 10
    assert len(sb["bands"]) == 5
    assert sb["towns"]
    for code, rows in sb["towns"].items():
        for band, n, price, ppm, area in rows:
            assert n >= sb["min_sales"], (code, band, n)
            assert 0 <= band < len(sb["bands"])
    for rows in r["towns"].values():
        for band, n, price, ppm, area in rows:
            assert n >= r["min_sales"], (band, n)


def test_place_card_answer_first_benchmarks_and_trend():
    js = (SITE / "assets" / "app.js").read_text(encoding="utf-8")
    css = (SITE / "assets" / "site.css").read_text(encoding="utf-8")
    assert "function answerHTML" in js and "function benchmarkSection" in js
    assert "place-answer" in js
    assert "vs the Israel median" in js
    assert "towns with a figure (5+ sales, reliable at" in js
    assert "fewer than 5 towns in this district" in js
    assert "size_bands" in js and "By home size" in js
    assert "Price per m² over time" in js
    assert ".place-answer" in css


def test_parcel_recent_cap_is_last_ten():
    src = (SITE / "tools" / "build_parcels.py").read_text(encoding="utf-8")
    assert "RECENT = 10" in src
    idx = DATA / "parcels" / "index.json"
    if idx.exists():
        assert json.loads(idx.read_text(encoding="utf-8"))["recent_per_parcel"] == 10


def test_search_index_is_held_and_offers_he_and_en():
    app = (SITE / "assets" / "app.js").read_text(encoding="utf-8")
    for token in ("const normSearch =", "const placeIndex = () =>", "addrIndexCache", "norm: r.norm", "id=\"pcl-sugg\"", "Street names in the register are in Hebrew"):
        assert token in app, token
    assert "placeIndex().filter((e) => e.kind === \"hood\")" in app
