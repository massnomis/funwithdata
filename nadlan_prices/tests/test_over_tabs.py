"""The neighbourhood map, property lookup and land tenders tabs, with over.org.il faked."""

import gzip
import json
from pathlib import Path

import hoods
import lookup
import pandas as pd
import surroundings as around
import tenders
from pipeline import hood_prices as H
from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parents[1]


def square(lon, lat, d=0.01):
    return {
        "type": "Polygon",
        "coordinates": [
            [[lon, lat], [lon + d, lat], [lon + d, lat + d], [lon, lat + d], [lon, lat]]
        ],
    }


# -- neighbourhood price tiles --------------------------------------------------------------


def test_tile_numbers_match_the_tile_that_holds_tel_aviv():
    assert H.tile_xy(34.78, 32.08) == (2443, 1662)
    tiles = H.tiles_for_bounds([(34.75, 32.03, 34.85, 32.13)])
    assert (2443, 1662) in tiles
    assert len(tiles) == len(set(tiles))


def test_merge_joins_a_neighbourhood_split_across_tiles():
    half_a = {
        "type": "Feature",
        "id": 7,
        "geometry": square(34.0, 32.0),
        "properties": {
            "id": 7,
            "name": "הצפון הישן, תל אביב -יפו",
            "n": 40,
            "med": 61000,
            "n0": 35,
            "chg": 4.2,
        },
    }
    half_b = {**half_a, "geometry": square(34.01, 32.0)}
    other = {
        "type": "Feature",
        "id": 8,
        "geometry": square(35.0, 31.0),
        "properties": {"id": 8, "name": "שכונה ד", "n": 1, "med": None, "n0": 0},
    }
    out = H.merge([half_a, half_b, other])
    assert len(out) == 2
    north = next(f for f in out if f["id"] == "7")
    assert north["properties"]["hood"] == "הצפון הישן"
    assert north["properties"]["town"] == "תל אביב -יפו"
    from shapely.geometry import shape

    assert abs(shape(north["geometry"]).area - 0.0002) < 1e-6
    d = next(f for f in out if f["id"] == "8")["properties"]
    assert d["town"] == "" and d["chg"] is None


class TileClient:
    def __init__(self):
        self.paths = []

    def get_json(self, path, params=None, timeout=60):
        self.paths.append((path, params))
        x = int(path.split("/")[-2])
        return {
            "features": [
                {
                    "type": "Feature",
                    "id": x,
                    "geometry": square(34 + x / 1000, 32),
                    "properties": {
                        "id": x,
                        "name": f"h{x}, עיר",
                        "n": 10,
                        "med": 1000 * x,
                        "n0": 9,
                        "chg": 1.0,
                    },
                }
            ]
        }


def test_build_writes_a_file_the_tab_can_show(tmp_path):
    client = TileClient()
    meta = H.build(years=1, client=client, tiles=[(1, 5), (2, 5)], out_dir=tmp_path)
    assert meta["neighbourhoods"] == 2 and meta["with_median"] == 2
    assert client.paths[0] == (
        "/api/deals/price-map/hood/12/1/5.geojson",
        {"kind": "apt", "years": 1},
    )
    path = tmp_path / "hood_prices_1y.geojson.gz"
    with gzip.open(path, "rt") as f:
        data = json.load(f)
    assert hoods.table(data)["town"].tolist() == ["עיר", "עיר"]
    at = AppTest.from_string(
        f"import sys; sys.path.insert(0, {str(ROOT)!r})\nfrom pathlib import Path\nimport hoods\nhoods.render(Path({str(path)!r}))",
        default_timeout=60,
    ).run()
    assert not at.exception
    assert any("2 neighbourhoods, 2 with a median" in c.value for c in at.caption)


def test_tooltip_handles_missing_price():
    props = hoods.tooltip_props(
        {"hood": "<b>x</b>", "town": "עיר", "n": 2, "med": None, "chg": None}
    )
    assert (
        "too few sales" in props["hv"] and "<b>x</b>" in props["title"]
    )  # shown as text, not parsed


# -- property lookup ------------------------------------------------------------------------

LOOKUP = {
    "data": [
        {
            "parcel_key": "7091-0-7",
            "identity": {
                "gush": 7091,
                "gush_suffix": 0,
                "helka": 7,
                "settlement": {"code": 5000, "name": "תל אביב -יפו"},
                "point": {"lat": 32.08, "lon": 34.77},
            },
            "stat_area": {
                "code": 511,
                "division": "2022",
                "population": 4100,
                "population_year": 2022,
                "socio": {"eshkol": 9, "index_year": 2019, "yishuv_stat": 50000344},
            },
            "deals": {"deals": 12},
            "match": {"method": "address"},
        }
    ],
    "caveats": ["הערה"],
}
LAYER = {
    "features": [
        {
            "type": "Feature",
            "geometry": square(34.77, 32.08, 0.0005),
            "properties": {
                "GUSH_NUM": "7091",
                "GUSH_SUFFI": "1",
                "PARCEL": "7",
                "LEGAL_AREA": "1.0",
            },
        },
        {
            "type": "Feature",
            "geometry": square(34.77, 32.08, 0.0005),
            "properties": {
                "GUSH_NUM": "7091",
                "GUSH_SUFFI": "0",
                "PARCEL": "7",
                "LEGAL_AREA": "812.0",
            },
        },
        {
            "type": "Feature",
            "geometry": square(34.77, 32.08, 0.0005),
            "properties": {
                "GUSH_NUM": "7091",
                "GUSH_SUFFI": "0",
                "PARCEL": "8",
                "LEGAL_AREA": "9.0",
            },
        },
    ]
}
SALES = {
    "data": [
        {
            "date": "2020-01-05",
            "amount": 3000000,
            "area_sqm": 80,
            "rooms": 3,
            "price_per_sqm": 37500,
            "settlement_code": 5000,
        },
        {
            "date": "2024-03-01",
            "amount": 4400000,
            "area_sqm": 80,
            "rooms": 3,
            "price_per_sqm": 55000,
            "settlement_code": 5000,
        },
        {
            "date": "2023-03-01",
            "amount": 1,
            "area_sqm": 1,
            "rooms": 1,
            "price_per_sqm": 1,
            "settlement_code": 6600,
        },
    ]
}
TENDERS = {
    "lots": [
        {
            "year": "2019",
            "tender_number": "1/2019",
            "lot_name": "1",
            "units": 20,
            "winning_amount": 9e6,
            "winner": 'חברה בע"מ',
            "status": "סגור",
        }
    ]
}


# What is around the fake parcel at 32.08 N, 34.77 E.
SHELTERS = {
    "features": [
        # about 111 m north, twice in one MultiPoint as the real layer does
        {"geometry": {"type": "MultiPoint", "coordinates": [[34.77, 32.081], [34.77, 32.081]]}},
        {"geometry": {"type": "Point", "coordinates": [34.77, 32.0827]}},  # about 300 m
        {"geometry": {"type": "Point", "coordinates": [34.77, 32.09]}},  # about 1.1 km: too far
    ]
}
NOISE = {
    "features": [
        {"geometry": square(34.76, 32.07, 0.02), "properties": {"ldn": "60-65", "name": "תל-אביב"}},
        {"geometry": square(34.79, 32.07, 0.02), "properties": {"ldn": "65+", "name": "תל-אביב"}},
    ]
}


def plan(number, use, code, status="אישור", sample="2026-11-06T21:47:35Z", geometry=None):
    return {
        "geometry": geometry or square(34.769, 32.079, 0.002),
        "properties": {
            "מספר תכנית": number,
            "שם תכנית": f"תכנית {number}",
            "סטטוס התכנית": status,
            "שם הישות": use,
            "קוד הישות": code,
            "מספר תא שטח": "1",
            "קישור לתוכנית": "https://mavat.iplan.gov.il/SV4/1/1/310",
            "תאריך דגימה": sample,
        },
    }


ZONING = {
    "features": [
        plan("507-1", "מגורים ב'", "60", sample="2026-08-02T21:37:00Z"),
        plan("507-1", "מגורים ב'", "60"),  # the same use sampled again later
        plan("507-2", 'יעוד עפ"י תכנית מאושרת אחרת', "995", status="הפקדה להתנגדויות/השגות"),
        plan("507-3", "התכנית אינה חלה", "999"),  # the plan does not apply here
        plan("507-4", "מגורים", "10", status="נדחתה"),  # rejected
        plan("507-5", "דרך מוצעת", "830", geometry=square(34.8, 32.1, 0.001)),  # elsewhere
    ]
}


def crime_records(filters):
    if filters.get("StatisticAreaKod") == 50000344:
        rows = (
            [("700", "עבירות כלפי הרכוש")] * 3
            + [("400", "עבירות נגד גוף")]
            + [("1999", "קבוצה חדשה")]
        )
        return [
            {"StatisticGroupKod": c, "StatisticGroup": n, "StatisticArea": "הצפון הישן (21)"}
            for c, n in rows
        ]
    if filters.get("YeshuvKod") == 5000:
        n = {None: 40, 700: 25, 200: 5}.get(filters.get("StatisticGroupKod"), 0)
        return [{"Year": "2025"}] * n
    return []


def fake_crime(path, params):
    p = dict(params)
    rows = crime_records(json.loads(p["filters"]))
    start = p["offset"]
    return {"result": {"records": rows[start : start + p["limit"]], "total": len(rows)}}


def fake_fetch(path, params=()):
    if path in around.SHELTER_LAYERS:
        return (
            SHELTERS if path == around.SHELTER_LAYERS[0] else {"features": SHELTERS["features"][:1]}
        )
    if path == around.NOISE_LAYER:
        return NOISE
    if path == around.ZONING_LAYER:
        return ZONING
    if path.endswith("/datastore_search"):
        return fake_crime(path, params)
    if path == "/api/nadlan/lookup":
        return LOOKUP
    if path == lookup.LAYER:
        return LAYER
    if path.startswith("/api/deals/parcel/"):
        return SALES
    if path.startswith("/api/michrazim/parcel/"):
        return TENDERS
    if path.startswith("/api/nadlan/parcel/"):
        return {
            "data": [
                {
                    "identity": {
                        "settlement": {"code": 5000, "name": "תל אביב -יפו"},
                        "point": {"lat": 32.08, "lon": 34.77},
                        "addresses": [{"street": "דיזנגוף", "number": 50}],
                    }
                }
            ]
        }
    raise AssertionError(path)


def test_lookup_helpers(monkeypatch):
    monkeypatch.setattr(lookup, "fetch", fake_fetch)
    found = lookup.by_address("תל אביב יפו", "דיזנגוף", "50")
    assert (found["gush"], found["helka"], found["town_code"]) == ("7091", "7", "5000")
    shape = lookup.parcel_shape(found["point"], "7091", "7")
    assert shape["properties"]["GUSH_SUFFI"] == "0"
    frame = lookup.sales("7091", "7", "5000")
    assert frame["date"].tolist() == ["2024-03-01", "2020-01-05"]
    lots = lookup.tenders("7091", "7")
    assert "winner" not in lots.columns and "Winning bid ₪" in lots.columns
    (only,) = lookup.by_parcel("7091", "7")
    assert only["addresses"] == ["דיזנגוף 50"]


def test_chart_points_leave_out_impossible_prices_per_sqm():
    frame = pd.DataFrame(
        {
            "date": ["2020-01-05", "2021-06-01", "2022-03-01", "2024-03-01", "2024-05-01", "bad"],
            # ₪52M/m² is the Dizengoff 50 record that flattened the chart; ₪900 is a share sale.
            "price_per_sqm": [48_000, 52_000, 55_000, 52_000_000, 900, 50_000],
        }
    )
    points, dropped = lookup.chart_points(frame)
    assert points["price_per_sqm"].tolist() == [48_000, 52_000, 55_000]
    assert dropped == 2  # the bad date is not counted: it was never chartable
    assert lookup.chart_points(pd.DataFrame())[1] == 0
    assert lookup.chart_points(pd.DataFrame({"date": ["2020-01-01"]}))[0].empty


def test_lookup_tab_says_when_a_sale_is_left_off_the_chart():
    script = (
        f"import sys; sys.path.insert(0, {str(ROOT)!r}); sys.path.insert(0, {str(Path(__file__).parent)!r})\n"
        "import copy, lookup, test_over_tabs as T\n"
        "sales = copy.deepcopy(T.SALES)\n"
        "sales['data'][0]['price_per_sqm'] = 52_000_000\n"
        "sales['data'].append(dict(sales['data'][1], date='2022-01-01'))\n"
        "sales['data'].append(dict(sales['data'][1], date='2023-01-01'))\n"
        "lookup.fetch = lambda p, q=(): sales if p.startswith('/api/deals/parcel/') else T.fake_fetch(p, q)\n"
        "lookup.render()"
    )
    at = AppTest.from_string(script, default_timeout=60).run()
    at.text_input(key="lk_city").input("תל אביב יפו")
    at.text_input(key="lk_street").input("דיזנגוף")
    at.text_input(key="lk_number").input("50").run()
    assert not at.exception
    assert any("left off the chart" in c.value for c in at.caption)


def test_lookup_tab_renders_a_parcel():
    script = (
        f"import sys; sys.path.insert(0, {str(ROOT)!r}); sys.path.insert(0, {str(Path(__file__).parent)!r})\n"
        "import lookup, test_over_tabs as T\nlookup.fetch = T.fake_fetch\nlookup.render()"
    )
    at = AppTest.from_string(script, default_timeout=60).run()
    at.text_input(key="lk_city").input("תל אביב יפו")
    at.text_input(key="lk_street").input("דיזנגוף")
    at.text_input(key="lk_number").input("50").run()
    assert not at.exception
    assert any("Parcel 7091/7" in s.value for s in at.subheader)
    # zoning, police cases, sales and tenders
    assert len(at.dataframe) == 4
    text = " ".join(m.value for m in at.markdown)
    assert "Shelters within 500 m:** 2" in text
    assert "60-65 dB Ldn" in text
    assert "Police cases in statistical area הצפון הישן (21), 2025:** 5 (town: 40)" in text


# -- land tenders ---------------------------------------------------------------------------


def test_compare_frame_puts_land_and_homes_on_one_scale():
    years = pd.DataFrame(
        {"year": [1999, 2020, 2021], "median_land_cost_per_unit": [1.0, 300000.0, None]}
    )
    homes = pd.DataFrame({"year": [2020, 2021], "median_price_nis": [1500000.0, 1600000.0]})
    out = tenders.compare_frame(years, homes)
    assert sorted(out["series"].unique()) == ["Land per home (tender)", "Median home sale"]
    assert out["year"].min() == 2020
    assert len(out) == 3


def test_tenders_tab_renders(monkeypatch):
    script = (
        f"import sys; sys.path.insert(0, {str(ROOT)!r})\n"
        "import lookup, tenders\n"
        "def fake(path, params=()):\n"
        "    if path.endswith('series'):\n"
        "        return {'years': [{'year': '2021', 'lots': 5, 'lots_won': 4, 'units_won': 80, 'median_land_cost_per_unit': 250000}]}\n"
        "    return {'data': [{'year': '2026', 'settlement_code': '9000', 'lot_name': 'א', 'status': 'פתוח להגשת הצעות', 'winner': None, 'units': 10}]}\n"
        "lookup.fetch = fake\n"
        "tenders.render()"
    )
    at = AppTest.from_string(script, default_timeout=60).run()
    assert not at.exception
    assert not any("Open for bids now" in m.value for m in at.markdown)
    at.text_input(key="td_town").input("באר שבע").run()
    assert not at.exception
    assert any("Open for bids now" in m.value for m in at.markdown)


def test_sales_pages_by_200(monkeypatch):
    """over.org.il refuses a limit above 200 (HTTP 422): sales are read 200 at a time."""
    asked = []

    def paged(path, params=()):
        p = dict(params)
        asked.append((p["limit"], p["offset"]))
        start, total = p["offset"], 450
        rows = [
            {"date": f"2020-01-{(i % 28) + 1:02d}", "amount": 1000 + i}
            for i in range(start, min(start + p["limit"], total))
        ]
        return {"data": rows, "total": total}

    monkeypatch.setattr(lookup, "fetch", paged)
    frame = lookup.sales("7092", "191")
    assert asked == [(200, 0), (200, 200), (200, 400)]
    assert len(frame) == 450


def test_lookup_page_survives_an_http_error():
    """An error answer from over.org.il shows a notice, not a traceback."""
    script = (
        f"import sys; sys.path.insert(0, {str(ROOT)!r}); sys.path.insert(0, {str(ROOT / 'tests')!r})\n"
        "import requests, lookup, test_over_tabs as T\n"
        "def fake(path, params=()):\n"
        "    if path.startswith('/api/deals/parcel/'):\n"
        "        raise requests.HTTPError('422 Client Error')\n"
        "    return T.fake_fetch(path, params)\n"
        "lookup.fetch = fake\n"
        "lookup.render()"
    )
    at = AppTest.from_string(script, default_timeout=60).run()
    at.text_input(key="lk_city").input("תל אביב יפו")
    at.text_input(key="lk_street").input("דיזנגוף")
    at.text_input(key="lk_number").input("50").run()
    assert not at.exception
    assert any("did not answer" in w.value for w in at.warning)
