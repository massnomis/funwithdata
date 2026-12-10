"""Bulk parcel shapes from the national parcel layer, with the API faked."""

import json

import pandas as pd
from pipeline import parcel_deals as PD
from pipeline import parcel_shapes as S
from pipeline.overapi import Client


def square(lon, lat, d=0.001):
    return {
        "type": "Polygon",
        "coordinates": [
            [[lon, lat], [lon + d, lat], [lon + d, lat + d], [lon, lat + d], [lon, lat]]
        ],
    }


def feature(gush, chelka, lon, lat, town="5000", suffix="0"):
    return {
        "type": "Feature",
        "geometry": square(lon, lat),
        "properties": {
            "GUSH_NUM": str(gush),
            "GUSH_SUFFI": suffix,
            "PARCEL": str(chelka),
            "LEGAL_AREA": "500.0",
            "LOCALITY_I": town,
        },
    }


class FakeClient(Client):
    """Answers bbox queries from a fixed list of features, two per page."""

    def __init__(self, features):
        super().__init__(interval=0, sleep=lambda s: None)
        self.features = features
        self.calls = []

    def get_json(self, path, params=None, timeout=60):
        self.calls.append(dict(params))
        x0, y0, x1, y1 = (float(v) for v in params["bbox"].split(","))
        hits = []
        for f in self.features:
            lon, lat = f["geometry"]["coordinates"][0][0]
            if x0 <= lon < x1 and y0 <= lat < y1:
                hits.append(f)
        page = hits[params["offset"] : params["offset"] + 2]
        return {
            "type": "FeatureCollection",
            "features": page,
            "exceededTransferLimit": params["offset"] + 2 < len(hits),
        }


def town_features():
    # Three parcels of town 5000 in the centre box, one two boxes east (reached by spreading),
    # one parcel of another town next door, and one far away that must not be reached.
    return [
        feature(6111, 1, 34.7815, 32.0715),
        feature(6111, 2, 34.7825, 32.0725),
        feature(6111, 3, 34.7835, 32.0735),
        feature(6112, 9, 34.8015, 32.0715),
        feature(6112, 9, 34.8015, 32.0716, suffix="1"),
        feature(7000, 4, 34.7715, 32.0715, town="6600"),
        feature(9999, 1, 35.2, 31.7),
    ]


def test_crawl_spreads_filters_and_pages(tmp_path):
    client = FakeClient(town_features())
    out = S.crawl("5000", client=client, out_dir=tmp_path, centre=(32.0715, 34.7815))
    rows = [json.loads(line) for line in (tmp_path / "5000.jsonl").read_text().splitlines()]
    keys = {(r["gush"], r["suffix"], r["chelka"]) for r in rows}
    assert keys == {
        ("6111", "0", "1"),
        ("6111", "0", "2"),
        ("6111", "0", "3"),
        ("6112", "0", "9"),
        ("6112", "1", "9"),
    }
    assert out["parcels"] == 5
    assert not out["stopped_at_cap"]
    # The centre box has three parcels, so it needed two pages.
    centre = S.cell_bbox(S.cell_of(32.0715, 34.7815))
    assert [c["offset"] for c in client.calls if c["bbox"] == centre] == [0, 2]
    assert all(c["columns"] == S.COLUMNS for c in client.calls)


def test_crawl_resumes_without_refetching(tmp_path):
    S.crawl("5000", client=FakeClient(town_features()), out_dir=tmp_path, centre=(32.0715, 34.7815))
    again = FakeClient(town_features())
    out = S.crawl("5000", client=again, out_dir=tmp_path, centre=(32.0715, 34.7815))
    assert again.calls == []
    assert out["cells_fetched_this_run"] == 0
    assert out["parcels"] == 5


def test_shapes_by_parcel_prefers_suffix_zero(tmp_path):
    S.crawl("5000", client=FakeClient(town_features()), out_dir=tmp_path, centre=(32.0715, 34.7815))
    shapes = S.shapes_by_parcel("5000", out_dir=tmp_path)
    assert set(shapes) == {("6111", "1"), ("6111", "2"), ("6111", "3"), ("6112", "9")}
    assert shapes[("6112", "9")]["suffix"] == "0"
    assert shapes[("6111", "1")]["legal_area"] == 500.0


def test_layer_shapes_fill_gaps_but_never_replace_a_fetched_polygon():
    fetched = pd.DataFrame(
        [
            {
                "gush": "1",
                "chelka": "1",
                "status": "ok",
                "geojson": json.dumps(square(1, 1)),
                "neighbourhoods": ["A"],
                "legal_area": 10,
            },
            {
                "gush": "1",
                "chelka": "2",
                "status": "not_found",
                "geojson": None,
                "neighbourhoods": [],
                "legal_area": None,
            },
            {
                "gush": "1",
                "chelka": "3",
                "status": "not_found",
                "geojson": None,
                "neighbourhoods": [],
                "legal_area": None,
            },
        ]
    )
    layer = {
        ("1", "1"): {"geometry": square(5, 5), "legal_area": 99.0, "suffix": "0"},
        ("1", "2"): {"geometry": square(2, 2), "legal_area": 20.0, "suffix": "0"},
        ("1", "4"): {"geometry": square(4, 4), "legal_area": 40.0, "suffix": "0"},
    }
    out = PD.with_layer_shapes(fetched, layer).set_index(["gush", "chelka"])
    assert out.loc[("1", "1"), "status"] == "ok"
    assert json.loads(out.loc[("1", "1"), "geojson"]) == square(1, 1)
    assert out.loc[("1", "2"), "status"] == "ok_layer"
    assert out.loc[("1", "3"), "status"] == "not_found"
    assert out.loc[("1", "4"), "status"] == "ok_layer"
    assert len(out) == 4


def test_layer_shapes_work_without_a_per_parcel_fetch():
    out = PD.with_layer_shapes(
        pd.DataFrame(columns=PD.PARCEL_COLUMNS),
        {("1", "2"): {"geometry": square(2, 2), "legal_area": 20.0, "suffix": "0"}},
    )
    assert out["status"].tolist() == ["ok_layer"]


def test_build_places_deals_on_layer_shapes(tmp_path, monkeypatch):
    deals = pd.DataFrame(
        {
            "settlement_code": ["5000"] * 4 + ["3000"],
            "gush": ["1", "1", "1", "2", "1"],
            "chelka": ["2", "2", "3", "5", "2"],
            "is_clean": [True, True, True, False, True],
            "ppm": [30000.0, 40000.0, 50000.0, 1.0, 9.0],
            "deal_amount": [3e6, 4e6, 5e6, 1.0, 9.0],
            "deal_year": [2024, 2025, 2025, 2025, 2025],
            "deal_date": pd.to_datetime(
                ["2024-05-01", "2025-12-30", "2025-06-01", "2025-01-01", "2025-01-01"]
            ),
        }
    )
    monkeypatch.setattr(PD.C, "load", lambda path: (deals, {}))
    monkeypatch.setattr(PD.P, "OUT_DIR", tmp_path / "none")
    monkeypatch.setattr(PD, "OUT", tmp_path / "out")
    monkeypatch.setattr(
        PD.S,
        "shapes_by_parcel",
        lambda code: {
            ("1", "2"): {"geometry": square(34.78, 32.07), "legal_area": 400.0, "suffix": "0"}
        },
    )
    cov = PD.build("5000")
    assert cov["clean_sales"] == 3
    assert cov["clean_sales_placed_on_parcel"] == 2
    assert cov["parcels_with_polygon_from_layer"] == 1
    assert cov["deal_rows_by_parcel_status"] == {"ok_layer": 2, "not_fetched": 2}
    import gzip

    with gzip.open(tmp_path / "out" / "5000_parcels.geojson.gz", "rt") as f:
        (feat,) = json.load(f)["features"]
    assert feat["properties"]["median_ppm_nis"] == 35000
    assert feat["properties"]["median_ppm_2025_nis"] == 40000
    assert feat["properties"]["legal_area_m2"] == 400
