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
    monkeypatch.setattr(PD.S, "crawl_complete", lambda code: False)
    monkeypatch.setattr(PD.S, "others_by_parcel", lambda code: {})
    monkeypatch.setattr(PD.S, "others_complete", lambda code: False)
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


def test_crawl_writes_done_marker_only_when_finished(tmp_path, monkeypatch):
    S.crawl("5000", client=FakeClient(town_features()), out_dir=tmp_path, centre=(32.0715, 34.7815))
    assert S.crawl_complete("5000", out_dir=tmp_path)
    assert json.loads((tmp_path / "5000.done.json").read_text())["parcels"] == 5

    capped = tmp_path / "capped"
    monkeypatch.setattr(S, "MAX_CELLS", 3)
    out = S.crawl(
        "5000", client=FakeClient(town_features()), out_dir=capped, centre=(32.0715, 34.7815)
    )
    assert out["stopped_at_cap"]
    assert not S.crawl_complete("5000", out_dir=capped)


def test_build_uses_nearby_parcels_and_gives_each_gap_a_reason(tmp_path, monkeypatch):
    deals = pd.DataFrame(
        {
            "settlement_code": ["5000"] * 6,
            # "01"/"02" must match the layer's "1"/"2"; 7/7 is filed under another town;
            # 1/99 is a parcel the layer doesn't list on a known block; 8/1 an unknown block;
            # the last row has no block number at all.
            "gush": ["01", "1", "7", "1", "8", ""],
            "chelka": ["02", "2.0", "7", "99", "1", "3"],
            "is_clean": [True] * 6,
            "ppm": [30000.0, 40000.0, 50000.0, 1e4, 1e4, 1e4],
            "deal_amount": [3e6, 4e6, 5e6, 1e6, 1e6, 1e6],
            "deal_year": [2025] * 6,
            "deal_date": pd.to_datetime(["2025-01-01"] * 5 + ["2025-12-30"]),
        }
    )
    monkeypatch.setattr(PD.C, "load", lambda path: (deals, {}))
    monkeypatch.setattr(PD.S, "crawl_complete", lambda code: True)
    monkeypatch.setattr(PD.S, "others_complete", lambda code: True)
    monkeypatch.setattr(PD.P, "OUT_DIR", tmp_path / "none")
    monkeypatch.setattr(PD, "OUT", tmp_path / "out")
    monkeypatch.setattr(
        PD.S,
        "shapes_by_parcel",
        lambda code: {
            ("1", "2"): {"geometry": square(34.78, 32.07), "legal_area": 400.0, "suffix": "0"}
        },
    )
    monkeypatch.setattr(
        PD.S,
        "others_by_parcel",
        lambda code: {
            ("7", "7"): {"geometry": square(34.79, 32.07), "legal_area": 300.0, "suffix": "0"}
        },
    )
    cov = PD.build("5000")
    assert cov["clean_sales_placed_on_parcel"] == 3
    assert cov["clean_sales_placed_by_source"] == {"ok_layer": 2, "ok_layer_nearby": 1}
    assert cov["clean_sales_unplaced_by_reason"] == {
        "parcel_not_in_layer": 1,
        "block_not_in_layer": 1,
        "no_block_number": 1,
    }
    assert cov["layer_crawl_complete"] is True
    assert cov["parcels_with_polygon_from_nearby"] == 1
    gaps = json.loads((tmp_path / "out" / "5000_gaps.json").read_text())
    assert gaps["top_blocks_by_reason"]["block_not_in_layer"] == [{"gush": "8", "clean_sales": 1}]

    # 1/99 is shown on block 1's outline; block 8 has no parcels in the layer, so it can't be.
    assert cov["clean_sales_on_block_outline"] == 1
    assert cov["blocks_with_outline"] == 1
    import gzip

    with gzip.open(tmp_path / "out" / "5000_blocks.geojson.gz", "rt") as f:
        (block,) = json.load(f)["features"]
    assert block["properties"]["gush"] == "1"
    assert block["properties"]["parcel_numbers"] == 1
    assert block["properties"]["clean_sales"] == 1
    assert block["properties"]["median_ppm_2025_nis"] == 10000
    assert block["geometry"]["type"] == "Polygon"


def test_block_outlines_join_a_blocks_parcels_from_every_source():
    own = {("1", "2"): {"geometry": square(34.78, 32.07)}, ("2", "1"): {"geometry": square(35, 31)}}
    nearby = {("1", "3"): {"geometry": square(34.781, 32.07)}}
    outlines = PD.block_outlines({"1", "5"}, [own, nearby])
    assert set(outlines) == {"1"}
    from shapely.geometry import shape

    geom = shape(outlines["1"])
    assert geom.geom_type == "Polygon"
    assert abs(geom.area - 2 * 0.001 * 0.001) < 1e-9


def test_norm_number():
    assert [PD.norm_number(v) for v in ["06111", "12.0", " 7 ", "", "0", "12a", None, "3.5"]] == [
        "6111",
        "12",
        "7",
        "",
        "",
        "",
        "",
        "",
    ]


def test_crawl_saves_other_town_parcels_and_collect_others_backfills(tmp_path):
    S.crawl("5000", client=FakeClient(town_features()), out_dir=tmp_path, centre=(32.0715, 34.7815))
    others = S.others_by_parcel("5000", out_dir=tmp_path)
    assert ("7000", "4") in others and others[("7000", "4")]["locality"] == "6600"
    assert S.others_complete("5000", out_dir=tmp_path)

    # A town walked before others were saved: drop the others files, then backfill.
    (tmp_path / "5000.others.jsonl").unlink()
    (tmp_path / "5000.others_cells.jsonl").unlink()
    assert not S.others_complete("5000", out_dir=tmp_path)
    client = FakeClient(town_features())
    out = S.collect_others("5000", client=client, out_dir=tmp_path)
    assert out["other_cells_fetched"] > 0
    assert ("7000", "4") in S.others_by_parcel("5000", out_dir=tmp_path)
    assert S.others_complete("5000", out_dir=tmp_path)
    again = FakeClient(town_features())
    assert S.collect_others("5000", client=again, out_dir=tmp_path)["other_cells_fetched"] == 0
    assert again.calls == []


def test_others_by_parcel_leaves_out_ambiguous_pairs(tmp_path):
    rows = [
        {"gush": "1", "suffix": "0", "chelka": "1", "locality": "6600", "geometry": square(0, 0)},
        {"gush": "1", "suffix": "0", "chelka": "1", "locality": "6200", "geometry": square(1, 1)},
        {"gush": "2", "suffix": "1", "chelka": "5", "locality": "", "geometry": square(2, 2)},
        {"gush": "2", "suffix": "0", "chelka": "5", "locality": "", "geometry": square(3, 3)},
    ]
    (tmp_path / "5000.others.jsonl").write_text("\n".join(json.dumps(r) for r in rows))
    out = S.others_by_parcel("5000", out_dir=tmp_path)
    assert ("1", "1") not in out
    assert out[("2", "5")]["suffix"] == "0"


def test_coverage_note_warns_only_while_shapes_are_still_being_fetched():
    import longrun

    finished = {
        "archive_rows": 250853,
        "clean_sales": 100133,
        "clean_sales_placed_on_parcel": 88091,
        "clean_share_placed": 0.8797,
        "deal_rows_by_parcel_status": {"ok_layer": 219755, "no_shape": 31098},
        "layer_crawl_complete": True,
        "clean_sales_unplaced_by_reason": {"parcel_not_in_layer": 9000, "block_not_in_layer": 3042},
    }
    level, text = longrun.parcel_coverage_note(finished)
    assert level == "caption"
    assert "88,091 of this town's 100,133 clean home sales (88%) are on the map" in text
    assert "still being fetched" not in text
    assert text.index("9,000") < text.index("3,042")
    assert "re-divided" in text
    assert "on their block" not in text

    level, text = longrun.parcel_coverage_note({**finished, "clean_sales_on_block_outline": 8500})
    assert "still shows 8,500 of those on their block" in text

    old_file = {k: v for k, v in finished.items() if k != "clean_sales_unplaced_by_reason"}
    level, text = longrun.parcel_coverage_note(old_file)
    assert "12,042" in text

    partial = {
        **finished,
        "layer_crawl_complete": False,
        "deal_rows_by_parcel_status": {"ok_layer": 219755, "not_fetched": 31098},
    }
    level, text = longrun.parcel_coverage_note(partial)
    assert level == "warning"
    assert "still being fetched" in text


def test_top_towns_orders_by_clean_sales(tmp_path):
    from pipeline import parcel_towns as T

    path = tmp_path / "localities.csv"
    pd.DataFrame(
        {
            "settlement_code": ["1", "2", "3", "4"],
            "all_clean_sales": [10, 300, None, 200],
            "lat": [31.0, 32.0, 32.0, None],
            "lon": [34.0, 34.8, 34.8, None],
        }
    ).to_csv(path, index=False)
    assert T.top_towns(3, localities=path) == ["2", "1", "3"]


def test_run_reports_a_failing_town_and_goes_on():
    from pipeline import parcel_towns as T

    def crawl(code):
        if code == "bad":
            raise RuntimeError("boom")
        return {"parcels": 7, "stopped_at_cap": False}

    out = T.run(
        ["bad", "5000"],
        crawl=crawl,
        build=lambda c: {"clean_sales": 3, "clean_share_placed": 1.0},
        collect=None,
    )
    assert out[0]["error"].startswith("RuntimeError")
    assert out[1]["parcels_in_layer"] == 7 and out[1]["clean_sales"] == 3


def test_load_parcels_reads_block_outlines_when_present(tmp_path, monkeypatch):
    import gzip

    import longrun

    folder = tmp_path / "parcels"
    folder.mkdir()
    for name, features in (("5000_parcels", []), ("5000_blocks", [{"type": "Feature"}])):
        with gzip.open(folder / f"{name}.geojson.gz", "wt") as f:
            json.dump({"type": "FeatureCollection", "features": features}, f)
    (folder / "5000_coverage.json").write_text("{}")
    monkeypatch.setattr(longrun, "DATA", tmp_path)
    longrun.load_parcels.clear()  # other tests may have cached the real Tel Aviv files
    assert longrun.load_parcels("5000")["blocks"] == [{"type": "Feature"}]
    (folder / "5000_blocks.geojson.gz").unlink()
    longrun.load_parcels.clear()  # st.cache_data keeps the first answer
    assert longrun.load_parcels("5000")["blocks"] == []


def test_block_outlines_survive_self_crossing_parcels():
    from pipeline import parcel_deals

    bowtie = {"type": "Polygon", "coordinates": [[[0, 0], [1, 1], [1, 0], [0, 1], [0, 0]]]}
    square = {"type": "Polygon", "coordinates": [[[1, 0], [2, 0], [2, 1], [1, 1], [1, 0]]]}
    source = {("7104", "1"): {"geometry": bowtie}, ("7104", "2"): {"geometry": square}}
    out = parcel_deals.block_outlines({"7104"}, [source], tolerance=0)
    assert out["7104"]["type"] in {"Polygon", "MultiPolygon"}


def test_block_outlines_drop_lines_left_by_repair():
    from pipeline import parcel_deals

    # A square with a spike: make_valid returns the square plus a stray line.
    spiky = {
        "type": "Polygon",
        "coordinates": [[[0, 0], [1, 0], [1, 1], [1, 2], [1, 1], [0, 1], [0, 0]]],
    }
    out = parcel_deals.block_outlines({"30212"}, [{("30212", "3"): {"geometry": spiky}}], 0)
    assert out["30212"]["type"] in {"Polygon", "MultiPolygon"}
    assert out["30212"]["coordinates"]
