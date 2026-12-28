"""The shared map helpers (ui.with_coords, ui.dots_map, ui.gap_map) and the meat & cheese
per-store index behind its map. Streamlit's chart call is captured, not rendered."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import data as D  # noqa: E402
import meat_cheese as MC  # noqa: E402
import streamlit as st  # noqa: E402
import ui  # noqa: E402


@pytest.fixture
def directory(monkeypatch):
    """A store directory: two stores with coordinates in a real area, one without."""
    area = D.area_meta().iloc[0]
    sd = pd.DataFrame(
        {
            "store_id": ["a", "b", "c"],
            "store_name": ["A", "B", "C"],
            "banner": ["Ban", "Ban", "Ban"],
            "brand": ["Br", "Br", "Br"],
            "city": ["", "", ""],
            "city_en": ["", "", ""],
            "store_en": ["", "", ""],
            "address": ["", "", ""],
            "area_id": [area["area_id"], area["area_id"], None],
            "dot_lat": [area["lat"], area["lat"] + 0.001, np.nan],
            "dot_lon": [area["lon"], area["lon"] + 0.001, np.nan],
        }
    )
    monkeypatch.setattr(D, "stores_df", lambda: sd)
    return sd


@pytest.fixture
def drawn(monkeypatch):
    calls = []
    monkeypatch.setattr(st, "pydeck_chart", lambda deck, **kw: calls.append((deck, kw)))
    return calls


def test_with_coords_adds_columns_and_keeps_unknown_stores(directory):
    out = ui.with_coords(pd.DataFrame({"store_id": ["a", "zzz"], "x": [1, 2]}))
    assert list(out["store_id"]) == ["a", "zzz"]
    assert out["dot_lat"].notna().tolist() == [True, False]


def test_with_coords_without_store_id_is_a_no_op(directory):
    df = pd.DataFrame({"x": [1]})
    assert ui.with_coords(df) is df


def test_dots_map_skips_stores_without_coordinates(directory, drawn):
    df = ui.with_coords(pd.DataFrame({"store_id": ["a", "b", "c"]}))
    n = ui.dots_map(
        df, fill=[[1, 2, 3]] * 3, tips=[ui.store_tip(r) for r in df.to_dict("records")], key="t"
    )
    assert n == 2
    assert len(drawn) == 1


def test_dots_map_with_no_coordinates_draws_nothing(directory, drawn):
    df = ui.with_coords(pd.DataFrame({"store_id": ["c", "zzz"]}))
    assert ui.dots_map(df, fill=[[1, 2, 3]] * 2, tips=[{}, {}], key="t") == 0
    assert drawn == []


def test_gap_map_draws_towns_without_dots(directory, drawn):
    stores = pd.DataFrame(
        {"store_id": ["a", "b", "c"], "vs": [-10.0, 15.0, 3.0], "price": [9.0, 11.5, 10.3]}
    )
    stores = stores.merge(directory, on="store_id")
    assert ui.gap_map(stores, key="t", title="x", typical=10.0, unit="/kg")
    assert len(drawn) == 1
    assert all(layer.type != "ScatterplotLayer" for layer in drawn[0][0].layers)


def test_gap_map_without_prices_and_with_nothing_to_draw(directory, drawn):
    assert ui.gap_map(pd.DataFrame({"store_id": ["a"], "vs": [2.0]}), key="t", title="x")
    assert not ui.gap_map(pd.DataFrame({"store_id": ["a"], "vs": [np.nan]}), key="t", title="x")
    assert not ui.gap_map(pd.DataFrame({"store_id": [], "vs": []}), key="t", title="x")


def test_gap_map_only_unlocated_stores_draws_nothing(directory, drawn):
    stores = pd.DataFrame({"store_id": ["c"], "vs": [2.0]})
    assert not ui.gap_map(stores, key="t", title="x")
    assert drawn == []


def test_store_tip_extra_rows_come_first():
    tip = ui.store_tip({"banner": "Ban", "brand": "Br"}, extra=[("Basket", "₪100")])
    assert tip["_k0"] == "Basket"
    assert tip["_v0"] == "₪100"


def rows():
    r = []
    for bc, per in [(1, {"s1": 10, "s2": 12, "s3": 20}), (2, {"s1": 30, "s2": 36, "s3": 60})]:
        for sid, v in per.items():
            r.append(
                {
                    "barcode": bc,
                    "product": str(bc),
                    "store_id": sid,
                    "banner": "B",
                    "brand": "B",
                    "store_name": sid,
                    "city": "",
                    "per_kg": v,
                }
            )
    # s4 lists only one product: below the minimum
    r.append({**r[0], "store_id": "s4"})
    return pd.DataFrame(r)


def test_store_index_averages_gaps_and_drops_thin_stores():
    out = MC.store_index(rows(), min_products=2).set_index("store_id")
    assert set(out.index) == {"s1", "s2", "s3"}
    assert out.loc["s1", "vs_typical"] < 0 < out.loc["s3", "vs_typical"]
    assert MC.store_index(rows(), min_products=1).shape[0] == 4


def test_store_index_empty():
    assert MC.store_index(pd.DataFrame(columns=MC.ROW_COLS)).empty


# -- the pages' own map sections, run in a Streamlit app ---------------------------------

ROOT = Path(__file__).resolve().parents[1]
_PRELUDE = f"""
import sys; sys.path.insert(0, {str(ROOT)!r})
import numpy as np, pandas as pd
import data as D
a = D.area_meta().iloc[0]
sd = pd.DataFrame({{
    "store_id": ["a", "b", "c"], "store_name": ["A", "B", "C"], "banner": ["Ban"] * 3,
    "brand": ["Br"] * 3, "city": ["", "", ""], "city_en": ["", "", ""], "store_en": ["", "", ""],
    "address": ["", "", ""], "area_id": [a["area_id"], a["area_id"], None],
    "dot_lat": [a["lat"], a["lat"] + 0.001, np.nan], "dot_lon": [a["lon"], a["lon"] + 0.001, np.nan],
}})
D.stores_df = lambda: sd
"""


def _run(body: str):
    from streamlit.testing.v1 import AppTest

    at = AppTest.from_string(_PRELUDE + body, default_timeout=60).run()
    assert not at.exception, at.exception
    return at


def test_deals_map_renders_and_survives_no_locations():
    at = _run(
        """
from views import deals
df = pd.DataFrame({"store_id": ["a", "b", "c"], "off": [40.0, 55.0, 35.0], "price": [6.0, 4.5, 6.5],
    "typical": [10.0] * 3, "name": ["x", "y", "z"], "name_en": ["", "", ""], "unit": ["", "/kg", ""],
    "banner": ["Ban"] * 3, "brand": ["Br"] * 3, "store_name": ["A", "B", "C"], "city": [""] * 3})
deals._bargain_map(df)
deals._bargain_map(df.assign(store_id="c"))
deals._bargain_map(pd.DataFrame())
"""
    )
    assert any("known location" in c.value or "No store bargains" in c.value for c in at.caption)


def test_deals_map_aisle_picker_keeps_fruit_and_veg_separate():
    at = _run(
        """
from views import deals
seen = {}
orig_pills = deals.st.pills
orig_choropleth = deals.ui.choropleth
orig_map_deck = deals.ui.map_deck
def fake_pills(label, options, **kw):
    seen[label] = list(options)
    return kw.get("default", "all")
deals.st.pills = fake_pills
captured = []
deals.ui.choropleth = lambda areas, tooltip: (captured.append(areas.copy()) or areas)
deals.ui.map_deck = lambda *a, **k: None
rows = []
for cat, name, name_en, off in [
    ("fruit", "תפוח", "Apple", 50.0),
    ("veg", "חסה", "Lettuce", 45.0),
    ("meat", "בשר", "Beef", 40.0),
]:
    rows.append({"store_id": "a", "off": off, "price": 5.0, "typical": 10.0, "name": name,
        "name_en": name_en, "unit": "/kg", "category": cat, "banner": "Ban", "brand": "Br",
        "store_name": "A", "city": "", "city_en": ""})
df = pd.DataFrame(rows)
deals._bargain_map(df, focus="fruit")
opts = seen["Shade this map by aisle"]
assert "fruit" in opts and "veg" in opts and "meat" in opts
assert "fruit_veg" not in opts and "produce" not in opts
assert set(captured[0]["category"]) == {"fruit"}
assert "Apple" in captured[0]["_deal"].iloc[0]
deals.st.pills = orig_pills
deals.ui.choropleth = orig_choropleth
deals.ui.map_deck = orig_map_deck
"""
    )
    assert not at.exception, at.exception


def test_exotic_map_renders():
    at = _run(
        """
from views import exotic
g = pd.DataFrame({"key": ["mango"] * 3, "store_id": ["a", "b", "c"], "price": [9.0, 11.0, 10.0],
    "updated": pd.Timestamp("2026-01-01", tz="UTC"), "banner": "Ban", "brand": "Br",
    "store_name": ["A", "B", "C"], "city": "", "area_id": [a["area_id"], a["area_id"], None]})
exotic._store_map(g, "mango", 10.0, "kg")
exotic._store_map(g, "mango", float("nan"), "kg")
"""
    )
    assert any("stores sell it" in c.value for c in at.caption)
    assert any("No store prices" in c.value for c in at.caption)


def test_basket_map_renders():
    _run(
        """
from views import basket
pool = pd.DataFrame({"store_id": ["a", "b", "c"], "est_total": [90.0, 110.0, 100.0],
    "carried": [3, 3, 2], "banner": "Ban", "brand": "Br", "store_name": ["A", "B", "C"], "city": ""})
res = D.BasketResult(items=pd.DataFrame(), stores=pool, lines=pd.DataFrame(), typical_total=100.0, n_items=3)
basket._store_map(pool, res)
basket._store_map(pool, D.BasketResult(pd.DataFrame(), pool, pd.DataFrame(), 0.0, 3))
"""
    )


def test_meat_cheese_page_renders_its_map():
    at = _run(
        """
import meat_cheese as MC
from views import meat_cheese as page
r = []
for bc in range(10_000_001, 10_000_007):
    for i, sid in enumerate(["a", "b", "c"]):
        r.append({"barcode": bc, "product": f"p{bc}", "store_id": sid, "banner": f"B{sid}",
                  "brand": f"B{sid}", "store_name": sid, "city": "", "per_kg": 50.0 + 10 * i})
rows = pd.DataFrame(r)
page._load = lambda aisle: (rows, MC.product_summary(rows))
page.render()
"""
    )
    assert len(at.get("deck_gl_json_chart")) == 1


# --- city shapes (Mapping Aliyah outlines) and the green -> amber -> red scale ---------------


def test_city_shapes_replace_area_polygons():
    import json

    from config import CITY_SHAPES_FILE

    shapes = json.loads(Path(CITY_SHAPES_FILE).read_text(encoding="utf-8"))
    meta = D.area_meta().set_index("area_id")
    assert len(shapes) > 150
    assert not meta.loc[list(shapes), "regional"].any()  # councils keep their own polygon
    parts = D.area_parts()
    aid = next(iter(shapes))
    got = parts[parts["area_id"] == aid]["polygon"].tolist()
    assert got == shapes[aid]["polygons"]


def test_city_shape_matches_aliyah_outline():
    import gzip
    import json

    path = Path(__file__).resolve().parents[2] / "mapping_aliyah" / "data" / "localities.geojson.gz"
    if not path.exists():
        pytest.skip("mapping_aliyah data not present")
    aliyah = {
        f["properties"]["name_he"]: f["geometry"]
        for f in json.loads(gzip.decompress(path.read_bytes()))["features"]
    }
    haifa = D.area_meta().query("area_he == 'חיפה'")["area_id"].iloc[0]  # noqa: F841 (used in the query)
    polys = D.area_parts().query("area_id == @haifa")["polygon"].tolist()
    g = aliyah["חיפה"]
    assert polys == (g["coordinates"] if g["type"] == "MultiPolygon" else [g["coordinates"]])


def test_map_scale_runs_green_to_red():
    green, mid, red = ui.diverging_rgb(-10, 10), ui.diverging_rgb(0, 10), ui.diverging_rgb(10, 10)
    assert green[1] > green[0] and red[0] > red[1]  # green-dominant vs red-dominant
    assert mid[0] > 180 and mid[1] > 150 and mid[2] < 120  # amber, not gray
    lo, hi = ui.seq_rgb(1, 100), ui.seq_rgb(100, 100)
    assert lo[1] > lo[0] and hi[0] > hi[1]
    assert ui.seq_rgb(None, 100) == list(ui.NO_DATA_RGB) == [138, 138, 138]
    few, many = ui.count_rgb(1, 100), ui.count_rgb(100, 100)
    assert few[0] > few[1] and many[1] > many[0]  # few stores red, many green


@pytest.mark.parametrize("lat0, lat1", [(29.5, 33.3), (31.9, 32.8), (32.03, 32.15)])
def test_fit_view_shows_everything_it_was_given(lat0, lat1):
    """The whole area fits in the map's height, and fills a good part of it."""
    view = ui.fit_view(
        pd.DataFrame({"lat0": [lat0], "lat1": [lat1], "lon0": [34.8], "lon1": [34.9]}), height=480
    )

    def y(lat):  # Mercator pixels at this zoom
        r = np.radians(lat)
        return np.log(np.tan(np.pi / 4 + r / 2)) * 512 * 2 ** view["zoom"] / (2 * np.pi)

    used = (y(lat1) - y(lat0)) / 480
    assert 0.5 < used <= 1


def test_a_town_click_picks_its_towns(monkeypatch):
    """The town layer carries area_id, and _pick_town turns a clicked one into the Towns filter."""
    from views import basket

    area = D.area_meta().iloc[0]["area_id"]
    values = pd.DataFrame({"area_id": [area], "_fill": [[1, 2, 3]], "area": ["x"]})
    layers = ui.choropleth(values, tooltip=ui.tooltip_html([("Area", "{area}")], title="{area}"))
    clicked = pd.DataFrame(layers[1].data).iloc[0].to_dict()
    state = {
        "bk_map": {"selection": {"objects": {"towns": [clicked]}}},
        "bk_area_cities": {area: ["Town A", "Town B"]},
    }
    monkeypatch.setattr(basket.st, "session_state", state)
    basket._pick_town()
    assert state["bk_towns"] == ["Town A", "Town B"]
