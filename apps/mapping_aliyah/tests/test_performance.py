"""Performance slice: compact deck spec, shared caches, once-built index.

The map layer is ~1,700 polygons with hover text. pydeck's default
to_json pretty-prints it (indent=2), so Streamlit sent a ~14 MB spec
to the browser on every rerun for a ~4 MB layer. These tests pin the
compact spec, the once-built place index, and the cache choices that
stop multi-megabyte pickle copies on every interaction.
"""

import json
import sys
from pathlib import Path

import pandas as pd
import pydeck as pdk

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import mapdata  # noqa: E402
from compact_deck import CompactDeck  # noqa: E402


def _features(n=50):
    return {
        "type": "FeatureCollection",
        "features": [
            {
                "type": "Feature",
                "geometry": {
                    "type": "Polygon",
                    "coordinates": [[[35.0 + i / 1000, 32.0], [35.01, 32.0],
                                     [35.01, 32.01], [35.0, 32.0]]],
                },
                "properties": {"name": f"Place {i}", "fill": [1, 2, 3],
                               "tt_1": "Founded: 1900"},
            }
            for i in range(n)
        ],
    }


def test_compact_deck_spec_parses_the_same_but_is_far_smaller():
    kwargs = dict(
        layers=[pdk.Layer("GeoJsonLayer", _features(), pickable=True,
                          get_fill_color="properties.fill")],
        initial_view_state=pdk.ViewState(latitude=31.75, longitude=35.05,
                                         zoom=7.4),
        map_style="dark",
        tooltip={"html": "<div>{name}</div><div>{tt_1}</div>"},
    )
    pretty = pdk.Deck(**kwargs).to_json()
    compact = CompactDeck(**kwargs).to_json()
    assert json.loads(compact) == json.loads(pretty)
    assert "\n  " not in compact
    assert len(compact) < len(pretty) / 2


def _index_fixture():
    df = pd.DataFrame(
        {
            "key": ["a", "b", "c"],
            "name": ["Rafat", "Rafat", "Haifa"],
            "region": ["West Bank", "West Bank", "Israel"],
        }
    )
    collection = {
        "features": [
            {"geometry": {"type": "Polygon",
                          "coordinates": [[[35.0, 32.0], [35.2, 32.0],
                                           [35.2, 32.2], [35.0, 32.0]]]},
             "properties": {"key": "a"}},
            {"geometry": {"type": "MultiPolygon",
                          "coordinates": [[[[36.0, 33.0], [36.2, 33.0],
                                            [36.2, 33.2], [36.0, 33.0]]]]},
             "properties": {"key": "b"}},
            {"geometry": {"type": "Polygon",
                          "coordinates": [[[34.9, 32.8], [35.0, 32.8],
                                           [35.0, 32.9], [34.9, 32.8]]]},
             "properties": {"key": "c"}},
        ]
    }
    base = {"a": "Rafat (West Bank)", "b": "Rafat (West Bank)",
            "c": "Haifa (Israel)"}
    return df, mapdata.place_index(df, collection, base)


def test_place_index_orders_by_name_and_keeps_rows_by_key():
    _, index = _index_fixture()
    assert index["ordered_keys"] == ["c", "a", "b"]  # Haifa, Rafat, Rafat
    assert index["by_key"]["c"]["name"] == "Haifa"


def test_place_labels_add_coordinates_only_for_shown_duplicates():
    df, index = _index_fixture()
    keys, by_key, labels = mapdata.place_labels(index, df)
    assert keys == ["c", "a", "b"]
    assert set(by_key) == {"a", "b", "c"}
    # Both Rafats shown: told apart by position, as before.
    assert labels["a"].startswith("Rafat (West Bank) (32.")
    assert labels["b"].startswith("Rafat (West Bank) (33.")
    assert labels["c"] == "Haifa (Israel)"
    # One Rafat shown: no coordinate suffix, as before.
    keys, _, labels = mapdata.place_labels(index, df[df["key"] == "a"])
    assert keys == ["a"]
    assert labels["a"] == "Rafat (West Bank)"


def test_app_shares_big_objects_instead_of_copying_them_per_rerun():
    source = (ROOT / "app.py").read_text(encoding="utf-8")
    # cache_data pickle-copies its return value on every hit; the
    # collection+frame, the map features and the place index are
    # read-only in the app, so they are shared resources instead.
    assert "@st.cache_resource" in source
    assert "def load()" in source
    assert "def map_features(" in source
    assert "def _place_index()" in source
    assert "CompactDeck(" in source
    # The old per-rerun index rebuilds are gone.
    assert "def _compare_index()" not in source
    assert "autocomplete_labels(shown)" not in source
