"""Municipality polygons for the map: load them and colour them from a table of values.

Boundaries come from sources/municipalities.geojson (built by build_boundaries.py). They are matched
to the Tax Authority's town names with the same normalisation as urban.py. Towns with no polygon
(most moshavim and kibbutzim) stay as points on the map. No Streamlit here.
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

import colors
from urban import normalize

PATH = Path(__file__).resolve().parent / "sources" / "municipalities.geojson"
NEIGHBOURHOOD_PATH = Path(__file__).resolve().parent / "sources" / "neighbourhoods.geojson"


def load(path: Path = PATH) -> dict:
    """The boundary FeatureCollection, each feature keyed by its normalised name."""
    doc = json.loads(path.read_text(encoding="utf-8"))
    for feat in doc["features"]:
        feat["properties"]["key"] = normalize(feat["properties"]["name"])
    return doc


def load_neighbourhoods(path: Path = NEIGHBOURHOOD_PATH) -> dict:
    """Neighbourhood polygons, each keyed by (normalised settlement, normalised neighbourhood)."""
    doc = json.loads(path.read_text(encoding="utf-8"))
    for feat in doc["features"]:
        p = feat["properties"]
        p["key"] = f"{normalize(p['settlement'])}|{normalize(p['name'])}"
    return doc


def neighbourhood_coverage(places: pd.DataFrame, boundaries: dict) -> pd.Series:
    """True for each neighbourhood row (settlement_name, name) that has a polygon."""
    keys = {f["properties"]["key"] for f in boundaries["features"]}
    row_keys = places["settlement_name"].fillna("").map(normalize) + "|" + places["name"].fillna("").map(normalize)
    return row_keys.isin(keys)


def neighbourhood_choropleth(places: pd.DataFrame, values: pd.Series, boundaries: dict, diverging: bool,
                             label_fmt) -> dict:
    """A FeatureCollection of neighbourhood polygons filled by ``values`` (aligned to ``places``).

    A polygon with no figure is drawn grey. Several polygons can share one name; each gets the figure.
    """
    row_keys = (places["settlement_name"].fillna("").map(normalize) + "|"
                + places["name"].fillna("").map(normalize))
    labels = dict(zip(row_keys, places["name"]))
    settlements = dict(zip(row_keys, places["settlement_name"]))
    value_by_key = {}
    for k, v in zip(row_keys, values):
        if k not in value_by_key or pd.isna(value_by_key[k]):
            value_by_key[k] = v
    keys = [k for k in value_by_key]
    fill_values = pd.Series([value_by_key[k] for k in keys], index=keys, dtype="float64")
    fills = dict(zip(keys, colors.scale(fill_values, diverging)))
    out = []
    for feat in boundaries["features"]:
        key = feat["properties"]["key"]
        if key not in value_by_key:
            continue
        v = value_by_key[key]
        out.append({
            "type": "Feature",
            "geometry": feat["geometry"],
            "properties": {
                "label": f"{labels[key]}, {settlements[key]}",
                "value_text": "n/a" if pd.isna(v) else label_fmt(v),
                "fill": fills.get(key, [90, 90, 90, 120]),
                "extra": "",
            },
        })
    return {"type": "FeatureCollection", "features": out}


def coverage(towns: pd.DataFrame, boundaries: dict) -> pd.Series:
    """True for each town that has a polygon."""
    keys = {f["properties"]["key"] for f in boundaries["features"]}
    return towns["settlement_name"].map(normalize).isin(keys)


def choropleth(towns: pd.DataFrame, values: pd.Series, boundaries: dict, diverging: bool,
               label_fmt, detail: dict[str, str] | None = None) -> dict:
    """A FeatureCollection of the towns that have a polygon, filled by ``values``.

    ``towns`` keeps its index; ``values`` is aligned to it. ``detail`` gives extra tooltip lines
    per town id, e.g. the urban-renewal figure.
    """
    by_key = {}
    for i, row in towns.iterrows():
        by_key.setdefault(normalize(row["settlement_name"]), []).append(i)
    fills = dict(zip(values.index, colors.scale(values, diverging), strict=True))
    out = []
    for feat in boundaries["features"]:
        ids = by_key.get(feat["properties"]["key"])
        if not ids:
            continue
        i = ids[0]
        v = values.get(i)
        text = "n/a" if pd.isna(v) else label_fmt(v)
        out.append({
            "type": "Feature",
            "geometry": feat["geometry"],
            "properties": {
                "label": towns.loc[i, "label"],
                "value_text": text,
                "fill": fills.get(i, [90, 90, 90, 120]),
                "extra": (detail or {}).get(str(towns.loc[i, "id"]), ""),
            },
        })
    return {"type": "FeatureCollection", "features": out}
