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


def load(path: Path = PATH) -> dict:
    """The boundary FeatureCollection, each feature keyed by its normalised name."""
    doc = json.loads(path.read_text(encoding="utf-8"))
    for feat in doc["features"]:
        feat["properties"]["key"] = normalize(feat["properties"]["name"])
    return doc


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
