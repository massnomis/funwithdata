"""Municipality polygons for the map: load them and colour them from a table of values.

Boundaries come from sources/municipalities.geojson (built by build_boundaries.py). They are matched
to the Tax Authority's town names with the same normalisation as urban.py. Towns with no polygon
(most moshavim and kibbutzim) stay as points on the map. No Streamlit here.
"""

from __future__ import annotations

import json
from pathlib import Path

import colors
import pandas as pd
from shapely.geometry import Point, shape
from shapely.strtree import STRtree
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


def neighbourhood_matches(places: pd.DataFrame, boundaries: dict) -> dict[int, object]:
    """Map each neighbourhood polygon (by feature index) to one row of ``places`` (by its index label).

    Two passes. First, a polygon takes the row with the same town and neighbourhood name. Then a row
    with no name match takes the first unclaimed polygon of its town that contains its point. Each row
    is used at most once, so no two polygons share one figure. Rows that match neither stay points.
    """
    feats = boundaries["features"]
    sett = [normalize(f["properties"]["settlement"]) for f in feats]
    by_key: dict[str, list[int]] = {}
    for i, f in enumerate(feats):
        by_key.setdefault(f["properties"]["key"], []).append(i)
    matches: dict[int, object] = {}
    claimed: set = set()
    sk = places["settlement_name"].fillna("").map(normalize)
    nk = places["name"].fillna("").map(normalize)
    for label, s, n in zip(places.index, sk, nk, strict=True):
        for i in by_key.get(f"{s}|{n}", []):
            if i not in matches:
                matches[i] = label
                claimed.add(label)
    # spatial pass: unclaimed rows with a point, against polygons of the same town
    shapes = [shape(f["geometry"]) for f in feats]
    tree = STRtree(shapes)
    taken = set(matches)
    for label, s, lat, lon in zip(
        places.index,
        sk,
        places.get("lat", pd.Series(index=places.index, dtype=float)),
        places.get("lon", pd.Series(index=places.index, dtype=float)),
        strict=True,
    ):
        if label in claimed or pd.isna(lat) or pd.isna(lon):
            continue
        pt = Point(lon, lat)
        for j in tree.query(pt):
            j = int(j)
            if j in taken or sett[j] != s or not shapes[j].contains(pt):
                continue
            matches[j] = label
            taken.add(j)
            claimed.add(label)
            break
    return matches


def neighbourhood_coverage(places: pd.DataFrame, boundaries: dict) -> pd.Series:
    """True for each row of ``places`` that has a polygon (by name or by point)."""
    used = set(neighbourhood_matches(places, boundaries).values())
    return pd.Series([label in used for label in places.index], index=places.index, dtype=bool)


def neighbourhood_choropleth(
    places: pd.DataFrame,
    values: pd.Series,
    boundaries: dict,
    diverging: bool,
    label_fmt,
    tips: dict | None = None,
) -> dict:
    """A FeatureCollection of neighbourhood polygons filled by ``values`` (aligned to ``places``).

    Only polygons matched to a row are drawn; a matched row with no figure is drawn grey. ``tips``
    gives the tooltip properties per row (by index label), see present.tooltip.
    """
    matches = neighbourhood_matches(places, boundaries)
    feats = boundaries["features"]
    idx = list(matches)
    vals = pd.Series([values.get(matches[i]) for i in idx], index=range(len(idx)), dtype="float64")
    fills = colors.scale(vals, diverging)
    out = []
    for k, i in enumerate(idx):
        f = feats[i]
        row = matches[i]
        v = vals.iloc[k]
        out.append(
            {
                "type": "Feature",
                "geometry": f["geometry"],
                "properties": {
                    "label": f"{places.loc[row, 'name']}, {places.loc[row, 'settlement_name']}",
                    "value_text": "–" if pd.isna(v) else label_fmt(v),
                    "fill": fills[k],
                    "extra": "",
                    **(tips.get(row) or {} if tips is not None else {}),
                },
            }
        )
    return {"type": "FeatureCollection", "features": out}


def coverage(towns: pd.DataFrame, boundaries: dict) -> pd.Series:
    """True for each town that has a polygon."""
    keys = {f["properties"]["key"] for f in boundaries["features"]}
    return towns["settlement_name"].map(normalize).isin(keys)


def choropleth(
    towns: pd.DataFrame,
    values: pd.Series,
    boundaries: dict,
    diverging: bool,
    label_fmt,
    detail: dict[str, str] | None = None,
    tips: dict | None = None,
) -> dict:
    """A FeatureCollection of the towns that have a polygon, filled by ``values``.

    ``towns`` keeps its index; ``values`` is aligned to it. ``detail`` gives extra tooltip lines
    per town id, e.g. the urban-renewal figure. ``tips`` gives the tooltip properties per town (by index label), see present.tooltip.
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
        text = "–" if pd.isna(v) else label_fmt(v)
        out.append(
            {
                "type": "Feature",
                "geometry": feat["geometry"],
                "properties": {
                    "label": towns.loc[i, "label"],
                    "value_text": text,
                    "fill": fills.get(i, [90, 90, 90, 120]),
                    "extra": (detail or {}).get(str(towns.loc[i, "id"]), ""),
                    **((tips.get(i) or {}) if tips is not None else {}),
                },
            }
        )
    return {"type": "FeatureCollection", "features": out}
