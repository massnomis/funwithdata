"""Municipality polygons for the map: load them and colour them from a table of values.

Boundaries come from sources/municipalities.geojson (built by build_boundaries.py). They are matched
to the Tax Authority's town names with the same normalisation as urban.py. Towns with no polygon
(most moshavim and kibbutzim) stay as points on the map. No Streamlit here.
"""

from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass
from pathlib import Path

import colors
import neighbourhood_ids
import pandas as pd
from shapely.geometry import MultiPoint, Point, mapping, shape
from shapely.ops import voronoi_diagram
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
    """Neighbourhood polygons, each with a stable ``id`` and a legacy ``key``.

    ``id`` is the identity (neighbourhood_ids.py): distinct areas that
    share settlement+name stay distinct, and a blank settlement is
    flagged ``settlement_unknown`` rather than guessed. Files built
    before ids existed get the derived id here, so old and new files
    key the same way. ``key`` (normalised settlement|name) is kept for
    the English-names join, which is name-based by design; it is NOT
    unique and must not be used as identity.
    """
    doc = json.loads(path.read_text(encoding="utf-8"))
    neighbourhood_ids.assign_ids(doc["features"])
    for feat in doc["features"]:
        p = feat["properties"]
        p["key"] = f"{normalize(p['settlement'])}|{normalize(p['name'])}"
    return doc


def neighbourhoods_by_id(boundaries: dict) -> dict[str, dict]:
    """Feature id -> feature. Raises on a duplicate id instead of merging."""
    out: dict[str, dict] = {}
    for feat in boundaries["features"]:
        fid = feat["properties"]["id"]
        if fid in out:
            raise ValueError(f"duplicate neighbourhood id: {fid!r}")
        out[fid] = feat
    return out


# Town names the Tax Authority spells differently from the Mapping Center layer (normalised keys
# are compared, so only real differences need a line). Letters ו and י are also ignored in town
# keys (זכרון / זיכרון, יקנעם / יוקנעם).
TOWN_ALIASES = {
    "נצרת עילית": "נוף הגליל",  # renamed in 2019
    "כוכב יאיר": "כוכב יאיר-צור יגאל",
    "מודיעין-מכבים-רע": "מודיעין-מכבים-רעות",  # the Tax Authority cuts names at 16-20 letters
    "בן שמן (מושב)": "בן שמן",
    "כסרא-סמיע": "כסרה - סמיע",
    "כעביה-טבאש-חג'אג'": "כעביה טבאש חג'אג'רה",
    "סאג'ור": "סג'ור",
    "שבלי - אום אל-גנם": "שבלי - אום אל-ר'נם",
}
_ALIASES = {normalize(k): normalize(v) for k, v in TOWN_ALIASES.items()}
_HIDDEN = re.compile("[\u200e\u200f\u202a-\u202e\u2066-\u2069\ufeff\u05be]")
_HOOD_PREFIX = re.compile(r"^\s*(שכונת|שכונה|שכ['׳])\s*")
_NUMBER = re.compile(r"^\s*(\d+)(\s+-\s+.*)?$")  # "5", "5 - הפרחים", not "17-18"
TRUNCATED_AT = 19  # a Tax Authority name this long may have been cut short
NEAR_M = 50  # a point this close to a polygon's edge counts as inside it
LOOSE_M = 5000  # a town matched by loose spelling must have its point this close to the outline


def _no_vowels(key: str) -> str:
    """Drop ו and י after the first letter (spelling with or without them), for keys of 3+ letters."""
    return key[0] + re.sub("[וי]", "", key[1:]) if len(key) > 2 else key


def town_key(name: str | None) -> str:
    """A town key that matches the Tax Authority's and the Mapping Center's spellings."""
    key = normalize(_HIDDEN.sub("", str(name or "")))
    return _no_vowels(_ALIASES.get(key, key))


def hood_key(name: str | None) -> str:
    """The exact neighbourhood key (as before), ignoring hidden marks."""
    return normalize(_HIDDEN.sub("", str(name or "")))


def loose_hood_key(name: str | None) -> str:
    """A looser neighbourhood key: no leading 'שכונה', and no ו or י after the first letter."""
    raw = _HOOD_PREFIX.sub("", _HIDDEN.sub("", str(name or "")))
    return _no_vowels(normalize(raw) or hood_key(name))


def _metres(pt: Point, geom) -> float:
    """Rough distance in metres from a point to a geometry (0 inside), fine at Israel's latitude."""
    return pt.distance(geom) * 111_000 * (1 + math.cos(math.radians(pt.y))) / 2


@dataclass
class HoodShape:
    """One outline drawn for one row of ``places``.

    ``how`` is "name" (same name), "loose name" (same name once spelling and a leading 'שכונה'
    are set aside, or a cut-short name), "point" (the row's point is in the polygon) or "split"
    (several rows' points fall in one polygon, which is shared between them by nearest point;
    these outlines are approximate). ``polygon`` is the Mapping Center's own name for it.
    """

    row: object
    geometry: object
    how: str
    polygon: str
    feature: int
    hood_id: str = ""


def neighbourhood_shapes(places: pd.DataFrame, boundaries: dict) -> list[HoodShape]:
    """The outline(s) for each row of ``places`` (by its index label).

    Three passes over the polygons of the row's own town. First, a polygon with the same name
    (all of its pieces, when the layer has several with that name). Then the same name in a looser
    form: spelling, a leading 'שכונה', a leading number ("5 - הפרחים" and "שכונה 5"), or a name the
    Tax Authority cut short. Last, the polygon that holds the row's point (or is within NEAR_M of
    it). When the points of several rows fall in one polygon, that polygon holds several of the Tax
    Authority's neighbourhoods, so it is split between them by nearest point instead of being given
    to whichever row came first. Rows that match nothing stay points.
    """
    feats = boundaries["features"]
    f_town = [town_key(f["properties"]["settlement"]) for f in feats]
    f_name = [f["properties"]["name"] for f in feats]
    f_id = [f["properties"].get("id", "") for f in feats]
    f_exact = [hood_key(n) for n in f_name]
    f_loose = [loose_hood_key(n) for n in f_name]
    shapes = [shape(f["geometry"]) for f in feats]
    by_town: dict[str, list[int]] = {}
    for i, t in enumerate(f_town):
        by_town.setdefault(t, []).append(i)

    rows = list(places.index)
    r_town = dict(zip(rows, places["settlement_name"].fillna("").map(town_key), strict=True))
    r_raw = dict(zip(rows, places["name"].fillna("").astype(str), strict=True))
    lat = places["lat"] if "lat" in places else pd.Series(index=places.index, dtype=float)
    lon = places["lon"] if "lon" in places else pd.Series(index=places.index, dtype=float)
    r_pt = {
        label: Point(x, y)
        for label, x, y in zip(rows, lon, lat, strict=True)
        if pd.notna(x) and pd.notna(y)
    }

    taken: dict[int, object] = {}  # feature index -> row label
    how: dict[int, str] = {}
    claimed: set = set()

    def give(label, idx: list[int], kind: str) -> None:
        for i in idx:
            taken[i] = label
            how[i] = kind
        claimed.add(label)

    # 1. same name
    for label in rows:
        key = hood_key(r_raw[label])
        idx = [i for i in by_town.get(r_town[label], []) if i not in taken and f_exact[i] == key]
        if key and idx:
            give(label, idx, "name")

    # 2. looser name; a key that two open rows of one town share is ambiguous and skipped
    def loose_candidates(label) -> list[int]:
        raw = r_raw[label]
        key = loose_hood_key(raw)
        if not key:
            return []
        open_idx = [i for i in by_town.get(r_town[label], []) if i not in taken]
        idx = [i for i in open_idx if f_loose[i] == key]
        if not idx:
            num = _NUMBER.match(raw)
            if num:
                idx = [i for i in open_idx if f_loose[i] == num.group(1)]
        if not idx and len(raw.strip()) >= TRUNCATED_AT and len(key) >= 6:
            idx = [i for i in open_idx if f_loose[i].startswith(key)]
        return idx if len({f_exact[i] for i in idx}) == 1 else []

    pending = [label for label in rows if label not in claimed]
    wanted: dict[int, list] = {}
    found = {}
    for label in pending:
        idx = loose_candidates(label)
        if idx:
            found[label] = idx
            for i in idx:
                wanted.setdefault(i, []).append(label)
    for label, idx in found.items():
        if all(len(wanted[i]) == 1 for i in idx):
            give(label, idx, "loose name")

    # 3. point in polygon; group the rows by the polygon their point falls in
    groups: dict[int, list] = {}
    for label in rows:
        if label in claimed or label not in r_pt:
            continue
        pt = r_pt[label]
        own = by_town.get(r_town[label], [])
        inside = [i for i in own if shapes[i].contains(pt)]
        if not inside:
            near = [(d, i) for i in own if (d := _metres(pt, shapes[i])) <= NEAR_M]
            inside = [min(near)[1]] if near else []
        if inside:
            groups.setdefault(inside[0], []).append(label)

    out: list[HoodShape] = []
    split: dict[int, list[tuple[object, object]]] = {}
    for i, members in groups.items():
        owner = taken.get(i)
        if owner is None and len(members) == 1:
            give(members[0], [i], "point")
            continue
        sharers = list(members)
        if owner is not None:
            if owner not in r_pt or _metres(r_pt[owner], shapes[i]) > NEAR_M:
                continue  # the owner has no point here: nothing to split by
            sharers = [owner, *sharers]
        pieces = _split(shapes[i], [(s, r_pt[s]) for s in sharers])
        if len(pieces) < 2:
            if owner is None and pieces:
                give(pieces[0][0], [i], "point")
            continue
        split[i] = pieces
        for s, _ in pieces:
            claimed.add(s)
        taken.pop(i, None)

    for i, label in taken.items():
        out.append(HoodShape(label, shapes[i], how[i], f_name[i], i, f_id[i]))
    for i, pieces in split.items():
        for label, geom in pieces:
            out.append(HoodShape(label, geom, "split", f_name[i], i, f_id[i]))
    return out


def _split(poly, sharers: list[tuple[object, Point]]) -> list[tuple[object, object]]:
    """Share ``poly`` between rows by nearest point (Voronoi cells clipped to it)."""
    seen, pts = set(), []
    for label, pt in sharers:
        key = (round(pt.x, 5), round(pt.y, 5))  # about 1 m: two rows on one spot cannot be split
        if key not in seen:
            seen.add(key)
            pts.append((label, pt))
    if len(pts) < 2:
        return [(pts[0][0], poly)] if pts else []
    cells = voronoi_diagram(MultiPoint([p for _, p in pts]), envelope=poly.envelope.buffer(0.01))
    out = []
    for label, pt in pts:
        cell = next((c for c in cells.geoms if c.contains(pt)), None)
        if cell is None:
            continue
        piece = poly.intersection(cell)
        if not piece.is_empty and piece.area > 0:
            out.append((label, piece))
    return out


def neighbourhood_matches(places: pd.DataFrame, boundaries: dict) -> dict[int, object]:
    """Whole polygons given to one row: feature index -> row label (split polygons left out)."""
    return {s.feature: s.row for s in neighbourhood_shapes(places, boundaries) if s.how != "split"}


def neighbourhood_coverage(places: pd.DataFrame, boundaries: dict) -> pd.Series:
    """True for each row of ``places`` that has an outline."""
    used = {s.row for s in neighbourhood_shapes(places, boundaries)}
    return pd.Series([label in used for label in places.index], index=places.index, dtype=bool)


def neighbourhood_choropleth(
    places: pd.DataFrame,
    values: pd.Series,
    boundaries: dict,
    diverging: bool,
    label_fmt,
    tips: dict | None = None,
    shapes: list[HoodShape] | None = None,
    domain=None,
) -> dict:
    """A FeatureCollection of neighbourhood outlines filled by ``values`` (aligned to ``places``).

    Only outlines matched to a row are drawn; a matched row with no figure is drawn grey. ``tips``
    gives the tooltip properties per row (by index label), see present.tooltip. An outline split
    from a larger polygon says in its tooltip footer that it is approximate.
    """
    shapes = shapes if shapes is not None else neighbourhood_shapes(places, boundaries)
    vals = pd.Series([values.get(s.row) for s in shapes], index=range(len(shapes)), dtype="float64")
    fills = colors.scale(vals, diverging, domain=domain)
    out = []
    for k, s in enumerate(shapes):
        row = s.row
        v = vals.iloc[k]
        props = {
            "id": s.hood_id,
            "label": f"{places.loc[row, 'name']}, {places.loc[row, 'settlement_name']}",
            "value_text": "–" if pd.isna(v) else label_fmt(v),
            "fill": fills[k],
            "extra": "",
            **((tips.get(row) or {}) if tips is not None else {}),
        }
        if s.how == "split":
            note = f"Outline approximate: part of the map's '{s.polygon}' area."
            props["foot"] = f"{props.get('foot', '')} {note}".strip()
        out.append(
            {"type": "Feature", "geometry": _round(mapping(s.geometry)), "properties": props}
        )
    return {"type": "FeatureCollection", "features": out}


def _round(obj):
    if isinstance(obj, float):
        return round(obj, 5)
    if isinstance(obj, list | tuple):
        return [_round(x) for x in obj]
    if isinstance(obj, dict):
        return {k: _round(v) for k, v in obj.items()}
    return obj


def _near(town: pd.Series, geometry: dict) -> bool:
    """False only when the town has a point and it is far from the outline (another place)."""
    lat, lon = town.get("lat"), town.get("lon")
    if pd.isna(lat) or pd.isna(lon):
        return True
    return _metres(Point(lon, lat), shape(geometry)) <= LOOSE_M


def _town_matches(towns: pd.DataFrame, boundaries: dict) -> dict[int, object]:
    """Feature index -> town index label. The same name first, then the looser ``town_key``,
    which is only trusted when the town's point is near the outline."""
    out: dict[int, object] = {}
    matched: set = set()
    for key in (normalize, town_key):
        by_key: dict[str, object] = {}
        for label, name in towns["settlement_name"].items():
            if label not in matched:
                by_key.setdefault(key(name), label)
        for i, feat in enumerate(boundaries["features"]):
            label = by_key.get(key(feat["properties"]["name"]))
            if i not in out and label is not None and label not in matched:
                if key is town_key and not _near(towns.loc[label], feat["geometry"]):
                    continue
                out[i] = label
                matched.add(label)
    return out


def coverage(towns: pd.DataFrame, boundaries: dict) -> pd.Series:
    """True for each town that has a polygon."""
    return pd.Series(
        towns.index.isin(list(_town_matches(towns, boundaries).values())),
        index=towns.index,
        dtype=bool,
    )


def choropleth(
    towns: pd.DataFrame,
    values: pd.Series,
    boundaries: dict,
    diverging: bool,
    label_fmt,
    detail: dict[str, str] | None = None,
    tips: dict | None = None,
    fills: dict | None = None,
    domain=None,
) -> dict:
    """A FeatureCollection of the towns that have a polygon, filled by ``values``.

    ``towns`` keeps its index; ``values`` is aligned to it. ``detail`` gives extra tooltip lines
    per town id, e.g. the urban-renewal figure. ``tips`` gives the tooltip properties per town (by index label), see present.tooltip.
    """
    paints = (
        fills
        if fills is not None
        else dict(zip(values.index, colors.scale(values, diverging, domain=domain), strict=True))
    )
    out = []
    for k, i in sorted(_town_matches(towns, boundaries).items()):
        feat = boundaries["features"][k]
        v = values.get(i)
        text = "–" if pd.isna(v) else label_fmt(v)
        out.append(
            {
                "type": "Feature",
                "geometry": feat["geometry"],
                "properties": {
                    "label": towns.loc[i, "label"],
                    "value_text": text,
                    "fill": paints.get(i, [138, 138, 138, 255]),
                    "extra": (detail or {}).get(str(towns.loc[i, "id"]), ""),
                    **((tips.get(i) or {}) if tips is not None else {}),
                },
            }
        )
    return {"type": "FeatureCollection", "features": out}
