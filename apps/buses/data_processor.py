"""
Data transformation layer.

Pure functions that turn Stride API payloads into tidy pandas frames. No
Streamlit imports: callers do their own caching.
"""

from __future__ import annotations

import math
import re
from collections.abc import Iterable
from dataclasses import dataclass
from typing import NamedTuple

import numpy as np
import pandas as pd
from config import (
    CITY_TEL_AVIV,
    INTERCITY_MIN_KM,
    ISRAEL_LAT_RANGE,
    ISRAEL_LON_RANGE,
    LIVE_ACTIVE_MAX_AGE_MIN,
    LIVE_STALE_NEWEST_MIN,
    LIVE_TAIL_MAX_AGE_MIN,
    LOOKBACK_CHOICES_MIN,
    OPERATOR_NAMES_EN,
    ROUTE_TYPE_NAMES,
    SPEED_BANDS,
    VOLUME_RAMP,
    hex_to_rgb,
)
from predict import Schedule, eta_range_min, predict

# ---------------------------------------------------------------------------
# Geometry
# ---------------------------------------------------------------------------


class BBox(NamedTuple):
    min_lat: float
    max_lat: float
    min_lon: float
    max_lon: float

    def as_api_params(self) -> dict[str, float]:
        """Stride uses suffix operators for ranges on lat/lon."""
        return {
            "lat__greater_or_equal": self.min_lat,
            "lat__lower_or_equal": self.max_lat,
            "lon__greater_or_equal": self.min_lon,
            "lon__lower_or_equal": self.max_lon,
        }

    def contains(self, lat: pd.Series, lon: pd.Series) -> pd.Series:
        return lat.between(self.min_lat, self.max_lat) & lon.between(self.min_lon, self.max_lon)


def haversine_bbox(lat: float, lon: float, radius_km: float) -> BBox:
    """Approximate lat/lon envelope around a point. Good enough for filtering."""
    lat_delta = radius_km / 111.0
    cos_lat = max(math.cos(math.radians(lat)), 1e-6)
    lon_delta = abs(radius_km / (111.0 * cos_lat))
    return BBox(lat - lat_delta, lat + lat_delta, lon - lon_delta, lon + lon_delta)


_EARTH_KM = 6371.0088


def distance_km(lat1, lon1, lat2, lon2):
    """Great-circle distance in km. Works on scalars or numpy/pandas arrays."""
    p1, p2 = np.radians(lat1), np.radians(lat2)
    dphi = p2 - p1
    dlmb = np.radians(np.asarray(lon2, dtype=float) - np.asarray(lon1, dtype=float))
    a = np.sin(dphi / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(dlmb / 2) ** 2
    return 2 * _EARTH_KM * np.arcsin(np.sqrt(np.clip(a, 0, 1)))


def distance_to_segment_km(lat: float, lon: float, a_lat, a_lon, b_lat, b_lon) -> np.ndarray:
    """Distance from a point to the straight segments A→B (arrays), in km.

    Uses a local flat projection around the point, which is accurate to well
    under 1% across Israel-sized distances."""
    kx = 111.32 * math.cos(math.radians(lat))
    ky = 110.57
    ax, ay = (np.asarray(a_lon, float) - lon) * kx, (np.asarray(a_lat, float) - lat) * ky
    bx, by = (np.asarray(b_lon, float) - lon) * kx, (np.asarray(b_lat, float) - lat) * ky
    dx, dy = bx - ax, by - ay
    seg2 = dx * dx + dy * dy
    with np.errstate(invalid="ignore", divide="ignore"):
        t = np.where(seg2 > 0, -(ax * dx + ay * dy) / seg2, 0.0)
    t = np.clip(t, 0, 1)
    return np.hypot(ax + t * dx, ay + t * dy)


_HEBREW = re.compile(r"[\u0590-\u05ff]")


def iso(text: object) -> str:
    """Wrap right-to-left (Hebrew) text in Unicode isolates so it doesn't
    scramble the English around it in plain-text labels."""
    t = str(text)
    return f"\u2068{t}\u2069" if _HEBREW.search(t) else t


def format_distance(km: float | None) -> str:
    if km is None or not np.isfinite(km):
        return ""
    if km < 0.95:
        return f"{max(50, round(km * 1000 / 50) * 50):.0f} m"
    if km < 10:
        return f"{km:.1f} km"
    return f"{km:.0f} km"


# ---------------------------------------------------------------------------
# Operators and route names
# ---------------------------------------------------------------------------


_TEL_AVIV = re.compile(r"\bTel[ -]Aviv[ -](?:Yafo|Yaffo|Jaffa|Jafo)\b", re.IGNORECASE)


def _lookup(t: str, names: dict) -> str | None:
    """The translation of `t`: exact, then with the feed's two spellings of the
    Hebrew abbreviation mark (the stop list says ר''ל, the translations ר"ל)."""
    hit = names.get(t)
    if hit:
        return hit
    if "''" in t:
        hit = names.get(t.replace("''", '"'))
    elif '"' in t:
        hit = names.get(t.replace('"', "''"))
    return hit or None


def translate(text: object, names: dict | None) -> str:
    """English name from the official feed's translations, else the text as is.

    A "corner/corner" stop missing as a whole is translated corner by corner
    when every part is known. "Tel Aviv Yafo", "Tel Aviv-Jaffa"... all come out
    as one spelling."""
    t = "" if text is None or (isinstance(text, float) and math.isnan(text)) else str(text).strip()
    if not names or not t:
        return t
    hit = _lookup(t, names)
    if hit is None and "/" in t:
        parts = [_lookup(p.strip(), names) for p in t.split("/")]
        if all(parts):
            hit = "/".join(parts)  # type: ignore[arg-type]
    return _TEL_AVIV.sub(CITY_TEL_AVIV, hit if hit is not None else t)


def esc(text: object) -> str:
    """HTML-escape for tooltips and markdown."""
    return str(text).replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def hebrew_html(text: object) -> str:
    """HTML for Hebrew text: isolated, right-to-left, and tagged lang="he" so
    browsers and screen readers render it in the right direction and voice.
    Mixed Hebrew+number names (e.g. a stop with a house number) keep their
    order instead of shuffling."""
    return f'<bdi lang="he" dir="rtl">{esc(text)}</bdi>'


def bilingual(en: object, he: object = None) -> str:
    """HTML for a place name: 'English · עברית' (Hebrew isolated) when the Hebrew adds
    something, the isolated Hebrew when there is no English, else just the English."""
    e = "" if en is None or (isinstance(en, float) and math.isnan(en)) else str(en).strip()
    h = "" if he is None or (isinstance(he, float) and math.isnan(he)) else str(he).strip()
    if e and _HEBREW.search(e):  # never translated: the "English" is Hebrew too
        return hebrew_html(e)
    if e and h and h != e and _HEBREW.search(h):
        return f"{esc(e)} · {hebrew_html(h)}"
    if not e and h and _HEBREW.search(h):
        return hebrew_html(h)
    return esc(e or h)


def bilingual_text(en: object, he: object = None) -> str:
    """The same for plain text (tables): Hebrew wrapped in Unicode isolates."""
    e = "" if en is None or (isinstance(en, float) and math.isnan(en)) else str(en).strip()
    h = "" if he is None or (isinstance(he, float) and math.isnan(he)) else str(he).strip()
    if e and _HEBREW.search(e):
        return iso(e)
    if e and h and h != e and _HEBREW.search(h):
        return f"{e} · {iso(h)}"
    return e or iso(h)


def operator_label(ref: object, hebrew_name: object = None, names: dict | None = None) -> str:
    """English operator name when we know it, else the feed's Hebrew name."""
    try:
        ref_int = int(ref)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        ref_int = None
    if ref_int in OPERATOR_NAMES_EN:
        return OPERATOR_NAMES_EN[ref_int]
    if isinstance(hebrew_name, str) and hebrew_name.strip():
        return translate(hebrew_name, names)
    return "Unknown operator"


def service_type(route_type: object, operator_ref: object = None) -> str:
    """Type of service from GTFS route_type: Bus, Train, Light rail, Cable car, ..."""
    rt = str(route_type).strip()
    try:
        if int(operator_ref) == CARMELIT_OPERATOR:  # type: ignore[arg-type]
            return "Underground funicular"
    except (TypeError, ValueError):
        pass
    if rt in ROUTE_TYPE_NAMES:
        return ROUTE_TYPE_NAMES[rt]
    return "Bus"


def line_name(short_name: object, service: object = "Bus") -> str:
    """'Line 480', or the service ('Train') for the lines that have no number."""
    t = (
        ""
        if short_name is None or (isinstance(short_name, float) and math.isnan(short_name))
        else str(short_name).strip()
    )
    if t and t.lower() not in ("nan", "none", "null", "?"):
        return f"Line {t}"
    return str(service) if service and str(service) != "Bus" else "Line"


# route_long_name looks like
#   "<origin stop>-<origin city><-><destination stop>-<destination city>-<direction><alternative>"
# e.g. "ת. מרכזית ירושלים/הורדה-ירושלים<->ת. רכבת תל אביב - סבידור/הורדה-תל אביב יפו-3#"
_DIRECTION_SUFFIX = re.compile(r"-\d+[#\w]*$")


def _split_stop_city(text: str) -> tuple[str, str]:
    text = text.strip()
    if "-" not in text:
        return text, ""
    stop, city = text.rsplit("-", 1)
    return stop.strip(), city.strip()


def split_route_long_name(name: object) -> tuple[str, str, str, str]:
    """→ (origin stop, origin city, destination stop, destination city)."""
    if not isinstance(name, str) or "<->" not in name:
        return (str(name or ""), "", "", "")
    origin, dest = name.split("<->", 1)
    dest = _DIRECTION_SUFFIX.sub("", dest.strip())
    return (*_split_stop_city(origin), *_split_stop_city(dest))


def _end_label(stop: str, city: str, other_city: str) -> str:
    """Short name for one end of a route: the city for intercity lines, else the stop."""
    if city and city != other_city:
        return city
    return stop or city


_END_COLS = ["origin_stop", "origin_city", "dest_stop", "dest_city"]


ROUTE_FIELDS = (
    "route_long_name",
    "route_short_name",
    "route_type",
    "route_mkt",
    "line_ref",
    "operator_ref",
    "agency_name",
)
STOP_FIELDS = ("id", "lat", "lon")


def missing_fields(rows: list[dict], required: tuple[str, ...]) -> list[str]:
    """The required keys that at least one row of a payload lacks (empty if none).

    The tables built from these payloads index their columns directly, so a missing
    key would fail later with a KeyError. Refuse the payload before it is saved.
    Every row is checked: one short row would otherwise pass."""
    return [f for f in required if any(f not in row for row in rows)]


def build_routes_table(routes: list[dict], names: dict | None = None) -> pd.DataFrame:
    """Today's routes with parsed endpoints and an English operator name.

    With `names` (Hebrew → English), stop and city names are in English; the
    original Hebrew stays in the `*_he` columns."""
    df = pd.DataFrame(routes)
    if df.empty:
        return df
    parts = pd.DataFrame(
        df["route_long_name"].map(split_route_long_name).tolist(),
        columns=_END_COLS,
        index=df.index,
    )
    for col in _END_COLS:
        df[f"{col}_he"] = parts[col]
        df[col] = [translate(x, names) for x in parts[col]]
    df["to_label"] = [
        _end_label(s, c, oc)
        for s, c, oc in zip(df.dest_stop, df.dest_city, df.origin_city, strict=False)
    ]
    df["from_label"] = [
        _end_label(s, c, dc)
        for s, c, dc in zip(df.origin_stop, df.origin_city, df.dest_city, strict=False)
    ]
    df["operator"] = [
        operator_label(r, h, names)
        for r, h in zip(df["operator_ref"], df["agency_name"], strict=False)
    ]
    df["to_label_he"] = [
        _end_label(s, c, oc)
        for s, c, oc in zip(df.dest_stop_he, df.dest_city_he, df.origin_city_he, strict=False)
    ]
    df["line_ref"] = pd.to_numeric(df["line_ref"], errors="coerce").astype("Int64")
    short = df["route_short_name"].fillna("").astype(str).str.strip()
    df["route_short_name"] = short.where(~short.str.lower().isin(["nan", "none", "null"]), "")
    df["service"] = [
        service_type(t, o) for t, o in zip(df["route_type"], df["operator_ref"], strict=False)
    ]
    df["line_name"] = [
        line_name(n, svc) for n, svc in zip(df["route_short_name"], df["service"], strict=False)
    ]
    # Trains have no line number and no 'makat': one line per pair of end stations.
    no_mkt = df["route_mkt"].isna() | (df["route_mkt"].astype(str).str.strip() == "")
    if no_mkt.any():
        df.loc[no_mkt, "route_mkt"] = (
            df.loc[no_mkt, "service"].str.lower().str.replace(" ", "-")
            + "|"
            + df.loc[no_mkt, "origin_stop_he"]
            + ">"
            + df.loc[no_mkt, "dest_stop_he"]
        )
        for col, fill in (("route_direction", "1"), ("route_alternative", "#")):
            df.loc[df[col].isna(), col] = fill
    return df


# ---------------------------------------------------------------------------
# What kind of line it is, and where it runs
# ---------------------------------------------------------------------------

CARMELIT_OPERATOR = 20  # Haifa's underground funicular; GTFS files it as a cable tram


def line_type(
    route_type: object,
    operator_ref: object,
    origin_city: str,
    dest_city: str,
    end_to_end_km: float | None,
) -> str:
    """Plain-language kind of line: City bus, Regional bus, Intercity bus, Train, ..."""
    rt = str(route_type).strip()
    try:
        if int(operator_ref) == CARMELIT_OPERATOR:  # type: ignore[arg-type]
            return "Underground funicular"
    except (TypeError, ValueError):
        pass
    if rt in ROUTE_TYPE_NAMES:
        return ROUTE_TYPE_NAMES[rt]
    if origin_city and origin_city == dest_city:
        return "City bus"
    if (
        end_to_end_km is not None
        and np.isfinite(end_to_end_km)
        and end_to_end_km >= INTERCITY_MIN_KM
    ):
        return "Intercity bus"
    return "Regional bus"


def place_lookup(stops: pd.DataFrame) -> tuple[dict, dict]:
    """(stop name, city) → (lat, lon), and city → (lat, lon), from the stops list.

    A name usually covers both sides of a street, so each name gets the mean
    position of its stops; a city gets the mean of all its stops."""
    if stops.empty:
        return {}, {}
    s = stops.dropna(subset=["lat", "lon"])
    by_stop = s.groupby(["name", "city"])[["lat", "lon"]].mean()
    by_city = s.groupby("city")[["lat", "lon"]].mean()
    return (
        {k: (r.lat, r.lon) for k, r in by_stop.iterrows()},
        {k: (r.lat, r.lon) for k, r in by_city.iterrows()},
    )


def _locate(stop: str, city: str, by_stop: dict, by_city: dict) -> tuple[float, float]:
    hit = by_stop.get((stop, city)) or by_city.get(city)
    return hit if hit else (np.nan, np.nan)


def summarize_line_groups(
    matches: pd.DataFrame,
    by_stop: dict,
    by_city: dict,
    here: tuple[float, float] | None = None,
    shapes=None,
) -> pd.DataFrame:
    """One row per distinct line (route_mkt) among `matches`.

    Columns: key, operator, kind, area, end_a / end_b (stop, city), the two end
    positions, `path` (along the streets, when `shapes` knows the line), length
    end-to-end, and `away_km` from `here` when a location is given: to the
    street route itself (`away_exact`), else to the straight line between the
    ends."""
    rows = []
    for mkt, g in matches.groupby("route_mkt", sort=False):
        g = g.sort_values(["route_direction", "route_alternative", "id"])
        first = g.iloc[0]
        pts = shapes.points(first["line_ref"]) if shapes is not None else None
        if pts is not None and len(pts) >= 2:
            (o_lon, o_lat), (d_lon, d_lat) = pts[0], pts[-1]
            path = np.round(pts, 6).tolist()
        else:
            o_lat, o_lon = _locate(
                first.get("origin_stop_he", first["origin_stop"]),
                first.get("origin_city_he", first["origin_city"]),
                by_stop,
                by_city,
            )
            d_lat, d_lon = _locate(
                first.get("dest_stop_he", first["dest_stop"]),
                first.get("dest_city_he", first["dest_city"]),
                by_stop,
                by_city,
            )
            path = None
        length = (
            float(distance_km(o_lat, o_lon, d_lat, d_lon))
            if np.isfinite([o_lat, d_lat]).all()
            else None
        )
        oc, dc = first["origin_city"], first["dest_city"]
        area = f"{oc} ↔ {dc}" if (oc and dc and oc != dc) else (oc or dc or first["to_label"])
        end_a = ", ".join(x for x in (first["origin_stop"], oc) if x)
        end_b = ", ".join(x for x in (first["dest_stop"], dc) if x)
        rows.append(
            {
                "key": str(mkt),
                "route_id": int(first["id"]),
                "line_ref": first["line_ref"],
                "path": path,
                "geometry": "gtfs_shape" if path else "missing",
                "line": first["route_short_name"],
                "operator": first["operator"],
                "kind": line_type(
                    first.get("route_type"), first.get("operator_ref"), oc, dc, length
                ),
                "area": area,
                "end_a": end_a,
                "end_b": end_b,
                "o_lat": o_lat,
                "o_lon": o_lon,
                "d_lat": d_lat,
                "d_lon": d_lon,
                "length_km": length,
                "variants": len(g),
                "directions": int(g["route_direction"].astype(str).nunique()),
                # One variant per direction: the distance from you is to the nearer of them.
                "direction_refs": [
                    r for r in g.drop_duplicates("route_direction")["line_ref"] if pd.notna(r)
                ],
            }
        )
    out = pd.DataFrame(rows)
    if out.empty:
        return out
    out["away_exact"] = False
    if here is not None:
        lat, lon = here
        o_ok = out["o_lat"].notna()
        d_lat = out["d_lat"].fillna(out["o_lat"])
        d_lon = out["d_lon"].fillna(out["o_lon"])
        away = distance_to_segment_km(lat, lon, out["o_lat"], out["o_lon"], d_lat, d_lon)
        out["away_km"] = np.where(o_ok, away, np.nan)
        if shapes is not None:
            exact = [
                min(
                    (shapes.distance_km(x, lat, lon) for x in refs or [r]),
                    key=lambda v: v if np.isfinite(v) else np.inf,
                )
                if p is not None
                else np.nan
                for r, refs, p in zip(
                    out["line_ref"], out["direction_refs"], out["path"], strict=False
                )
            ]
            has = np.isfinite(exact)
            out.loc[has, "away_km"] = np.asarray(exact)[has]
            out.loc[has, "away_exact"] = True
        out = out.sort_values(["away_km", "area", "operator"], na_position="last")
    else:
        out["away_km"] = np.nan
        out = out.sort_values(["kind", "area", "operator"])
    return out.reset_index(drop=True)


MAIN_ALTERNATIVES = ("#", "0")  # how the timetable marks a direction's main route


def line_directions(variants: pd.DataFrame) -> list[dict]:
    """A line's route variants grouped by direction, for a two-way line page.

    Each item: `direction` (the GTFS route_direction), `label` ("To Or Yehuda"),
    `rows` (that direction's variants, the main route first, each with a
    `variant_label`) and `line_refs` (every variant's line_ref, so a live bus on
    a shortened variant still counts as going this way)."""
    if variants.empty:
        return []
    df = variants.copy()
    df["_alt"] = df["route_alternative"].fillna("").astype(str)
    df["_side"] = ~df["_alt"].isin(MAIN_ALTERNATIVES)
    out = []
    for direction, g in df.groupby(df["route_direction"].fillna("").astype(str), sort=True):
        g = g.sort_values(["_side", "_alt", "id"]).reset_index(drop=True)
        g["variant_label"] = _variant_labels(g)
        out.append(
            {
                "direction": direction,
                "rows": g.drop(columns=["_alt", "_side"]),
                "line_refs": {int(x) for x in g["line_ref"].dropna()},
            }
        )
    labels = [f"To {d['rows']['to_label'].iloc[0]}" for d in out]
    labels = [
        f"{label}, from {d['rows']['from_label'].iloc[0]}" if labels.count(label) > 1 else label
        for label, d in zip(labels, out, strict=True)
    ]
    for i, d in enumerate(out):  # a loop run both ways from the same stop: number the ways
        same = labels.count(labels[i])
        d["label"] = (
            labels[i] if same == 1 else f"{labels[i]} (way {labels[: i + 1].count(labels[i])})"
        )
    return out


def _variant_labels(g: pd.DataFrame) -> list[str]:
    """'Main route' for the first variant, the stretch it runs for the others."""
    labels: list[str] = []
    for i, row in enumerate(g.itertuples()):
        if i == 0:
            label = "Main route"
        else:
            label = f"{row.origin_stop} to {row.dest_stop}"
        if label in labels:
            label += f" ({labels.count(label) + 1})"
        labels.append(label)
    return labels


def build_line_catalog(
    routes: pd.DataFrame, shapes=None, night_keys: Iterable[str] = ()
) -> pd.DataFrame:
    """One row per line (route_mkt) in today's schedule, for the line finders.

    Columns: key, line, line_name, operator, operator_ref, service (type of
    service from GTFS route_type), kind (City / Regional / Intercity bus, else the
    service), night (True for lines in `night_keys`), area, variants.
    End-to-end length comes from the street shapes when there are any."""
    cols = [
        "key",
        "line",
        "line_name",
        "operator",
        "operator_ref",
        "service",
        "kind",
        "night",
        "area",
        "variants",
    ]
    if routes.empty or "route_mkt" not in routes.columns:
        return pd.DataFrame(columns=cols)
    r = routes.sort_values(["route_mkt", "route_direction", "route_alternative", "id"])
    variants = r.groupby("route_mkt", sort=False).size()
    first = r.drop_duplicates("route_mkt").reset_index(drop=True)
    length = np.full(len(first), np.nan)
    if shapes is not None:
        for i, ref in enumerate(first["line_ref"]):
            span = shapes._span(ref)
            if span is not None and span[1] - span[0] >= 2:
                (o_lon, o_lat), (d_lon, d_lat) = shapes.coords[span[0]], shapes.coords[span[1] - 1]
                length[i] = float(distance_km(o_lat, o_lon, d_lat, d_lon))
    kinds = [
        line_type(rt, op, oc, dc, ln if np.isfinite(ln) else None)
        for rt, op, oc, dc, ln in zip(
            first["route_type"],
            first["operator_ref"],
            first["origin_city"],
            first["dest_city"],
            length,
            strict=False,
        )
    ]
    night = set(night_keys)
    oc, dc = first["origin_city"], first["dest_city"]
    area = [
        f"{a} ↔ {b}" if (a and b and a != b) else (a or b or t)
        for a, b, t in zip(oc, dc, first["to_label"], strict=False)
    ]
    return pd.DataFrame(
        {
            "key": first["route_mkt"].astype(str),
            "line": first["route_short_name"],
            "line_name": first["line_name"],
            "operator": first["operator"],
            "operator_ref": first["operator_ref"],
            "service": first["service"],
            "kind": kinds,
            "night": first["route_mkt"].astype(str).isin(night),
            "area": area,
            "variants": variants.reindex(first["route_mkt"]).to_numpy(),
        }
    )


def filter_catalog(
    cat: pd.DataFrame,
    *,
    operators: Iterable[str] = (),
    services: Iterable[str] = (),
    kinds: Iterable[str] = (),
) -> pd.DataFrame:
    """Lines matching the filters. An empty selection means 'all'; the selections
    are combined with AND, the values inside one selection with OR. 'Night line'
    in `kinds` matches the night flag, the other kinds match the line's kind."""
    out = cat
    operators, services, kinds = list(operators), list(services), list(kinds)
    if operators:
        out = out[out["operator"].isin(operators)]
    if services:
        out = out[out["service"].isin(services)]
    if kinds:
        m = out["kind"].isin([k for k in kinds if k != "Night line"])
        if "Night line" in kinds:
            m = m | out["night"]
        out = out[m]
    return out


def nearest_stop_km(shape: RouteGeometry | None, lat: float, lon: float) -> float:
    """Distance from a point to the closest stop of a route (km); NaN without stops."""
    if shape is None or not shape.stops:
        return float("nan")
    lons = [s["coordinates"][0] for s in shape.stops]
    lats = [s["coordinates"][1] for s in shape.stops]
    return float(np.min(distance_km(lat, lon, lats, lons)))


def refine_line_distances(
    groups: pd.DataFrame, shapes: dict, here: tuple[float, float]
) -> pd.DataFrame:
    """Replace the end-to-end estimate with the distance to the nearest real
    stop for the lines whose shapes are given, then re-sort nearest first."""
    if groups.empty or not shapes:
        return groups
    out = groups.copy()
    for i, rid in out["route_id"].items():
        if int(rid) in shapes and shapes[int(rid)] is not None:
            km = nearest_stop_km(shapes[int(rid)], *here)
            if np.isfinite(km):
                out.at[i, "away_km"] = km
                out.at[i, "away_exact"] = True
    # Measured lines first (nearest first), then the estimated ones.
    out = out.sort_values(["away_exact", "away_km"], ascending=[False, True], na_position="last")
    return out.reset_index(drop=True)


# ---------------------------------------------------------------------------
# Live vehicle positions (SIRI)
# ---------------------------------------------------------------------------

SIRI_NUMERIC_COLS = ("lat", "lon", "bearing", "velocity")

# Vehicle enrichment from ziondata-core (shared/buses.py contract, all
# optional). Stride records do not carry these, so sanitize_siri adds
# them as None: downstream code can always read the columns, and an
# unknown detail is None, never invented.
VEHICLE_FIELDS = (
    "vehicle_plate",
    "vehicle_year",
    "vehicle_country",
    "vehicle_flag",
    "vehicle_propulsion",
    "vehicle_seats",
    "vehicle_accessible",
    "vehicle_urban",
)


def _clean_vehicle_text(value: object, max_len: int, *, allow_int: bool = False) -> str | None:
    if value is None or isinstance(value, bool):
        return None
    if allow_int and isinstance(value, (int, np.integer)):
        value = str(int(value))
    if not isinstance(value, str):
        return None
    text = value.strip()
    if not text or len(text) > max_len or "<" in text or ">" in text:
        return None
    if text.lower() in ("nan", "none", "<na>", "null"):
        return None
    return text


def _clean_vehicle_int(value: object, low: int, high: int) -> int | None:
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, str):
        text = value.strip()
        if not text.lstrip("-").isdigit():
            return None
        value = int(text)
    if isinstance(value, (float, np.floating)):
        if not math.isfinite(float(value)) or float(value) != int(float(value)):
            return None
        value = int(float(value))
    if not isinstance(value, (int, np.integer)):
        return None
    value = int(value)
    return value if low <= value <= high else None


def clean_vehicle_fields(row) -> dict:
    """One record's vehicle fields, validated; bad/missing -> None.

    Accepts a dict, a pandas Series or anything with .get. Never raises:
    a junk detail must not lose the bus.
    """
    get = row.get if hasattr(row, "get") else lambda _k, _d=None: None
    propulsion = _clean_vehicle_text(get("vehicle_propulsion"), 40)
    if propulsion is not None and propulsion.lower() in ("electric", "diesel"):
        propulsion = propulsion.lower()
    accessible = get("vehicle_accessible")
    urban = get("vehicle_urban")
    return {
        "vehicle_plate": _clean_vehicle_text(get("vehicle_plate"), 32, allow_int=True),
        "vehicle_year": _clean_vehicle_int(get("vehicle_year"), 1950, 2100),
        "vehicle_country": _clean_vehicle_text(get("vehicle_country"), 80),
        "vehicle_flag": _clean_vehicle_text(get("vehicle_flag"), 16),
        "vehicle_propulsion": propulsion,
        "vehicle_seats": _clean_vehicle_int(get("vehicle_seats"), 1, 200),
        "vehicle_accessible": bool(accessible)
        if isinstance(accessible, (bool, np.bool_))
        else None,
        "vehicle_urban": bool(urban) if isinstance(urban, (bool, np.bool_)) else None,
    }


def vehicle_line(row, lang: str = "en") -> str:
    """'12-345-67 · 2021 · 🇨🇳 סין · ♿ Accessible · ⚡ Electric · 45 seats'.

    Only the parts the feed knows; "" when it knows none, so callers can
    drop the line entirely instead of showing placeholders.
    """
    f = clean_vehicle_fields(row)
    he = lang == "he"
    parts: list[str] = []
    if f["vehicle_plate"]:
        parts.append(f["vehicle_plate"])
    if f["vehicle_year"]:
        parts.append(str(f["vehicle_year"]))
    origin = " ".join(x for x in (f["vehicle_flag"], f["vehicle_country"]) if x)
    if origin:
        parts.append(iso(origin))
    if f["vehicle_accessible"] is True:
        parts.append("♿ נגיש" if he else "♿ Accessible")
    propulsion = f["vehicle_propulsion"]
    if propulsion == "electric":
        parts.append("⚡ חשמלי" if he else "⚡ Electric")
    elif propulsion == "diesel":
        parts.append("דיזל" if he else "Diesel")
    elif propulsion:
        parts.append(propulsion)
    if f["vehicle_seats"]:
        seats = f["vehicle_seats"]
        parts.append(f"{seats} מושבים" if he else f"{seats} seat" + ("" if seats == 1 else "s"))
    return " · ".join(parts)


def vehicle_matches(row, *, accessible_only: bool = False, electric_only: bool = False) -> bool:
    """AND-combined vehicle filters for one record.

    Unknown is excluded while a filter is on: accessible means known
    accessible (True), electric means known electric.
    """
    f = clean_vehicle_fields(row)
    return not (
        (accessible_only and f["vehicle_accessible"] is not True)
        or (electric_only and f["vehicle_propulsion"] != "electric")
    )


def vehicle_info_lines(
    row,
    *,
    show: bool = True,
    accessible_only: bool = False,
    electric_only: bool = False,
    lang: str = "en",
) -> list[str]:
    """Tooltip lines for a tracked/selected bus: its vehicle line (when
    details are on and known), plus a kept-visible mark when the vehicle
    filters would otherwise hide it. Tracked buses are never filtered
    out of their own trip view; they are marked instead."""
    lines: list[str] = []
    if show:
        line = vehicle_line(row, lang)
        if line:
            lines.append(line)
    if (accessible_only or electric_only) and not vehicle_matches(
        row, accessible_only=accessible_only, electric_only=electric_only
    ):
        lines.append(
            "נשאר גלוי: מחוץ למסנני הרכב"
            if lang == "he"
            else "Kept visible: outside the vehicle filters"
        )
    return lines


def vehicle_filter_mask(
    df: pd.DataFrame, *, accessible_only: bool = False, electric_only: bool = False
) -> pd.Series:
    """Row mask for vehicle_matches; all True when no filter is on."""
    if df.empty or not (accessible_only or electric_only):
        return pd.Series(True, index=df.index)
    mask = pd.Series(True, index=df.index)
    if accessible_only:
        col = df.get("vehicle_accessible")
        mask &= (
            pd.Series(False, index=df.index)
            if col is None
            else col.map(lambda v: v is True)
        )
    if electric_only:
        col = df.get("vehicle_propulsion")
        mask &= (
            pd.Series(False, index=df.index)
            if col is None
            else col.map(
                lambda v: isinstance(v, str) and v.strip().lower() == "electric"
            )
        )
    return mask
# The feed contains pings stamped 2033–2038. Anything from this year on is that junk,
# even if a caller passes a clock that is itself wrong.
JUNK_FROM_YEAR = 2030
LIVE_PAGE_LIMIT = 15000  # Stride rejects a larger limit with HTTP 500
MAX_LIVE_PAGES = 4  # only for fetch_live_window's fixed time slices


def collect_pages(fetch_page, page_size: int, max_pages: int = MAX_LIVE_PAGES):
    """Pull pages until one is short. The last full page of ``max_pages`` means the window was cut off.

    ``fetch_page(offset, limit)`` returns a list. An empty list ends the walk.
    """
    rows: list = []
    truncated = False
    for page in range(max_pages):
        chunk = list(fetch_page(page * page_size, page_size) or [])
        if not chunk:
            break
        rows.extend(chunk)
        if len(chunk) < page_size:
            break
    else:
        truncated = True
    return rows, truncated


def sanitize_siri(
    records: Iterable[dict] | pd.DataFrame, now: pd.Timestamp | None = None
) -> pd.DataFrame:
    """Normalise raw SIRI records.

    * numeric coercion, drops rows without coordinates or outside Israel
    * drops rows timestamped in the future, and any ping dated 2030 or later (known junk years)
    * adds a stable `vehicle` id and de-duplicates (vehicle, timestamp)
    """
    df = records.copy() if isinstance(records, pd.DataFrame) else pd.DataFrame(list(records))
    if df.empty:
        return df

    for col in SIRI_NUMERIC_COLS:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
    df = df.dropna(subset=["lat", "lon"])
    df = df[df["lat"].between(*ISRAEL_LAT_RANGE) & df["lon"].between(*ISRAEL_LON_RANGE)]

    df["recorded_at_time"] = pd.to_datetime(df["recorded_at_time"], errors="coerce", utc=True)
    now = now if now is not None else pd.Timestamp.now(tz="UTC")
    df = df[
        df["recorded_at_time"].notna()
        & (df["recorded_at_time"] <= now + pd.Timedelta(minutes=2))
        & (df["recorded_at_time"].dt.year < JUNK_FROM_YEAR)
    ]

    # Vehicle fields: present on core records, absent on Stride ones.
    # Normalise to the contract types (bad -> None) and always create
    # the columns, so every later reader sees the same shape.
    cleaned = [clean_vehicle_fields(r) for r in df.to_dict("records")]
    for field in VEHICLE_FIELDS:
        # dtype=object keeps unknown as None, not NaN/<NA>.
        df[field] = pd.Series([c[field] for c in cleaned], index=df.index, dtype=object)

    vehicle = df.get("siri_ride__vehicle_ref")
    ride = df.get("siri_ride__id")
    if vehicle is None:
        vehicle = pd.Series(pd.NA, index=df.index)
    fallback = ("ride-" + ride.astype(str)) if ride is not None else pd.Series("?", index=df.index)
    df["vehicle"] = vehicle.astype("string").fillna(fallback.astype("string"))

    df = df.sort_values("recorded_at_time").drop_duplicates(
        ["vehicle", "recorded_at_time"], keep="last"
    )
    return df.reset_index(drop=True)


def attach_route_info(siri: pd.DataFrame, routes: pd.DataFrame) -> pd.DataFrame:
    """Add line number, operator and destination to each SIRI ping via line_ref."""
    if siri.empty:
        return siri
    out = siri.copy()
    out["line_ref"] = pd.to_numeric(out.get("siri_route__line_ref"), errors="coerce").astype(
        "Int64"
    )

    wanted = [
        "id",
        "route_short_name",
        "operator",
        "to_label",
        "from_label",
        "to_label_he",
        "route_long_name",
        "route_mkt",
        "route_direction",
        "service",
        "line_name",
    ]
    if not routes.empty and "line_ref" in routes.columns:
        lookup = (
            routes.dropna(subset=["line_ref"])
            .drop_duplicates("line_ref", keep="last")
            .set_index("line_ref")[[c for c in wanted if c in routes.columns]]
            .rename(columns={"id": "gtfs_route_id"})
        )
        out = out.merge(lookup, left_on="line_ref", right_index=True, how="left")

    for col in (
        "gtfs_route_id",
        "route_short_name",
        "operator",
        "to_label",
        "from_label",
        "to_label_he",
        "route_long_name",
        "route_mkt",
        "route_direction",
        "service",
        "line_name",
    ):
        if col not in out.columns:
            out[col] = pd.NA

    op_ref = out.get("siri_route__operator_ref")
    missing_op = out["operator"].isna()
    if op_ref is not None and missing_op.any():
        out.loc[missing_op, "operator"] = op_ref[missing_op].map(operator_label)
    out["route_short_name"] = out["route_short_name"].fillna("?").astype(str)
    out["service"] = out["service"].fillna("Bus")
    out["line_name"] = out["line_name"].fillna("Line ?")
    out["to_label_he"] = out["to_label_he"].fillna("")
    out["to_label"] = out["to_label"].fillna("")
    out["operator"] = out["operator"].fillna("Unknown operator")
    return out


def latest_per_vehicle(pings: pd.DataFrame) -> pd.DataFrame:
    """One row per vehicle: its most recent ping."""
    if pings.empty:
        return pings
    return (
        pings.sort_values("recorded_at_time")
        .drop_duplicates("vehicle", keep="last")
        .reset_index(drop=True)
    )


def newest_ping_age_s(pings: pd.DataFrame, now: pd.Timestamp) -> float | None:
    """Age in seconds of the newest ping at `now`, or None when there are none."""
    if pings.empty or "recorded_at_time" not in pings.columns:
        return None
    newest = pings["recorded_at_time"].max()
    if pd.isna(newest):
        return None
    return max(0.0, (now - newest).total_seconds())


def next_lookback_min(current_min: int, newest_age_s: float | None) -> int | None:
    """The look-back to widen to, or None to stay.

    Widen only when the window came back empty (`newest_age_s` is None) or
    the newest report in its scope is stale (over LIVE_STALE_NEWEST_MIN
    old). Steps are LOOKBACK_CHOICES_MIN; the widest stays.
    """
    if newest_age_s is not None and newest_age_s <= LIVE_STALE_NEWEST_MIN * 60:
        return None
    for step in sorted(LOOKBACK_CHOICES_MIN):
        if step > current_min:
            return step
    return None


@dataclass(frozen=True)
class LiveAgeStats:
    """How current a set of latest-per-vehicle rows is, at a moment."""

    active: int  # latest report within LIVE_ACTIVE_MAX_AGE_MIN
    tail: int  # not heard from in ACTIVE..TAIL minutes
    older: int  # not heard from in over LIVE_TAIL_MAX_AGE_MIN
    typical_age_s: float | None  # median age of the active vehicles
    newest_age_s: float | None


def live_age_stats(buses: pd.DataFrame, now: pd.Timestamp) -> LiveAgeStats:
    """Split latest-per-vehicle rows into active / tail / older by report age.

    The headline count and "typically" age come from the active vehicles
    only, so a long look-back window cannot inflate either with vehicles
    that stopped reporting minutes ago.
    """
    if buses.empty or "recorded_at_time" not in buses.columns:
        return LiveAgeStats(0, 0, 0, None, None)
    ages = (now - buses["recorded_at_time"]).dt.total_seconds().clip(lower=0)
    active = ages[ages <= LIVE_ACTIVE_MAX_AGE_MIN * 60]
    tail = ages[(ages > LIVE_ACTIVE_MAX_AGE_MIN * 60) & (ages <= LIVE_TAIL_MAX_AGE_MIN * 60)]
    return LiveAgeStats(
        active=len(active),
        tail=len(tail),
        older=len(ages) - len(active) - len(tail),
        typical_age_s=float(active.median()) if len(active) else None,
        newest_age_s=float(ages.min()) if len(ages) else None,
    )


def followed_line_lines(line_buses: pd.DataFrame, stats: LiveAgeStats) -> list[str]:
    """Plain lines for a followed line: its route ends and reporting state.

    Ends come from the vehicles on the road now (both directions collapse to
    one pair), so the wording says "on the road now", not the timetable: a
    variant with no vehicle out is not listed. Reporting splits the same
    active / tail / older ages as the headline, so a quiet line reads as
    quiet instead of looking broken.
    """
    pairs: list[tuple[str, str]] = []
    if {"from_label", "to_label"} <= set(line_buses.columns):
        for a, b in zip(line_buses["from_label"], line_buses["to_label"], strict=False):
            a = "" if pd.isna(a) else str(a).strip()
            b = "" if pd.isna(b) else str(b).strip()
            if a and b and a.lower() not in ("nan", "<na>") and b.lower() not in ("nan", "<na>"):
                pair = tuple(sorted((a, b)))
                if pair not in pairs:
                    pairs.append(pair)
    if pairs:
        shown = "; ".join(f"{iso(a)} \u2194 {iso(b)}" for a, b in pairs[:3])
        more = f" (+{len(pairs) - 3} more end pairs)" if len(pairs) > 3 else ""
        ends = f"Route ends on the road now: {shown}{more}."
    else:
        ends = "Route ends are not in the live feed for this line; its timetable " \
            "and every stop are linked under the map."
    word = fleet_word(line_buses, 2)
    if stats.active:
        parts = [
            f"{stats.active:,} {fleet_word(line_buses, stats.active)} heard from "
            f"in the last {LIVE_ACTIVE_MAX_AGE_MIN} min"
        ]
    else:
        parts = [f"no {word} heard from in the last {LIVE_ACTIVE_MAX_AGE_MIN} min"]
    if stats.tail:
        parts.append(
            f"{stats.tail:,} not heard from for "
            f"{LIVE_ACTIVE_MAX_AGE_MIN}\u2013{LIVE_TAIL_MAX_AGE_MIN} min"
        )
    if stats.older:
        parts.append(f"{stats.older:,} not heard from for over {LIVE_TAIL_MAX_AGE_MIN} min")
    if stats.newest_age_s is not None:
        parts.append(f"newest report {humanize_age(stats.newest_age_s)}")
    return [ends, "Reporting now: " + " \u00b7 ".join(parts) + "."]


RAIL_OPERATORS = frozenset({"Israel Railways", "Kfir"})


def fleet_word(buses: pd.DataFrame, count: int) -> str:
    """The right noun for a live count: bus(es), or vehicle(s) when rail is in the feed.

    The live feed carries more than buses (light rail and trains, see LIVE_NOTE).
    Counts and table labels should not call a light-rail tram a bus."""
    services = set(buses["service"].dropna().astype(str)) if "service" in buses else set()
    # Rail pings whose line is missing from the route feed still say service "Bus".
    operators = set(buses["operator"].dropna().astype(str)) if "operator" in buses else set()
    mixed = bool(services - {"Bus", "On-demand bus"} or operators & RAIL_OPERATORS)
    if count == 1:
        return "vehicle" if mixed else "bus"
    return "vehicles" if mixed else "buses"


def speed_band_index(velocity: pd.Series) -> np.ndarray:
    """km/h → index into SPEED_BANDS."""
    v = pd.to_numeric(velocity, errors="coerce").fillna(0).clip(lower=0).to_numpy()
    uppers = [b.upper_kmh for b in SPEED_BANDS[:-1]]
    return np.searchsorted(uppers, v, side="right")


def speed_band_labels() -> list[str]:
    labels = []
    lower = 0
    for band in SPEED_BANDS:
        if math.isinf(band.upper_kmh):
            labels.append(f"{band.label} ({lower:g}+ km/h)")
        elif lower == 0:
            labels.append(f"{band.label} (under {band.upper_kmh:g} km/h)")
        else:
            labels.append(f"{band.label} ({lower:g}–{band.upper_kmh:g} km/h)")
        lower = band.upper_kmh
    return labels


def build_trails(pings: pd.DataFrame, start: pd.Timestamp) -> list[dict]:
    """Per-vehicle paths with timestamps (seconds since `start`) for a TripsLayer."""
    if pings.empty:
        return []
    df = pings.sort_values("recorded_at_time")
    seconds = (df["recorded_at_time"] - start).dt.total_seconds().round().astype(int)
    df = df.assign(_t=seconds)
    trails: list[dict] = []
    for vehicle, g in df.groupby("vehicle", sort=False):
        if len(g) < 2:
            continue
        trails.append(
            {
                "vehicle": str(vehicle),
                "line_ref": None
                if pd.isna(g["line_ref"].iloc[-1])
                else int(g["line_ref"].iloc[-1]),
                "path": g[["lon", "lat"]].to_numpy().round(6).tolist(),
                "timestamps": g["_t"].tolist(),
            }
        )
    return trails


def ride_start_delay(
    pings: pd.DataFrame,
    window_start: pd.Timestamp,
    *,
    start_distance_m: float = 1000.0,
    max_late_s: float = 2 * 3600,
) -> pd.Series:
    """Minutes late at the start of each ride (index: siri_ride__id), where we know.

    Known when the first ping we have of the ride came from near its start and
    after the window opened (so we saw it set off, not join mid-route). The delay
    is that first ping's time minus the scheduled start; early buses count as 0."""
    need = {"siri_ride__id", "siri_ride__scheduled_start_time", "distance_from_journey_start"}
    if pings.empty or not need.issubset(pings.columns):
        return pd.Series(dtype="float64")
    df = pings.dropna(subset=["siri_ride__id", "siri_ride__scheduled_start_time"])
    first = df.sort_values("recorded_at_time").drop_duplicates("siri_ride__id", keep="first")
    scheduled = pd.to_datetime(first["siri_ride__scheduled_start_time"], utc=True, errors="coerce")
    late = (first["recorded_at_time"] - scheduled).dt.total_seconds()
    dist = pd.to_numeric(first["distance_from_journey_start"], errors="coerce")
    ok = (
        scheduled.notna()
        & (dist <= start_distance_m)
        & (first["recorded_at_time"] > window_start + pd.Timedelta(minutes=2))
        & (late <= max_late_s)
    )
    out = (late[ok].clip(lower=0) / 60).round()
    out.index = first.loc[ok, "siri_ride__id"].to_numpy()
    return out


def _delay_text(sched: str, delay) -> str:
    if not sched:
        return ""
    txt = f"Scheduled start {sched}"
    if delay is not None and delay == delay:
        txt += " · left on time" if delay < 3 else f" · left {delay:.0f} min late"
    return txt


def bus_tooltip_fields(
    buses: pd.DataFrame,
    now_utc: pd.Timestamp,
    pings: pd.DataFrame,
    lookback_min: int,
    *,
    show_vehicle: bool = True,
    lang: str = "en",
    outside_filter_ids: set | None = None,
) -> pd.DataFrame:
    """Tooltip HTML for one row per vehicle (its latest ping, route info attached):
    title_html (line · operator), to_html (destination, English · Hebrew),
    info (speed, report age, vehicle details when known and shown, scheduled
    start and start delay when known, vehicle). A bus kept visible outside
    the vehicle filters (followed line) says so in its info."""
    if buses.empty:
        return pd.DataFrame(columns=["title_html", "to_html", "info"], index=buses.index)
    age_s = (now_utc - buses["recorded_at_time"]).dt.total_seconds()
    speed = buses["velocity"].fillna(0).clip(lower=0).round().astype(int)
    delay = ride_start_delay(pings, now_utc - pd.Timedelta(minutes=lookback_min))
    if "siri_ride__scheduled_start_time" in buses.columns:
        sched = (
            pd.to_datetime(buses["siri_ride__scheduled_start_time"], utc=True, errors="coerce")
            .dt.tz_convert("Asia/Jerusalem")
            .dt.strftime("%H:%M")
            .fillna("")
        )
    else:
        sched = pd.Series("", index=buses.index)
    if "siri_ride__id" in buses.columns and not delay.empty:
        ride_delay = buses["siri_ride__id"].map(delay)
    else:
        ride_delay = pd.Series(np.nan, index=buses.index)
    records = buses.to_dict("records")
    info = []
    for sp, a, sc, dl, v, rec in zip(
        speed, age_s, sched, ride_delay, buses["vehicle"], records, strict=False
    ):
        rows = [f"{sp:,} km/h · reported {humanize_age(a)}"]
        if show_vehicle:
            line = vehicle_line(rec, lang)
            if line:
                rows.append(line)
        if outside_filter_ids and str(v) in outside_filter_ids:
            rows.append(
                "נשאר גלוי: מחוץ למסנני הרכב"
                if lang == "he"
                else "Kept visible: outside the vehicle filters"
            )
        rows += [_delay_text(sc, dl), f"Vehicle {v}"]
        info.append("\n".join(r for r in rows if r))
    return pd.DataFrame(
        {
            "title_html": [
                f"{n} · {bilingual_text(o)}"
                for n, o in zip(buses["line_name"], buses["operator"], strict=False)
            ],
            "to_html": [
                "To " + (bilingual_text(a, b) or "unknown")
                for a, b in zip(buses["to_label"], buses["to_label_he"], strict=False)
            ],
            "info": info,
        },
        index=buses.index,
    )


def humanize_age(seconds: float) -> str:
    seconds = max(0, int(seconds))
    if seconds < 60:
        return f"{seconds} s ago"
    minutes = seconds // 60
    return f"{minutes} min ago"


# ---------------------------------------------------------------------------
# Route shapes (stops in order for one ride)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class RouteGeometry:
    ride_id: int
    path: list[list[float]]  # [[lon, lat], ...] in stop order
    stops: list[dict]  # one dict per stop

    @property
    def is_drawable(self) -> bool:
        return len(self.path) >= 2


def build_route_geometry(
    ride_id: int, ride_stops: list[dict], names: dict | None = None
) -> RouteGeometry | None:
    """Path + stop list from `gtfs_ride_stops/list` output for one ride."""
    if not ride_stops:
        return None
    df = pd.DataFrame(ride_stops)
    df["lat"] = pd.to_numeric(df.get("gtfs_stop__lat"), errors="coerce")
    df["lon"] = pd.to_numeric(df.get("gtfs_stop__lon"), errors="coerce")
    df = df.dropna(subset=["lat", "lon"]).sort_values("stop_sequence")
    if df.empty:
        return None

    arrival = pd.to_datetime(df.get("arrival_time"), errors="coerce", utc=True)
    start = arrival.min()
    minutes = ((arrival - start).dt.total_seconds() / 60).round()

    stops = [
        {
            "seq": int(seq),
            "name": translate(name, names) or "Unnamed stop",
            "name_he": "" if pd.isna(name) else str(name).strip(),
            "city": translate(city, names),
            "code": str(code or ""),
            "stop_id": None if pd.isna(sid) else int(sid),
            "minutes": None if pd.isna(m) else int(m),
            "coordinates": [round(float(lon), 6), round(float(lat), 6)],
        }
        for seq, name, city, code, sid, m, lon, lat in zip(
            df["stop_sequence"],
            df.get("gtfs_stop__name"),
            df.get("gtfs_stop__city"),
            df.get("gtfs_stop__code"),
            pd.to_numeric(df.get("gtfs_stop_id"), errors="coerce"),
            minutes,
            df["lon"],
            df["lat"],
            strict=False,
        )
    ]
    return RouteGeometry(ride_id=ride_id, path=[s["coordinates"] for s in stops], stops=stops)


# ---------------------------------------------------------------------------
# Corridors: how many scheduled buses run between neighbouring stops
# ---------------------------------------------------------------------------


def corridor_segments(ride_stops: pd.DataFrame, hours: float, shapes=None) -> pd.DataFrame:
    """Undirected stop-to-stop segments with scheduled buses per hour.

    With `shapes`, a segment whose street path can be cut from a GTFS shape
    (one of the lines that drives it) carries that `path` and
    geometry='gtfs_shape'. Every other segment is geometry='missing' with
    path=None: no straight stop-to-stop line is ever handed out as if it
    were the street."""
    if "gtfs_route__line_ref" not in ride_stops.columns:
        ride_stops = ride_stops.assign(gtfs_route__line_ref=pd.NA)
    cols = [
        "gtfs_ride_id",
        "stop_sequence",
        "gtfs_stop_id",
        "lat",
        "lon",
        "name",
        "gtfs_route__line_ref",
    ]
    if ride_stops.empty or not set(cols).issubset(ride_stops.columns):
        return pd.DataFrame(
            columns=["a", "b", "path", "geometry", "trips", "per_hour", "from_name", "to_name"]
        )
    df = ride_stops[cols].sort_values(["gtfs_ride_id", "stop_sequence"])
    nxt = df.groupby("gtfs_ride_id").shift(-1)
    seg = df.assign(
        n_seq=nxt["stop_sequence"],
        n_stop=nxt["gtfs_stop_id"],
        n_lat=nxt["lat"],
        n_lon=nxt["lon"],
        n_name=nxt["name"],
    ).dropna(subset=["n_stop"])
    seg = seg[(seg["n_seq"] - seg["stop_sequence"]) == 1]
    if seg.empty:
        return pd.DataFrame(
            columns=["a", "b", "path", "geometry", "trips", "per_hour", "from_name", "to_name"]
        )

    seg = seg.assign(
        a=np.minimum(seg["gtfs_stop_id"], seg["n_stop"]).astype(int),
        b=np.maximum(seg["gtfs_stop_id"], seg["n_stop"]).astype(int),
    )
    grouped = (
        seg.groupby(["a", "b"])
        .agg(
            trips=("gtfs_ride_id", "nunique"),
            lat1=("lat", "first"),
            lon1=("lon", "first"),
            lat2=("n_lat", "first"),
            lon2=("n_lon", "first"),
            from_name=("name", "first"),
            to_name=("n_name", "first"),
            line_ref=("gtfs_route__line_ref", "first"),
        )
        .reset_index()
    )
    grouped["per_hour"] = (grouped["trips"] / max(hours, 1e-9)).round(1)
    paths, geometry = [], []
    for a, b, c, d, ref in zip(
        grouped.lon1, grouped.lat1, grouped.lon2, grouped.lat2, grouped.line_ref, strict=False
    ):
        # gtfs_feed.StreetShapes.between cuts the stretch from the official
        # GTFS shapes.txt polyline; None means geometry missing, not a
        # licence to draw the straight stop-to-stop line.
        street = shapes.between(ref, (b, a), (d, c)) if shapes is not None else None
        paths.append(street)
        geometry.append("gtfs_shape" if street else "missing")
    grouped["path"] = paths
    grouped["geometry"] = geometry
    return grouped.sort_values("trips", ascending=False).reset_index(drop=True)


def busiest_stops(ride_stops: pd.DataFrame, hours: float) -> pd.DataFrame:
    """Scheduled buses per hour at each stop.

    Stops with the same name in the same city (usually the two sides of a
    street) count as one place, so every name appears once."""
    if ride_stops.empty:
        return pd.DataFrame(columns=["name", "city", "trips", "per_hour", "lat", "lon"])
    df = ride_stops.assign(
        name=ride_stops["name"].fillna("Unnamed stop"),
        city=ride_stops["city"].fillna("") if "city" in ride_stops else "",
    )
    out = (
        df.groupby(["name", "city"])
        .agg(
            trips=("gtfs_ride_id", "nunique"),
            lat=("lat", "mean"),
            lon=("lon", "mean"),
            platforms=("gtfs_stop_id", "nunique"),
        )
        .reset_index()
        .sort_values("trips", ascending=False)
    )
    out["per_hour"] = (out["trips"] / max(hours, 1e-9)).round(1)
    return out.reset_index(drop=True)


def volume_colors(values: pd.Series) -> list[list[int]]:
    """Map values onto the volume ramp (red = few buses, green = many), solid."""
    if values.empty:
        return []
    v = values.astype(float)
    lo, hi = v.min(), v.max()
    span = hi - lo if hi > lo else 1.0
    # Square-root scale: a few trunk corridors would otherwise wash everything else out.
    t = np.sqrt((v - lo) / span)
    idx = np.clip((t * (len(VOLUME_RAMP) - 1)).round().astype(int), 0, len(VOLUME_RAMP) - 1)
    return [hex_to_rgb(VOLUME_RAMP[i], 255) for i in idx]


# ---------------------------------------------------------------------------
# Next buses at the stops near a point
# ---------------------------------------------------------------------------


def _gtfs_trip(journey_ref: pd.Series) -> pd.Series:
    """GTFS journey refs look like '4087164_061226' (trip id, ddmmyy)."""
    return journey_ref.astype("string").str.split("_").str[0]


def _siri_trip(journey_ref: pd.Series) -> pd.Series:
    """SIRI journey refs look like '2026-12-06-4087164' (date, trip id)."""
    return journey_ref.astype("string").str.rsplit("-", n=1).str[-1]


def _minutes_text(m: float) -> str:
    return "now" if m < 1 else f"{m:.0f} min"


def live_ride_ids(rows: list[dict], pings: pd.DataFrame, limit: int = 30) -> tuple[int, ...]:
    """Ride ids of the scheduled arrivals in `rows` whose bus is in the live `pings`."""
    if pings is None or pings.empty or "siri_ride__journey_ref" not in pings:
        return ()
    live = set(_siri_trip(pings["siri_ride__journey_ref"]).dropna())
    ids: dict[int, None] = {}
    for r in sorted(rows, key=lambda r: str(r.get("arrival_time"))):
        trip = str(r.get("gtfs_ride__journey_ref")).split("_")[0]
        if trip in live and r.get("gtfs_ride_id") is not None:
            ids[int(r["gtfs_ride_id"])] = None
    return tuple(ids)[:limit]


def nearby_departures_board(
    ride_stops: list[dict] | pd.DataFrame,
    here: tuple[float, float],
    now: pd.Timestamp,
    live_pings: pd.DataFrame | None = None,
    live_max_age_s: int = 240,
    names: dict | None = None,
    schedules: dict[int, Schedule] | None = None,
    lang: str = "en",
) -> pd.DataFrame:
    """A departures board for the stops around `here`.

    One row per line and direction, at the nearby stop closest to `here`:
    line, operator, destination, stop, walking distance, minutes to the next
    bus and the ones after. When that next bus is live in `live_pings`, `live`
    says how far along its route it still is from the stop.

    With `schedules` (ride id → timetable, see `predict`), a live bus also gets an
    `expected` time of arrival, and its distance is moved on for the age of its report."""
    df = (
        ride_stops.copy()
        if isinstance(ride_stops, pd.DataFrame)
        else pd.DataFrame(list(ride_stops))
    )
    if df.empty:
        return pd.DataFrame()
    df["lat"] = pd.to_numeric(df["gtfs_stop__lat"], errors="coerce")
    df["lon"] = pd.to_numeric(df["gtfs_stop__lon"], errors="coerce")
    df["arrival"] = pd.to_datetime(df["arrival_time"], errors="coerce", utc=True)
    df = df.dropna(subset=["lat", "lon", "arrival"])
    now_utc = now.tz_convert("UTC")
    df = df[df["arrival"] >= now_utc - pd.Timedelta(minutes=1)]
    if df.empty:
        return pd.DataFrame()

    df["walk_km"] = distance_km(here[0], here[1], df["lat"], df["lon"])
    ends = df["gtfs_route__route_long_name"].map(split_route_long_name)
    df["to_label"] = [
        _end_label(translate(e[2], names), translate(e[3], names), translate(e[1], names))
        for e in ends
    ]
    df["operator"] = [
        operator_label(r, h, names)
        for r, h in zip(df["gtfs_route__operator_ref"], df["gtfs_route__agency_name"], strict=False)
    ]
    df["stop_name"] = [translate(x, names) for x in df["gtfs_stop__name"]]
    df["line"] = df["gtfs_route__route_short_name"].astype(str)
    df["trip"] = _gtfs_trip(df["gtfs_ride__journey_ref"])
    df["dir_key"] = (
        df["gtfs_route__route_mkt"].astype(str)
        + "|"
        + df["gtfs_route__route_direction"].astype(str)
        + "|"
        + df["to_label"]
    )

    # Each line-direction is shown at its nearest stop; one trip can pass
    # several of the nearby stops, so this also drops the repeats.
    nearest = df.loc[df.groupby("dir_key")["walk_km"].idxmin(), ["dir_key", "gtfs_stop_id"]]
    df = df.merge(nearest, on=["dir_key", "gtfs_stop_id"]).sort_values("arrival")
    df["mins"] = ((df["arrival"] - now_utc).dt.total_seconds() / 60).clip(lower=0)

    live_togo: dict[str, float] = {}
    live_seen: dict[str, pd.Timestamp] = {}
    live_vehicle: dict[str, str] = {}
    if live_pings is not None and not live_pings.empty and "siri_ride__journey_ref" in live_pings:
        fresh = live_pings[
            (now_utc - live_pings["recorded_at_time"]).dt.total_seconds() <= live_max_age_s
        ]
        fresh = fresh.sort_values("recorded_at_time").drop_duplicates(
            "siri_ride__journey_ref", keep="last"
        )
        dist = pd.to_numeric(fresh.get("distance_from_journey_start"), errors="coerce")
        trips = _siri_trip(fresh["siri_ride__journey_ref"])
        live_togo = dict(zip(trips, dist, strict=False))
        live_seen = dict(zip(trips, fresh["recorded_at_time"], strict=False))
        # The matched vehicle's details, when the feed knows them; the
        # board row is a departure, so this is display-only here.
        live_vehicle = {
            trip: vehicle_line(rec, lang)
            for trip, rec in zip(trips, fresh.to_dict("records"), strict=False)
        }

    def live_status(trip_row: pd.Series) -> tuple[str, bool]:
        """(text, has_passed) for a trip whose bus we can see."""
        done = live_togo.get(trip_row["trip"])
        stop_at = pd.to_numeric(trip_row.get("shape_dist_traveled"), errors="coerce")
        if done is None or pd.isna(done) or pd.isna(stop_at):
            return "", False
        togo_km = (stop_at - done) / 1000
        if togo_km < -0.3:
            return "Already passed", True
        if togo_km < 0.15:
            return "At the stop", False
        return f"{format_distance(togo_km)} away", False

    rows = []
    for _, g in df.groupby("dir_key", sort=False):
        # Skip trips whose bus has clearly gone past the stop already.
        statuses = [live_status(r) for _, r in g.iterrows()]
        keep = [i for i, (_, passed) in enumerate(statuses) if not passed]
        if not keep:
            continue
        g = g.iloc[keep]
        first = g.iloc[0]
        live = statuses[keep[0]][0]
        expected = None
        ride = first.get("gtfs_ride_id")
        # Buses only: the prediction was not tested on trains or light rail.
        if live and schedules and pd.notna(ride) and str(first.get("gtfs_route__route_type")) == "3":
            schedule = schedules.get(int(ride))
            stop_at = float(pd.to_numeric(first.get("shape_dist_traveled"), errors="coerce"))
            if schedule is not None:
                expected = predict(
                    schedule,
                    float(live_togo[first["trip"]]),
                    live_seen[first["trip"]],
                    stop_at,
                    now_utc,
                )
        expected_min = None
        expected_range = ""
        if expected is not None:
            expected_min = max((expected.arrival - now_utc).total_seconds() / 60, 0.0)
            togo_km = max(stop_at - expected.position_m, 0.0) / 1000
            live = "At the stop" if togo_km < 0.15 else f"{format_distance(togo_km)} away"
            lo, hi = eta_range_min(expected_min)
            expected_range = f"{lo:.0f}-{hi:.0f} min"
        rows.append(
            {
                "line": first["line"],
                "operator": first["operator"],
                "to": first["to_label"],
                "stop": first["stop_name"],
                "walk": format_distance(first["walk_km"]),
                "walk_km": first["walk_km"],
                "next_min": float(first["mins"]),
                "next": _minutes_text(first["mins"]),
                "live": live,
                "vehicle": live_vehicle.get(first["trip"], "") if live else "",
                "expected_min": expected_min,
                "expected": "" if expected_min is None else _minutes_text(expected_min),
                "expected_range": expected_range,
                "later": ", ".join(_minutes_text(m) for m in g["mins"].iloc[1:4]),
                "route_id": first.get("gtfs_ride__gtfs_route_id"),
            }
        )
    if not rows:
        return pd.DataFrame()
    return pd.DataFrame(rows).sort_values(["next_min", "walk_km"]).reset_index(drop=True)
