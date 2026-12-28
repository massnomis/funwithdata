"""Export the nadlan2 site's data from the existing nadlan_prices history exports.

Reads ../nadlan_prices/history_data and ../nadlan_prices/sources and writes small
JSON files into ../nadlan2/data/. Nothing here recomputes prices: it only reshapes
what the pipeline already produced, so the numbers agree with the current site.

Run from anywhere:  python3 nadlan2/tools/build_data.py
"""

from __future__ import annotations

import gzip
import json
import math
from pathlib import Path

import pandas as pd
from shapely.geometry import mapping, shape

HERE = Path(__file__).resolve().parent
SITE = HERE.parent
REPO = SITE.parent
PRICES = REPO / "nadlan_prices"
HIST = PRICES / "history_data"
SRC = PRICES / "sources"
OUT = SITE / "data"
OUT.mkdir(exist_ok=True)

LATEST_FULL_YEAR = 2025
YTD_YEAR = 2026
SIMPLIFY = 0.00012  # degrees, roughly 13 m; keeps neighbourhood shapes readable


def clean(v):
    """NaN -> None, numpy scalars -> python, floats rounded for compact JSON."""
    if v is None:
        return None
    if isinstance(v, float):
        if math.isnan(v):
            return None
        return round(v, 1) if abs(v) < 1000 else round(v)
    if hasattr(v, "item"):
        return clean(v.item())
    return v


EN_OVERRIDES = {
    "תל אביב -יפו": "Tel Aviv-Yafo",
}

DISTRICT_EN = {
    "הצפון": "North",
    "המרכז": "Centre",
    "הדרום": "South",
    "חיפה": "Haifa",
    "ירושלים": "Jerusalem",
    "תל אביב": "Tel Aviv",
    "אזור יהודה ושומרון": "Judea and Samaria",
}


def _norm(s: str) -> str:
    return "".join(ch for ch in s if ch not in " -\u00a0\"'׳״")


# Shape-file spellings that no normalisation reconciles with the town
# list (verified same place; e.g. the municipalities file writes שהם
# where the deal records write שוהם).
SHAPE_ALIASES = {"שהם": "שוהם"}


def _strong_norm(s: str) -> str:
    """Looser key for joining boundary shapes to towns: also drops the
    maqaf/en-dash (תל־אביב–יפו), parentheses, final-letter forms and
    doubled letters (הרצליה/הרצלייה, קרית/קריית). Only used when the
    exact _norm key misses and the loose key names exactly one town,
    so it can never merge two different towns."""
    finals = {"ם": "מ", "ן": "נ", "ף": "פ", "ץ": "צ", "ך": "כ"}
    out = []
    for ch in s or "":
        if ch in " -\u00a0\"'׳״־–—()":
            continue
        ch = finals.get(ch, ch)
        if out and out[-1] == ch:
            continue
        out.append(ch)
    return "".join(out)


class EnglishNames(dict):
    """Lookup of Hebrew locality name -> English, tolerant of spacing and dashes."""

    def __init__(self) -> None:
        with open(SRC / "locality_names_en.json", encoding="utf-8") as f:
            raw = json.load(f)
        super().__init__(raw)
        self._norm = {_norm(k): v for k, v in raw.items()}

    def get(self, key, default=None):
        if key in EN_OVERRIDES:
            return EN_OVERRIDES[key]
        if key in self:
            return self[key]
        return self._norm.get(_norm(key or ""), default)


def load_english_names() -> EnglishNames:
    return EnglishNames()


def build_national() -> dict:
    nat = pd.read_csv(HIST / "national_year.csv")
    rows = []
    for r in nat.itertuples(index=False):
        rows.append(
            {
                "year": int(r.year),
                "deals": clean(r.all_deals),
                "clean_sales": clean(r.clean_sales),
                "median_price": clean(r.median_price_nis),
                "median_ppm": clean(r.median_ppm_nis),
                "p25_ppm": clean(r.p25_ppm_nis),
                "p75_ppm": clean(r.p75_ppm_nis),
                "median_area": clean(r.median_area_m2),
                "reliable": bool(r.reliable),
            }
        )
    return {"series": rows}


def build_towns() -> tuple[list[dict], dict[str, list]]:
    ly = pd.read_csv(HIST / "locality_year.csv")
    loc = pd.read_csv(HIST / "localities.csv")
    en = load_english_names()

    info = {}
    for r in loc.itertuples(index=False):
        info[int(r.settlement_code)] = r

    series: dict[str, list] = {}
    summaries = []
    for code, g in ly.groupby("settlement_code"):
        g = g.sort_values("year")
        rows = g[g.median_ppm_nis.notna()]
        if rows.empty:
            continue
        code = int(code)
        meta = info.get(code)
        name_he = (meta.name if meta is not None else rows.iloc[-1]["name"]) or ""
        s = []
        for r in rows.itertuples(index=False):
            s.append(
                [
                    int(r.year),
                    clean(r.median_ppm_nis),
                    clean(r.median_price_nis),
                    clean(r.clean_sales),
                    bool(r.reliable),
                    clean(r.median_area_m2),
                ]
            )
        series[str(code)] = s

        by_year = {int(r.year): r for r in rows.itertuples(index=False)}
        latest = max(by_year)
        last = by_year[latest]
        full = by_year.get(LATEST_FULL_YEAR)
        prev = by_year.get(LATEST_FULL_YEAR - 1)
        five = by_year.get(LATEST_FULL_YEAR - 5)

        def pct(a, b):
            if a is None or b is None or not a or not b:
                return None
            return round((a / b - 1) * 100, 1)

        head = full if full is not None else last

        def comparable(a, b):
            """Five-year change is headline-worthy only like-for-like: both years
            reliable with >=20 sales, neither year's typical home plot-sized
            (>250 m2), and typical size not shifting materially (mix artefact)."""
            if a is None or b is None:
                return False
            vals = [a.clean_sales, b.clean_sales, a.median_area_m2, b.median_area_m2]
            if any(v is None or (isinstance(v, float) and math.isnan(v)) for v in vals):
                return False
            return bool(
                a.reliable and b.reliable
                and a.clean_sales >= 20 and b.clean_sales >= 20
                and a.median_area_m2 <= 250 and b.median_area_m2 <= 250
                and 0.7 <= a.median_area_m2 / b.median_area_m2 <= 1.43
            )
        summaries.append(
            {
                "code": code,
                "he": name_he,
                "en": en.get(name_he),
                "district": clean(meta.district) if meta is not None else None,
                "district_en": DISTRICT_EN.get(clean(meta.district)) if meta is not None else None,
                "subdistrict": clean(meta.subdistrict) if meta is not None else None,
                "lat": clean(meta.lat) if meta is not None else None,
                "lon": clean(meta.lon) if meta is not None else None,
                "latest_year": latest,
                "ppm_year": int(head.year),
                "ppm": clean(head.median_ppm_nis),
                "price": clean(head.median_price_nis),
                "area": clean(head.median_area_m2),
                "p25_ppm": clean(head.p25_ppm_nis),
                "p75_ppm": clean(head.p75_ppm_nis),
                "clean_sales": clean(head.clean_sales),
                "reliable": bool(head.reliable),
                "chg_1y": pct(
                    full.median_ppm_nis if full is not None else None,
                    prev.median_ppm_nis if prev is not None else None,
                ),
                "chg_5y": pct(
                    full.median_ppm_nis if full is not None else None,
                    five.median_ppm_nis if five is not None else None,
                ),
                "base_clean_sales": clean(five.clean_sales) if five is not None else None,
                "base_area": clean(five.median_area_m2) if five is not None else None,
                "base_reliable": bool(five.reliable) if five is not None else False,
                "chg_5y_comparable": comparable(full, five),
                "large_homes": bool(
                    head.median_area_m2 is not None
                    and not (isinstance(head.median_area_m2, float) and math.isnan(head.median_area_m2))
                    and head.median_area_m2 > 250
                ),
                "ytd_ppm": clean(by_year[YTD_YEAR].median_ppm_nis) if YTD_YEAR in by_year else None,
            }
        )
    summaries.sort(key=lambda t: t["he"])
    return summaries, series


def build_hoods(town_codes: dict[str, int]) -> dict:
    """town_codes maps a normalised Hebrew town name to its settlement code."""
    with gzip.open(HIST / "hood_prices_1y.geojson.gz", "rt", encoding="utf-8") as f:
        g = json.load(f)
    en = load_english_names()
    feats = []
    unmatched = set()
    for f in g["features"]:
        p = f["properties"]
        if p.get("med") is None:
            continue
        code = town_codes.get(_norm(p["town"]))
        if code is None:
            unmatched.add(p["town"])
            continue
        geom = shape(f["geometry"]).simplify(SIMPLIFY, preserve_topology=True)
        if geom.is_empty:
            continue
        m = mapping(geom)
        if m["type"] == "Polygon":
            m["coordinates"] = [
                [[round(x, 5), round(y, 5)] for x, y in ring] for ring in m["coordinates"]
            ]
        elif m["type"] == "MultiPolygon":
            m["coordinates"] = [
                [[[round(x, 5), round(y, 5)] for x, y in ring] for ring in poly]
                for poly in m["coordinates"]
            ]
        feats.append(
            {
                "type": "Feature",
                "properties": {
                    "id": p["id"],
                    "code": code,
                    "town": p["town"],
                    "town_en": en.get(p["town"]),
                    "hood": p["hood"],
                    "ppm": p["med"],
                    "deals": p["n"],
                    "chg": p.get("chg"),
                },
                "geometry": m,
            }
        )
    if unmatched:
        print(
            f"neighbourhood towns not matched to a code: {sorted(unmatched)[:10]} ({len(unmatched)})"
        )
    return {"type": "FeatureCollection", "features": feats}


def build_town_shapes(towns: list[dict]) -> dict:
    """Town boundary polygons (municipalities.geojson), joined to settlement
    codes by name. Exact normalised name first; on a miss, the looser
    _strong_norm key (maqaf/dash variants, doubled letters) when it names
    exactly one town, plus SHAPE_ALIASES. Without the loose pass, 24
    reliable towns — Tel Aviv, Herzliya, Nahariya, nine Kiryat towns —
    had no outline and fell back to dots."""
    from shapely.ops import unary_union

    exact = {_norm(t["he"]): t["code"] for t in towns}
    strong: dict[str, int | None] = {}
    for t in towns:
        key = _strong_norm(t["he"])
        strong[key] = t["code"] if key not in strong else None  # ambiguous: never guess

    def code_for(name: str) -> int | None:
        name = SHAPE_ALIASES.get(name, name)
        return exact.get(_norm(name)) or strong.get(_strong_norm(name))

    raw = json.loads((SRC / "municipalities.geojson").read_text(encoding="utf-8"))
    by_code: dict[int, list] = {}
    for f in raw["features"]:
        code = code_for(f["properties"].get("name") or "")
        if code is None or f["geometry"] is None:
            continue
        by_code.setdefault(code, []).append(shape(f["geometry"]))
    feats = []
    for code, geoms in by_code.items():
        geom = unary_union(geoms).simplify(0.0004, preserve_topology=True)
        if geom.is_empty:
            continue
        m = mapping(geom)

        def rnd(ring):
            return [[round(x, 5), round(y, 5)] for x, y in ring]

        if m["type"] == "Polygon":
            m["coordinates"] = [rnd(r) for r in m["coordinates"]]
        elif m["type"] == "MultiPolygon":
            m["coordinates"] = [[rnd(r) for r in poly] for poly in m["coordinates"]]
        else:
            continue
        feats.append({"type": "Feature", "properties": {"code": code}, "geometry": m})
    return {"type": "FeatureCollection", "features": feats}


def build_meta(national: dict, towns: list[dict]) -> dict:
    hed = json.loads((SRC / "hedonic.json").read_text(encoding="utf-8"))
    manifest = json.loads((HIST / "build_manifest.json").read_text(encoding="utf-8"))
    return {
        "latest_full_year": LATEST_FULL_YEAR,
        "ytd_year": YTD_YEAR,
        "deals_through": hed.get("deals_through"),
        "archive_retrieved": manifest.get("inputs", {}).get("archive_retrieved_at"),
        "built_at": manifest.get("built_at"),
        "towns_with_prices": len(towns),
        "towns_reliable_full_year": sum(
            1 for t in towns if t["reliable"] and t["ppm_year"] == LATEST_FULL_YEAR
        ),
        "hedonic": {
            "r2": hed.get("r2"),
            "r2_from_2022": hed.get("r2_from_2022"),
            "n_deals": hed.get("n_deals"),
            "coefficients": hed.get("coefficients"),
            "plain_language": hed.get("plain_language"),
            "note": hed.get("note"),
        },
    }


def main() -> None:
    national = build_national()
    towns, series = build_towns()
    town_codes = {_norm(t["he"]): t["code"] for t in towns}
    hoods = build_hoods(town_codes)
    shapes = build_town_shapes(towns)
    meta = build_meta(national, towns)

    (OUT / "national.json").write_text(
        json.dumps(national, ensure_ascii=False, separators=(",", ":")), encoding="utf-8"
    )
    (OUT / "towns.json").write_text(
        json.dumps(towns, ensure_ascii=False, separators=(",", ":")), encoding="utf-8"
    )
    (OUT / "series.json").write_text(
        json.dumps(series, ensure_ascii=False, separators=(",", ":")), encoding="utf-8"
    )
    (OUT / "hoods.geojson").write_text(
        json.dumps(hoods, ensure_ascii=False, separators=(",", ":")), encoding="utf-8"
    )
    (OUT / "town_shapes.geojson").write_text(
        json.dumps(shapes, ensure_ascii=False, separators=(",", ":")), encoding="utf-8"
    )
    (OUT / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")

    for name in [
        "national.json",
        "towns.json",
        "series.json",
        "hoods.geojson",
        "town_shapes.geojson",
        "meta.json",
    ]:
        print(f"{name:16s} {(OUT / name).stat().st_size / 1024:8.1f} KB")
    print(
        f"towns={len(towns)} series={len(series)} hood_polygons={len(hoods['features'])} town_shapes={len(shapes['features'])}"
    )


if __name__ == "__main__":
    main()
