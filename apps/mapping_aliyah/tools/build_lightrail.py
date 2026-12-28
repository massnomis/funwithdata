#!/usr/bin/env python3
"""Build lightrail.json: MOT light-rail stations (existing + planned).

Source: Ministry of Transport dataset `lrt_stat` on data.gov.il
(86fce9f0-0e5a-4012-8a84-86a233e83191), licence_id `cc-by`
(Creative Commons Attribution) -- verified via CKAN package_show
2026-12-28. Resource LRT_STAT_CSV b2ca8ac5-d7ea-41a5-8119-a30e98cf71e0,
fetched via CKAN datastore API. Notes field: "תחנות רכבת קלה, קיימות
ומתוכננות, בפריסה ארצית" (existing and planned, nationwide).

WARNING (status staleness): STATUS is reproduced verbatim and is NOT
current operating status. Only 33/314 rows are קיימת (existing): all 23
pre-2025 Jerusalem Red stations + the 10 Tel Aviv Red underground
stations. The 24 operating Tel Aviv Red surface stations (line opened
2023-08-18, 34 stations) are labelled מתוכננת (planned), as are the
Jerusalem Red extensions opened Feb 2025 and Green-line sections opened
2026. YEARMONTH vintage is 2024-09 (Jerusalem) / 2024-11+2025-02
(Tel Aviv) / 2026-02 (Haifa-Nofit). Do NOT publish
nearest_existing_labelled_* as "distance to light rail" without a
status refresh; it is included, clearly named, for diagnosis only.

Coordinates: X/Y are ITM (EPSG:2039) metres, converted with the same
inverse transverse-Mercator as tools/build_infra_env.py. Station names
are Hebrew only in the source; name_en is null (no invented
transliteration). Line/metro/status/type English values are literal
translations of the Hebrew colour/status words; Hebrew is authoritative.

Towns: nearest-station straight-line km from locality outline centroid
(largest polygon), exactly as infra_env.json nearest_rail_km. Keys:
CBS code bare, non-CBS places keep full geojson key (infra_env
convention). Two distances: to any-status station (future-network
proximity) and to existing-labelled station (stale, see above).

Usage: python3 build_lightrail.py [--offline]
Refuses to write if the source collapses or drifts (shape guards).
"""
from __future__ import annotations

import argparse
import gzip
import json
import math
import sys
import urllib.parse
import urllib.request
from collections import Counter
from datetime import date
from pathlib import Path

HERE = Path(__file__).resolve().parent
CACHE = HERE / ".cache" / "lightrail"
OUT = HERE.parent / "data" / "extra" / "lightrail.json"
LOCALITIES = HERE.parent / "data" / "localities.geojson.gz"
UA = {"User-Agent": "ziondata-mapping-aliyah-lightrail/1.0 (research build)"}
RESOURCE_ID = "b2ca8ac5-d7ea-41a5-8119-a30e98cf71e0"
EXPECTED_ROWS = 314
EXPECTED_STATUS = {"קיימת": 33, "מתוכננת": 281}

LINE_EN = {
    "אדום": "Red", "ירוק": "Green", "סגול": "Purple", "כחול": "Blue",
    "תכלת": "Light Blue", "ירוק בהיר": "Light Green", "חום": "Brown",
    "חום דרומי": "Southern Brown", "צהוב": "Yellow", "ורוד": "Pink",
    "נופית": "Nofit",
}
METRO_EN = {
    "מטרופולין ירושלים": "Jerusalem metropolitan area",
    "מטרופולין תל אביב": "Tel Aviv metropolitan area",
    "מטרופולין חיפה": "Haifa metropolitan area",
}
STATUS_EN = {"קיימת": "existing", "מתוכננת": "planned"}
TYPE_EN = {"עילית": "at-grade", "תחתית": "underground", "מוגבהת": "elevated"}


def line_en(line_he: str) -> str:
    """Literal colour-word translation; '_מקוקו' = dashed variant in source."""
    parts = []
    for tok in line_he.split("_"):
        tok = tok.strip()
        dashed = tok.endswith("מקוקו")
        base = tok.replace(" מקוקו", "").strip()
        if base not in LINE_EN:
            sys.exit(f"unmapped line token: {tok!r} in {line_he!r}")
        parts.append(LINE_EN[base] + (" (dashed)" if dashed else ""))
    return " / ".join(parts)


def itm_to_wgs84(x, y):
    # Copied from tools/build_infra_env.py (wave 1) for identical output.
    a, f = 6378137.0, 1 / 298.257222101
    lat0, lon0, k0 = (math.radians(31.7343936111111),
                      math.radians(35.2045169444444), 1.0000067)
    fe, fn = 219529.584, 626907.39
    e2 = f * (2 - f); ep2 = e2 / (1 - e2)
    m = (y - fn) / k0 + a * ((1 - e2 / 4 - 3 * e2**2 / 64) * lat0
          - (3 * e2 / 8 + 3 * e2**2 / 32) * math.sin(2 * lat0)
          + (15 * e2**2 / 256) * math.sin(4 * lat0))
    mu = m / (a * (1 - e2 / 4 - 3 * e2**2 / 64 - 5 * e2**3 / 256))
    e1 = (1 - math.sqrt(1 - e2)) / (1 + math.sqrt(1 - e2))
    lat = (mu + (3 * e1 / 2 - 27 * e1**3 / 32) * math.sin(2 * mu)
           + (21 * e1**2 / 16 - 55 * e1**4 / 32) * math.sin(4 * mu)
           + (151 * e1**3 / 96) * math.sin(6 * mu))
    n = a / math.sqrt(1 - e2 * math.sin(lat) ** 2)
    rho = a * (1 - e2) / (1 - e2 * math.sin(lat) ** 2) ** 1.5
    t, c = math.tan(lat) ** 2, ep2 * math.cos(lat) ** 2
    d = (x - fe) / (n * k0)
    lat_out = lat - (n * math.tan(lat) / rho) * (d**2 / 2
              - (5 + 3 * t + 10 * c - 4 * c**2 - 9 * ep2) * d**4 / 24
              + (61 + 90 * t + 298 * c + 45 * t**2 - 252 * ep2 - 3 * c**2) * d**6 / 720)
    lon_out = lon0 + (d - (1 + 2 * t + c) * d**3 / 6
              + (5 - 2 * c + 28 * t - 8 * c**2 + 8 * ep2 + 24 * t**2) * d**5 / 120) / math.cos(lat)
    return math.degrees(lat_out), math.degrees(lon_out)


def hav(lat1, lon1, lat2, lon2):
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp, dl = math.radians(lat2 - lat1), math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * 6371.0088 * math.asin(math.sqrt(a))


def ring_centroid(ring):
    a = cx = cy = 0.0
    for (x1, y1), (x2, y2) in zip(ring, ring[1:] + ring[:1]):
        f = x1 * y2 - x2 * y1
        a += f; cx += (x1 + x2) * f; cy += (y1 + y2) * f
    if abs(a) < 1e-12:
        return (sum(p[0] for p in ring) / len(ring),
                sum(p[1] for p in ring) / len(ring), 0.0)
    return cx / (3 * a), cy / (3 * a), abs(a) / 2


def feature_centroid(geom):
    if geom["type"] == "Point":
        return geom["coordinates"][1], geom["coordinates"][0]
    polys = geom["coordinates"] if geom["type"] == "MultiPolygon" else [geom["coordinates"]]
    best = None
    for poly in polys:
        lon, lat, area = ring_centroid(poly[0])
        if best is None or area > best[2]:
            best = (lon, lat, area)
    return best[1], best[0]


def fetch_records(offline: bool) -> list[dict]:
    path = CACHE / "lrt_stat.json"
    if offline or path.exists():
        if not path.exists():
            sys.exit(f"offline and no cache: {path}")
        return json.loads(path.read_text(encoding="utf-8"))["records"]
    records, fields, offset = [], [], 0
    while True:
        url = "https://data.gov.il/api/3/action/datastore_search?" + urllib.parse.urlencode(
            {"resource_id": RESOURCE_ID, "limit": 5000, "offset": offset})
        req = urllib.request.Request(url, headers=UA)
        result = json.loads(urllib.request.urlopen(req, timeout=120).read())["result"]
        fields = [f["id"] for f in result["fields"]]
        records += result["records"]
        if len(records) >= result["total"] or not result["records"]:
            break
        offset += len(result["records"])
    CACHE.mkdir(exist_ok=True)
    path.write_text(json.dumps({"fields": fields, "records": records,
                                "total": len(records)}, ensure_ascii=False),
                    encoding="utf-8")
    return records


def build(offline: bool) -> dict:
    records = fetch_records(offline)
    # --- shape guards ---
    if len(records) != EXPECTED_ROWS:
        sys.exit(f"row count {len(records)} != expected {EXPECTED_ROWS}; "
                 "re-verify source/status before updating the guard")
    status_counts = Counter(r["STATUS"] for r in records)
    if dict(status_counts) != EXPECTED_STATUS:
        sys.exit(f"status counts drifted: {dict(status_counts)}")
    for r in records:
        if not r.get("STAT_NAME") or not r.get("LINE") or not r.get("STATUS"):
            sys.exit(f"row missing name/line/status: {r}")
        if r["STATUS"] not in STATUS_EN or r["MTR_AREA"] not in METRO_EN:
            sys.exit(f"unmapped status/metro: {r['STATUS']!r} {r['MTR_AREA']!r}")
        if not (100_000 < r["X"] < 300_000 and 500_000 < r["Y"] < 850_000):
            sys.exit(f"coordinates outside ITM Israel range: {r}")

    points = []
    for r in records:
        lat, lon = itm_to_wgs84(r["X"], r["Y"])
        if not (29.0 < lat < 33.6 and 34.0 < lon < 36.1):
            sys.exit(f"converted point outside Israel bbox: {r['STAT_NAME']} {lat},{lon}")
        ym = int(r["YEARMONTH"]) if r.get("YEARMONTH") else None
        points.append({
            "name": r["STAT_NAME"],          # Hebrew; source has no English name
            "name_he": r["STAT_NAME"],
            "name_en": None,
            "lat": round(lat, 5), "lon": round(lon, 5),
            "kind": "light_rail_station",
            "line_he": r["LINE"], "line_en": line_en(r["LINE"]),
            "status_he": r["STATUS"], "status": STATUS_EN[r["STATUS"]],
            "metro_he": r["MTR_AREA"], "metro_en": METRO_EN[r["MTR_AREA"]],
            "station_type_he": r.get("TYPE") or None,
            "station_type": TYPE_EN.get(r.get("TYPE")),
            "operator_he": r.get("COMP") or None,
            "source_vintage_yyyymm": ym,
        })
    points.sort(key=lambda p: (p["metro_en"], p["status"], p["line_he"], p["name_he"]))

    # --- nearest per town (infra_env method) ---
    if not LOCALITIES.exists():
        sys.exit(f"localities geojson not found: {LOCALITIES}")
    geo = json.loads(gzip.open(LOCALITIES, "rt", encoding="utf-8").read())
    if not 1600 <= len(geo["features"]) <= 1800:
        sys.exit(f"localities count {len(geo['features'])} outside 1600-1800")
    existing = [p for p in points if p["status"] == "existing"]
    towns = {}
    for feat in geo["features"]:
        key = feat["properties"]["key"]
        town_key = key[4:] if key.startswith("cbs-") else key
        lat, lon = feature_centroid(feat["geometry"])

        def nearest(cands):
            best = min(cands, key=lambda p: hav(lat, lon, p["lat"], p["lon"]))
            return best, round(hav(lat, lon, best["lat"], best["lon"]), 1)

        any_p, any_km = nearest(points)
        ex_p, ex_km = nearest(existing)
        towns[town_key] = {
            "nearest_lightrail_any_status_km": any_km,
            "nearest_lightrail_any_status": {
                "name_he": any_p["name_he"], "line_he": any_p["line_he"],
                "line_en": any_p["line_en"], "status": any_p["status"],
                "metro_en": any_p["metro_en"]},
            "nearest_lightrail_existing_labelled_km": ex_km,
            "nearest_lightrail_existing_labelled": {
                "name_he": ex_p["name_he"], "line_he": ex_p["line_he"],
                "line_en": ex_p["line_en"], "metro_en": ex_p["metro_en"]},
        }

    by_metro_status = Counter(f"{p['metro_en']}|{p['status']}" for p in points)
    return {
        "meta": {
            "title": "Light-rail stations, existing-labelled + planned (MOT lrt_stat)",
            "built": date.today().isoformat(),
            "source": {
                "publisher": "Ministry of Transport and Road Safety "
                             "(משרד התחבורה והבטיחות בדרכים)",
                "dataset": "lrt_stat (תחנות רכבת קלה)",
                "dataset_id": "86fce9f0-0e5a-4012-8a84-86a233e83191",
                "dataset_url": "https://data.gov.il/dataset/lrt_stat",
                "resource_id": RESOURCE_ID,
                "licence_id": "cc-by",
                "licence_note": "Creative Commons Attribution (CC BY), as "
                                "stated in CKAN license_id/license_title, "
                                "verified 2026-12-28. Attribute the "
                                "Ministry of Transport / data.gov.il.",
                "dataset_notes_he": "תחנות רכבת קלה, קיימות ומתוכננות, בפריסה ארצית",
                "resource_last_modified": "2026-11-16T13:40:21Z (CKAN)",
                "row_vintage": "YEARMONTH per row: Jerusalem 202409, "
                               "Tel Aviv 202411 (planned) / 202502 "
                               "(existing-labelled), Haifa-Nofit 202602",
                "fetched_via": "data.gov.il CKAN datastore API",
            },
            "status_warning": "STATUS is stale and reproduced verbatim. "
                "Only 33 rows are labelled existing (23 Jerusalem Red "
                "pre-2025 + 10 Tel Aviv Red underground). Operating "
                "stations labelled planned include the 24 Tel Aviv Red "
                "surface stations (line opened 2023-08-18), Jerusalem "
                "Red extensions opened Feb 2025, and Jerusalem Green "
                "sections opened 2026. Never present status, or "
                "nearest_existing_labelled_*, as current operating "
                "reality without a status refresh from MOT/NTA/JLRT.",
            "names_note": "Source station names are Hebrew only; name_en "
                "is null rather than invented transliteration. line_en/"
                "metro_en/status/type are literal translations; Hebrew "
                "fields are authoritative. Compound LINE values (e.g. "
                "אדום_ירוק בהיר_חום) mean the station is shared by those "
                "planned lines; מקוקו = dashed variant.",
            "distances": "straight-line km from locality outline centroid "
                "(largest polygon), not road/travel time; same method as "
                "infra_env.json nearest_rail_km",
            "towns_keyed_by": "CBS locality code (bare); non-CBS places "
                              "keep their full geojson key",
            "point_count": len(points),
            "counts_by_metro_status": dict(sorted(by_metro_status.items())),
            "town_count": len(towns),
            "schema_note": "points.lightrail_stations[] matches infra_env "
                "point shape {name,name_he,lat,lon,kind} plus line/status/"
                "metro fields. towns[code].nearest_lightrail_any_status_* "
                "= future-network proximity (existing+planned); "
                "nearest_lightrail_existing_labelled_* = stale-status "
                "diagnostic, do not publish as amenity distance.",
        },
        "towns": towns,
        "points": {"lightrail_stations": points},
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--offline", action="store_true", help="use cache/ only")
    args = ap.parse_args()
    data = build(args.offline)
    # Ship only the honest any-status (existing+planned) proximity; the
    # existing-labelled diagnostic stays out of the visitor file because
    # MOT status labels lag real openings.
    for town in data["towns"].values():
        near = town.pop("nearest_lightrail_any_status", {}) or {}
        town.pop("nearest_lightrail_existing_labelled", None)
        town.pop("nearest_lightrail_existing_labelled_km", None)
        town["nearest_lightrail_km"] = town.pop(
            "nearest_lightrail_any_status_km", None)
        town["nearest_lightrail_name_he"] = near.get("name_he")
        town["nearest_lightrail_line_en"] = near.get("line_en")
        town["nearest_lightrail_status"] = near.get("status")
    for point in data["points"]["lightrail_stations"]:
        point["detail"] = (
            f"Light-rail station · {point.get('line_en') or ''} line · "
            f"{point.get('status') or ''} (MOT status may lag openings)")
    data["meta"]["schema_note"] = (
        "towns nearest_lightrail_* = nearest station existing or planned "
        "(future-network proximity); MOT status labels lag real openings, "
        "see status_warning. The existing-labelled diagnostic is not shipped.")
    text = json.dumps(data, ensure_ascii=False, separators=(",", ":"))
    if len(text.encode("utf-8")) > 1_500_000:
        sys.exit(f"lightrail.json would exceed 1.5MB: {len(text)} bytes")
    OUT.write_text(text, encoding="utf-8")
    print(f"wrote {OUT} ({len(text.encode('utf-8')):,} bytes, "
          f"{data['meta']['point_count']} points, "
          f"{data['meta']['town_count']} towns)")
    print(data["meta"]["counts_by_metro_status"])


if __name__ == "__main__":
    main()
