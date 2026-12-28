#!/usr/bin/env python3
"""Build education_dira_air.json for Mapping Aliyah wave 2 (data only).

Three data.gov.il datasets cleared by the wave-2 licence research
(slices-wave2/licences/REPORT.md): all carry no different licence attached
(license_id "notspecified"/blank), so the default data.gov.il licence applies
- reuse/derivatives/commercial use allowed, attribution required:
  https://data.gov.il/he/terms-of-use

  1. Education institutions  mosdot_edu        (Ministry of Education)
     Per-town counts of ACTIVE institutions by stage / framework group /
     supervision stream. Join SEMEL_ISHUV_PNIM = CBS locality code.
     NOTE: the table has NO student-count field, so no student totals.
  2. Dira BeHanacha lotteries mechir-lamishtaken (Ministry of Housing)
     Per-town lottery/unit/subscriber aggregates. Join LamasCode = CBS code.
     Weekly upstream refresh; the file is a historical/periodic record -
     latest signup end in the 2026-12-28 pull was 2025-01-21, i.e. no open
     or upcoming lotteries are in it. Label vintage, link out for registration.
  3. Air-quality station LIST air-stations (Ministry of Environmental
     Protection, Apr 2024 vintage). Fixed stations as a point layer plus
     nearest-station straight-line distance per town (locality outline
     centroid, largest polygon - same method as wave-1 infra_env).
     Station list ONLY: no index values (Envista licence ambiguous, held).

Town universe / centroids / population: the app's localities.geojson.gz
(1,708 places; 1,264 with cbs-<code> keys, the rest osm-* keys kept whole,
as in infra_env.json). Education/Dira join only to CBS codes, exact match,
no guessed joins; unmatched codes are reported in meta.join_report.

Stdlib only (urllib). CKAN datastore paging is polite (10k/page, 0.5s sleep,
3 retries) and cached under --cache-dir / $MAPPING_EDUCATION_CACHE /
tools/.cache/education-dira-air; --offline rebuilds from cache,
--refresh re-pulls. Cache and output writes are atomic (tmp + os.replace).
Attribution dates come from each resource's last_modified metadata, never
hardcoded. Shape guards refuse to write if a source collapses,
a join rate is implausible, unmapped categories exceed 1%, or the output
exceeds 1.5MB.
"""
import argparse
import collections
import datetime
import gzip
import json
import math
import os
import statistics
import sys
import time
import urllib.parse
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
CACHE = os.environ.get("MAPPING_EDUCATION_CACHE") or os.path.join(
    HERE, ".cache", "education-dira-air")


def atomic_write(path, text):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    tmp = f"{path}.tmp{os.getpid()}"
    with open(tmp, "w", encoding="utf-8") as f:
        f.write(text)
    os.replace(tmp, path)


def fmt_date_en(iso):
    """'2026-10-05' -> '5 Oct 2026'; unknown stays honest, never invented."""
    try:
        d = datetime.date.fromisoformat(str(iso)[:10])
    except (TypeError, ValueError):
        return "date not published in metadata"
    return d.strftime("%-d %b %Y")


def fmt_date_he(iso):
    try:
        d = datetime.date.fromisoformat(str(iso)[:10])
    except (TypeError, ValueError):
        return "תאריך לא פורסם"
    return f"{d.day}.{d.month}.{d.year}"
UA = {"User-Agent": "ziondata-mapping-aliyah/1.0 (open-data build; contact via ziondata.link)"}
CKAN = "https://data.gov.il/api/3/action/"
LICENCE = ("data.gov.il default licence (no different licence attached to the "
           "dataset; license_id notspecified/blank) - reuse, redistribution, "
           "derivatives and commercial use allowed, attribution required")
LICENCE_URL = "https://data.gov.il/he/terms-of-use"
MAX_BYTES = 1_500_000
POP_FLOOR_PER_1000 = 500  # below this, per-1,000 ratios are noise (regional schools)

DATASETS = {
    "mosdot_edu": {
        "package": "mosdot_edu", "org": "ministry_of_education",
        "resource_id": "2055063b-93e8-4d6a-b2c5-c253d18c0cf6", "min_rows": 30000,
    },
    "dira_lotteries": {
        "package": "mechir-lamishtaken", "org": "ministry_of_housing",
        "resource_id": "7c8255d0-49ef-49db-8904-4cf917586031", "min_rows": 2000,
    },
    "air_stations": {
        "package": "air-stations", "org": "ministry_of_the_environment",
        "resource_id": "782cfb94-ebbd-4f41-aba2-80c298457a58", "min_rows": 140,
    },
}

# --- education category mappings (dataset's own Hebrew classifications) ---
# TEUR_SHLAV_HINUH (education stage) -> English key; serving levels derived.
STAGE_MAP = {
    "גן ילדים בלבד": ("kindergarten_only", ["kindergarten"]),
    "יסודי בלבד": ("elementary_only", ["elementary"]),
    "חט\"ב בלבד": ("middle_only", ["middle"]),
    "עליונה בלבד": ("high_only", ["high"]),
    "יסודי וחט\"ב": ("elementary_middle", ["elementary", "middle"]),
    "חט\"ב + עליונה": ("middle_high", ["middle", "high"]),
    "יסודי ועליונה": ("elementary_high", ["elementary", "high"]),
    "יסודי חט\"ב ועליונה": ("elementary_middle_high", ["elementary", "middle", "high"]),
    "לא רלוונטי": ("not_applicable", ["not_applicable"]),
}
# TEUR_TAT_SUG_MISGERET (framework subtype, 45 values in 2026-12-28 pull)
# grouped; full mapping is also emitted in meta for audit.
FRAMEWORK_GROUPS = {
    "daycare": ["מעון יום", "משפחתון", "בית ילדים"],
    "kindergarten": ["גן ילדים", "אשכול גנים", "גן רפואי"],
    "school": ["בית ספר", "בי\"ס כנסייתי", "בי\"ס קיבוצי", "בי\"ס מושבי",
               "בי\"ס חקלאי", "בי\"ס רפואי", "בי\"ס תורני", "בי\"ס אקסטרני",
               "בי\"ס - הילה חסות", "מפת\"ן"],
    "yeshiva_ulpana_talmud_torah": ["ישיבה קטנה", "ישיבה תיכונית", "אולפנה",
                                    "תלמוד תורה"],
    "boarding_hostel": ["פנימיה צמודה לבית ספר", "פנימיה לא צמודה לבית ספר",
                        "הוסטל", "חברת נוער"],
    "higher_adult_preparatory": ["אוניברסיטה", "מכללה איזורית", "סמינר רגיל",
                                 "שלוחה של סמינר", "מכינה קדם צבאית",
                                 "אולפן עולים", "אולפן גיור", "תהילה", "ת.ג.ת."],
    "support_enrichment_other": ["מרכז חינוך", "היל\"ה ברשות", "היל\"ה בהוסטל",
                                 "היל\"ה במעון", "היל\"ה בכלא", "מתי\"א",
                                 "מרכז פסגה (מרפ\"ד)", "חוה חקלאית", "מחוננים",
                                 "מרכז טיפולי", "מרכז ימי", "הדרכת חברה ונוער"],
}
FRAMEWORK_MAP = {he: g for g, hes in FRAMEWORK_GROUPS.items() for he in hes}
# TEUR_PIKOH1 (supervision stream); "NULL"/empty -> unknown
SUPERVISION_MAP = {"ממלכתי": "state", "ממלכתי דתי": "state_religious",
                   "חרדי": "haredi"}
# Dira LotteryStatusValue / LotteryType
DIRA_STATUS_MAP = {"פורסמו תוצאות": "results_published",
                   "חידוש הרשמה במשרדי הקבלן": "registration_renewed_at_developer",
                   "הגרלה נסגרה לרישום": "registration_closed"}
DIRA_TYPE_MAP = {"ראשונה": "first", "המשך": "continuation"}


def http_json(url, params):
    full = url + "?" + urllib.parse.urlencode(params)
    last = None
    for attempt in range(3):
        try:
            req = urllib.request.Request(full, headers=UA)
            with urllib.request.urlopen(req, timeout=60) as r:
                return json.load(r)
        except Exception as e:  # polite retry with backoff
            last = e
            time.sleep(2 * (attempt + 1))
    raise SystemExit(f"fetch failed after retries: {full}: {last!r}")


def fetch_dataset(name, cfg, offline, refresh):
    """Cached CKAN datastore paging + package metadata. Returns (records, pkg)."""
    rec_path = os.path.join(CACHE, name + ".json")
    pkg_path = os.path.join(CACHE, name + "_package.json")
    if not refresh and os.path.exists(rec_path) and os.path.exists(pkg_path):
        return json.load(open(rec_path)), json.load(open(pkg_path))
    if offline:
        raise SystemExit(f"--offline but cache missing for {name}")
    pkg = http_json(CKAN + "package_show", {"id": cfg["package"]})["result"]
    records, offset = [], 0
    while True:
        res = http_json(CKAN + "datastore_search",
                        {"resource_id": cfg["resource_id"],
                         "limit": 10000, "offset": offset})["result"]
        records += res["records"]
        if len(records) >= res["total"] or not res["records"]:
            break
        offset += len(res["records"])
        time.sleep(0.5)
    if len(records) < cfg["min_rows"]:
        raise SystemExit(f"GUARD: {name} collapsed to {len(records)} rows "
                         f"(<{cfg['min_rows']}); refusing to cache/write")
    atomic_write(rec_path, json.dumps(records, ensure_ascii=False))
    slim = {k: pkg.get(k) for k in ("id", "name", "title", "license_id",
                                    "metadata_modified")}
    slim["organization"] = (pkg.get("organization") or {}).get("name")
    slim["resources"] = [{k: r.get(k) for k in
                          ("id", "name", "format", "last_modified")}
                         for r in pkg.get("resources", [])]
    atomic_write(pkg_path, json.dumps(slim, ensure_ascii=False))
    return records, slim


def find_localities(explicit):
    candidates = [explicit, os.environ.get("MAPPING_ALIYAH_LOCALITIES"),
                  os.path.join(HERE, "..", "data", "localities.geojson.gz"),
                  os.path.join(os.getcwd(), "data", "localities.geojson.gz")]
    for c in candidates:
        if c and os.path.exists(c):
            return os.path.abspath(c)
    raise SystemExit("localities.geojson.gz not found; pass --localities PATH")


# --- geometry (same approach as wave-1 build_infra_env.py) ---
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
    """(lat, lon) of the largest polygon's outer-ring centroid."""
    if geom["type"] == "Point":
        return geom["coordinates"][1], geom["coordinates"][0]
    polys = (geom["coordinates"] if geom["type"] == "MultiPolygon"
             else [geom["coordinates"]])
    best = None
    for poly in polys:
        lon, lat, area = ring_centroid(poly[0])
        if best is None or area > best[2]:
            best = (lon, lat, area)
    return best[1], best[0]


def haversine_km(lat1, lon1, lat2, lon2):
    p = math.radians
    h = (math.sin(p(lat2 - lat1) / 2) ** 2
         + math.cos(p(lat1)) * math.cos(p(lat2))
         * math.sin(p(lon2 - lon1) / 2) ** 2)
    return 2 * 6371.0088 * math.asin(math.sqrt(h))


def itm_to_wgs84(x, y):
    """EPSG:2039 (Israel TM, GRS80) inverse transverse Mercator (wave-1 code)."""
    a, f = 6378137.0, 1 / 298.257222101
    lat0, lon0, k0 = (math.radians(31.7343936111111),
                      math.radians(35.2045169444444), 1.0000067)
    fe, fn = 219529.584, 626907.39
    e2 = f * (2 - f); ep2 = e2 / (1 - e2)

    def meridian_arc(lat):
        return a * ((1 - e2 / 4 - 3 * e2 ** 2 / 64 - 5 * e2 ** 3 / 256) * lat
                    - (3 * e2 / 8 + 3 * e2 ** 2 / 32 + 45 * e2 ** 3 / 1024)
                    * math.sin(2 * lat)
                    + (15 * e2 ** 2 / 256 + 45 * e2 ** 3 / 1024)
                    * math.sin(4 * lat)
                    - (35 * e2 ** 3 / 3072) * math.sin(6 * lat))
    m = meridian_arc(lat0) + (y - fn) / k0
    mu = m / (a * (1 - e2 / 4 - 3 * e2 ** 2 / 64 - 5 * e2 ** 3 / 256))
    e1 = (1 - math.sqrt(1 - e2)) / (1 + math.sqrt(1 - e2))
    fp = (mu + (3 * e1 / 2 - 27 * e1 ** 3 / 32) * math.sin(2 * mu)
          + (21 * e1 ** 2 / 16 - 55 * e1 ** 4 / 32) * math.sin(4 * mu)
          + (151 * e1 ** 3 / 96) * math.sin(6 * mu)
          + (1097 * e1 ** 4 / 512) * math.sin(8 * mu))
    sf, cf, tf = math.sin(fp), math.cos(fp), math.tan(fp)
    n1 = a / math.sqrt(1 - e2 * sf ** 2)
    r1 = a * (1 - e2) / (1 - e2 * sf ** 2) ** 1.5
    t1, c1 = tf ** 2, ep2 * cf ** 2
    d = (x - fe) / (n1 * k0)
    lat = fp - (n1 * tf / r1) * (d ** 2 / 2
                                 - (5 + 3 * t1 + 10 * c1 - 4 * c1 ** 2 - 9 * ep2)
                                 * d ** 4 / 24
                                 + (61 + 90 * t1 + 298 * c1 + 45 * t1 ** 2
                                    - 252 * ep2 - 3 * c1 ** 2) * d ** 6 / 720)
    lon = lon0 + (d - (1 + 2 * t1 + c1) * d ** 3 / 6
                  + (5 - 2 * c1 + 28 * t1 - 8 * c1 ** 2 + 8 * ep2
                     + 24 * t1 ** 2) * d ** 5 / 120) / cf
    return round(math.degrees(lat), 6), round(math.degrees(lon), 6)


def num(v):
    try:
        return float(str(v).replace(",", "").strip())
    except (TypeError, ValueError):
        return None


def parse_date(v, formats):
    if not v:
        return None
    for fmt in formats:
        try:
            return datetime.datetime.strptime(str(v).strip(), fmt).date()
        except ValueError:
            continue
    return None


def clean_counter(c):
    return {k: v for k, v in sorted(c.items()) if v}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--offline", action="store_true")
    ap.add_argument("--refresh", action="store_true", help="re-pull from CKAN")
    ap.add_argument("--localities", default=None)
    ap.add_argument("--out", default=os.path.join(HERE, "..", "data", "extra", "education_dira_air.json"))
    ap.add_argument("--cache-dir", default=None,
                    help="cache dir (default $MAPPING_EDUCATION_CACHE or "
                         "tools/.cache/education-dira-air)")
    args = ap.parse_args()
    global CACHE
    if args.cache_dir:
        CACHE = args.cache_dir
    pull_date = datetime.date.today().isoformat()

    data, pkgs = {}, {}
    for name, cfg in DATASETS.items():
        data[name], pkgs[name] = fetch_dataset(name, cfg, args.offline,
                                               args.refresh)
        print(name, len(data[name]), "rows; package modified",
              pkgs[name].get("metadata_modified"))
        if pkgs[name].get("license_id") not in (None, "", "notspecified"):
            raise SystemExit(
                f"GUARD: {name} licence is now "
                f"{pkgs[name].get('license_id')!r}, not blank/notspecified; "
                "refusing to build pending human review")

    geo = json.load(gzip.open(find_localities(args.localities), "rt"))
    places = []          # every locality feature, infra_env key convention
    cbs_props = {}       # bare CBS code -> properties
    for feat in geo["features"]:
        key = feat["properties"]["key"]
        lat, lon = feature_centroid(feat["geometry"])
        out_key = key[4:] if key.startswith("cbs-") else key
        places.append({"key": out_key, "lat": lat, "lon": lon,
                       "props": feat["properties"]})
        if key.startswith("cbs-"):
            cbs_props[out_key] = feat["properties"]
    if len(places) < 1500 or len(cbs_props) < 1200:
        raise SystemExit(f"GUARD: town list collapsed ({len(places)} places, "
                         f"{len(cbs_props)} CBS)")
    towns = {p["key"]: {} for p in places}
    print("places", len(places), "cbs towns", len(cbs_props))

    # ---------------- 1. Education ----------------
    edu_nat = {"by_stage": collections.Counter(),
               "by_framework_group": collections.Counter(),
               "by_supervision": collections.Counter(),
               "serving_level": collections.Counter()}
    edu_stats = collections.Counter()
    edu_unmatched = {}   # code -> [count, name_he]
    unmapped = {"stage": collections.Counter(),
                "framework": collections.Counter(),
                "supervision": collections.Counter()}
    per_town_edu = {}
    for r in data["mosdot_edu"]:
        edu_stats["source_rows"] += 1
        if (r.get("TEUR_STATUS") or "").strip() != "פעיל":
            edu_stats["inactive_excluded"] += 1
            continue
        edu_stats["active_rows"] += 1
        code = str(r.get("SEMEL_ISHUV_PNIM") or "").strip()
        if code not in cbs_props:
            edu_stats["unjoined_rows"] += 1
            e = edu_unmatched.setdefault(
                code, [0, (r.get("ISV_SHEM_ISHUV") or "").strip()])
            e[0] += 1
            continue
        edu_stats["joined_rows"] += 1
        t = per_town_edu.setdefault(code, {
            "total": 0, "by_stage": collections.Counter(),
            "serving_level": collections.Counter(),
            "by_framework_group": collections.Counter(),
            "by_supervision": collections.Counter(), "special": 0})
        t["total"] += 1
        stage_he = (r.get("TEUR_SHLAV_HINUH") or "").strip()
        if stage_he in STAGE_MAP:
            key, levels = STAGE_MAP[stage_he]
        else:
            key, levels = "unmapped_stage", []
            unmapped["stage"][stage_he] += 1
        t["by_stage"][key] += 1
        edu_nat["by_stage"][key] += 1
        for lv in levels:
            t["serving_level"][lv] += 1
            edu_nat["serving_level"][lv] += 1
        fw_he = (r.get("TEUR_TAT_SUG_MISGERET") or "").strip()
        grp = FRAMEWORK_MAP.get(fw_he)
        if grp is None:
            grp = "unmapped_framework"
            unmapped["framework"][fw_he] += 1
        t["by_framework_group"][grp] += 1
        edu_nat["by_framework_group"][grp] += 1
        sup_he = (r.get("TEUR_PIKOH1") or "").strip()
        sup = SUPERVISION_MAP.get(sup_he, "unknown")
        if sup_he and sup_he != "NULL" and sup_he not in SUPERVISION_MAP:
            unmapped["supervision"][sup_he] += 1
        t["by_supervision"][sup] += 1
        edu_nat["by_supervision"][sup] += 1
        if (r.get("TEUR_SUG_CHINUCH") or "").strip() == "מיוחד":
            t["special"] += 1
    if edu_stats["joined_rows"] < 25000 or len(per_town_edu) < 1000:
        raise SystemExit(f"GUARD: education join collapsed {dict(edu_stats)}")
    for kind, c in unmapped.items():
        if sum(c.values()) > 0.01 * max(edu_stats["joined_rows"], 1):
            raise SystemExit(f"GUARD: unmapped education {kind} >1%: {dict(c)}")
    per1000_towns = 0
    for code, t in per_town_edu.items():
        rec = {"institutions_total": t["total"],
               "serving_level": clean_counter(t["serving_level"]),
               "by_stage": clean_counter(t["by_stage"]),
               "by_framework_group": clean_counter(t["by_framework_group"]),
               "by_supervision": clean_counter(t["by_supervision"]),
               "special_education_institutions": t["special"]}
        pop = cbs_props[code].get("population")
        if pop and pop >= POP_FLOOR_PER_1000:
            rec["institutions_per_1000_residents"] = round(
                t["total"] / pop * 1000, 2)
            per1000_towns += 1
        towns[code]["education"] = rec
    print("education joined", edu_stats["joined_rows"], "rows /",
          len(per_town_edu), "towns; unjoined", edu_stats["unjoined_rows"],
          "; per-1000 towns", per1000_towns)

    # ---------------- 2. Dira BeHanacha ----------------
    dira_rows = collections.defaultdict(list)
    dira_unmatched = {}
    for r in data["dira_lotteries"]:
        code = str(r.get("LamasCode") or "").strip()
        if code in cbs_props:
            dira_rows[code].append(r)
        else:
            e = dira_unmatched.setdefault(
                code, [0, (r.get("LamasName") or "").strip()])
            e[0] += 1
    joined_dira = sum(len(v) for v in dira_rows.values())
    if joined_dira < 2000 or len(dira_rows) < 90:
        raise SystemExit(f"GUARD: dira join collapsed ({joined_dira} rows, "
                         f"{len(dira_rows)} towns)")
    today = datetime.date.today()
    dira_nat = {"by_status": collections.Counter(), "units": 0,
                "subscribers": 0, "prices": [], "latest_signup_end": None,
                "open_or_upcoming": 0}
    unmapped_status = collections.Counter()
    for code, rows in dira_rows.items():
        units = sum(int(num(r.get("LotteryHousingUnits")) or 0) for r in rows)
        local_units = sum(int(num(r.get("LotteryNativeHousingUnits")) or 0)
                          for r in rows)
        subs = sum(int(num(r.get("Subscribers")) or 0) for r in rows)
        prices = [p for p in (num(r.get("PriceForMeter")) for r in rows) if p]
        statuses = collections.Counter()
        types = collections.Counter()
        signup_ends, executions, open_upcoming = [], [], 0
        for r in rows:
            st_he = (r.get("LotteryStatusValue") or "").strip()
            st = DIRA_STATUS_MAP.get(st_he, "unmapped_status")
            if st == "unmapped_status":
                unmapped_status[st_he] += 1
            statuses[st] += 1
            dira_nat["by_status"][st] += 1
            types[DIRA_TYPE_MAP.get((r.get("LotteryType") or "").strip(),
                                    "unmapped_type")] += 1
            end = parse_date(r.get("LotteryEndSignupDate"), ["%d/%m/%Y"])
            if end:
                signup_ends.append(end)
                if end >= today:
                    open_upcoming += 1
            exe = parse_date(r.get("LotteryExecutionDate"),
                             ["%m/%d/%Y %I:%M:%S %p", "%m/%d/%Y %H:%M:%S",
                              "%d/%m/%Y"])
            if exe:
                executions.append(exe)
        dira_nat["units"] += units
        dira_nat["subscribers"] += subs
        dira_nat["prices"] += prices
        dira_nat["open_or_upcoming"] += open_upcoming
        if signup_ends:
            latest = max(signup_ends)
            if (dira_nat["latest_signup_end"] is None
                    or latest > dira_nat["latest_signup_end"]):
                dira_nat["latest_signup_end"] = latest
        towns[code]["dira_behanacha"] = {
            "lotteries_total": len(rows),
            "projects_total": len({r.get("ProjectId") for r in rows}),
            "housing_units_total": units,
            "units_for_local_residents_total": local_units,
            "subscribers_total": subs,
            "subscribers_per_unit": round(subs / units, 2) if units else None,
            "median_price_per_m2_nis": (int(statistics.median(prices))
                                        if prices else None),
            "by_status": clean_counter(statuses),
            "by_type": clean_counter(types),
            "open_or_upcoming_lotteries": open_upcoming,
            "latest_signup_end_date": (max(signup_ends).isoformat()
                                       if signup_ends else None),
            "latest_lottery_execution_date": (max(executions).isoformat()
                                              if executions else None),
        }
    if sum(unmapped_status.values()) > 0.01 * joined_dira:
        raise SystemExit(f"GUARD: unmapped dira status >1%: "
                         f"{dict(unmapped_status)}")
    print("dira joined", joined_dira, "lotteries /", len(dira_rows),
          "towns; latest signup end", dira_nat["latest_signup_end"],
          "; open/upcoming", dira_nat["open_or_upcoming"])

    # ---------------- 3. Air-quality stations (list only) ----------------
    stations, excluded = [], collections.Counter()
    for r in data["air_stations"]:
        stype_he = (r.get("סוג התחנה") or "").strip()
        if stype_he == "ניידת":
            excluded["mobile"] += 1
            continue
        if stype_he == "מטאורולוגית":
            excluded["meteorological_only"] += 1
            continue
        x, y = num(r.get("X")), num(r.get("Y"))
        if x is None or y is None:
            excluded["no_coordinates"] += 1
            continue
        lat, lon = itm_to_wgs84(x, y)
        if not (29.4 <= lat <= 33.4 and 34.2 <= lon <= 36.0):
            excluded["outside_israel_bbox"] += 1
            continue
        name_he = (r.get("שם התחנה החדש") or "").strip()
        year = num(str(r.get("שנת הקמה") or "")[:4])
        pt = {"name": name_he, "name_he": name_he,
              "lat": round(lat, 5), "lon": round(lon, 5),
              "detail": "air-quality monitoring station (list only, no index values)",
              "station_type": (r.get("Station type") or "").strip() or None,
              "station_type_he": stype_he or None,
              "area_type": (r.get("Area type") or "").strip() or None,
              "area_type_he": (r.get("סיווג אזור") or "").strip() or None,
              "town_he": (r.get("ישוב") or "").strip() or None,
              "region_he": (r.get("אזור") or "").strip() or None,
              "established_year": int(year) if year else None,
              "pollutants_measured": (r.get("מזהמי אוויר") or "").split() or None}
        stations.append({k: v for k, v in pt.items() if v is not None})
    if len(stations) < 140:
        raise SystemExit(f"GUARD: air stations collapsed to {len(stations)}")
    stations.sort(key=lambda p: p["name_he"])
    for p in places:
        dists = [(haversine_km(p["lat"], p["lon"], s["lat"], s["lon"]), s)
                 for s in stations]
        dists.sort(key=lambda d: d[0])
        km, s = dists[0]
        rec = {"nearest_station_name_he": s["name_he"],
               "nearest_station_distance_km": round(km, 1),
               "stations_within_10km": sum(1 for d, _ in dists if d <= 10)}
        if s.get("town_he"):
            rec["nearest_station_town_he"] = s["town_he"]
        if s.get("station_type"):
            rec["nearest_station_type"] = s["station_type"]
        towns[p["key"]]["air_quality"] = rec
    print("air stations", len(stations), "excluded", dict(excluded),
          "; nearest computed for", len(places), "places")

    # ---------------- meta / national / write ----------------
    def resource_modified(name):
        rid = DATASETS[name]["resource_id"]
        for r in pkgs[name].get("resources", []):
            if r.get("id") == rid:
                return (r.get("last_modified") or "")[:10] or None
        return None

    def source_meta(name, source, attribution_en, attribution_he, coverage,
                    join_key, caveats):
        cfg = DATASETS[name]
        return {
            "id": name, "source": source,
            "dataset_url": (f"https://data.gov.il/he/datasets/"
                            f"{cfg['org']}/{cfg['package']}"),
            "package_id": pkgs[name].get("id"),
            "resource_id": cfg["resource_id"],
            "api_url": (f"https://data.gov.il/api/3/action/datastore_search"
                        f"?resource_id={cfg['resource_id']}"),
            "licence": LICENCE, "licence_url": LICENCE_URL,
            "ckan_license_id": pkgs[name].get("license_id"),
            "attribution_en": attribution_en,
            "attribution_he": attribution_he,
            "pull_date": pull_date,
            "dataset_modified": resource_modified(name),
            "coverage": coverage, "join_key": join_key, "caveats": caveats,
        }

    doc = {
        "meta": {
            "built": pull_date,
            "slice": "education institutions + Dira BeHanacha lotteries + "
                     "air-quality station list (wave 2, licence-cleared)",
            "towns_keyed_by": "CBS locality code (bare) for cbs- places; "
                              "non-CBS places keep their full osm-* key "
                              "(infra_env convention). Education/Dira exist "
                              "only for CBS towns; air_quality for all places.",
            "town_count": len(towns),
            "distances": "straight-line km from locality outline centroid "
                         "(largest polygon), not road/travel time",
            "sources": [
                source_meta(
                    "mosdot_edu",
                    "Ministry of Education, Educational Institutions "
                    "(מוסדות חינוך) via data.gov.il",
                    "Source: Ministry of Education, \"Educational Institutions\" "
                    "dataset (מוסדות חינוך), via data.gov.il, updated "
                    f"{fmt_date_en(resource_modified('mosdot_edu'))}, "
                    "under the data.gov.il licence "
                    "(https://data.gov.il/he/terms-of-use). Counts are active "
                    "institutions per town, aggregated by Mapping Aliyah.",
                    "מקור: משרד החינוך, מאגר \"מוסדות חינוך\", באמצעות "
                    f"data.gov.il, עודכן {fmt_date_he(resource_modified('mosdot_edu'))}, "
                    "לפי רישיון השימוש של "
                    "data.gov.il. המספרים הם מוסדות פעילים לפי יישוב, "
                    "בעיבוד Mapping Aliyah.",
                    f"{edu_stats['joined_rows']} active institutions joined "
                    f"to {len(per_town_edu)} CBS towns of "
                    f"{edu_stats['source_rows']} source rows; "
                    f"{edu_stats['unjoined_rows']} rows in "
                    f"{len(edu_unmatched)} codes with no matching CBS town "
                    f"in localities.geojson (see join_report).",
                    "SEMEL_ISHUV_PNIM = CBS locality code, exact match, "
                    "active institutions only (TEUR_STATUS = פעיל)",
                    "Counts include daycares, kindergartens, schools, "
                    "yeshivot/ulpanot, boarding and support frameworks - "
                    "use by_framework_group / serving_level, not the total "
                    "alone, as 'schools'. serving_level counts a multi-stage "
                    "institution in every level it serves, so its values sum "
                    "to more than institutions_total. The source table has "
                    "no student-count field. institutions_per_1000_residents "
                    f"uses the geojson population (mostly CBS 2024) and is "
                    f"omitted where population is missing or < "
                    f"{POP_FLOOR_PER_1000} ({per1000_towns} towns have it); "
                    "regional institutions serve catchments beyond the town, "
                    "so it is not a provision/quality measure. Yearly "
                    "upstream cadence."),
                source_meta(
                    "dira_lotteries",
                    "Ministry of Construction and Housing, Dira BeHanacha "
                    "programme periodic data (נתונים תקופתיים – תכנית דירה "
                    "בהנחה) via data.gov.il",
                    "Source: Ministry of Construction and Housing, \"Dira "
                    "BeHanacha programme — periodic data\" (נתונים תקופתיים "
                    "– תכנית דירה בהנחה), via data.gov.il, updated "
                    f"{fmt_date_en(resource_modified('dira_lotteries'))}, "
                    "under the data.gov.il licence "
                    "(https://data.gov.il/he/terms-of-use). Aggregated by "
                    "town by Mapping Aliyah; registration is via the "
                    "ministry only.",
                    "מקור: משרד הבינוי והשיכון, \"נתונים תקופתיים – תכנית "
                    "דירה בהנחה\", באמצעות data.gov.il, עודכן "
                    f"{fmt_date_he(resource_modified('dira_lotteries'))}, "
                    "לפי רישיון השימוש של data.gov.il. עיבוד לפי יישוב: "
                    "Mapping Aliyah; ההרשמה באמצעות המשרד בלבד.",
                    f"{joined_dira} lotteries joined to {len(dira_rows)} "
                    f"CBS towns; {sum(v[0] for v in dira_unmatched.values())} "
                    f"row(s) unjoined (see join_report). Latest signup end "
                    f"in file: {dira_nat['latest_signup_end']}; "
                    f"open/upcoming at pull date: "
                    f"{dira_nat['open_or_upcoming']}.",
                    "LamasCode = CBS locality code, exact match",
                    "Historical/periodic record refreshed weekly upstream - "
                    "NOT live availability. open_or_upcoming_lotteries counts "
                    "lotteries whose signup end date is on/after the pull "
                    "date; by_status keeps the published status (results "
                    "published / registration renewed at developer / "
                    "registration closed). Continuation lotteries (by_type) "
                    "re-offer units from a parent lottery, so units summed "
                    "over all lotteries can double-count the same flats. "
                    "median_price_per_m2_nis is the median published "
                    "PriceForMeter across the town's lotteries (all years). "
                    "Registration/eligibility only via the ministry - "
                    "link out, never imply a flat can be obtained here."),
                source_meta(
                    "air_stations",
                    "Ministry of Environmental Protection, Air quality "
                    "monitoring stations (תחנות ניטור איכות אוויר) via "
                    "data.gov.il",
                    "Source: Ministry of Environmental Protection, \"Air "
                    "quality monitoring stations\" (תחנות ניטור איכות "
                    "אוויר), via data.gov.il, updated "
                    f"{fmt_date_en(resource_modified('air_stations'))}, "
                    "under the "
                    "data.gov.il licence (https://data.gov.il/he/terms-of-use). "
                    "Nearest-station distances calculated by Mapping Aliyah.",
                    "מקור: המשרד להגנת הסביבה, \"תחנות ניטור איכות אוויר\", "
                    "באמצעות data.gov.il, עודכן "
                    f"{fmt_date_he(resource_modified('air_stations'))}, "
                    "לפי רישיון "
                    "השימוש של data.gov.il. מרחק לתחנה הקרובה חושב "
                    "ב-Mapping Aliyah.",
                    f"{len(stations)} fixed stations with coordinates of "
                    f"{len(data['air_stations'])} source rows (excluded: "
                    f"{dict(excluded)}); nearest station computed for all "
                    f"{len(places)} places.",
                    "no town code in source; ITM (EPSG:2039) X/Y converted "
                    "to WGS84, nearest by haversine from town centroid",
                    "Station LIST only - no air-quality index values "
                    "(Envista values held pending licence confirmation; "
                    "link to air.sviva.gov.il). List vintage "
                    f"{fmt_date_en(resource_modified('air_stations'))}: "
                    "stations may have moved/closed/opened since. Mobile "
                    "and meteorological-only stations excluded. One fixed "
                    "station (Jerusalem- Malchei Yisrael) has no published "
                    "station type. Distance to a station says nothing "
                    "about air quality itself."),
            ],
            "field_definitions": {
                "education.institutions_total": "active institutions in town",
                "education.serving_level": "institutions serving each level "
                    "(kindergarten/elementary/middle/high/not_applicable); "
                    "multi-stage institutions counted in each level served",
                "education.by_stage": "exact TEUR_SHLAV_HINUH stage, English keys",
                "education.by_framework_group": "TEUR_TAT_SUG_MISGERET grouped "
                    "(see category_mappings)",
                "education.by_supervision": "TEUR_PIKOH1 stream: state / "
                    "state_religious / haredi / unknown",
                "education.special_education_institutions":
                    "TEUR_SUG_CHINUCH = מיוחד",
                "education.institutions_per_1000_residents":
                    f"total / geojson population * 1000, population >= "
                    f"{POP_FLOOR_PER_1000} only",
                "dira_behanacha.*": "see source caveats; units = "
                    "LotteryHousingUnits, local-resident units = "
                    "LotteryNativeHousingUnits, subscribers = Subscribers",
                "air_quality.nearest_station_distance_km":
                    "straight-line km, town centroid to station",
                "points.air_quality_stations": "fixed stations, WGS84",
            },
            "category_mappings": {
                "education_stage_he_to_key": {he: v[0] for he, v in
                                              STAGE_MAP.items()},
                "education_framework_group_to_he_values": FRAMEWORK_GROUPS,
                "education_supervision_he_to_key": SUPERVISION_MAP,
                "dira_status_he_to_key": DIRA_STATUS_MAP,
                "dira_type_he_to_key": DIRA_TYPE_MAP,
                "unmapped_values_seen": {k: dict(v) for k, v in
                                         unmapped.items() if v},
            },
            "join_report": {
                "education_unmatched_codes": [
                    {"code": c, "institutions": n, "name_he": name}
                    for c, (n, name) in sorted(edu_unmatched.items())],
                "dira_unmatched_codes": [
                    {"code": c, "lotteries": n, "name_he": name}
                    for c, (n, name) in sorted(dira_unmatched.items())],
                "air_excluded_rows": dict(excluded),
            },
            "stats": {
                "education": dict(edu_stats),
                "education_towns": len(per_town_edu),
                "education_per_1000_towns": per1000_towns,
                "dira_lotteries_joined": joined_dira,
                "dira_towns": len(dira_rows),
                "air_stations": len(stations),
                "places_with_air_quality": len(places),
            },
        },
        "towns": towns,
        "points": {"air_quality_stations": stations},
        "national": {
            "education": {
                "institutions_joined": edu_stats["joined_rows"],
                "institutions_source_rows": edu_stats["source_rows"],
                "towns": len(per_town_edu),
                "serving_level": clean_counter(edu_nat["serving_level"]),
                "by_stage": clean_counter(edu_nat["by_stage"]),
                "by_framework_group": clean_counter(
                    edu_nat["by_framework_group"]),
                "by_supervision": clean_counter(edu_nat["by_supervision"]),
            },
            "dira_behanacha": {
                "lotteries_joined": joined_dira,
                "towns": len(dira_rows),
                "housing_units_total": dira_nat["units"],
                "subscribers_total": dira_nat["subscribers"],
                "subscribers_per_unit": (round(
                    dira_nat["subscribers"] / dira_nat["units"], 2)
                    if dira_nat["units"] else None),
                "median_price_per_m2_nis": int(statistics.median(
                    dira_nat["prices"])) if dira_nat["prices"] else None,
                "by_status": clean_counter(dira_nat["by_status"]),
                "open_or_upcoming_lotteries": dira_nat["open_or_upcoming"],
                "latest_signup_end_date": (dira_nat["latest_signup_end"]
                                           .isoformat()
                                           if dira_nat["latest_signup_end"]
                                           else None),
            },
            "air_quality_stations": {
                "fixed_stations": len(stations),
                "by_station_type": clean_counter(collections.Counter(
                    s.get("station_type", "unknown") for s in stations)),
            },
        },
    }

    blob = json.dumps(doc, ensure_ascii=False, separators=(",", ":"))
    if len(blob.encode("utf-8")) > MAX_BYTES:
        raise SystemExit(f"GUARD: output {len(blob.encode('utf-8'))} bytes "
                         f"> {MAX_BYTES}")
    atomic_write(args.out, blob)
    print(f"wrote {args.out} {len(blob.encode('utf-8'))} bytes, "
          f"towns={len(towns)}, points={len(stations)}")


if __name__ == "__main__":
    main()
