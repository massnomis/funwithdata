#!/usr/bin/env python3
"""Build planning.json: iplan XPLAN online plans aggregated per town.

Source: Planning Administration (מינהל התכנון) XPLAN map service,
layer 1 "קוים כחולים-תכניות מקוונות" (blue lines - online plans):
  https://ags.iplan.gov.il/arcgisiplan/rest/services/PlanningPublic/Xplan/MapServer/1
Catalogued on data.gov.il as dataset `xplan_services`
(6a2f8a51-ee1a-444c-903f-c5c5bbefae3a), licence CC BY
(license_id "cc-by", verified via CKAN package_show 2026-12-28).
Credit: Planning Administration / data.gov.il.

Reachability: the service answers from an Israeli IP (verified from
Samuel's PC 2026-12-28) but returns an empty reply to the cloud VM.
Run this builder on the PC / in ziondata-core, not in cloud CI.
It is polite: statistics queries only (no geometry, no full feature
pull), 2s between requests, every page cached, resume-safe.

Coverage limits (must be shown wherever these numbers are shown):
- XPLAN shows detailed plans filed online, from 2011 onward, that
  passed the entry-threshold stage; districts joined at different
  dates, so absence is not proof that nothing is planned.
- A plan is not a building approval and not a promise anything
  will be built. Housing-unit figures are the net change in units
  written in the plan (quantity_delta_120), not homes under
  construction.
- `plan_county_name` (שם יישוב) is empty for ~15% of plans; those
  are excluded from town totals and counted in meta. A separate
  jurisdiction-name fallback (jurstiction_area_name, the authority)
  is reported per town but never merged into the town total.

Join: XPLAN has no CBS locality code. Towns are matched by Hebrew
name only: exact match to localities.geojson `name_he`, then a
deterministic normalisation (hyphen spacing, quote variants,
whitespace), then the explicit ALIASES table below (spelling
variants reviewed by a human). Ambiguous or unmatched names are
reported in meta, never guessed.

Usage: python build_planning.py [--offline] [--designations]
       [--out PATH] [--cache-dir DIR]
Cache dir: --cache-dir, else $MAPPING_PLANNING_CACHE, else tools/.cache/planning.
Unless --offline, the CKAN licence for xplan_services is re-checked
(must stay cc-by) before anything is fetched or written. Output and
cache writes are atomic (tmp + os.replace).
Refuses to write if totals/coverage drift outside guards.
"""
from __future__ import annotations

import argparse
import gzip
import http.cookiejar
import json
import os
import re
import sys
import time
import urllib.parse
import urllib.request
from collections import defaultdict
from datetime import date, datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
CACHE = HERE / ".cache" / "planning"
OUT = HERE.parent / "data" / "extra" / "planning.json"
CKAN_PACKAGE = "https://data.gov.il/api/3/action/package_show?id=xplan_services"


def atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f".tmp{os.getpid()}")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def check_licence() -> str:
    """Re-check the CKAN licence each online run; refuse if it drifted."""
    req = urllib.request.Request(CKAN_PACKAGE, headers={"User-Agent": UA})
    with urllib.request.urlopen(req, timeout=30) as r:
        licence = json.load(r)["result"].get("license_id")
    if licence != "cc-by":
        raise SystemExit(
            f"guard: xplan_services licence is now {licence!r}, not "
            "'cc-by'; refusing to build pending human review")
    return licence
LOCALITIES = HERE.parent / "data" / "localities.geojson.gz"

BASE = ("https://ags.iplan.gov.il/arcgisiplan/rest/services/"
        "PlanningPublic/Xplan/MapServer/1/query")
WARMUP = "https://ags.iplan.gov.il/services/"
UA = ("Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 "
      "(KHTML, like Gecko) Chrome/120.0 Safari/537.36 "
      "ziondata-mapping-aliyah-planning/1.0")
PAGE = 1000
SLEEP_S = 2.0

# internet_short_status (שלב תכנוני) -> visitor-facing group.
# Hebrew is authoritative; unknown new values fail the build so a
# human re-groups them instead of silently mislabelling.
STATUS_GROUPS = {
    "approved": ["פרסום אישור", "התכנית אושרה", "אושרה הקלה"],
    "in_process": [
        "קיום תנאי סף", "פרסום הפקדה", "בתהליך הפקדה", "החלטה בדיון",
        "בתהליך אישור", "פרסום הכנה", "פרסום הבקשה", "הועברה לו. מקומית",
        "בתהליך פרסום", "קבלת תכנית", "תסקיר סביבתי", "טרום הפקדה",
        "רישום התנגדויות  לפי 106ב'", "העברה להערות והשגות",
        "פרסום תיקון לפי 106 ב", "תיקון תכנית", "טיפול בבקשה",
        "הערות והשגות הציבור", "התכנית פורסמה", "פרסום תנאים",
    ],
    # סיום טיפול (treatment ended) is ambiguous for older plans, so
    # it is grouped with ended/rejected, never with approved.
    "ended_or_rejected": [
        "סיום טיפול", "דחיית תכנית", "התכנית נדחתה", "ביטול פרסום",
        "לא מולאו תנאים",
    ],
}
STATUS_TO_GROUP = {s: g for g, ss in STATUS_GROUPS.items() for s in ss}

# Reviewed spelling variants: XPLAN plan_county_name -> CBS name_he.
# Only add a row after eyeballing the unmatched list; never fuzzy.
ALIASES: dict[str, str] = {
    # Reviewed 2026-12-28 against CBS name_he in localities.geojson:
    # XPLAN spelling (left) -> CBS spelling (right). Same town.
    "פתח תקוה": "פתח תקווה", "גני תקוה": "גני תקווה",
    "הרצליה": "הרצלייה", "נהריה": "נהרייה", "דבוריה": "דבורייה",
    "ערערה בנגב": "ערערה-בנגב", "שגב שלום": "שגב-שלום",
    "באקה אל גרבייה": "באקה אל-גרביה",
    "מג'ד אל כרום": "מג'ד אל-כרום",
    "שבלי אום אל גנם": "שבלי - אום אל-גנם",
    "דיר חנא": "דייר חנא", "דיר אל-אסד": "דייר אל-אסד",
    "תמרה": "טמרה", "כסייפה": "כסיפה",
    "יהוד": "יהוד-מונוסון", "צורן קדימה": "קדימה-צורן",
    "שהם": "שוהם", "מג'אר": "מגאר", "עין מאה'ל": "עין מאהל",
    "בועיינה-נוג'יידאת": "בועיינה-נוג'ידאת",
    "בוקעאתה": "בוקעאתא",
    "קרית אתא": "קריית אתא", "קרית מוצקין": "קריית מוצקין",
    "קרית גת": "קריית גת", "קרית ביאליק": "קריית ביאליק",
    "קרית ים": "קריית ים", "קרית אונו": "קריית אונו",
    "קרית שמונה": "קריית שמונה", "קרית טבעון": "קריית טבעון",
    "קרית מלאכי": "קריית מלאכי", "קרית יערים": "קריית יערים",
    "קרית עקרון": "קריית עקרון",
}


def normalise(name: str) -> str:
    s = (name or "").strip()
    s = s.replace("״", '"').replace("׳", "'").replace("’", "'")
    s = re.sub(r"\s*-\s*", "-", s)
    s = re.sub(r"\s+", " ", s)
    return s


class Fetcher:
    def __init__(self, offline: bool, cache_dir: Path = CACHE):
        self.cache_dir = cache_dir
        self.offline = offline
        self.cj = http.cookiejar.CookieJar()
        self.opener = urllib.request.build_opener(
            urllib.request.HTTPCookieProcessor(self.cj))
        self.warmed = False
        self.cache_dir.mkdir(parents=True, exist_ok=True)

    def _warmup(self):
        if self.warmed or self.offline:
            return
        req = urllib.request.Request(WARMUP, headers={"User-Agent": UA})
        with self.opener.open(req, timeout=30) as r:
            r.read()
        self.warmed = True
        time.sleep(SLEEP_S)

    def query(self, cache_key: str, params: dict) -> dict:
        path = self.cache_dir / f"{cache_key}.json"
        if path.exists():
            return json.loads(path.read_text(encoding="utf-8"))
        if self.offline:
            raise SystemExit(f"offline and no cache for {cache_key}")
        self._warmup()
        print(f"  fetch {cache_key}", flush=True)
        data = urllib.parse.urlencode(params).encode()
        last_err = None
        for attempt, backoff in enumerate([0, 20, 60]):
            if backoff:
                print(f"  retry {cache_key} after {backoff}s ({last_err})",
                      flush=True)
                time.sleep(backoff)
            try:
                req = urllib.request.Request(
                    BASE, data=data, headers={"User-Agent": UA})
                with self.opener.open(req, timeout=60) as r:
                    body = r.read()
                d = json.loads(body)  # WAF block pages are not JSON
                if "error" in d:
                    raise RuntimeError(f"ArcGIS error: {d['error']}")
                atomic_write_text(path, json.dumps(d, ensure_ascii=False))
                time.sleep(SLEEP_S)
                return d
            except Exception as e:  # noqa: BLE001 - retry then fail closed
                last_err = e
        raise SystemExit(f"fetch failed for {cache_key}: {last_err}. "
                         "Cache kept; rerun to resume (PC/Israeli IP only).")


STATS = [
    {"statisticType": "count", "onStatisticField": "objectid",
     "outStatisticFieldName": "n"},
    {"statisticType": "sum", "onStatisticField": "quantity_delta_120",
     "outStatisticFieldName": "units_delta"},
    {"statisticType": "sum",
     "onStatisticField": "pq_authorised_quantity_120",
     "outStatisticFieldName": "units_authorised"},
    {"statisticType": "max", "onStatisticField": "last_update_date",
     "outStatisticFieldName": "max_update"},
    {"statisticType": "max", "onStatisticField": "date_saf",
     "outStatisticFieldName": "max_saf"},
    {"statisticType": "max", "onStatisticField": "pl_date_8",
     "outStatisticFieldName": "max_gazette"},
]


def fetch_grouped(fx: Fetcher, key: str, where: str,
                  group_fields: str) -> list[dict]:
    """One statistics query; the service ignores resultOffset for
    statistics (verified 2026-12-28: offset 0 and 1000 returned
    byte-identical pages), so callers partition by WHERE clause and
    every partition must fit under the 1000-row cap."""
    d = fx.query(key, {
        "where": where,
        "groupByFieldsForStatistics": group_fields,
        "outStatistics": json.dumps(STATS),
        "orderByFields": group_fields,
        "resultRecordCount": str(PAGE),
        "returnGeometry": "false",
        "f": "json",
    })
    page = [f["attributes"] for f in d.get("features", [])]
    print(f"  {key}: {len(page)} rows", flush=True)
    if d.get("exceededTransferLimit"):
        raise SystemExit(f"{key}: partition exceeds {PAGE} rows; "
                         "split it further before building")
    return page


# Hebrew initial-letter buckets keep each county x status partition
# under the 1000-row statistics cap (~5.5k group rows nationally).
LETTER_BUCKETS = ["אב", "גד", "הו", "זח", "טי", "כל",
                  "מנ", "סע", "פצ", "קר", "שת"]


def fetch_county_status(fx: Fetcher) -> list[dict]:
    rows = []
    for bucket in LETTER_BUCKETS:
        where = " OR ".join(
            f"plan_county_name LIKE '{ch}%'" for ch in bucket)
        rows += fetch_grouped(fx, f"county-status-{bucket}", where,
                              "plan_county_name,internet_short_status")
    return rows


def fetch_jurisdiction_status(fx: Fetcher) -> list[dict]:
    rows = []
    for group, statuses in STATUS_GROUPS.items():
        in_list = ",".join(
            "'" + s.replace("'", "''") + "'" for s in statuses)
        rows += fetch_grouped(
            fx, f"jurisdiction-{group}",
            f"plan_county_name IS NULL AND "
            f"internet_short_status IN ({in_list})",
            "jurstiction_area_name,internet_short_status")
    known = ",".join(
        "'" + st.replace("'", "''") + "'"
        for ss in STATUS_GROUPS.values() for st in ss)
    rows += fetch_grouped(
        fx, "jurisdiction-unknown2",
        "plan_county_name IS NULL AND (internet_short_status IS NULL "
        f"OR internet_short_status NOT IN ({known}))",
        "jurstiction_area_name,internet_short_status")
    return rows


DISTRICTS = ["צפון", "מרכז", "דרום", "ירושלים", "חיפה", "תל-אביב", "מטה"]


def fetch_residential(fx: Fetcher) -> list[dict]:
    rows = []
    for district in DISTRICTS:
        rows += fetch_grouped(
            fx, f"residential-{district}",
            f"pl_landuse_string LIKE '%מגורים%' AND "
            f"district_name='{district}' AND "
            f"plan_county_name IS NOT NULL",
            "plan_county_name")
    rows += fetch_grouped(
        fx, "residential-nodistrict",
        "pl_landuse_string LIKE '%מגורים%' AND district_name IS NULL "
        "AND plan_county_name IS NOT NULL",
        "plan_county_name")
    return rows


def ms_to_date(v):
    if not v:
        return None
    return datetime.fromtimestamp(v / 1000, tz=timezone.utc).date().isoformat()


def load_towns() -> dict[str, dict]:
    """normalised Hebrew name -> {code, name_he}; ambiguous dropped."""
    towns_json = HERE / "towns_he.json"
    if towns_json.exists():  # slice/PC run: [{key, name_he}, ...]
        props = json.loads(towns_json.read_text(encoding="utf-8"))
    else:
        with gzip.open(LOCALITIES, "rt", encoding="utf-8") as fh:
            geo = json.load(fh)
        props = [f["properties"] for f in geo["features"]]
    by_norm: dict[str, dict] = {}
    ambiguous = set()
    for p in props:
        key = p.get("key", "")
        if not key.startswith("cbs-") or not p.get("name_he"):
            continue
        norm = normalise(p["name_he"])
        entry = {"code": key[4:], "name_he": p["name_he"]}
        if norm in by_norm and by_norm[norm]["code"] != entry["code"]:
            ambiguous.add(norm)
        else:
            by_norm[norm] = entry
    for norm in ambiguous:
        by_norm.pop(norm, None)
    print(f"towns: {len(by_norm)} joinable Hebrew names, "
          f"{len(ambiguous)} ambiguous dropped", flush=True)
    return by_norm


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--offline", action="store_true")
    ap.add_argument("--designations", action="store_true",
                    help="also count plans whose designation list "
                         "includes מגורים (residential)")
    ap.add_argument("--out", default=str(OUT),
                    help="output path (default data/extra/planning.json)")
    ap.add_argument("--cache-dir",
                    default=os.environ.get("MAPPING_PLANNING_CACHE"),
                    help="cache dir (default $MAPPING_PLANNING_CACHE or "
                         "tools/.cache/planning)")
    args = ap.parse_args()
    if args.offline:
        print("offline: CKAN licence not re-checked", flush=True)
    else:
        print(f"CKAN licence re-check: {check_licence()}", flush=True)
    fx = Fetcher(args.offline,
                 Path(args.cache_dir) if args.cache_dir else CACHE)
    towns_by_name = load_towns()

    total = fx.query("count-all", {
        "where": "1=1", "returnCountOnly": "true", "f": "json"})["count"]
    print(f"total blue-line features: {total}", flush=True)
    if not 20000 <= total <= 80000:
        raise SystemExit(f"guard: total {total} outside 20k-80k")

    null_county_total = fx.query("count-null-county", {
        "where": "plan_county_name IS NULL",
        "returnCountOnly": "true", "f": "json"})["count"]
    rows = fetch_county_status(fx)
    summed = sum(r["n"] for r in rows)
    if summed + null_county_total != total:
        raise SystemExit(
            f"guard: named {summed} + null-county {null_county_total} "
            f"!= total {total} (a locality name may start with a "
            "character outside the letter buckets)")

    fallback_rows = fetch_jurisdiction_status(fx)
    fb_summed = sum(r["n"] for r in fallback_rows)
    if fb_summed != null_county_total:
        raise SystemExit(f"guard: jurisdiction rows {fb_summed} != "
                         f"null-county {null_county_total}")

    residential: dict[str, int] = defaultdict(int)
    if args.designations:
        for r in fetch_residential(fx):
            if r["plan_county_name"]:
                residential[r["plan_county_name"]] += r["n"]

    unknown_statuses = sorted({
        r["internet_short_status"] for r in rows + fallback_rows
        if r["internet_short_status"]
        and r["internet_short_status"] not in STATUS_TO_GROUP})
    if unknown_statuses:
        raise SystemExit(f"new status values need grouping: "
                         f"{unknown_statuses}")

    towns: dict[str, dict] = {}
    unmatched: dict[str, int] = defaultdict(int)
    null_county = null_county_total
    matched_plans = named_plans = 0
    max_update = None

    def town_entry(code: str) -> dict:
        return towns.setdefault(code, {
            "plans_total": 0,
            "by_status_he": {},
            "status_groups": {"approved": 0, "in_process": 0,
                              "ended_or_rejected": 0, "unknown": 0},
            "housing_units_delta_total": 0,
            "housing_units_delta_approved": 0,
            "housing_units_delta_in_process": 0,
            "authorised_units_total": 0,
            "latest_update": None,
            "latest_threshold_date": None,
            "latest_gazette_date": None,
            "jurisdiction_fallback_plans": 0,
            "residential_designation_plans": 0,
        })

    def resolve(name):
        if not name:
            return None
        name = ALIASES.get(name, name)
        hit = towns_by_name.get(normalise(name))
        return hit["code"] if hit else None

    for r in rows:
        max_update = max(max_update or 0, r["max_update"] or 0)
        if not r["plan_county_name"]:
            null_county += r["n"]
            continue
        named_plans += r["n"]
        code = resolve(r["plan_county_name"])
        if code is None:
            unmatched[r["plan_county_name"]] += r["n"]
            continue
        matched_plans += r["n"]
        t = town_entry(code)
        status = r["internet_short_status"]
        group = STATUS_TO_GROUP.get(status, "unknown")
        t["plans_total"] += r["n"]
        if status:
            t["by_status_he"][status] = \
                t["by_status_he"].get(status, 0) + r["n"]
        t["status_groups"][group] += r["n"]
        delta = int(round(r["units_delta"] or 0))
        t["housing_units_delta_total"] += delta
        if group in ("approved", "in_process"):
            t[f"housing_units_delta_{group}"] += delta
        t["authorised_units_total"] += int(round(r["units_authorised"] or 0))
        for field, src in [("latest_update", "max_update"),
                           ("latest_threshold_date", "max_saf"),
                           ("latest_gazette_date", "max_gazette")]:
            d = ms_to_date(r[src])
            if d and (t[field] is None or d > t[field]):
                t[field] = d

    fallback_matched = 0
    for r in fallback_rows:
        code = resolve(r["jurstiction_area_name"])
        if code is not None:
            town_entry(code)["jurisdiction_fallback_plans"] += r["n"]
            fallback_matched += r["n"]

    for name, n in residential.items():
        code = resolve(name)
        if code is not None:
            town_entry(code)["residential_designation_plans"] += n

    # Drop towns that only have fallback rows (no county-named plans)
    # from the headline set? Keep them: fallback is labelled separately
    # and plans_total stays 0, which the UI must not render as "no plans".
    null_share = null_county / total
    match_share = matched_plans / named_plans if named_plans else 0
    print(f"null county {null_county} ({null_share:.1%}), "
          f"matched {matched_plans}/{named_plans} named ({match_share:.1%}), "
          f"towns {len(towns)}, fallback matched {fallback_matched}")
    if not 0.03 <= null_share <= 0.30:
        raise SystemExit(f"guard: null-county share {null_share:.1%}")
    if match_share < 0.70 or len(towns) < 500:
        raise SystemExit("guard: join coverage collapsed")

    out = {
        "meta": {
            "title": "Online planning applications (XPLAN) by town",
            "generated": date.today().isoformat(),
            "source": {
                "publisher": "Planning Administration (מינהל התכנון)",
                "dataset": "xplan_services",
                "dataset_url": "https://data.gov.il/he/datasets/iplan/xplan_services",
                "service_url": BASE.rsplit("/query", 1)[0],
                "layer": "1 קוים כחולים-תכניות מקוונות",
                "licence_id": "cc-by",
                "licence_note": "CC BY — credit the Planning "
                                "Administration / data.gov.il.",
                "fetched_via": "ArcGIS REST statistics queries from an "
                               "Israeli IP (service refuses cloud IPs)",
            },
            "coverage": {
                "plans_total": total,
                "plans_with_locality_name": named_plans,
                "plans_without_locality_name": null_county,
                "plans_matched_to_town": matched_plans,
                "towns_with_plans": sum(
                    1 for t in towns.values() if t["plans_total"]),
                "latest_plan_update_in_source": ms_to_date(max_update),
                "limits": [
                    "Detailed plans filed online from 2011 that passed "
                    "the entry-threshold stage; districts joined at "
                    "different dates. Absence is not proof nothing "
                    "is planned.",
                    "A plan is not a building approval and not a "
                    "promise anything will be built.",
                    "Housing units are the net change written in the "
                    "plan, not homes under construction. Summing "
                    "across plans can double-count amended or "
                    "replaced plans; it is not a pipeline total.",
                    "Plans with no locality name (~15%) are excluded "
                    "from town totals; jurisdiction_fallback_plans "
                    "counts some of them by authority name and must "
                    "be labelled separately, never added in.",
                ],
            },
            "join": "Hebrew locality name (plan_county_name) exact/"
                    "normalised match to CBS name_he; no code in "
                    "source; unmatched names listed, never guessed.",
            "unmatched_locality_names_top": sorted(
                unmatched.items(), key=lambda kv: -kv[1])[:50],
            "status_groups_he": STATUS_GROUPS,
        },
        "towns": dict(sorted(towns.items(), key=lambda kv: int(kv[0]))),
    }
    out_path = Path(args.out)
    atomic_write_text(out_path, json.dumps(
        out, ensure_ascii=False, separators=(",", ":")))
    print(f"wrote {out_path} ({out_path.stat().st_size} bytes)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
