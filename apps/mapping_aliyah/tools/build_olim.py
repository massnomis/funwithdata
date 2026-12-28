#!/usr/bin/env python3
"""Build olim.json + match_table.json for Mapping Aliyah wave 3 slice B.

New-olim FLOW (arrivals by absorption locality), card/compare only.
Never colour or rank the map by aliyah/origin (standing site policy).

Sources (all Ministry of Aliyah & Integration / CBS via data.gov.il,
licence_id "other-open" = the data.gov.il terms, attribution required,
https://data.gov.il/he/terms-of-use):
  1. new-olim-by-years: person-level rows 2015-2025 (one resource per year).
     Fields used: year_aliya, yeshuv_klita (absorption locality, Hebrew name
     ONLY, no CBS code), erez_moza (country of origin), subcont.
     Rows are aggregated in memory as they stream in; person-level rows are
     never written to disk or output. Only aggregate counters are cached.
  2. new-olim-by-cities: Ministry aggregate by receiving locality WITH
     yeshuv_code (CBS locality code), 2014-2023 (322 towns, all >=10 olim)
     and 2009-2018 (910 towns). Code join; also the Ministry's own
     name->code alias table for matching source 1, and a cross-check.
  3. new-olim-by-month 1989-2023: national monthly totals (cross-check).
  4. CBS localities file 2023 (package localities-in-israel): the reference
     name<->CBS-code list for the match table.

Match table (no guessed joins), in tier order:
  T1 raw exact Hebrew name in CBS 2023 list, unique code.
  T2 normalized exact name in CBS 2023 list, unique code. Normalization is
     orthographic only: whitespace, dash/geresh/quote/parenthesis variants.
  T3 Ministry alias: the name appears in new-olim-by-cities (either period)
     with a yeshuv_code, unique, and does not conflict with a CBS mapping.
  T4 official alias: name+code pair in Central Elections Committee
     votes-knesset locality rows (2013-2022) or the Population Authority
     locality list, unique code.
  T5 defective-spelling (כתיב חסר) variant: the CBS normalized name is the
     source normalized name with only י/ו matres inserted, unique code,
     and the name is multi-token or >=6 characters. (Insertion-only:
     קדימה does NOT match קדמה, where the source is the fuller spelling.)
     Every T5 match is listed in match_table.json for eyeball audit.
  No curated merged-name alias tier: pre-merger/short names with no
  official name->code pair (e.g. יהוד, קדימה, צורן) stay unmatched and
  are counted as such, never assigned to the merged town by hand.
  Ambiguous (name maps to >1 code at the tier reached, or alias conflicts
  with CBS) and unmatched names are EXCLUDED and counted, never guessed.
  Blank absorption locality is counted separately.

Suppression: every published town cell is >=5 or suppressed. Primary
suppression of 1-4 counts, plus complementary suppression so a suppressed
cell cannot be recovered exactly by subtracting published cells from a
published total (year series vs period totals; origin groups vs total,
where small groups fold into an "other" residual that is itself >=5 or 0).
Towns with <5 arrivals over 2015-2025 are omitted entirely and counted.
Origin breakdown is published for one period only (2015-2025) so that
period subtraction cannot derive a small cell. The Ministry 2014-2023
table block is republished with the same <5 origin-cell suppression;
its town totals are >=10 in the source. Absence from that block means
"not in the Ministry table", never zero.

This is FLOW (olim recorded at absorption locality on arrival), not stock
(olim resident today; that is the Census 2022 card fields already live),
and absorption locality is not necessarily later residence.

Stdlib only. CKAN datastore paging 10k/page, polite sleep, retries.
Aggregate cache in tools/.cache/olim (--cache-dir / $MAPPING_OLIM_CACHE);
--offline rebuilds from cache, --refresh re-pulls. Outputs default to
data/extra/olim.json + data/extra/olim_match_table.json, written atomically.
Shape guards refuse to write on source collapse, licence change,
implausible join rate, or output >1.5MB.
"""
import argparse
import collections
import datetime
import gzip
import json
import os
import re
import sys
import time
import urllib.parse
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
CACHE = os.environ.get("MAPPING_OLIM_CACHE") or os.path.join(
    HERE, ".cache", "olim")
def atomic_write(path, text):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    tmp = f"{path}.tmp{os.getpid()}"
    with open(tmp, "w", encoding="utf-8") as f:
        f.write(text)
    os.replace(tmp, path)
UA = {"User-Agent": "ziondata-mapping-aliyah-olim/1.0 (open-data build; contact via ziondata.link)"}
CKAN = "https://data.gov.il/api/3/action/"
LICENCE = ("other-open: data.gov.il terms - copy, distribute, derivatives and "
           "commercial use allowed, attribution required, no misleading use, "
           "no use harming privacy")
LICENCE_URL = "https://data.gov.il/he/terms-of-use"
MAX_BYTES = 1_500_000
SUPPRESS_BELOW = 5
YEARS = list(range(2015, 2026))
RECENT = list(range(2022, 2026))

# package name -> expected licence; resource ids verified 2026-12-28
PACKAGES = {
    "new-olim-by-years": "other-open",
    "new-olim-by-cities": "other-open",
    "new-olim-by-month": "other-open",
    "votes-knesset": "other-open",
    "citiesandsettelments": "other-open",
    "localities-in-israel": "other-open",
}
CEC_RESOURCES = [  # votes-knesset locality rows, Knessets 19-25
    "c20cdcef-4d42-4241-a41b-6ca7ae51002d", "929b50c6-f455-4be2-b438-ec6af01421f2",
    "1a1c7b2b-e819-4ba9-b159-d68e3566c58b", "bd22cd14-138c-4917-931a-ef628c2a5a30",
    "3dc36e20-25d6-4496-ba6a-71d9bc917349", "9921a347-8466-4ef4-81f9-22523c5c4632",
    "b392b8ee-ba45-4ea0-bfed-f03a1a36e99c",
]
POPAUTH_LOCALITIES = "5c78e9fa-c2e2-4771-93ff-7f400a12f7ba"  # citiesandsettelments, current
MICRO_RESOURCES = {  # year -> resource_id (new-olim-by-years)
    2015: "c2c5ca35-3360-4971-9cc1-4b63f6210616",
    2016: "ff002fa2-f3fa-4c28-b879-a329c5e3f86f",
    2017: "5d5e4160-3c1f-4d5b-9ff1-c1b53d475352",
    2018: "a274911e-1b00-42f8-87b6-24f15111343b",
    2019: "8f19a856-d2cb-4016-9545-74b7fb4897b7",
    2020: "98d4a6c2-fad1-4f74-8310-960fd64c41fa",
    2021: "48af68fb-271d-4fa4-b44c-5df2788270ba",
    2022: "f64f0d5c-8c4f-4fa2-ae35-63613ab4d404",
    2023: "f7ec5de0-e7e7-4427-a6ab-56f16f3a6083",
    2024: "a6482cb1-6464-4200-89a9-f65d9a6a4c60",
    2025: "4db16035-7e85-42c0-8cd6-f4db0f3e96ac",
}
BY_CITIES_2014_2023 = "d735ad06-8bde-41aa-8350-a15a36bac18f"
BY_CITIES_2009_2018 = "98f17aed-8f6a-49a0-94e6-0338cdf99365"
BY_MONTH = "99a3db09-aa88-4af1-81d2-ecf3c791002a"
CBS_LOCALITIES_2023 = "d47a54ff-87f0-44b3-b33a-f284c0c38e5a"  # localities-in-israel

# Ministry subcontinent values -> English keys (national context only)
SUBCONT_EN = {
    "מזרח אירופה": "eastern_europe",
    "מערב אירופה": "western_europe",
    "צפון אמריקה": "north_america",
    "דרום אמריקה": "south_america",
    "שאר אפריקה": "rest_of_africa",
    "ארצות ערב אפריקה": "arab_countries_africa",
    "ארצות ערב אסיה": "arab_countries_asia",
    "שאר אסיה": "rest_of_asia",
    "אוקיאניה": "oceania",
    "אחרות": "other",
}
# Origin countries published per town if nationally large (see threshold);
# Hebrew source value -> English key. Guard fails if a large country is
# missing here, so a future vintage cannot silently mislabel.
COUNTRY_EN = {
    "רוסיה": "russia", "אוקראינה": "ukraine", "צרפת": "france",
    'ארה"ב': "usa", "בלארוס": "belarus", "אתיופיה": "ethiopia",
    "בריטניה": "uk", "ארגנטינה": "argentina", "קנדה": "canada",
    "גאורגיה": "georgia", 'דרא"פ': "south_africa", "ברזיל": "brazil",
    "גרמניה": "germany", "הודו": "india", "אוזבקיסטאן": "uzbekistan",
    "קזחסטאן": "kazakhstan", "אוסטרליה": "australia",
    "מכסיקו": "mexico", "לטביה": "latvia", "מולדביה": "moldova",
}
COUNTRY_NATIONAL_MIN = 2500  # 2015-2025 arrivals to get its own town column


def fetch_json(url, tries=3):
    last = None
    for i in range(tries):
        try:
            req = urllib.request.Request(url, headers=UA)
            with urllib.request.urlopen(req, timeout=90) as r:
                return json.load(r)
        except Exception as e:  # noqa: BLE001 - retry then raise
            last = e
            time.sleep(2 * (i + 1))
    raise RuntimeError(f"fetch failed {url}: {last}")


def datastore_all(resource_id, fields=None):
    """Page a whole datastore resource (aggregate-size resources only)."""
    out, offset = [], 0
    while True:
        params = {"resource_id": resource_id, "limit": 10000, "offset": offset}
        if fields:
            params["fields"] = ",".join(fields)
        url = CKAN + "datastore_search?" + urllib.parse.urlencode(params)
        res = fetch_json(url)["result"]
        out.extend(res["records"])
        offset += len(res["records"])
        if offset >= res["total"] or not res["records"]:
            return out, res["total"]
        time.sleep(0.3)


TOKEN_VARIANTS = {"עלית": "עילית", "נוה": "נווה", "קרית": "קריית"}


def norm(name):
    """Orthographic normalization only: punctuation/quote/dash variants,
    doubled mater collapse (תקווה=תקוה, גבעתיים=גבעתים), and three token
    spelling variants (עלית/עילית, נוה/נווה, קרית/קריית). Applied to both
    sides; ambiguity after normalization is excluded, never guessed."""
    s = (name or "").strip()
    s = s.replace("־", "-").replace("–", "-").replace("—", "-")
    s = s.replace("׳", "").replace("״", "").replace("`", "")
    s = s.replace('"', "").replace("'", "")
    s = re.sub(r"[()\[\],.]", " ", s)
    s = s.replace("-", " ")
    s = re.sub(r"וו+", "ו", s)
    s = re.sub(r"יי+", "י", s)
    tokens = [TOKEN_VARIANTS.get(t, t) for t in s.split()]
    return " ".join(tokens)


def mater_insertion_only(source_norm, cbs_norm):
    """True if cbs_norm = source_norm with only י/ו characters inserted."""
    i = 0
    for ch in cbs_norm:
        if i < len(source_norm) and ch == source_norm[i]:
            i += 1
        elif ch in "יו":
            continue
        else:
            return False
    return i == len(source_norm) and len(cbs_norm) > len(source_norm)


def check_licences():
    meta = {}
    for pkg, expected in PACKAGES.items():
        url = CKAN + "package_show?" + urllib.parse.urlencode({"id": pkg})
        p = fetch_json(url)["result"]
        if p.get("license_id") != expected:
            raise SystemExit(f"LICENCE CHANGED for {pkg}: {p.get('license_id')!r} "
                             f"(expected {expected!r}) - refusing to build")
        meta[pkg] = {
            "title": p.get("title"), "license_id": p.get("license_id"),
            "org": (p.get("organization") or {}).get("name"),
            "metadata_modified": p.get("metadata_modified"),
            "resources": {r["id"]: {"name": r.get("name"),
                                     "last_modified": r.get("last_modified")}
                          for r in p.get("resources", [])},
        }
    return meta


# 2024 resource uses Hebrew field names; all other years English.
FIELD_ALIASES = {
    "year_aliya": ["year_aliya", "שנת עלייה"],
    "yeshuv_klita": ["yeshuv_klita", "ישוב"],
    "erez_moza": ["erez_moza", "ארץ מוצא"],
    "subcont": ["subcont", "תת יבשת"],
}


def pull_aggregates(refresh=False):
    """Stream person-level rows, keep only aggregate counters.

    Per-year aggregate cache (.cache/year-YYYY.json) lets an interrupted
    pull resume; it holds counters only, never rows."""
    agg = {
        "national_year": collections.Counter(),
        "national_country": collections.Counter(),
        "national_subcont": collections.Counter(),
        "town_year": collections.Counter(),      # (raw name, year)
        "town_country": collections.Counter(),   # (raw name, country)
        "town_total": collections.Counter(),     # raw name
        "blank_town_year": collections.Counter(),
    }
    for year in YEARS:
        rid = MICRO_RESOURCES[year]
        year_cache = os.path.join(CACHE, f"year-{year}.json")
        if not refresh and os.path.exists(year_cache):
            with open(year_cache, encoding="utf-8") as f:
                saved = json.load(f)
            if saved.get("resource_id") == rid:
                for k in ("national_year", "national_country", "national_subcont",
                          "town_total", "blank_town_year"):
                    agg[k].update(saved[k])
                for k in ("town_year", "town_country"):
                    for kk, vv in saved[k].items():
                        agg[k][tuple(kk.rsplit("\t", 1)) if k == "town_country"
                               else (kk.rsplit("\t", 1)[0], int(kk.rsplit("\t", 1)[1]))] += vv
                print(f"  {year}: aggregate cache", flush=True)
                continue
        before = {k: collections.Counter(v) for k, v in agg.items()}
        offset, seen, total = 0, 0, None
        while total is None or offset < total:
            params = {"resource_id": rid, "limit": 10000, "offset": offset}
            url = CKAN + "datastore_search?" + urllib.parse.urlencode(params)
            res = fetch_json(url)["result"]
            total = res["total"]
            for r in res["records"]:
                seen += 1
                def field(name, r=r):
                    for alias in FIELD_ALIASES[name]:
                        if alias in r:
                            return r[alias]
                    raise SystemExit(f"missing field {name} in {year} resource")
                y = int(field("year_aliya"))
                if y != year:
                    raise SystemExit(f"year mismatch in {year} resource: {y}")
                agg["national_year"][str(y)] += 1
                agg["national_country"][(field("erez_moza") or "").strip()] += 1
                agg["national_subcont"][(field("subcont") or "").strip()] += 1
                town = (field("yeshuv_klita") or "").strip()
                if not town:
                    agg["blank_town_year"][str(y)] += 1
                    continue
                agg["town_total"][town] += 1
                agg["town_year"][(town, y)] += 1
                agg["town_country"][(town, (field("erez_moza") or "").strip())] += 1
            offset += len(res["records"])
            if not res["records"]:
                break
            time.sleep(0.3)
        if seen != total:
            raise SystemExit(f"{year}: saw {seen} rows, datastore total {total}")
        print(f"  {year}: {seen:,} rows aggregated", flush=True)
        delta = {}
        for k, counter in agg.items():
            d = counter - before[k]
            delta[k] = {("\t".join(map(str, kk)) if isinstance(kk, tuple) else kk): vv
                        for kk, vv in d.items()}
        delta["resource_id"] = rid
        with open(year_cache, "w", encoding="utf-8") as f:
            json.dump(delta, f, ensure_ascii=False)
    # serialize tuple keys
    return {
        "national_year": dict(agg["national_year"]),
        "national_country": dict(agg["national_country"]),
        "national_subcont": dict(agg["national_subcont"]),
        "blank_town_year": dict(agg["blank_town_year"]),
        "town_total": dict(agg["town_total"]),
        "town_year": {f"{t}\t{y}": n for (t, y), n in agg["town_year"].items()},
        "town_country": {f"{t}\t{c}": n for (t, c), n in agg["town_country"].items()},
    }


def suppress_origin(groups, total):
    """Publish groups >=5; fold the rest into 'other' (>=5 or absent).

    Complementary: if the residual would be 1-4 (exactly recoverable as
    total - published), fold the smallest published group in too.
    Returns dict or None if nothing publishable beyond the total itself.
    """
    published = {k: v for k, v in groups.items() if v >= SUPPRESS_BELOW}
    residual = total - sum(published.values())
    while 0 < residual < SUPPRESS_BELOW and published:
        smallest = min(published, key=lambda k: published[k])
        residual += published.pop(smallest)
    if residual:
        if residual < SUPPRESS_BELOW:
            return None  # total itself <5 or single small group: publish none
        published["other"] = residual
    return published or None


def suppress_years(year_counts, windows):
    """Primary-suppress 1-4; complementary-suppress so no published window
    total (full period / recent period) leaves exactly one suppressed
    non-zero year recoverable by subtraction. Zeros are published as 0.
    Returns (published dict year->count|None, suppressed years list)."""
    suppressed = {y for y, n in year_counts.items() if 0 < n < SUPPRESS_BELOW}
    for window in windows:
        while True:
            in_window = [y for y in window if y in suppressed]
            if len(in_window) != 1:
                break
            candidates = [y for y in window
                          if y not in suppressed and year_counts.get(y, 0) >= SUPPRESS_BELOW]
            if not candidates:
                break
            suppressed.add(min(candidates, key=lambda y: year_counts[y]))
    published = {str(y): (None if y in suppressed else year_counts.get(y, 0))
                 for y in sorted(year_counts)}
    return published, sorted(suppressed)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--offline", action="store_true", help="cache only")
    ap.add_argument("--refresh", action="store_true", help="ignore cache")
    ap.add_argument("--refresh-refs", action="store_true",
                    help="re-pull reference/alias tables, reuse microdata aggregates")
    ap.add_argument("--site-geojson", default=None,
                    help="path to app localities.geojson.gz for code-universe check")
    ap.add_argument("--out", default=os.path.join(
        HERE, "..", "data", "extra", "olim.json"))
    ap.add_argument("--match-table", default=os.path.join(
        HERE, "..", "data", "extra", "olim_match_table.json"))
    ap.add_argument("--cache-dir", default=None,
                    help="aggregate cache dir (default $MAPPING_OLIM_CACHE "
                         "or tools/.cache/olim)")
    args = ap.parse_args()
    global CACHE
    if args.cache_dir:
        CACHE = args.cache_dir
    os.makedirs(CACHE, exist_ok=True)
    cache_path = os.path.join(CACHE, "aggregates.json")

    if args.offline:
        with open(cache_path, encoding="utf-8") as f:
            bundle = json.load(f)
    elif not (args.refresh or args.refresh_refs) and os.path.exists(cache_path):
        with open(cache_path, encoding="utf-8") as f:
            bundle = json.load(f)
        print("using aggregate cache (use --refresh to re-pull)")
    else:
        print("checking licences...")
        pkg_meta = check_licences()
        print("pulling CBS localities 2023 reference...")
        cbs_rows, cbs_total = datastore_all(
            CBS_LOCALITIES_2023, fields=["שם יישוב", "סמל יישוב", "שם יישוב באנגלית"])
        print("pulling Ministry by-cities tables (code-joined)...")
        cities_new, _ = datastore_all(BY_CITIES_2014_2023)
        cities_old, _ = datastore_all(BY_CITIES_2009_2018)
        print("pulling national by-month totals...")
        by_month, _ = datastore_all(BY_MONTH)
        print("pulling CEC + Population Authority name/code alias pairs...")
        alias_pairs = []
        for rid in CEC_RESOURCES:
            rows, _ = datastore_all(rid, fields=["שם ישוב", "סמל ישוב"])
            alias_pairs += [{"name": (r.get("שם ישוב") or "").strip(),
                             "code": str(int(float(r["סמל ישוב"]))),
                             "source": "CEC votes-knesset"}
                            for r in rows if r.get("שם ישוב") and r.get("סמל ישוב")]
        rows, _ = datastore_all(POPAUTH_LOCALITIES,
                                fields=["שם_ישוב", "סמל_ישוב"])
        alias_pairs += [{"name": (r.get("שם_ישוב") or "").strip(),
                         "code": str(int(float(r["סמל_ישוב"]))),
                         "source": "Population Authority locality list"}
                        for r in rows if r.get("שם_ישוב") and r.get("סמל_ישוב")]
        print("streaming new-olim microdata into aggregates (rows never stored)...")
        agg = pull_aggregates(refresh=args.refresh)
        bundle = {"pulled_at": datetime.datetime.now(datetime.timezone.utc).isoformat(),
                  "packages": pkg_meta, "cbs_rows": cbs_rows, "cbs_total": cbs_total,
                  "cities_2014_2023": cities_new, "cities_2009_2018": cities_old,
                  "by_month": by_month, "alias_pairs": alias_pairs, "agg": agg}
        with open(cache_path, "w", encoding="utf-8") as f:
            json.dump(bundle, f, ensure_ascii=False)
    agg = bundle["agg"]
    town_total = agg["town_total"]
    national_total = sum(int(v) for v in agg["national_year"].values())

    # --- reference lists -------------------------------------------------
    cbs_by_code = {}
    cbs_raw = collections.defaultdict(set)    # raw name -> codes
    cbs_norm = collections.defaultdict(set)   # normalized name -> codes
    for r in bundle["cbs_rows"]:
        code = str(int(r["סמל יישוב"]))
        name = (r["שם יישוב"] or "").strip()
        cbs_by_code[code] = {"name_he": name, "name_en": r.get("שם יישוב באנגלית")}
        cbs_raw[name].add(code)
        cbs_norm[norm(name)].add(code)

    alias_raw = collections.defaultdict(set)  # Ministry name -> codes
    alias_norm = collections.defaultdict(set)
    for rows in (bundle["cities_2014_2023"], bundle["cities_2009_2018"]):
        for r in rows:
            code = str(int(r["yeshuv_code"]))
            name = (r["yeshuv"] or "").strip()
            alias_raw[name].add(code)
            alias_norm[norm(name)].add(code)

    official_raw = collections.defaultdict(set)
    official_norm = collections.defaultdict(set)
    for pair in bundle.get("alias_pairs", []):
        if pair["code"] in ("0", "9999", "99999"):
            continue
        official_raw[pair["name"]].add(pair["code"])
        official_norm[norm(pair["name"])].add(pair["code"])

    site_codes = set()
    geojson_path = args.site_geojson
    if geojson_path is None:
        for cand in ("../data/localities.geojson.gz",):
            p = os.path.normpath(os.path.join(HERE, cand))
            if os.path.exists(p):
                geojson_path = p
                break
    if geojson_path and os.path.exists(geojson_path):
        with gzip.open(geojson_path, "rt", encoding="utf-8") as f:
            gj = json.load(f)
        site_codes = {ft["properties"]["key"][4:] for ft in gj["features"]
                      if ft["properties"]["key"].startswith("cbs-")}

    # --- match table ------------------------------------------------------
    match = {}          # raw source name -> {code, tier} or {status, reason}
    for name in town_total:
        n = norm(name)
        if name in cbs_raw:
            codes = cbs_raw[name]
            match[name] = ({"code": next(iter(codes)), "tier": "T1_cbs_raw_exact"}
                           if len(codes) == 1 else
                           {"status": "ambiguous", "reason": "raw name maps to "
                            f"{len(codes)} CBS codes", "codes": sorted(codes)})
            continue
        if n in cbs_norm:
            codes = cbs_norm[n]
            match[name] = ({"code": next(iter(codes)), "tier": "T2_cbs_normalized_exact"}
                           if len(codes) == 1 else
                           {"status": "ambiguous", "reason": "normalized name maps to "
                            f"{len(codes)} CBS codes", "codes": sorted(codes)})
            continue
        alias_codes = alias_raw.get(name) or alias_norm.get(n)
        if alias_codes:
            if len(alias_codes) == 1:
                code = next(iter(alias_codes))
                match[name] = {"code": code, "tier": "T3_ministry_alias_code"}
            else:
                match[name] = {"status": "ambiguous",
                               "reason": f"Ministry alias maps to {len(alias_codes)} codes",
                               "codes": sorted(alias_codes)}
            continue
        official_codes = official_raw.get(name) or official_norm.get(n)
        if official_codes:
            if len(official_codes) == 1:
                match[name] = {"code": next(iter(official_codes)),
                               "tier": "T4_official_alias_code"}
            else:
                match[name] = {"status": "ambiguous",
                               "reason": f"official alias maps to {len(official_codes)} codes",
                               "codes": sorted(official_codes)}
            continue
        if len(n.split()) >= 2 or len(n) >= 6:
            mater_codes = {code for cbs_n, codes in cbs_norm.items()
                           if mater_insertion_only(n, cbs_n) for code in codes}
            if len(mater_codes) == 1:
                match[name] = {"code": next(iter(mater_codes)),
                               "tier": "T5_defective_spelling_variant"}
                continue
            if len(mater_codes) > 1:
                match[name] = {"status": "ambiguous",
                               "reason": "defective-spelling variant maps to "
                                         f"{len(mater_codes)} CBS codes",
                               "codes": sorted(mater_codes)}
                continue
        match[name] = {"status": "unmatched",
                       "reason": "no exact/normalized CBS name, no official "
                                 "alias, no unique defective-spelling variant"}

    # alias-vs-CBS conflict audit: alias names that CBS maps elsewhere
    alias_conflicts = []
    for name, codes in alias_raw.items():
        cbs_codes = cbs_raw.get(name) or cbs_norm.get(norm(name))
        if cbs_codes and not (codes & cbs_codes):
            alias_conflicts.append({"name": name, "alias_codes": sorted(codes),
                                    "cbs_codes": sorted(cbs_codes)})

    tier_olim = collections.Counter()
    tier_names = collections.Counter()
    for name, count in town_total.items():
        m = match[name]
        key = m.get("tier") or m["status"]
        tier_olim[key] += count
        tier_names[key] += 1
    blank_total = sum(agg["blank_town_year"].values())
    matched_olim = sum(v for k, v in tier_olim.items() if k.startswith("T"))
    join_rate = matched_olim / national_total if national_total else 0
    print(f"national {national_total:,}  matched {matched_olim:,} "
          f"({join_rate:.2%})  blank-town {blank_total:,}")
    for k in sorted(tier_olim):
        print(f"  {k}: {tier_names[k]} names, {tier_olim[k]:,} olim")

    if national_total < 300_000:
        raise SystemExit("shape guard: national total collapsed")
    if join_rate < 0.90:
        raise SystemExit(f"shape guard: join rate {join_rate:.2%} implausibly low")

    # --- aggregate matched olim by CBS code -------------------------------
    code_year = collections.defaultdict(collections.Counter)
    code_country = collections.defaultdict(collections.Counter)
    code_names = collections.defaultdict(set)
    for key, count in agg["town_year"].items():
        name, year = key.rsplit("\t", 1)
        m = match.get(name) or {}
        if "code" in m:
            code_year[m["code"]][int(year)] += count
            code_names[m["code"]].add(name)
    for key, count in agg["town_country"].items():
        name, country = key.rsplit("\t", 1)
        m = match.get(name) or {}
        if "code" in m:
            code_country[m["code"]][country] += count

    # origin country columns: nationally large countries only
    big_countries = {c: n for c, n in agg["national_country"].items()
                     if n >= COUNTRY_NATIONAL_MIN}
    missing_labels = [c for c in big_countries if c not in COUNTRY_EN]
    if missing_labels:
        raise SystemExit(f"unlabelled large origin countries: {missing_labels}")
    country_keys = {c: COUNTRY_EN[c] for c in big_countries}

    # --- Ministry by-cities 2014-2023 block (code join) -------------------
    ministry_block = {}
    ministry_origin_keys = {"f_ussr": "former_ussr", "ethiopia": "ethiopia",
                            "india": "india", "france": "france", "usa": "usa",
                            "argentina": "argentina", "britain": "uk",
                            "other": "other_source"}
    for r in bundle["cities_2014_2023"]:
        code = str(int(r["yeshuv_code"]))
        total = int(r["amount"])
        groups = {en: int(r[he] or 0) for he, en in ministry_origin_keys.items()
                  if he != "other"}
        # source 'other' joins the residual so suppression stays consistent
        groups["other_source"] = int(r["other"] or 0)
        # suppress over all groups incl. source 'other' as a named group;
        # any folded residual merges back into 'other' below
        origin = suppress_origin(groups, total)
        if origin and "other" in origin and "other_source" in origin:
            origin["other"] += origin.pop("other_source")
        elif origin and "other_source" in origin:
            origin["other"] = origin.pop("other_source")
        ministry_block[code] = {
            "arrivals_2014_2023": total,
            "origin_2014_2023": origin,
            "source_name_he": (r["yeshuv"] or "").strip(),
        }

    # --- cross-checks ------------------------------------------------------
    # microdata 2015-2023 matched per code vs Ministry 2014-2023 amount:
    # Ministry includes 2014, so micro should be <= amount (plus any
    # definition drift); report the distribution, flag micro > amount.
    ratios, micro_over = [], []
    for code, blk in ministry_block.items():
        micro_15_23 = sum(n for y, n in code_year.get(code, {}).items() if y <= 2023)
        if blk["arrivals_2014_2023"]:
            ratios.append(micro_15_23 / blk["arrivals_2014_2023"])
        if micro_15_23 > blk["arrivals_2014_2023"]:
            micro_over.append({"code": code, "micro_2015_2023": micro_15_23,
                               "ministry_2014_2023": blk["arrivals_2014_2023"]})
    ratios.sort()
    by_month_year = collections.Counter()
    for r in bundle["by_month"]:
        by_month_year[int(r["year"])] += int(r["olim"])
    month_vs_micro = {str(y): {"by_month": by_month_year[y],
                               "microdata": int(agg["national_year"][str(y)]),
                               "diff": int(agg["national_year"][str(y)]) - by_month_year[y]}
                      for y in YEARS if y <= 2023}
    cities_old_sum = sum(int(r["olim"]) for r in bundle["cities_2009_2018"])
    cities_new_sum = sum(int(r["amount"]) for r in bundle["cities_2014_2023"])
    cross = {
        "ministry_2014_2023_towns": len(ministry_block),
        "ministry_2014_2023_sum": cities_new_sum,
        "by_month_national_2014_2023": sum(by_month_year[y] for y in range(2014, 2024)),
        "ministry_2009_2018_towns": len(bundle["cities_2009_2018"]),
        "ministry_2009_2018_sum": cities_old_sum,
        "by_month_national_2009_2018": sum(by_month_year[y] for y in range(2009, 2019)),
        "micro_2015_2023_over_ministry_2014_2023_towns": len(micro_over),
        "micro_over_examples": micro_over[:10],
        "ratio_micro2015_2023_to_ministry2014_2023_median":
            round(ratios[len(ratios) // 2], 4) if ratios else None,
        "by_month_vs_microdata": month_vs_micro,
    }

    # --- build town output --------------------------------------------------
    towns = {}
    omitted_small_towns = omitted_small_olim = 0
    suppressed_year_cells = 0
    for code in sorted(set(code_year) | set(ministry_block),
                       key=lambda c: int(c)):
        years = {y: code_year.get(code, {}).get(y, 0) for y in YEARS}
        total = sum(years.values())
        entry = {}
        if total >= SUPPRESS_BELOW:
            recent = sum(years[y] for y in RECENT)
            published_years, suppressed = suppress_years(
                years, [YEARS, RECENT])
            suppressed_year_cells += len(suppressed)
            entry["arrivals_2015_2025"] = total
            entry["arrivals_2022_2025"] = recent if recent >= SUPPRESS_BELOW else None
            entry["by_year"] = published_years
            entry["suppressed_years"] = suppressed
            groups = {}
            for country_he, key in country_keys.items():
                groups[key] = code_country.get(code, {}).get(country_he, 0)
            other = total - sum(groups.values())
            groups = {k: v for k, v in groups.items() if v}
            # fold non-column countries into the residual via total math:
            origin = suppress_origin({**groups, "__other_countries__": other}, total)
            if origin:
                residual = origin.pop("__other_countries__", 0) + origin.pop("other", 0)
                if residual:
                    origin["other"] = residual
                entry["origin_country_2015_2025"] = origin
            entry["source_names_he"] = sorted(code_names.get(code, []))
        elif total > 0:
            omitted_small_towns += 1
            omitted_small_olim += total
        if code in ministry_block:
            entry["ministry_table_2014_2023"] = ministry_block[code]
        if entry:
            if code in cbs_by_code:
                entry["name_he"] = cbs_by_code[code]["name_he"]
            towns[code] = entry

    codes_not_in_cbs = sorted([c for c in towns if c not in cbs_by_code], key=int)
    codes_not_on_site = (sorted([c for c in towns if site_codes and c not in site_codes],
                                key=int) if site_codes else [])

    national_country_out = {}
    for c, n in sorted(agg["national_country"].items(), key=lambda kv: -kv[1]):
        if n >= SUPPRESS_BELOW:
            national_country_out[COUNTRY_EN.get(c, c)] = n
    national_subcont_out = {}
    for s, n in agg["national_subcont"].items():
        if s not in SUBCONT_EN:
            raise SystemExit(f"unlabelled subcontinent value: {s!r}")
        national_subcont_out[SUBCONT_EN[s]] = n

    meta = {
        "built_at": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "pulled_at": bundle.get("pulled_at"),
        "join_key": "CBS locality code (string); site key is cbs-<code>",
        "measure_kind": "FLOW: olim recorded at absorption locality "
                        "(yeshuv_klita) in year of aliyah. Not resident stock, "
                        "not later residence. Card/compare only - never "
                        "colour or rank by aliyah/origin.",
        "suppression": f"town cells <{SUPPRESS_BELOW} suppressed (null in "
                       "by_year, listed in suppressed_years); complementary "
                       "suppression prevents exact recovery from period "
                       "totals; origin groups <5 fold into 'other' residual "
                       "(>=5 or absent); towns with <5 arrivals 2015-2025 "
                       "omitted and counted below; origin breakdown for "
                       "2015-2025 only (no period subtraction).",
        "towns_published": len(towns),
        "towns_with_flow_2015_2025": sum(1 for t in towns.values()
                                         if "arrivals_2015_2025" in t),
        "omitted_small_towns_2015_2025": omitted_small_towns,
        "omitted_small_olim_2015_2025": omitted_small_olim,
        "suppressed_year_cells": suppressed_year_cells,
        "join_quality": {
            "national_olim_2015_2025": national_total,
            "matched_olim": matched_olim,
            "matched_pct": round(100 * join_rate, 3),
            "blank_absorption_locality": blank_total,
            "by_tier_olim": dict(tier_olim),
            "by_tier_names": dict(tier_names),
            "distinct_source_names": len(town_total),
            "matched_codes": len(code_year),
            "alias_vs_cbs_conflicts": len(alias_conflicts),
            "codes_not_in_cbs_2023": codes_not_in_cbs,
            "codes_not_on_site_geojson": codes_not_on_site,
        },
        "cross_checks": cross,
        "origin_country_columns": {v: int(big_countries[k])
                                   for k, v in country_keys.items()},
        "sources": [
            {"name": "Ministry of Aliyah & Integration, new olim by years "
                     "(person-level rows, aggregated at build; rows never stored)",
             "package": "new-olim-by-years", "licence": LICENCE,
             "url": "https://data.gov.il/api/3/action/package_show?id=new-olim-by-years",
             "vintage": "2015-2025, one resource per year; 2025 resource "
                        "modified 2026-02-23"},
            {"name": "Ministry of Aliyah & Integration, new olim by receiving "
                     "locality (yeshuv_code = CBS code)",
             "package": "new-olim-by-cities", "licence": LICENCE,
             "url": "https://data.gov.il/api/3/action/package_show?id=new-olim-by-cities",
             "vintage": "2014-2023 table (322 towns, >=10) + 2009-2018 "
                        "table (910 towns, alias/cross-check only)"},
            {"name": "Ministry of Aliyah & Integration, new olim by month",
             "package": "new-olim-by-month", "licence": LICENCE,
             "url": "https://data.gov.il/api/3/action/package_show?id=new-olim-by-month",
             "vintage": "1989-2023 national monthly totals, cross-check only"},
            {"name": "CEC votes-knesset locality name/code pairs + Population "
                     "Authority locality list (match-table aliases only)",
             "package": "votes-knesset + citiesandsettelments", "licence": LICENCE,
             "url": "https://data.gov.il/api/3/action/package_show?id=votes-knesset",
             "vintage": "Knessets 19-25 (2013-2022); PopAuth list current"},
            {"name": "CBS localities file 2023 (name/code reference)",
             "package": "localities-in-israel", "licence": LICENCE,
             "url": "https://data.gov.il/api/3/action/package_show?id=localities-in-israel",
             "vintage": "2023, 1,484 localities"},
        ],
        "attribution": "Source: Ministry of Aliyah and Integration via "
                       "data.gov.il (other-open terms); CBS localities file "
                       "2023 via data.gov.il. Aggregated and small cells "
                       "suppressed by ziondata.link.",
    }
    out = {"meta": meta,
           "national": {
               "arrivals_by_year": {y: int(agg["national_year"][y])
                                    for y in sorted(agg["national_year"])},
               "origin_country_2015_2025": national_country_out,
               "origin_subcontinent_2015_2025": national_subcont_out,
           },
           "towns": towns}
    payload = json.dumps(out, ensure_ascii=False, separators=(",", ":"))
    if len(payload.encode("utf-8")) > MAX_BYTES:
        raise SystemExit(f"shape guard: olim.json {len(payload)} bytes > 1.5MB")
    atomic_write(args.out, payload)
    print(f"{args.out}: {len(towns)} towns, {len(payload.encode('utf-8')):,} bytes")

    # --- match table summary (counts <5 shown as '<5') ---------------------
    def shown(n):
        return n if n >= SUPPRESS_BELOW else "<5"
    entries = []
    for name in sorted(town_total, key=lambda s: -town_total[s]):
        m = match[name]
        e = {"source_name_he": name, "olim_2015_2025": shown(town_total[name])}
        e.update(m)
        if "code" in m and m["code"] in cbs_by_code:
            e["cbs_name_he"] = cbs_by_code[m["code"]]["name_he"]
        entries.append(e)
    match_out = {
        "meta": {
            "built_at": meta["built_at"],
            "tiers": {
                "T1_cbs_raw_exact": "raw Hebrew name exact in CBS localities 2023, unique code",
                "T2_cbs_normalized_exact": "exact after orthographic normalization "
                    "(whitespace/dash/geresh/quote/parenthesis variants), unique code",
                "T3_ministry_alias_code": "name in Ministry new-olim-by-cities with "
                    "yeshuv_code, unique; Ministry's own coding",
                "T4_official_alias_code": "name+code pair in CEC votes-knesset "
                    "locality rows or Population Authority locality list, unique",
                "T5_defective_spelling_variant": "CBS name = source name with only "
                    "י/ו matres inserted (כתיב חסר), unique code, multi-token or "
                    ">=6 chars; listed for eyeball audit",
                "ambiguous": "excluded and counted, never guessed",
                "unmatched": "excluded and counted, never guessed",
            },
            "join_quality": meta["join_quality"],
            "alias_vs_cbs_conflicts": alias_conflicts,
            "note": "olim counts <5 shown as '<5' (suppression). Blank "
                    "absorption locality counted in join_quality, not listed.",
        },
        "entries": entries,
    }
    atomic_write(args.match_table,
                 json.dumps(match_out, ensure_ascii=False, indent=1))
    print(f"{args.match_table}: {len(entries)} source names")
    unmatched = [e for e in entries if e.get("status")]
    print(f"excluded names: {len(unmatched)}")
    for e in unmatched[:40]:
        print("  ", e)


if __name__ == "__main__":
    main()
