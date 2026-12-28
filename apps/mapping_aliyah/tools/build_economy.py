#!/usr/bin/env python3
"""Build economy.json for Mapping Aliyah (economy/money/work slice).

Sources (all cached under cache/; polite single fetches, --refresh to re-fetch):
 1. Arnona Israel API (mikey641/arnona-israel) - data CC BY 4.0, code MIT.
    Residential tariff rows per authority-year from the official tax orders.
 2. Ministry of Interior audited local-authority financial reports 2025
    (data.gov.il dataset `local-authorities`, licence cc-by) via CKAN datastore.
    Long-format rows selected by field code; values in thousand ILS unless noted.
 3. CBS price-index API (CPI 120010, dwelling prices 40010) - CBS open licence.
 4. Bank of Israel representative FX (PublicApi + SDMX EXR) - BOI terms are
    restrictive (see REPORT.md); small factual extract with attribution.
 5. CBS press releases (DOCX): construction begun/completed 2025 (089/2026),
    average gross wage Sep 2026 (390/2026), employer demography 2024 (008/2026).

Join: town -> local authority. A town that is itself a city/local council
matches the authority by Hebrew name (spelling variants canonicalised, and
cross-checked against the Arnona `cbs-<code>` key where present). A town in a
regional council matches via its `local_authority` name in localities.geojson.
No guessed joins: unmatched towns are listed in meta and get no entry.
"""
import argparse, csv, gzip, io, json, re, statistics, sys, urllib.parse, urllib.request
import zipfile
from datetime import date, timedelta
from pathlib import Path
import xml.etree.ElementTree as ET

HERE = Path(__file__).resolve().parent.parent
CACHE = HERE / ".cache" / "economy"
UA = {"User-Agent": "ziondata-mapping-aliyah-economy/1.0 (polite cached research)"}
REFRESH = False


def fetch(name, url, binary=False):
    CACHE.mkdir(parents=True, exist_ok=True)
    p = CACHE / name
    if p.exists() and p.stat().st_size > 0 and not REFRESH:
        data = p.read_bytes()
    else:
        req = urllib.request.Request(url, headers=UA)
        with urllib.request.urlopen(req, timeout=180) as r:
            data = r.read()
        p.write_bytes(data)
    return data if binary else data.decode("utf-8-sig")


def fetch_json(name, url):
    return json.loads(fetch(name, url))


# ---------------------------------------------------------------- names/join
ALIASES = {
    "קריית": "קרית", "הרצלייה": "הרצליה", "נהרייה": "נהריה",
    "פרדסייה": "פרדסיה", "דבורייה": "דבוריה", "דייר": "דיר",
    "טובא-זנגרייה": "טובא-זנגריה", "באקה אל-גרביה": "באקה אל-גרבייה",
    "בוסתן": "בוסתאן", "ג'ולס": "ג'וליס",
    "בית אריה-עופרים": "בית אריה", "כוכב יאיר צור יגאל": "כוכב יאיר",
    "יהוד-מונסון": "יהוד-מונוסון", "שבלי-אום אל-גנם": "שבלי-אום אל ג'נם",
    "שבלי - אום אל-גנם": "שבלי-אום אל ג'נם",
}


def canon(s):
    s = (s or "").strip().replace("־", "-").replace("–", "-").replace("׳", "'")
    s = re.sub(r"\s*-\s*", "-", s)
    s = re.sub(r"\s+", " ", s).replace('"', "")
    for a, b in sorted(ALIASES.items(), key=lambda kv: -len(kv[0])):
        s = s.replace(a, b)
    if s == "אפרת":  # audited reports spell the council אפרתה
        s = "אפרתה"
    return s


def num(v, nd=2):
    if v is None:
        return None
    return round(float(v), nd)


def pct(v, nd=1):
    """Fraction (0-1) -> percent, or None."""
    if v is None:
        return None
    return round(float(v) * 100, nd)


def nz(v):
    """Zero means 'not reported' for the fields this is used on."""
    return v if v not in (None, 0, 0.0) else None


# ------------------------------------------------------------------- sources
def arnona():
    meta = fetch_json("arnona-meta.json", "https://arnona-israel.vercel.app/api/v1/meta")
    cities = fetch_json("arnona-cities.json",
                        "https://arnona-israel.vercel.app/api/v1/cities")["cities"]
    text = fetch("arnona-tariffs.csv",
                 "https://arnona-israel.vercel.app/api/v1/tariffs?format=csv&category=residential")
    rows = list(csv.DictReader(io.StringIO(text)))
    assert len(cities) >= 250, f"arnona cities collapsed: {len(cities)}"
    assert len(rows) >= 1000, f"arnona residential tariffs collapsed: {len(rows)}"
    by_auth = {}
    for r in rows:
        if r["needs_review"] == "true":
            continue
        by_auth.setdefault(canon(r["city_name"]), []).append(r)
    out = {}
    for name, rs in by_auth.items():
        year = max(int(r["year"]) for r in rs)
        latest = [r for r in rs if int(r["year"]) == year]
        rates = sorted(float(r["rate_per_sqm"]) for r in latest)
        assert 5 < rates[0] and rates[-1] < 300, (name, rates)
        out[name] = {
            "tariff_year": year,
            "tariff_residential_ils_m2_year": {
                "min": num(rates[0]), "median": num(statistics.median(rates)),
                "max": num(rates[-1]), "tariff_rows": len(rates)},
            "tariff_source_url": latest[0]["source_url"],
        }
    city_by_canon = {canon(c["name"]): c for c in cities}
    return meta, cities, city_by_canon, out, len(rows)


MUNI_CODES = {
    2988: "own_revenue_kils", 2989: "own_revenue_share", 3013: "total_revenue_kils",
    3028: "edu_salary_kils", 3033: "edu_actions_kils", 3038: "welfare_salary_kils",
    3043: "welfare_actions_kils", 3058: "total_expenditure_kils",
    3063: "surplus_deficit_kils", 3067: "accumulated_deficit_share",
    3069: "loan_burden_share", 3073: "spend_per_resident_ils",
    3074: "spend_per_resident_ils_prev", 3091: "accumulated_deficit_kils",
    3107: "accumulated_surplus_kils", 3121: "arnona_collected_kils",
    3125: "arnona_collection_current_share", 6542: "arnona_collection_arrears_share",
    3129: "arnona_avg_residential_ils_m2", 3130: "arnona_avg_residential_ils_m2_prev",
    2136: "arnona_weighted_residential_ils_m2",
    2137: "arnona_weighted_residential_ils_m2_prev",
    2138: "arnona_weighted_residential_ils_m2_prev2",
    17416: "households", 43192: "population", 40738: "loans_banks_kils",
    40740: "loans_other_kils",
}


def municipal():
    pkg = fetch_json("local-authorities-package.json",
                     "https://data.gov.il/api/3/action/package_show?id=local-authorities")
    pkg = pkg.get("result", pkg)  # cache may hold the bare result object
    assert pkg["license_id"] == "cc-by", pkg["license_id"]
    res = next(r for r in pkg["resources"] if "2025" in r["name"])
    rid = res["id"]
    cache_name = "muni-2025-selected-v2.json"
    if (CACHE / cache_name).exists() and not REFRESH:
        recs = json.loads((CACHE / cache_name).read_text())
    else:
        codes = ",".join(str(c) for c in MUNI_CODES)
        q = (f'SELECT "קוד_למס","שם_רשות","קוד","ערך" FROM "{rid}" '
             f'WHERE "קוד" IN ({codes})')
        url = "https://data.gov.il/api/3/action/datastore_search_sql?" + \
            urllib.parse.urlencode({"sql": q})
        recs = fetch_json(cache_name, url)["result"]["records"]
        (CACHE / cache_name).write_text(json.dumps(recs, ensure_ascii=False))
    auth = {}
    for r in recs:
        a = auth.setdefault(canon(r["שם_רשות"]),
                            {"name_he": r["שם_רשות"], "lamas_code": r["קוד_למס"]})
        a[MUNI_CODES[r["קוד"]]] = r["ערך"]
    assert len(auth) >= 250, f"municipal authorities collapsed: {len(auth)}"
    for a in auth.values():
        # shape guards on the fields we publish (0 = not reported for some)
        if nz(a.get("spend_per_resident_ils")):
            assert 2000 < a["spend_per_resident_ils"] < 200000, a
        if nz(a.get("arnona_avg_residential_ils_m2")):
            assert 5 < a["arnona_avg_residential_ils_m2"] < 200, a
        if a.get("own_revenue_share") is not None:
            assert 0 <= a["own_revenue_share"] <= 1.01, a
    return pkg, res, auth


def cbs_index(name, code):
    d = fetch_json(name, f"https://api.cbs.gov.il/index/data/price?id={code}"
                         "&format=json&lang=en&last=25")
    s = d["month"][0]
    dates = sorted(s["date"], key=lambda x: (x["year"], x["month"]), reverse=True)
    assert len(dates) >= 13, (code, len(dates))
    latest = dates[0]
    return {
        "series": s["name"], "code": code,
        "latest_period": f"{latest['year']}-{latest['month']:02d}",
        "index_value": latest["currBase"]["value"],
        "base": latest["currBase"]["baseDesc"],
        "change_1m_pct": latest["percent"], "change_1y_pct": latest["percentYear"],
        "last_13_months": [[f"{x['year']}-{x['month']:02d}", x["currBase"]["value"]]
                           for x in reversed(dates[:13])],
    }



def docx_tables_and_text(name, url):
    data = fetch(name, url, binary=True)
    assert data[:2] == b"PK", name
    with zipfile.ZipFile(io.BytesIO(data)) as z:
        root = ET.fromstring(z.read("word/document.xml"))
    tables = []
    for tbl in root.iter(f"{{{NS['w']}}}tbl"):
        rows = []
        for tr in tbl.findall("w:tr", NS):
            cells = ["".join(t.text or "" for t in tc.iter(f"{{{NS['w']}}}t")).strip()
                     for tc in tr.findall("w:tc", NS)]
            rows.append(cells)
        tables.append(rows)
    text = "\n".join("".join(t.text or "" for t in p.iter(f"{{{NS['w']}}}t"))
                     for p in root.iter(f"{{{NS['w']}}}p"))
    return tables, text


def to_int(s):
    return int(s.replace(",", "").strip())


def construction():
    tables, text = docx_tables_and_text(
        "cbs-construction-2025.docx",
        "https://www.cbs.gov.il/he/mediarelease/DocLib/2026/089/04_26_089b.docx")
    table = next(t for t in tables
                 if any("סך הכל ארצי" in c for row in t for c in row)
                 and any("קצרין" in c for row in t for c in row))
    towns, national = {}, None
    for row in table:
        cells = [c for c in row if c != ""]
        if len(cells) < 5 or not re.search(r"[א-ת]", cells[0]):
            continue
        name, vals = cells[0], cells[1:5]
        try:
            years = [to_int(v) for v in vals]
        except ValueError:
            continue
        rec = {"starts_by_year": dict(zip(("2022", "2023", "2024", "2025"), years))}
        if name == "סך הכל ארצי":
            national = rec
        else:
            towns[canon(name)] = rec
    assert national and national["starts_by_year"]["2025"] > 50000, national
    assert len(towns) >= 30, len(towns)
    permits = re.search(r"הונפקו היתרי בנייה עבור כ-?([\d,]+)", text)
    completions = re.search(r"הסתיימה בנייתן של כ-?([\d,]+)", text)
    national.update({
        "year": 2025,
        "permits_dwellings": to_int(permits.group(1)) if permits else None,
        "completions_dwellings": to_int(completions.group(1)) if completions else None,
        "note": "Town rows: only localities with >500 starts in 2025 (Table A).",
    })
    return towns, national


HE_MONTHS = {"ינואר": 1, "פברואר": 2, "מרץ": 3, "אפריל": 4, "מאי": 5, "יוני": 6,
             "יולי": 7, "אוגוסט": 8, "ספטמבר": 9, "אוקטובר": 10, "נובמבר": 11,
             "דצמבר": 12}


def wage_and_employers():
    _, text = docx_tables_and_text(
        "cbs-wage-390.docx",
        "https://www.cbs.gov.il/he/mediarelease/DocLib/2026/390/26_26_390b.docx")
    m = re.search(r"בחודש (\S+) (\d{4})", text)
    w = re.search(r"השכר הממוצע למשרת שכיר במחירים שוטפים היה ([\d,]+) ש\"ח, "
                  r"עלייה של ([\d.]+)%", text)
    assert m and w, "wage release shape changed"
    wage = {"period": f"{m.group(2)}-{HE_MONTHS[m.group(1)]:02d}",
            "avg_gross_monthly_ils_israeli_workers": to_int(w.group(1)),
            "change_1y_pct": float(w.group(2)),
            "release": "CBS 390/2026, 3 Dec 2026"}
    tables, _ = docx_tables_and_text(
        "cbs-employers-2024.docx",
        "https://www.cbs.gov.il/he/mediarelease/DocLib/2026/008/29_26_008b.docx")
    employers = jobs = None
    for t in tables:
        for row in t:
            cells = [c for c in row if c]
            if cells and cells[0] == "סך הכל" and len(cells) >= 5:
                try:
                    v = float(cells[4].replace(",", "").split()[0])
                except ValueError:
                    continue
                if 300000 < v < 400000:
                    employers = int(v)
                elif 1000 < v < 10000:
                    jobs = v
    assert employers and employers > 300000, employers
    return wage, {"year": 2024, "active_employers": employers,
                  "employee_jobs_thousands": jobs,
                  "release": "CBS 008/2026 (district level only; no town table)"}


# ---------------------------------------------------------------------- main
def authority_block(a, arn, city):
    total_rev = a.get("total_revenue_kils")
    total_exp = a.get("total_expenditure_kils")
    edu = sum(a.get(k) or 0 for k in ("edu_salary_kils", "edu_actions_kils"))
    wel = sum(a.get(k) or 0 for k in ("welfare_salary_kils", "welfare_actions_kils"))
    loans = sum(a.get(k) or 0 for k in ("loans_banks_kils", "loans_other_kils"))
    block = {
        "authority": {"name_he": a["name_he"],
                      "name_en": city["name_en"] if city else None,
                      "lamas_code": a["lamas_code"]},
        "municipal_2025": {
            "population": int(a["population"]) if nz(a.get("population")) else None,
            "households": int(a["households"]) if a.get("households") else None,
            "total_revenue_kils": num(total_rev, 0),
            "total_expenditure_kils": num(total_exp, 0),
            "spend_per_resident_ils": num(nz(a.get("spend_per_resident_ils")), 0),
            "spend_per_resident_ils_2024": num(nz(a.get("spend_per_resident_ils_prev")), 0),
            "own_revenue_share_pct": pct(a.get("own_revenue_share")),
            "education_share_of_spend_pct": pct(edu / total_exp) if total_exp else None,
            "welfare_share_of_spend_pct": pct(wel / total_exp) if total_exp else None,
            "arnona_collected_share_of_revenue_pct":
                pct(a["arnona_collected_kils"] / total_rev)
                if total_rev and a.get("arnona_collected_kils") is not None else None,
            "surplus_deficit_kils": num(a.get("surplus_deficit_kils"), 0),
            "accumulated_deficit_pct_of_revenue": pct(a.get("accumulated_deficit_share")),
            "accumulated_surplus_kils": num(a.get("accumulated_surplus_kils"), 0),
            "loan_burden_kils": num(loans, 0),
            "loan_burden_pct_of_revenue": pct(a.get("loan_burden_share")),
        },
        "arnona": {
            "avg_residential_ils_m2_year": {
                "2023": num(nz(a.get("arnona_weighted_residential_ils_m2_prev2"))),
                "2024": num(nz(a.get("arnona_avg_residential_ils_m2_prev"))),
                "2025": num(nz(a.get("arnona_avg_residential_ils_m2")))},
            "collection_current_pct": pct(nz(a.get("arnona_collection_current_share"))),
            "collection_arrears_pct": pct(a.get("arnona_collection_arrears_share")),
        },
    }
    if arn:
        block["arnona"].update(arn)
    return block


def main():
    global REFRESH
    ap = argparse.ArgumentParser()
    ap.add_argument("--refresh", action="store_true")
    ap.add_argument("--towns", default=str(
        HERE / "data/localities.geojson.gz"))
    ap.add_argument("--out", default=str(HERE / "data" / "extra" / "economy.json"))
    args = ap.parse_args()
    REFRESH = args.refresh

    arn_meta, arn_cities, city_by_canon, arn_by_auth, n_tariffs = arnona()
    pkg, muni_res, auth = municipal()
    cons_towns, cons_national = construction()
    wage, employers = wage_and_employers()

    geo = json.loads(gzip.decompress(Path(args.towns).read_bytes()))
    towns_in = [f["properties"] for f in geo["features"]]
    assert len(towns_in) >= 1500, len(towns_in)

    blocks = {name: authority_block(a, arn_by_auth.get(name), city_by_canon.get(name))
              for name, a in auth.items()}
    # cross-check: arnona cbs-<code> key vs town key for own-authority towns
    arn_key_to_canon = {}
    for c in arn_cities:
        m = re.fullmatch(r"cbs-(\d+)", c["key"])
        if m:
            arn_key_to_canon[int(m.group(1))] = canon(c["name"])

    towns, unmatched, relations, key_checked = {}, [], {}, 0
    for t in towns_in:
        if not t["key"].startswith("cbs-"):
            unmatched.append(t["key"])
            continue
        code = t["key"][4:]
        la = t.get("local_authority")
        if la and canon(la) in blocks:
            name, relation = canon(la), "regional_council"
        elif canon(t["name_he"]) in blocks:
            name, relation = canon(t["name_he"]), "own_authority"
            if arn_key_to_canon.get(int(code)) == name:
                key_checked += 1
        else:
            unmatched.append(t["key"])
            continue
        relations[relation] = relations.get(relation, 0) + 1
        rec = {"key": t["key"], "name": t["name"], "name_he": t["name_he"],
               "authority_relation": relation}
        rec.update(json.loads(json.dumps(blocks[name])))  # copy
        if canon(t["name_he"]) in cons_towns:
            rec["construction"] = cons_towns[canon(t["name_he"])]
        towns[code] = rec

    assert len(towns) >= 1150, f"town match collapsed: {len(towns)}"
    for sample in ("3000", "5000", "4100"):
        assert sample in towns, sample
    assert towns["4100"]["construction"]["starts_by_year"]["2025"] > 500

    national = {
        "cpi": cbs_index("cbs-cpi.json", 120010),
        "dwelling_prices": cbs_index("cbs-housing.json", 40010),
                "average_wage": wage,
        "construction": cons_national,
        "employers": employers,
    }
    out = {
        "meta": {
            "generated": date.today().isoformat(),
            "towns_keyed_by": "CBS locality code (string); each record also has key=cbs-<code>",
            "coverage": {
                "places_in_map": len(towns_in), "towns_with_economy": len(towns),
                "by_relation": relations,
                "own_authority_key_cross_checked_vs_arnona_cbs_key": key_checked,
                "authorities_in_municipal_2025": len(auth),
                "authorities_with_arnona_tariffs": len(arn_by_auth),
                "arnona_residential_tariff_rows": n_tariffs,
                "construction_towns": sum(1 for v in towns.values() if "construction" in v),
                "unmatched_place_keys": unmatched,
            },
            "sources": [
                {"name": "Arnona Israel API (mikey641/arnona-israel)",
                 "licence": "Data CC BY 4.0; code MIT. Attribute Arnona Israel + link source_url per authority.",
                 "synced_at": arn_meta["synced_at"], "authorities": arn_meta["authorities"],
                 "note": "Tariffs extracted from official municipal tax orders; discounts excluded; most authorities have one tariff year only, so trend comes from the audited reports."},
                {"name": "Ministry of Interior audited local-authority reports 2025, data.gov.il `local-authorities`",
                 "licence": "cc-by (Creative Commons Attribution) per dataset metadata",
                 "resource_id": muni_res["id"], "resource": muni_res["name"],
                 "note": "Money values in thousand ILS (kils) unless field says ils. avg_residential is the reported weighted-average residential arnona rate (Appendix 6 / resident report)."},
                {"name": "CBS price indices API + press releases 089/2026, 390/2026, 008/2026",
                 "licence": "CBS open licence (attribution: The Central Bureau of Statistics (CBS), product, access date, link; https://www.cbs.gov.il/en/Pages/Enduser-license.aspx)",
                 "note": "Dwelling-price index: last three values provisional."},
                {"name": "Bank of Israel representative exchange rates",
                 "licence": "BOI terms of use are restrictive (no copying/publishing without prior written consent); values are NOT written to the shipped file; catalogue-only until licence confirmed.",
                 "note": "Latest via PublicApi; 1y-ago via SDMX EXR."},
            ],
            "caveats": [
                "Regional-council towns share their council's authority-level figures; they are not town-level budgets.",
                "Arnona tariff range spans zones/building classes in the tax order; median is the median tariff row, not a population-weighted average. The weighted average actually charged is avg_residential_ils_m2_year.",
                "Construction starts by town exist only for localities with >500 starts in 2025; absence means 'not in CBS Table A', not zero.",
                "Palestinian places, Bedouin tribes and a few institutional localities have no Israeli local authority in the source data and are unmatched - not guessed.",
            ],
        },
        "towns": towns,
        "national": national,
    }
    Path(args.out).write_text(json.dumps(out, ensure_ascii=False, indent=1))
    size = Path(args.out).stat().st_size
    assert size < 3_000_000, size
    print(f"towns={len(towns)} relations={relations} key_checked={key_checked} "
          f"unmatched={len(unmatched)} size={size}")
    for code in ("3000", "5000", "4100"):
        print(code, json.dumps(towns[code], ensure_ascii=False)[:900])


if __name__ == "__main__":
    main()
