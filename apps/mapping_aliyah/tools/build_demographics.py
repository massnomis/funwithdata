#!/usr/bin/env python3
"""Build demographics.json: CBS demographics depth per locality, keyed by CBS code.

    python tools/build_demographics.py            # download (cached), then build
    python tools/build_demographics.py --offline  # cache only
    python tools/build_demographics.py --refresh  # ignore cache

Sources (all CBS via data.gov.il CKAN datastore, licence other-open = data.gov.il
terms, NOT CC BY; credit CBS / data.gov.il):
- Census 2022 selected data by locality + statistical area (9a9e085f-...):
  locality totals only (StatArea blank); statistical-area rows are dropped.
  Census day 2 April 2022; estimates, small places suppressed/rounded by CBS.
- Census 2022 population & households by locality (38207cf8-...).
- Localities files 2017-2023 (package localities-in-israel): population series
  + 2023 composition/status fields. 2023 population is provisional (ארעי).
  over.org.il mirrors the same package as bulk CSVs (append tables); the
  datastore is used here because it carries every year with the same shape.

Join key everywhere: CBS locality code (סמל יישוב / LocalityCode). No name joins.
Blank means CBS did not publish it for that place - never filled in.

Sensitivity: religion / population-group / origin / religiosity fields are
official CBS aggregates only, shown on the town card with source labels.
The map is never coloured or ranked by religion/group.

Found but excluded from the JSON to stay under 2 MB (see REPORT.md for
coverage): names/transliteration (site already has them), code-only fields
(municipal/natural-region/metro/type/organisation/planning/police/religion/
religiosity codes), local-authorities cluster name, computers per household,
household parking, overall median marriage age, and the rounded duplicates
pop_approx / hh_total_approx (exact census totals are kept instead), and
top origin country shem_eretz1 (ישראל for 1,048 of 1,052 towns - near-constant).
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import requests

HERE = Path(__file__).resolve().parent.parent
CACHE = HERE / ".cache"
OUT = HERE / "data" / "extra" / "demographics.json"
USER_AGENT = "ziondata-mapping-aliyah-demographics/1.0 (open-data research, cached)"
DATASTORE = "https://data.gov.il/api/3/action/datastore_search"

CENSUS_SELECTED = "9a9e085f-3bc8-41df-b15f-be0daaf99e30"
CENSUS_HOUSEHOLDS = "38207cf8-afe2-48ed-a3b0-c8f70c796015"
# Localities file per year: resource_id, code field, total-population field.
LOCALITIES_YEARS = {
    2017: ("acab04be-e6cc-4a64-b578-a25fddad8a37", "סמל", "סך הכל אוכלוסייה 2017"),
    2018: ("9d4fa9d4-b20b-4182-a14d-22785d610135", "סמל יישוב", "סך הכל אוכלוסייה 2018"),
    2019: ("990ae78e-2dae-4a15-a13b-0b5dcc56056c", "סמל יישוב", "סך הכל אוכלוסייה 2019"),
    2020: ("2d218594-73e3-40de-b36b-23b22f0a2627", "סמל יישוב", "סך הכל אוכלוסייה 2020"),
    2021: ("95435941-d7e5-46c6-876a-761a74a5928d", "סמל יישוב", "סך הכל אוכלוסייה 2021"),
    2022: ("199b15db-3bcb-470e-ba03-73364737e352", "סמל יישוב", "סך הכל אוכלוסייה 2022"),
    2023: ("d47a54ff-87f0-44b3-b33a-f284c0c38e5a", "סמל יישוב", "סך הכל אוכלוסייה 2023 - ארעי"),
}

# Census selected-data fields kept: output name -> datastore field.
# The first 14 are the fields the site already shows (same output names as
# tools/build_town_info.py); the rest are the additional depth in this slice.
CENSUS_FIELDS = {
    # already on the site
    "change_since_2008_pcnt": "change_pcnt",
    "age_median": "age_median",
    "age_0_19_pcnt": "age0_19_pcnt",
    "age_65_plus_pcnt": "age65_pcnt",
    "household_size_avg": "size_avg",
    "households_children_0_5_pcnt": "hh0_5_pcnt",
    "children_born_avg": "ChldBorn_avg",
    "academic_degree_pcnt": "AcadmCert_pcnt",
    "worked_past_year_pcnt": "WrkY_pcnt",
    "work_outside_locality_pcnt": "WrkOutLoc_pcnt",
    "employee_median_annual_wage": "employeesAnnual_medWage",
    "own_home_pcnt": "own_pcnt",
    "rent_home_pcnt": "rent_pcnt",
    "households_no_car_pcnt": "Vehicle0_pcnt",
    # additional: size, density, sex, institutions, foreigners
    "pop_density": "pop_density",
    "sex_ratio_m_per_100f": "sexRatio",
    "institutional_residents_pcnt": "inst_pcnt",
    "foreigners_pcnt": "Foreign_pcnt",
    # additional: age structure
    "age_20_64_pcnt": "age20_64_pcnt",
    "dependency_ratio": "DependencyRatio",
    "age_median_male": "m_age_median",
    "age_median_female": "w_age_median",
    # additional: marriage / fertility timing
    "married_18_34_pcnt": "married18_34_pcnt",
    "married_45_54_pcnt": "married45_54_pcnt",
    "marriage_age_median_male": "m_MarriageAge_mdn",
    "marriage_age_median_female": "w_MarriageAge_mdn",
    # additional: origin / aliyah (Jewish population; blank elsewhere - see REPORT)
    "jews_born_israel_pcnt": "j_isr_pcnt",
    "jews_born_abroad_pcnt": "j_abr_pcnt",
    "aliya_2002_plus_pcnt": "aliya2002_pcnt",
    "aliya_2010_plus_pcnt": "aliya2010_pcnt",
    "origin_israel_pcnt": "israel_pcnt",
    "origin_asia_pcnt": "asia_pcnt",
    "origin_africa_pcnt": "africa_pcnt",
    "origin_europe_pcnt": "europe_pcnt",
    "origin_america_pcnt": "america_pcnt",
    # additional: difficulty in daily functioning (koshi = קושי; verify wording)
    "difficulty_age5plus_pcnt": "koshi5_pcnt",
    "difficulty_age65plus_pcnt": "koshi65_pcnt",
    # additional: work depth
    "employed_pcnt": "Empl_pcnt",
    "self_employed_pcnt": "SelfEmpl_pcnt",
    "work_hours_week_avg": "HrsWrkWk_avg",
    "worked_age15_17_pcnt": "Wrk_15_17_pcnt",
    "employees_top_decile_pcnt": "EmployeesWage_decile9Up",
    "self_empl_median_wage": "SelfEmployedAnnual_medWage",
    "self_empl_top_decile_pcnt": "SelfEmployedWage_decile9Up",
    # additional: households / housing depth
    "households_young_18_24_pcnt": "hh18_24_pcnt",
    "households_2plus_cars_pcnt": "Vehicle2up_pcnt",
    # sensitive official aggregates - display only with Samuel's decision
}
CENSUS_TEXT_FIELDS = {
    "religion_majority_he": "ReligionHeb",
    "religiosity_mode_he": "hh_MidatDatiyut",
}
# Census population & households resource.
HOUSEHOLD_FIELDS = {
    "census_pop_total_2022": "Total_Population",
    "census_institutional_2022": "Residents_in_collective_residences_and_institutions",
    "census_foreigners_2022": "Foreigners",
    "census_households_2022": "Households",
}
# Localities file 2023 extra fields (beyond district/subdistrict/elevation,
# founding year, kind, movement, religion, headline population already used).
LOCALITIES_2023_FIELDS = {
    "pop_2023_israelis": "סך הכל ישראלים 2023 - ארעי",
    "pop_2023_jews_and_others": "יהודים ואחרים - ארעי",
    "pop_2023_arabs": "ערבים - ארעי",
    "pop_2023_foreigners": "זרים - ארעי",
}
LOCALITIES_2023_TEXT = {
    "municipal_status_he": "שם מעמד מונציפאלי",
}

MIN_TOWNS = 1400
MIN_CENSUS_TOWNS = 1000
# Per-field floors: a renamed source field must fail the build, not blank towns.
FIELD_FLOORS = {
    "age_20_64_pcnt": 1000, "census_pop_total_2022": 1000, "sex_ratio_m_per_100f": 1000,
    # 1,484 rows in the 2023 file but only 1,221 carry a population (the rest
    # are sub-locality/other rows CBS lists without one) - floors sit below that.
    "pop_2023": 1150, "pop_2017": 1100, "census_households_2022": 1000,
    "municipal_status_he": 1400,  # names/codes dropped for size; see REPORT
}
MAX_BYTES = 2_000_000


def _num(value):
    if value in (None, "", "-"):
        return None
    if isinstance(value, str):
        value = value.replace(",", "").strip()
        if value in ("", "-"):
            return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    if number == int(number):
        return int(number)
    return round(number, 2)


def _text(value):
    text = str(value or "").strip()
    return text or None


def datastore(session, resource_id, fields=None):
    rows, offset = [], 0
    while True:
        params = {"resource_id": resource_id, "limit": 1000, "offset": offset}
        if fields:
            params["fields"] = ",".join(fields)
        r = session.get(DATASTORE, params=params, timeout=60)
        if r.status_code == 429:  # rate limit is a hard stop, never retry into it
            raise SystemExit(f"data.gov.il rate limit (429), Retry-After={r.headers.get('Retry-After')}")
        r.raise_for_status()
        result = r.json()["result"]
        rows += result["records"]
        offset += 1000
        if offset >= result["total"]:
            return rows
        time.sleep(0.4)


def cached(name, fetch, offline, refresh=False):
    path = CACHE / name
    if path.exists() and not refresh:
        return json.loads(path.read_text(encoding="utf-8"))
    if offline:
        raise SystemExit(f"{path} is missing and --offline was given")
    print(f"fetching {name}", file=sys.stderr)
    data = fetch()
    CACHE.mkdir(exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    return data


def build(census, households, localities_by_year):
    towns = {}

    def town(code):
        return towns.setdefault(str(int(code)), {})

    # Localities files: population series 2017-2023 + 2023 extras.
    for year, rows in sorted(localities_by_year.items()):
        _, code_field, pop_field = LOCALITIES_YEARS[year]
        seen = set()
        for r in rows:
            code = _num(r.get(code_field))
            if code is None:
                continue
            if int(code) in seen:
                raise SystemExit(f"duplicate locality code {int(code)} in {year} file")
            seen.add(int(code))
            t = town(code)
            pop = _num(r.get(pop_field))
            if pop is not None:
                t[f"pop_{year}"] = pop
            if year == 2023:
                for out, src in LOCALITIES_2023_FIELDS.items():
                    v = _num(r.get(src))
                    if v is not None:
                        t[out] = v
                for out, src in LOCALITIES_2023_TEXT.items():
                    v = _text(r.get(src))
                    if v is not None:
                        t[out] = v

    # Census selected data: locality totals only.
    national, census_towns, stat_rows = None, 0, 0
    for r in census:
        if str(r.get("StatArea") or "").strip() not in ("", "0"):
            stat_rows += 1
            continue
        values = {}
        for out, src in CENSUS_FIELDS.items():
            v = _num(r.get(src))
            if v is not None:
                values[out] = v
        for out, src in CENSUS_TEXT_FIELDS.items():
            v = _text(r.get(src))
            if v is not None:
                values[out] = v
        code = _num(r.get("LocalityCode"))
        if code is None:
            if (r.get("LocNameHeb") or "").strip() == "כלל ארצי":
                national = values
            continue
        census_towns += 1
        t = town(code)
        if "age_median" in t:
            raise SystemExit(f"duplicate census locality code {int(code)}")
        t.update(values)

    # Census population & households by locality.
    hh_towns = 0
    for r in households:
        code = _num(r.get("LocalityCode"))
        if code is None:
            continue
        hh_towns += 1
        t = town(code)
        for out, src in HOUSEHOLD_FIELDS.items():
            v = _num(r.get(src))
            if v is not None:
                t[out] = v

    # Derived, labelled as derived: population change over the series.
    for t in towns.values():
        if t.get("pop_2017") and t.get("pop_2023") is not None:
            t["pop_change_2017_2023_pcnt"] = round(
                100.0 * (t["pop_2023"] - t["pop_2017"]) / t["pop_2017"], 1
            )

    # The 14 census fields already in data/cbs_town_info.json are not
    # duplicated per town here (national row in meta keeps them).
    _dup = ("change_since_2008_pcnt","age_median","age_0_19_pcnt","age_65_plus_pcnt",
            "household_size_avg","households_children_0_5_pcnt","children_born_avg",
            "academic_degree_pcnt","worked_past_year_pcnt","work_outside_locality_pcnt",
            "employee_median_annual_wage","own_home_pcnt","rent_home_pcnt",
            "households_no_car_pcnt","pop_2018","pop_2019","pop_2021","pop_2022")
    for t in towns.values():
        for f in _dup:
            t.pop(f, None)
    towns = {c: t for c, t in sorted(towns.items(), key=lambda kv: int(kv[0])) if t}
    coverage = {}
    all_fields = sorted({k for t in towns.values() for k in t})
    for f in all_fields:
        coverage[f] = sum(1 for t in towns.values() if t.get(f) is not None)

    problems = []
    if len(towns) < MIN_TOWNS:
        problems.append(f"only {len(towns)} towns (< {MIN_TOWNS})")
    if census_towns < MIN_CENSUS_TOWNS:
        problems.append(f"only {census_towns} census towns (< {MIN_CENSUS_TOWNS})")
    if not national:
        problems.append("national census row missing")
    for f, floor in FIELD_FLOORS.items():
        if coverage.get(f, 0) < floor:
            problems.append(f"{f} on {coverage.get(f, 0)} towns (< {floor})")
    for code, label in (("3000", "Jerusalem"), ("5000", "Tel Aviv-Yafo"), ("4100", "Katzrin")):
        if code not in towns or towns[code].get("pop_2023") is None:
            problems.append(f"{label} ({code}) missing pop_2023")
    if problems:
        raise SystemExit("refusing to write, source shape changed? " + "; ".join(problems))

    return {
        "meta": {
            "built_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "join_key": "CBS locality code (string); site key is cbs-<code>",
            "towns": len(towns),
            "census_locality_rows": census_towns,
            "census_statistical_area_rows_dropped": stat_rows,
            "census_households_rows": hh_towns,
            "coverage": coverage,
            "national_census_2022": national,
            "sources": [
                {
                    "name": "CBS Population and Housing Census 2022, selected data by locality and statistical area (locality totals only)",
                    "vintage": "census day 2 April 2022; estimates; resource last modified 2024-06-03",
                    "resource_id": CENSUS_SELECTED,
                    "package": "2022 (מפקד האוכלוסין והדיור 2022), org lamas",
                    "licence": "other-open (Other (Open)) - data.gov.il terms, NOT CC BY; credit CBS/data.gov.il",
                    "fetched_via": "data.gov.il CKAN datastore_search",
                },
                {
                    "name": "CBS Census 2022, population and households by locality",
                    "vintage": "census day 2 April 2022; resource last modified 2024-03-14",
                    "resource_id": CENSUS_HOUSEHOLDS,
                    "package": "2022, org lamas",
                    "licence": "other-open - data.gov.il terms, NOT CC BY",
                    "fetched_via": "data.gov.il CKAN datastore_search",
                },
                {
                    "name": "CBS localities files 2017-2023 (population series; 2023 composition/status)",
                    "vintage": "end-of-year population per file year; 2023 provisional (ארעי); package modified 2025-04-24",
                    "resource_ids": {str(y): v[0] for y, v in LOCALITIES_YEARS.items()},
                    "package": "localities-in-israel, org lamas",
                    "licence": "other-open - data.gov.il terms, NOT CC BY",
                    "fetched_via": "data.gov.il CKAN datastore_search (over.org.il mirrors the same package as bulk CSV)",
                },
            ],
            "sensitivity_note": (
                "religion_*, religiosity_*, origin_*, jews_born_*, aliya_*, pop_2023_jews_and_others/arabs "
                "are official CBS aggregates. Current site policy does not collect group/religiosity "
                "breakdowns; display needs Samuel's explicit decision. Blank = not published, never a guess."
            ),
            "derived_fields": ["pop_change_2017_2023_pcnt"],
        },
        "towns": towns,
        "national": national or {},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--offline", action="store_true", help="use the cache only")
    parser.add_argument("--refresh", action="store_true", help="re-download, ignoring cache")
    args = parser.parse_args()
    session = requests.Session()
    session.headers["User-Agent"] = USER_AGENT

    census = cached("census_selected.json",
                    lambda: datastore(session, CENSUS_SELECTED), args.offline, args.refresh)
    households = cached("census_households.json",
                        lambda: datastore(session, CENSUS_HOUSEHOLDS), args.offline, args.refresh)
    localities = {}
    for year, (rid, code_field, pop_field) in LOCALITIES_YEARS.items():
        if year == 2023:
            fetch = lambda rid=rid: datastore(session, rid)  # full row for extras
        else:
            fetch = lambda rid=rid, cf=code_field, pf=pop_field: datastore(
                session, rid, fields=[cf, pf])
        localities[year] = cached(f"localities_{year}.json", fetch, args.offline, args.refresh)

    data = build(census, households, localities)
    payload = json.dumps(data, ensure_ascii=False, separators=(",", ":"))
    if len(payload.encode("utf-8")) > MAX_BYTES:
        raise SystemExit(f"refusing to write: {len(payload)} bytes > {MAX_BYTES}")
    tmp = OUT.with_suffix(".json.tmp")
    tmp.write_text(payload, encoding="utf-8")
    tmp.replace(OUT)
    print(f"{data['meta']['towns']} towns, {len(data['meta']['coverage'])} fields, "
          f"{OUT.stat().st_size/1e6:.2f} MB -> {OUT}")
    for f, n in sorted(data["meta"]["coverage"].items(), key=lambda kv: -kv[1]):
        print(f"  {f}: {n}")


if __name__ == "__main__":
    main()
