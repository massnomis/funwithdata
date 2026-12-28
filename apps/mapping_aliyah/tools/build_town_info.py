"""Build data/cbs_town_info.json: rich CBS facts per locality, keyed by CBS code.

    python tools/build_town_info.py            # download, then build
    python tools/build_town_info.py --offline  # build from .cache/ only

Sources (all CBS):
- Localities file 2023: district, subdistrict and average elevation, fetched
  as one bulk CSV from over.org.il (its mirror of the data.gov.il localities
  dataset; the CBS section of over.org.il is a publications index with no
  town tables, and the Census is not mirrored there). The map's GeoJSON
  already carries name, founding year, kind, movement, religion and the
  headline population. Only fields the site shows are kept — the population
  split by group, religiosity and similar breakdowns are not collected.
- Population and Housing Census 2022, selected data by locality (locality
  totals only, not statistical areas): age structure and median age,
  households, children, education, work and wages, home ownership/renting,
  cars, density and population change since the 2008 census.

Every figure keeps its source vintage in the output metadata. Census values
are estimates for 2 April 2022; small places are rounded/suppressed by CBS
and stay blank here rather than being filled in.
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import sys
import time
from pathlib import Path

import requests

HERE = Path(__file__).resolve().parent.parent
CACHE = HERE / ".cache"
OUT = HERE / "data" / "cbs_town_info.json"
USER_AGENT = "funwithdata-mapping-aliyah/1.0 (open-data map)"
DATASTORE = "https://data.gov.il/api/3/action/datastore_search"
CBS_LOCALITIES = "d47a54ff-87f0-44b3-b33a-f284c0c38e5a"  # localities 2023
# over.org.il mirror of the same dataset, one bulk CSV (no paging):
# GET /api/v1/datasets?ckan_id=d9b1e04c-426f-4e32-ba40-a1ad9d8748a7
OVER_LOCALITIES_CSV = (
    "https://www.over.org.il/api/append/e1b22638-d3de-4aa0-a9f2-ed731b602ef9/download.csv"
    "?table=append_localities_in_israel_e1b22638_d47a54ff&current=true"
)
CBS_CENSUS_2022 = "9a9e085f-3bc8-41df-b15f-be0daaf99e30"  # census 2022 selected data

# Census fields kept, output name -> datastore field. Percentages stay as
# published (one decimal); the app formats them.
CENSUS_FIELDS = {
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
}

# A build that suddenly loses most towns is a shape failure, not fresh data:
# refuse to write it (the previous file stays live).
MIN_LOCALITIES = 1000
MIN_CENSUS_TOWNS = 800
# Per-field coverage floors: a renamed source field must fail the build,
# not silently blank every town.
MIN_FIELD_COVERAGE = {"district_he": 1000, "elevation_m": 800}
MIN_CENSUS_FIELD_COVERAGE = 600


def _num(value):
    if value in (None, ""):
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return int(number) if number == int(number) else number


def _text(value):
    text = str(value or "").strip()
    return text or None


def datastore(session: requests.Session, resource_id: str) -> list[dict]:
    rows, offset = [], 0
    while True:
        for attempt in range(6):
            try:
                r = session.get(
                    DATASTORE,
                    params={"resource_id": resource_id, "limit": 1000, "offset": offset},
                    timeout=60,
                )
                r.raise_for_status()
                break
            except requests.RequestException:
                if attempt == 5:
                    raise
                time.sleep(5 * (attempt + 1))
        result = r.json()["result"]
        rows += result["records"]
        offset += 1000
        if offset >= result["total"]:
            return rows


def over_localities(session: requests.Session) -> list[dict]:
    """Localities file 2023 as one bulk CSV from over.org.il."""
    r = session.get(OVER_LOCALITIES_CSV, timeout=120)
    if r.status_code == 429:  # rate limit is a hard stop, never retry into it
        raise SystemExit(f"over.org.il rate limit (429), Retry-After={r.headers.get('Retry-After')}")
    r.raise_for_status()
    return list(csv.DictReader(io.StringIO(r.content.decode("utf-8-sig"))))


def cached(name: str, fetch, offline: bool, refresh: bool = False):
    path = CACHE / name
    if path.exists() and not refresh:
        return json.loads(path.read_text())
    if offline:
        raise SystemExit(f"{path} is missing and --offline was given")
    print(f"fetching {name}", file=sys.stderr)
    data = fetch()
    CACHE.mkdir(exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False))
    return data


def town_info(localities: list[dict], census: list[dict]) -> dict:
    """Pure join: CBS code -> rich facts. Locality totals only from census."""
    towns: dict[str, dict] = {}
    for r in localities:
        code = _num(r.get("סמל יישוב"))
        if code is None:
            continue
        elevation = next(
            (_num(v) for k, v in r.items() if k.startswith("גובה ממוצע")),
            None,
        )
        key = str(int(code))
        if key in towns:
            raise SystemExit(f"duplicate locality code {key} in localities file")
        towns[key] = {
            "district_he": _text(r.get("שם מחוז")),
            "subdistrict_he": _text(r.get("שם נפה")),
            "elevation_m": elevation,
        }
    national = None
    census_towns = 0
    for r in census:
        if str(r.get("StatArea") or "").strip() not in ("", "0"):
            continue  # statistical areas are neighbourhoods, not towns
        values = {
            out: (_text(r.get(src)) if out.endswith("_he") else _num(r.get(src)))
            for out, src in CENSUS_FIELDS.items()
        }
        code = _num(r.get("LocalityCode"))
        if code is None:
            if (r.get("LocNameHeb") or "").strip() == "כלל ארצי":
                national = values
            continue
        census_towns += 1
        town = towns.setdefault(str(int(code)), {})
        if "census_2022" in town:
            raise SystemExit(f"duplicate census locality code {int(code)}")
        town["census_2022"] = values
    problems = []
    if len(towns) < MIN_LOCALITIES or census_towns < MIN_CENSUS_TOWNS:
        problems.append(f"{len(towns)} localities, {census_towns} census towns")
    if not national:
        problems.append("national census row missing")
    for field, floor in MIN_FIELD_COVERAGE.items():
        got = sum(1 for t in towns.values() if t.get(field) is not None)
        if got < floor:
            problems.append(f"{field} on {got} towns (< {floor})")
    for field in CENSUS_FIELDS:
        got = sum(
            1 for t in towns.values() if (t.get("census_2022") or {}).get(field) is not None
        )
        if got < MIN_CENSUS_FIELD_COVERAGE:
            problems.append(f"census {field} on {got} towns (< {MIN_CENSUS_FIELD_COVERAGE})")
    if problems:
        raise SystemExit("refusing to write, source shape changed? " + "; ".join(problems))
    # Drop empty leaves so the file stays slim and blanks mean "not published".
    for town in towns.values():
        if "census_2022" in town:
            town["census_2022"] = {
                k: v for k, v in town["census_2022"].items() if v is not None
            }
    towns = {
        code: {k: v for k, v in town.items() if v not in (None, {}, "")}
        for code, town in towns.items()
    }
    return {
        "meta": {
            "sources": [
                {
                    "name": "CBS localities file",
                    "vintage": "2023 (elevation updated 2025)",
                    "resource_id": CBS_LOCALITIES,
                    "fetched_via": "over.org.il bulk CSV mirror of data.gov.il localities-in-israel",
                },
                {
                    "name": "CBS Population and Housing Census, selected data by locality",
                    "vintage": "2022 (census day 2 April 2022; estimates)",
                    "resource_id": CBS_CENSUS_2022,
                    "fetched_via": "data.gov.il datastore (not mirrored on over.org.il)",
                },
            ],
            "national_census_2022": national,
            "towns": len(towns),
            "census_towns": census_towns,
        },
        "towns": towns,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--offline", action="store_true", help="use the cache only")
    parser.add_argument("--refresh", action="store_true", help="re-download, ignoring cache")
    args = parser.parse_args()
    session = requests.Session()
    session.headers["User-Agent"] = USER_AGENT
    localities = cached(
        "cbs_localities.json", lambda: over_localities(session), args.offline, args.refresh
    )
    census = cached(
        "cbs_census_2022.json", lambda: datastore(session, CBS_CENSUS_2022),
        args.offline, args.refresh,
    )
    data = town_info(localities, census)
    OUT.parent.mkdir(exist_ok=True)
    tmp = OUT.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, separators=(",", ":")))
    tmp.replace(OUT)  # atomic: an interrupted build never corrupts the live file
    print(
        f"{data['meta']['towns']} towns ({data['meta']['census_towns']} with census) "
        f"-> {OUT} ({OUT.stat().st_size / 1e6:.2f} MB)"
    )


if __name__ == "__main__":
    main()
