"""Build data/cbs_town_info.json: rich CBS facts per locality, keyed by CBS code.

    python tools/build_town_info.py            # download, then build
    python tools/build_town_info.py --offline  # build from .cache/ only

Sources (all CBS, via data.gov.il datastore):
- Localities file 2023: district, subdistrict, municipal status, average elevation, and the 2023 population
  split (Israelis / Jews and others / Arabs / foreigners). The map's GeoJSON
  already carries name, founding year, kind, movement, religion and the
  headline population; this file adds everything else that file holds.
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
CBS_CENSUS_2022 = "9a9e085f-3bc8-41df-b15f-be0daaf99e30"  # census 2022 selected data

# Census fields kept, output name -> datastore field. Percentages stay as
# published (one decimal); the app formats them.
CENSUS_FIELDS = {
    "pop_approx": "pop_approx",
    "change_since_2008_pcnt": "change_pcnt",
    "density_per_km2": "pop_density",
    "age_median": "age_median",
    "age_0_19_pcnt": "age0_19_pcnt",
    "age_20_64_pcnt": "age20_64_pcnt",
    "age_65_plus_pcnt": "age65_pcnt",
    "dependency_ratio": "DependencyRatio",
    "households_approx": "hh_total_approx",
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
    "households_2plus_cars_pcnt": "Vehicle2up_pcnt",
    "foreigners_pcnt": "Foreign_pcnt",
    "observance_main_he": "hh_MidatDatiyut",
}

# A build that suddenly loses most towns is a shape failure, not fresh data:
# refuse to write it (the previous file stays live).
MIN_LOCALITIES = 1000
MIN_CENSUS_TOWNS = 800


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


def cached(name: str, fetch, offline: bool):
    path = CACHE / name
    if path.exists():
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
        towns[str(int(code))] = {
            "district_he": _text(r.get("שם מחוז")),
            "subdistrict_he": _text(r.get("שם נפה")),
            "municipal_status_he": _text(r.get("שם מעמד מונציפאלי")),
            "elevation_m": elevation,
            "pop_2023": {
                "total": _num(r.get("סך הכל אוכלוסייה 2023 - ארעי")),
                "israelis": _num(r.get("סך הכל ישראלים 2023 - ארעי")),
                "jews_and_others": _num(r.get("יהודים ואחרים - ארעי")),
                "arabs": _num(r.get("ערבים - ארעי")),
                "foreigners": _num(r.get("זרים - ארעי")),
            },
        }
    national = None
    census_towns = 0
    for r in census:
        if r.get("StatArea"):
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
        towns.setdefault(str(int(code)), {})["census_2022"] = values
    if len(towns) < MIN_LOCALITIES or census_towns < MIN_CENSUS_TOWNS:
        raise SystemExit(
            f"refusing to write: {len(towns)} localities, {census_towns} census towns "
            f"(expected at least {MIN_LOCALITIES}/{MIN_CENSUS_TOWNS}); source shape changed?"
        )
    # Drop empty leaves so the file stays slim and blanks mean "not published".
    for town in towns.values():
        if "pop_2023" in town:
            town["pop_2023"] = {k: v for k, v in town["pop_2023"].items() if v is not None}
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
                    "vintage": "2023 (population split provisional; elevation updated 2025)",
                    "resource_id": CBS_LOCALITIES,
                },
                {
                    "name": "CBS Population and Housing Census, selected data by locality",
                    "vintage": "2022 (census day 2 April 2022; estimates)",
                    "resource_id": CBS_CENSUS_2022,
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
    args = parser.parse_args()
    session = requests.Session()
    session.headers["User-Agent"] = USER_AGENT
    localities = cached(
        "cbs_localities.json", lambda: datastore(session, CBS_LOCALITIES), args.offline
    )
    census = cached(
        "cbs_census_2022.json", lambda: datastore(session, CBS_CENSUS_2022), args.offline
    )
    data = town_info(localities, census)
    OUT.parent.mkdir(exist_ok=True)
    OUT.write_text(json.dumps(data, ensure_ascii=False, separators=(",", ":")))
    print(
        f"{data['meta']['towns']} towns ({data['meta']['census_towns']} with census) "
        f"-> {OUT} ({OUT.stat().st_size / 1e6:.2f} MB)"
    )


if __name__ == "__main__":
    main()
