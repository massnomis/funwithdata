"""Add community and demographic fields to data/localities.geojson.gz.

    python tools/add_demographics.py            # patches the file in place

Reads three open sources (see demographics.py for the exact fields and licences):
  1. CBS localities file 2023 (data.gov.il datastore): Arab / Jewish-and-other / foreign people.
  2. CBS Census 2022 selected data by locality (data.gov.il datastore): religion group, age, ...
  3. Wikipedia "Bedouin localities in Israel" category, matched by Wikidata item.

Run after tools/build_data.py and tools/over_settlements.py. Safe to run again.
Raw downloads are cached in .cache/; delete a file there to fetch it again.
"""

from __future__ import annotations

import gzip
import json
import sys
import time
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import demographics  # noqa: E402

DATA = ROOT / "data" / "localities.geojson.gz"
CACHE = ROOT / ".cache"
DATASTORE = "https://data.gov.il/api/3/action/datastore_search"
CBS_LOCALITIES = "d47a54ff-87f0-44b3-b33a-f284c0c38e5a"
CENSUS_2022 = "9a9e085f-3bc8-41df-b15f-be0daaf99e30"
WIKIPEDIA = "https://en.wikipedia.org/w/api.php"
BEDOUIN_CATEGORY = "Category:Bedouin localities in Israel"
HEADERS = {"User-Agent": "funwithdata-mapping-aliyah/1.0 (open-data map)"}


def datastore(session: requests.Session, resource_id: str) -> list[dict]:
    rows, offset = [], 0
    while True:
        r = session.get(
            DATASTORE,
            params={"resource_id": resource_id, "limit": 1000, "offset": offset},
            timeout=60,
        )
        r.raise_for_status()
        result = r.json()["result"]
        rows += result["records"]
        offset += 1000
        if offset >= result["total"]:
            return rows


def wikipedia_bedouin(session: requests.Session) -> set[str]:
    """Wikidata items of the pages in the Bedouin localities category."""
    titles, params = [], {
        "action": "query",
        "list": "categorymembers",
        "cmtitle": BEDOUIN_CATEGORY,
        "cmlimit": 500,
        "cmnamespace": 0,
        "format": "json",
    }
    body = session.get(WIKIPEDIA, params=params, timeout=60).json()
    titles = [m["title"] for m in body["query"]["categorymembers"]]
    qids: set[str] = set()
    for i in range(0, len(titles), 50):
        body = session.get(
            WIKIPEDIA,
            params={
                "action": "query",
                "prop": "pageprops",
                "ppprop": "wikibase_item",
                "redirects": 1,
                "titles": "|".join(titles[i : i + 50]),
                "format": "json",
            },
            timeout=60,
        ).json()
        for page in body["query"]["pages"].values():
            qid = page.get("pageprops", {}).get("wikibase_item")
            if qid:
                qids.add(qid)
        time.sleep(1)
    return qids


def cached(name: str, fetch):
    path = CACHE / name
    if path.exists():
        return json.loads(path.read_text())
    print(f"fetching {name}", file=sys.stderr)
    data = fetch()
    CACHE.mkdir(exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False))
    return data


def main() -> None:
    session = requests.Session()
    session.headers.update(HEADERS)
    cbs = cached("cbs_localities.json", lambda: datastore(session, CBS_LOCALITIES))
    census = cached("census_2022.json", lambda: datastore(session, CENSUS_2022))
    bedouin = set(cached("wikipedia_bedouin.json", lambda: sorted(wikipedia_bedouin(session))))

    with gzip.open(DATA, "rt", encoding="utf-8") as f:
        collection = json.load(f)
    counts = demographics.enrich(
        collection,
        demographics.cbs_population_groups(cbs),
        demographics.census_rows(census),
        bedouin,
    )
    with gzip.open(DATA, "wt", encoding="utf-8") as f:
        json.dump(collection, f, ensure_ascii=False, separators=(",", ":"))
    json.dump(counts, sys.stdout, indent=2)
    print()


if __name__ == "__main__":
    main()
