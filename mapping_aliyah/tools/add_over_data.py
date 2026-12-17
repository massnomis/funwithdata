"""Add industry, founding period and mosque fields to data/localities.geojson.gz.

    python tools/add_over_data.py            # patches the file in place

Reads three public GET tables on over.org.il (see overdata.py for fields and publishers; the SQL
endpoints need a login, these do not). over.org.il limits each IP to 30-120 requests a minute,
so pages are fetched one at a time with a pause, and every response is cached in .cache/.

Run after tools/add_demographics.py (that script rewrites the top-level "sources", this one adds
to it). Safe to run again; delete a file in .cache/ to fetch it again.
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

import overdata  # noqa: E402

DATA = ROOT / "data" / "localities.geojson.gz"
CACHE = ROOT / ".cache"
BASE = "https://www.over.org.il/api"
INDUSTRY = f"{BASE}/append/ecc7e542-eb7f-408d-a590-0aa3fb5442d2/rows"
MOSQUES = f"{BASE}/append/1bc603ff-a543-472e-90f9-d3a867782b84/rows"
DEVELOPMENT = f"{BASE}/tables/govmap_238012_d1f5203b_2277cdde/features"
HEADERS = {"User-Agent": "funwithdata-mapping-aliyah/1.0 (open-data map)"}
PAUSE = 1.5  # seconds between pages: well under 30 requests a minute


def pages(session: requests.Session, url: str, key: str, size: int) -> list[dict]:
    out: list[dict] = []
    offset = 0
    while True:
        r = session.get(url, params={"limit": size, "offset": offset}, timeout=90)
        r.raise_for_status()
        batch = r.json()[key]
        out += batch
        if len(batch) < size:
            return out
        offset += size
        time.sleep(PAUSE)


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
    industry = cached("over_industry_2008.json", lambda: pages(session, INDUSTRY, "rows", 500))
    development = cached("over_development.json", lambda: pages(session, DEVELOPMENT, "features", 200))
    mosques = cached("over_mosques.json", lambda: pages(session, MOSQUES, "rows", 500))

    with gzip.open(DATA, "rt", encoding="utf-8") as f:
        collection = json.load(f)
    mosque_counts, unmatched = overdata.mosque_counts(mosques, overdata.unique_names(collection))
    counts = overdata.enrich(
        collection,
        overdata.industry_rows(industry),
        overdata.founding_periods(development),
        mosque_counts,
    )
    counts["mosque_list_names_unmatched"] = len(unmatched)
    with gzip.open(DATA, "wt", encoding="utf-8") as f:
        json.dump(collection, f, ensure_ascii=False, separators=(",", ":"))
    json.dump(counts, sys.stdout, indent=2)
    print()
    if unmatched:
        print("unmatched mosque-list names:", " | ".join(unmatched), file=sys.stderr)


if __name__ == "__main__":
    main()
