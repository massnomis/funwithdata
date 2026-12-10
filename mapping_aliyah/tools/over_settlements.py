"""Refresh populations to CBS 2024 and add each place's local authority, from over.org.il.

    python tools/over_settlements.py            # rewrites data/localities.geojson.gz

Source: GET https://www.over.org.il/api/settlements, an open endpoint (no key, no sign-in)
that serves the CBS localities list with the 2024 population, district and the local
authority (city, local council or regional council) each place belongs to.

Only places keyed "cbs-<code>" are touched. A place keeps its CBS 2023 population when the
list has none for it. Run it after tools/build_data.py.
"""

from __future__ import annotations

import gzip
import json
import sys
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "localities.geojson.gz"
URL = "https://www.over.org.il/api/settlements"
PAGE = 1000


def fetch_all(session=None) -> list[dict]:
    session = session or requests.Session()
    rows, offset = [], 0
    while True:
        r = session.get(
            URL,
            params={"limit": PAGE, "offset": offset},
            headers={"User-Agent": "funwithdata-mapping-aliyah/1.0 (ziondata.link)"},
            timeout=60,
        )
        r.raise_for_status()
        batch = r.json().get("settlements") or []
        new = [b for b in batch if b.get("code") not in {x.get("code") for x in rows}]
        rows.extend(new)
        if not new:  # an empty page, or a server that ignores offset
            return rows
        offset += len(batch)


def enrich(collection: dict, settlements: list[dict]) -> dict:
    """Update features in place; return counts."""
    by_code = {str(s["code"]): s for s in settlements if s.get("code") is not None}
    counts = {"matched": 0, "population_2024": 0, "local_authority": 0}
    for f in collection["features"]:
        p = f["properties"]
        key = str(p.get("key", ""))
        if not key.startswith("cbs-"):
            continue
        s = by_code.get(key.removeprefix("cbs-"))
        if not s:
            continue
        counts["matched"] += 1
        if s.get("population"):
            p["population"] = int(s["population"])
            p["population_source"] = f"CBS {s.get('year') or 2024}"
            counts["population_2024"] += 1
        authority = (s.get("local_authority") or "").strip()
        if authority and authority != (p.get("name_he") or "").strip():
            p["local_authority"] = authority
            counts["local_authority"] += 1
    return counts


def main() -> None:
    with gzip.open(DATA, "rt", encoding="utf-8") as f:
        collection = json.load(f)
    counts = enrich(collection, fetch_all())
    with gzip.open(DATA, "wt", encoding="utf-8") as f:
        json.dump(collection, f, ensure_ascii=False, separators=(",", ":"))
    json.dump(counts, sys.stdout, indent=2)
    print()


if __name__ == "__main__":
    main()
