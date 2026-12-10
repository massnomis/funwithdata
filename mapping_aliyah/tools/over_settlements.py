"""Refresh populations to CBS 2024 and add each place's local authority, from over.org.il.

    python tools/over_settlements.py            # rewrites data/localities.geojson.gz

Source: GET https://www.over.org.il/api/settlements, an open endpoint (no key, no sign-in)
that serves the CBS localities list with the 2024 population, district and the local
authority (city, local council or regional council) each place belongs to.

The list endpoint returns at most 200 places and ignores offset, so every place it leaves
out is then asked for by code (GET /api/settlements/<code>), two a second: about 1,000
calls, some 9 minutes.

Only places keyed "cbs-<code>" are touched. A place keeps its CBS 2023 population when
over.org.il has none for it. Run it after tools/build_data.py.
"""

from __future__ import annotations

import gzip
import json
import sys
import time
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
            headers=HEADERS,
            timeout=60,
        )
        r.raise_for_status()
        batch = r.json().get("settlements") or []
        new = [b for b in batch if b.get("code") not in {x.get("code") for x in rows}]
        rows.extend(new)
        if not new:  # an empty page, or a server that ignores offset
            return rows
        offset += len(batch)


HEADERS = {"User-Agent": "funwithdata-mapping-aliyah/1.0 (ziondata.link)"}


def fetch_one(code: str, session=None, tries: int = 3, pause: float = 0.5) -> dict | None:
    """One place by its CBS code, or None if over.org.il has no such place."""
    session = session or requests.Session()
    for attempt in range(tries):
        try:
            r = session.get(f"{URL}/{int(code)}", headers=HEADERS, timeout=60)
        except requests.RequestException:
            time.sleep(pause * 4 * (attempt + 1))
            continue
        if r.status_code == 404:
            return None
        if r.status_code == 429 or r.status_code >= 500:
            time.sleep(min(30.0, float(r.headers.get("Retry-After") or 5 * (attempt + 1))))
            continue
        r.raise_for_status()
        return r.json()
    return None


def fetch_missing(have: list[dict], codes: list[str], session=None, pause: float = 0.5):
    """Add every code the list left out, asked for one at a time."""
    session = session or requests.Session()
    known = {str(s.get("code")) for s in have}
    rows = list(have)
    todo = [c for c in codes if c not in known]
    for i, code in enumerate(todo, 1):
        row = fetch_one(code, session, pause=pause)
        if row:
            rows.append(row)
        if i % 100 == 0:
            print(f"  {i:,} of {len(todo):,} places asked for", file=sys.stderr)
        time.sleep(pause)
    return rows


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
    codes = [
        str(f["properties"].get("key", "")).removeprefix("cbs-")
        for f in collection["features"]
        if str(f["properties"].get("key", "")).startswith("cbs-")
    ]
    session = requests.Session()
    counts = enrich(collection, fetch_missing(fetch_all(session), codes, session))
    with gzip.open(DATA, "wt", encoding="utf-8") as f:
        json.dump(collection, f, ensure_ascii=False, separators=(",", ":"))
    json.dump(counts, sys.stdout, indent=2)
    print()


if __name__ == "__main__":
    main()
