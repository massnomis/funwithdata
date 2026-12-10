"""Fetch one settlement's deals from over.org.il's GovMap deal layer, with coordinates.

    python -m pipeline.govmap_deals "תל אביב-יפו"

Source: the public GET endpoint behind over.org.il's deals pages,
    https://www.over.org.il/api/deals/govmap/search?settlement=...&sort=date_asc|date_desc
Each row is a deal with a point (lon/lat), a gush and parcel, the amount and the area.
Limits seen from this client: at most 200 rows a page, offsets up to 100,000, and the
reported total is capped at 10,000 even when more rows exist. A single sort order
therefore cannot reach every row of a large city. Reading both orders and keeping the
union (deduplicated on objectid) covers up to 200,000 rows.

Output: .cache/govmap/{safe_name}.jsonl, one line per deal, resumable.
"""

from __future__ import annotations

import json
import re
import sys
import time
from pathlib import Path
from urllib.parse import quote

import requests

from . import fetch as F
from . import runlog

API = "https://www.over.org.il/api/deals/govmap/search"
USER_AGENT = "funwithdata-israel-real-estate/1.0 (open-data audit)"
PAGE = 200
MAX_OFFSET = 100_000
MAX_ATTEMPTS = 8
REQUEST_INTERVAL = 0.6  # about 100 requests a minute, leaving room for the parcel fetch
OUT_DIR = F.CACHE / "govmap"


def _safe(name: str) -> str:
    return re.sub(r"[^\w]+", "_", name).strip("_")


def _seen(path: Path) -> set[int]:
    if not path.exists():
        return set()
    seen = set()
    for line in path.read_text(encoding="utf-8").splitlines():
        try:
            seen.add(json.loads(line)["objectid"])
        except (json.JSONDecodeError, KeyError):
            continue
    return seen


def _get(session: requests.Session, url: str) -> requests.Response:
    """Retry server errors and rate limits with backoff; fail loudly after that."""
    last = "no response"
    for attempt in range(MAX_ATTEMPTS):
        try:
            r = session.get(url, headers={"User-Agent": USER_AGENT}, timeout=120)
        except requests.RequestException as exc:
            last = f"{type(exc).__name__}: {str(exc)[:120]}"
            time.sleep(min(60, 2**attempt))
            continue
        if r.status_code == 200:
            return r
        last = f"HTTP {r.status_code}"
        if r.status_code == 429:
            time.sleep(float(r.headers.get("Retry-After", 60)))
            continue
        if r.status_code >= 500:
            time.sleep(min(60, 2**attempt))
            continue
        raise RuntimeError(f"HTTP {r.status_code} for {url}")
    raise PageFailed(f"{MAX_ATTEMPTS} attempts, last {last}")


class PageFailed(RuntimeError):
    """The server keeps failing on this page. The caller records it as a gap and moves on."""


def fetch(settlement: str) -> dict:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out = OUT_DIR / f"{_safe(settlement)}.jsonl"
    seen = _seen(out)
    session = requests.Session()
    added = 0
    pages = 0
    gaps: list[dict] = []
    with out.open("a", encoding="utf-8") as f:
        for sort in ("date_asc", "date_desc"):
            offset = 0
            while offset <= MAX_OFFSET:
                t0 = time.time()
                url = (
                    f"{API}?settlement={quote(settlement)}&limit={PAGE}&offset={offset}&sort={sort}"
                )
                try:
                    r = _get(session, url)
                except PageFailed as exc:
                    gaps.append({"sort": sort, "offset": offset})
                    runlog.beat(f"gap {sort} offset {offset}: {exc}")
                    offset += PAGE
                    continue
                rows = r.json().get("data", [])
                for row in rows:
                    if row["objectid"] in seen:
                        continue
                    seen.add(row["objectid"])
                    f.write(json.dumps(row, ensure_ascii=False) + "\n")
                    added += 1
                f.flush()
                pages += 1
                if pages % 25 == 0:
                    runlog.beat(
                        f"{sort} offset {offset:,}: {len(seen):,} rows kept, "
                        f"{len(gaps)} gaps so far"
                    )
                if len(rows) < PAGE:
                    break
                offset += PAGE
                spare = REQUEST_INTERVAL - (time.time() - t0)
                if spare > 0:
                    time.sleep(spare)
    return {
        "settlement": settlement,
        "rows_total": len(seen),
        "rows_added": added,
        "file": str(out),
        "gaps": gaps,
    }


if __name__ == "__main__":
    if len(sys.argv) < 2:
        raise SystemExit(
            "usage: python -m pipeline.govmap_deals <settlement name as GovMap writes it>"
        )
    runlog.install(f"govmap {sys.argv[1]}")
    result = fetch(sys.argv[1])
    runlog.done()
    print(json.dumps(result, ensure_ascii=False, indent=2), flush=True)
