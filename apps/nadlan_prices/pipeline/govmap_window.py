"""Apartment deals dated in a window from the GovMap deal layer, via over.org.il.

    python -m pipeline.govmap_window 2026-09-18 2026-12-21 data/govmap_window.jsonl

The processed feed used by over_deals.py stops at 2026-09-17, and its months from July on
are thin. The GovMap layer (the Tax Authority's deal layer) accepts date_from/date_to and
property_type, so one weekly query returns the whole week without the 10,000-row cap.
Rows are kept when property_type is the apartment type ('דירה') and the date is inside
the window; each row is written once, keyed on objectid.
"""

from __future__ import annotations

import json
import sys
import time
from datetime import date, timedelta
from pathlib import Path

import requests

API = "https://www.over.org.il/api/deals/govmap/search"
USER_AGENT = "funwithdata-israel-real-estate/1.0 (open-data audit)"
APARTMENT = "דירה"
PAGE = 200
PAUSE_S = 4.0
ATTEMPTS = 6


def _get(session: requests.Session, params: dict) -> dict:
    last = "no response"
    for attempt in range(ATTEMPTS):
        try:
            r = session.get(API, params=params, headers={"User-Agent": USER_AGENT}, timeout=120)
        except requests.RequestException as exc:
            last = str(exc)[:120]
        else:
            if r.status_code == 200:
                return r.json()
            last = f"HTTP {r.status_code}"
        time.sleep(20 * (attempt + 1))
    raise RuntimeError(f"gave up after {ATTEMPTS} attempts: {last}")


def weeks(start: date, end: date):
    s = start
    while s <= end:
        e = min(s + timedelta(days=6), end)
        yield s, e
        s = e + timedelta(days=1)


def fetch(start: date, end: date, out: Path) -> dict:
    session = requests.Session()
    seen: set[int] = set()
    if out.exists():
        for line in out.read_text(encoding="utf-8").splitlines():
            if line.strip():
                seen.add(json.loads(line)["objectid"])
    stats = {"windows": 0, "requests": 0, "added": 0, "outside_window": 0}
    with out.open("a", encoding="utf-8") as f:
        for s, e in weeks(start, end):
            offset = 0
            total = None
            while total is None or offset < total:
                params = {
                    "date_from": s.isoformat(),
                    "date_to": e.isoformat(),
                    "property_type": APARTMENT,
                    "sort": "date_desc",
                    "limit": PAGE,
                    "offset": offset,
                }
                page = _get(session, params)
                stats["requests"] += 1
                total = page.get("total") or 0
                if total >= 10000 or page.get("total_capped"):
                    raise RuntimeError(f"window {s}..{e} is capped; split it")
                rows = page.get("data") or []
                if not rows:
                    break
                for row in rows:
                    d = str(row.get("deal_date") or "")[:10]
                    if not (start.isoformat() <= d <= end.isoformat()):
                        stats["outside_window"] += 1
                        continue
                    if row["objectid"] in seen:
                        continue
                    seen.add(row["objectid"])
                    f.write(json.dumps(row, ensure_ascii=False) + "\n")
                    stats["added"] += 1
                offset += PAGE
                time.sleep(PAUSE_S)
            stats["windows"] += 1
            print(f"{s}..{e}: total {total}", flush=True)
    return stats


if __name__ == "__main__":
    a, b, path = sys.argv[1], sys.argv[2], Path(sys.argv[3])
    path.parent.mkdir(parents=True, exist_ok=True)
    print(fetch(date.fromisoformat(a), date.fromisoformat(b), path))
