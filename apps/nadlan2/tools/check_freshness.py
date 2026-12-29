"""Freshness check for the bundled deal data: is deals_through too old?

The trust line on every page shows the deals-through date, but nothing
noticed if a refresh stopped happening. This is the small check health
monitoring can call: it reads ``data/meta.json``, prints one JSON line,
and exits 0 when fresh, 1 when stale, 2 when the meta file is missing,
unreadable or impossible (for example a deals-through date in the
future). The live wiring is the hub's interpret_data (same 120-day
limit), judged every 3 minutes by ops/data_freshness.py through the
existing alert log/hook; this script stays the standalone drill.

The default limit is 120 days. The Tax Authority records lag reality:
the current snapshot was retrieved 2026-12-08 with deals through
2026-09-17, an 82-day lag on the day it was fetched, and the hub
already calls the snapshot stale 30 days after retrieval. 82 + 30
plus a small margin is 120, so a normal monthly refresh never trips
this, and a missed one does. ops/data_freshness.py alerts on both
archive_retrieved age (30 days) and this deals-through age, because a
fresh retrieval can still carry an unmoving archive.

Usage:
    python3 tools/check_freshness.py [--meta PATH] [--max-age-days N]
                                     [--today YYYY-MM-DD]
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import date
from pathlib import Path

DEFAULT_META = Path(__file__).resolve().parent.parent / "data" / "meta.json"
DEFAULT_MAX_AGE_DAYS = 120


def check(meta: dict, today: date, max_age_days: int = DEFAULT_MAX_AGE_DAYS) -> dict:
    """Judge one meta document. Raises ValueError on impossible input."""
    raw = meta.get("deals_through")
    if not isinstance(raw, str):
        raise ValueError("meta.json has no deals_through date")
    try:
        through = date.fromisoformat(raw)
    except ValueError:
        raise ValueError(f"deals_through is not an ISO date: {raw!r}") from None
    age = (today - through).days
    if age < 0:
        raise ValueError(f"deals_through {raw} is in the future (today {today})")
    return {
        "ok": age <= max_age_days,
        "deals_through": raw,
        "age_days": age,
        "max_age_days": max_age_days,
        "archive_retrieved": meta.get("archive_retrieved"),
        "latest_full_year": meta.get("latest_full_year"),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Nadlan data freshness check")
    parser.add_argument("--meta", type=Path, default=DEFAULT_META)
    parser.add_argument("--max-age-days", type=int, default=DEFAULT_MAX_AGE_DAYS)
    parser.add_argument("--today", type=date.fromisoformat, default=date.today())
    args = parser.parse_args(argv)
    try:
        meta = json.loads(args.meta.read_text(encoding="utf-8"))
        if not isinstance(meta, dict):
            raise ValueError("meta.json is not a JSON object")
        result = check(meta, args.today, args.max_age_days)
    except (OSError, ValueError) as exc:
        print(json.dumps({"ok": False, "error": str(exc)}))
        return 2
    print(json.dumps(result))
    return 0 if result["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
