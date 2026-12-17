"""Build data/israeli_registry.json: every Israeli (4X-) registration in the public
ADS-B Exchange aircraft database, with type, model and owner where it has one.

Run once, then now and then (about 15 MB download):
    python3.11 tools/fetch_aircraft_db.py
"""

from __future__ import annotations

import gzip
import json
import urllib.request
from datetime import UTC, datetime
from pathlib import Path

URL = "https://downloads.adsbexchange.com/downloads/basic-ac-db.json.gz"
# Shared data file, read by both the planes and flights apps (see sky/israel.py).
OUT = Path.home() / "funwithdata-data" / "israeli_registry.json"


def main() -> None:
    req = urllib.request.Request(URL, headers={"User-Agent": "sky-over-israel/1.0"})
    with urllib.request.urlopen(req, timeout=180) as resp:
        raw = resp.read()
    rows = []
    for line in gzip.decompress(raw).decode("utf-8").splitlines():
        if not line.strip():
            continue
        rec = json.loads(line)
        reg = rec.get("reg") or ""
        if not reg.startswith("4X-"):
            continue
        rows.append(
            {
                "hex": (rec.get("icao") or "").lower(),
                "reg": reg,
                "type": rec.get("short_type") or None,
                "model": rec.get("model") or None,
                "owner": rec.get("ownop") or None,
                "year": rec.get("year") or None,
                "military": bool(rec.get("mil")),
            }
        )
    rows = [r for r in rows if r["hex"]]
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(
        json.dumps(
            {
                "source": "ADS-B Exchange basic aircraft database",
                "fetched": datetime.now(UTC).isoformat(timespec="seconds"),
                "count": len(rows),
                "with_owner": sum(1 for r in rows if r["owner"]),
                "aircraft": rows,
            },
            ensure_ascii=False,
            indent=1,
        ),
        encoding="utf-8",
    )
    print(f"wrote {len(rows)} Israeli registrations to {OUT}")


if __name__ == "__main__":
    main()
