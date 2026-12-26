"""Download the deal archive and the CBS locality table, and record what was fetched.

    python -m pipeline.fetch            # writes .cache/archive.csv and manifest entries

Sources
- Deal archive: "עסקאות נדל"ן — רשות המסים (מיסוי מקרקעין)", kept by the civic project
  over.org.il as an append-only history of a public gov.il search page. Its own
  metadata gives no separate licence; the records are public gov.il data. The download endpoint documented at
  /api/append/{id}/download.csv returns the whole archive; a settlement filter is
  ignored by that endpoint, so the file is always complete.
- CBS localities 2023: data.gov.il datastore, resource d47a54ff-87f0-44b3-b33a-f284c0c38e5a
  (Central Bureau of Statistics, open data).

Every download writes its size, SHA-256 and time to .cache/manifest.json, so a later
build can say exactly which bytes it used.
"""

from __future__ import annotations

import hashlib
import json
import sys
import time
from datetime import UTC, datetime
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / ".cache"
ARCHIVE_ID = "fd06f5ae-8a4f-4120-b275-8a514ad23499"
ARCHIVE_URL = f"https://www.over.org.il/api/append/{ARCHIVE_ID}/download.csv"
ARCHIVE_SCHEMA_URL = f"https://www.over.org.il/api/append/{ARCHIVE_ID}/schema"
CBS_RESOURCE = "d47a54ff-87f0-44b3-b33a-f284c0c38e5a"
DATASTORE = "https://data.gov.il/api/3/action/datastore_search"
USER_AGENT = "funwithdata-israel-real-estate/1.0 (open-data audit)"
ARCHIVE_FILE = CACHE / "archive.csv"
CBS_FILE = CACHE / "cbs_localities_raw.json"


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _manifest_add(entry: dict) -> None:
    path = CACHE / "manifest.json"
    entries = json.loads(path.read_text(encoding="utf-8")) if path.exists() else []
    entries.append(entry)
    path.write_text(json.dumps(entries, ensure_ascii=False, indent=2), encoding="utf-8")


def _check_archive(path: Path, schema: dict) -> None:
    """The downloaded CSV must hold about as many rows as the schema claims.

    A truncated or gutted download otherwise replaces the good archive and
    every later build quietly loses deals."""
    total = schema.get("total")
    if not isinstance(total, int) or total <= 0:
        raise RuntimeError("archive schema carried no row total; refusing the download")
    with path.open("rb") as f:
        rows = sum(1 for _ in f) - 1  # header
    if rows < 0.99 * total:
        raise RuntimeError(f"archive download truncated: {rows} rows vs schema total {total}")


def fetch_archive(session: requests.Session | None = None) -> dict:
    http = session or requests.Session()
    CACHE.mkdir(exist_ok=True)
    schema = http.get(ARCHIVE_SCHEMA_URL, headers={"User-Agent": USER_AGENT}, timeout=60).json()
    started = time.time()
    tmp = ARCHIVE_FILE.with_suffix(".part")
    with http.get(
        ARCHIVE_URL, headers={"User-Agent": USER_AGENT}, stream=True, timeout=(30, 900)
    ) as r:
        r.raise_for_status()
        with tmp.open("wb") as out:
            for block in r.iter_content(chunk_size=1 << 20):
                out.write(block)
    _check_archive(tmp, schema)
    tmp.replace(ARCHIVE_FILE)
    entry = {
        "source": "over.org.il archive",
        "url": ARCHIVE_URL,
        "retrieved_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "bytes": ARCHIVE_FILE.stat().st_size,
        "sha256": _sha256(ARCHIVE_FILE),
        "seconds": round(time.time() - started),
        "schema_total_rows": schema.get("total"),
        "schema_table": schema.get("table"),
        "schema_last_seen_column": schema.get("last_seen_column"),
    }
    _manifest_add(entry)
    return entry


def fetch_cbs(session: requests.Session | None = None) -> list[dict]:
    http = session or requests.Session()
    rows, offset = [], 0
    while True:
        r = http.get(
            DATASTORE,
            params={"resource_id": CBS_RESOURCE, "limit": 1000, "offset": offset},
            headers={"User-Agent": USER_AGENT},
            timeout=60,
        )
        r.raise_for_status()
        result = r.json()["result"]
        rows += result["records"]
        offset += 1000
        if offset >= result["total"]:
            break
    CACHE.mkdir(exist_ok=True)
    CBS_FILE.write_text(json.dumps(rows, ensure_ascii=False), encoding="utf-8")
    _manifest_add(
        {
            "source": "CBS localities 2023 (data.gov.il)",
            "url": f"{DATASTORE}?resource_id={CBS_RESOURCE}",
            "retrieved_at": datetime.now(UTC).isoformat(timespec="seconds"),
            "records": len(rows),
            "sha256": _sha256(CBS_FILE),
        }
    )
    return rows


if __name__ == "__main__":
    if "--cbs-only" not in sys.argv:
        print(fetch_archive())
    print(f"{len(fetch_cbs())} CBS localities")
