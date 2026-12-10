"""Fetch parcel polygons for every gush/chelka pair in one settlement.

    python -m pipeline.parcels 5000          # Tel Aviv-Yafo

Source: the public GET endpoint behind over.org.il's nadlan project,
    https://www.over.org.il/api/nadlan/parcel/{gush}/{chelka}/geometry?suffix=0
The site documents its GET endpoints as public. Its anonymous limit is 300 requests a
minute, so this client paces itself to REQUEST_INTERVAL and backs off on 429 using the
Retry-After header.

Output: .cache/parcels/{settlement_code}.jsonl, one line per parcel, appended as it
arrives. A rerun skips every parcel already present, so an interrupted run resumes.
Parcels the register does not know come back as status 404 and are kept, so the
coverage gap is visible in the output rather than hidden.
"""

from __future__ import annotations

import json
import sys
import time
from datetime import UTC, datetime
from pathlib import Path

import pandas as pd
import requests

from . import fetch as F
from . import runlog

API = "https://www.over.org.il/api/nadlan/parcel"
USER_AGENT = "funwithdata-israel-real-estate/1.0 (open-data audit)"
REQUEST_INTERVAL = 0.4  # seconds between requests: about 150 a minute, well under the 300 limit
MAX_ATTEMPTS = 6
OUT_DIR = F.CACHE / "parcels"


def distinct_parcels(settlement_code: str) -> pd.DataFrame:
    """Every gush/chelka pair the archive has for one settlement, in a stable order."""
    usecols = ["settlement_code", "gush", "chelka"]
    frame = pd.read_csv(
        F.ARCHIVE_FILE,
        dtype=str,
        keep_default_na=False,
        encoding="utf-8-sig",
        usecols=usecols,
    )
    subset = frame[frame["settlement_code"].eq(settlement_code)][["gush", "chelka"]]
    return (
        subset.drop_duplicates()
        .sort_values(["gush", "chelka"], key=lambda s: s.astype(int))
        .reset_index(drop=True)
    )


def _done_keys(path: Path) -> set[tuple[str, str]]:
    if not path.exists():
        return set()
    keys = set()
    with path.open(encoding="utf-8") as f:
        for line in f:
            rec = json.loads(line)
            keys.add((rec["gush"], rec["chelka"]))
    return keys


def _summarise(item: dict, target: str) -> dict:
    """Keep what the deals need from one parcel item: its polygon, point and neighbourhoods."""
    ident = item.get("identity", {})
    addresses = ident.get("addresses") or []
    neighbourhoods = sorted({a["neighbourhood"] for a in addresses if a.get("neighbourhood")})
    geometry = item.get("geometry")  # a GeoJSON string, or None when the register has no shape
    return {
        "settlement_code": str((ident.get("settlement") or {}).get("code", "")),
        "settlement": (ident.get("settlement") or {}).get("name"),
        "point": ident.get("point"),
        "neighbourhoods": neighbourhoods,
        "geojson": geometry if isinstance(geometry, str) else None,
        "legal_area": item.get("legal_area"),
        "matches_target": str((ident.get("settlement") or {}).get("code", "")) == target,
    }


def fetch_one(session: requests.Session, gush: str, chelka: str, target: str) -> dict:
    """One call returns the settlement and the polygon together.

    Gush and chelka are not unique on their own: the same pair can exist in two towns.
    A parcel is only kept when the API's settlement equals the archive's settlement
    for the deal, so a polygon from another town never gets attached.
    """
    url = f"{API}/{gush}/{chelka}"
    record = {"gush": gush, "chelka": chelka, "target": target, "retrieved_at": None}
    for attempt in range(MAX_ATTEMPTS):
        try:
            r = session.get(
                url,
                params={"geometry": "true", "suffix": 0},
                headers={"User-Agent": USER_AGENT},
                timeout=60,
            )
        except requests.RequestException as exc:
            record.update(status="error", detail=str(exc)[:200])
            time.sleep(min(60, 2**attempt))
            continue
        record["retrieved_at"] = datetime.now(UTC).isoformat(timespec="seconds")
        if r.status_code == 200:
            items = r.json().get("data", [])
            if not items:
                record.update(status="not_found", items=0)
                return record
            summaries = [_summarise(it, target) for it in items]
            match = next((s for s in summaries if s["matches_target"]), None)
            if match is None:
                record.update(
                    status="other_settlement",
                    items=len(items),
                    other=summaries[0]["settlement_code"],
                )
                return record
            record.update(status="ok", items=len(items), **match)
            return record
        if r.status_code == 429:
            time.sleep(float(r.headers.get("Retry-After", 60)))
            continue
        if r.status_code >= 500:
            time.sleep(min(60, 2**attempt))
            continue
        record.update(status=f"http_{r.status_code}")
        return record
    record.update(status="gave_up")
    return record


def run(settlement_code: str) -> dict:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out = OUT_DIR / f"{settlement_code}.jsonl"
    wanted = distinct_parcels(settlement_code)
    done = _done_keys(out)
    todo = [
        (g, c) for g, c in zip(wanted["gush"], wanted["chelka"], strict=True) if (g, c) not in done
    ]
    print(
        f"{settlement_code}: {len(wanted):,} parcels, {len(done):,} already fetched, {len(todo):,} to go",
        flush=True,
    )

    session = requests.Session()
    started = time.time()
    with out.open("a", encoding="utf-8") as f:
        for i, (gush, chelka) in enumerate(todo, 1):
            t0 = time.time()
            record = fetch_one(session, gush, chelka, settlement_code)
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
            f.flush()
            if record["status"] in ("error", "gave_up") or record["status"].startswith("http_"):
                runlog.beat(
                    f"parcel {gush}/{chelka}: {record['status']} {record.get('detail', '')}".rstrip()
                )
            if i % 250 == 0:
                rate = i / (time.time() - started) * 60
                runlog.beat(f"  {i:,}/{len(todo):,} ({rate:.0f}/min)")
            spare = REQUEST_INTERVAL - (time.time() - t0)
            if spare > 0:
                time.sleep(spare)

    counts: dict[str, int] = {}
    with out.open(encoding="utf-8") as f:
        for line in f:
            status = json.loads(line)["status"]
            counts[status] = counts.get(status, 0) + 1
    return {"settlement": settlement_code, "parcels": len(wanted), "by_status": counts}


if __name__ == "__main__":
    if len(sys.argv) < 2:
        raise SystemExit("usage: python -m pipeline.parcels <settlement_code>")
    runlog.install(f"parcels {sys.argv[1]}")
    result = run(sys.argv[1])
    runlog.done()
    print(result, flush=True)
