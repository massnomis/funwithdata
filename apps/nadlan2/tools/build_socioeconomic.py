"""CBS socio-economic cluster of localities and local councils, for the town pages.

Source: "אשכול כלכלי חברתי של מועצות מקומיות ויישובים לשנת 2019" on data.gov.il (National
Digital Agency), published from the Central Bureau of Statistics. The clusters run from 1
(lowest) to 10 (highest). This list is the 2019 release.

The list covers localities and local councils. Cities are not in it, so towns such as
Jerusalem or Haifa have no cluster here. Names and symbols agree with towns.json for every
matched town; the builder checks this and stops if they do not.

Writes data/socioeconomic.json. Fetches the data.gov.il datastore API, read-only and
unauthenticated, unless a saved copy is given with --source.

Run:  python3 nadlan2/tools/build_socioeconomic.py [--source cluster2019.json]
"""

from __future__ import annotations

import argparse
import json
import urllib.parse
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
SITE = HERE.parent
TOWNS = SITE / "data" / "towns.json"
OUT = SITE / "data" / "socioeconomic.json"
RESOURCE = "7c860e04-9f8d-41c2-9f24-6249958d2081"
API = "https://data.gov.il/api/3/action/datastore_search"
PAGE = 1000


def fetch_records() -> list[dict]:
    recs, offset = [], 0
    while True:
        q = urllib.parse.urlencode({"resource_id": RESOURCE, "limit": PAGE, "offset": offset})
        with urllib.request.urlopen(f"{API}?{q}", timeout=60) as r:
            batch = json.load(r)["result"]["records"]
        recs += batch
        if len(batch) < PAGE:
            return recs
        offset += PAGE


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", type=Path, help="a saved JSON list of the datastore records")
    args = ap.parse_args()
    recs = json.loads(args.source.read_text(encoding="utf-8")) if args.source else fetch_records()

    towns = {str(t["code"]): t for t in json.loads(TOWNS.read_text(encoding="utf-8"))}
    out, mismatch, unmatched = {}, [], 0
    for r in recs:
        code = str(r["LOCALITY SYMBOL"]).strip()
        cluster = r["ESHKOL 2019"]
        if code not in towns:
            unmatched += 1
            continue
        if str(r["HEBREW NAME OF LOCALITY"]).strip() != str(towns[code]["he"]).strip():
            mismatch.append((code, r["HEBREW NAME OF LOCALITY"], towns[code]["he"]))
            continue
        if not isinstance(cluster, int) or not 1 <= cluster <= 10:
            raise SystemExit(f"unexpected cluster {cluster!r} for {code}")
        out[code] = cluster
    if mismatch:
        raise SystemExit(
            f"names disagree with towns.json for {len(mismatch)} codes, e.g. {mismatch[:3]}"
        )

    body = {
        "year": 2019,
        "scale": {"lowest": 1, "highest": 10},
        "source": "Central Bureau of Statistics, socio-economic cluster of localities and local councils, 2019 list, via data.gov.il.",
        "note": "A cluster describes the place, not the homes in it. Cities are not in this list.",
        "towns": out,
    }
    OUT.write_text(json.dumps(body, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    print(
        f"records={len(recs)} matched={len(out)} not_in_towns={unmatched} size={OUT.stat().st_size / 1024:.1f} KB"
    )


if __name__ == "__main__":
    main()
