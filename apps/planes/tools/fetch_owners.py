"""Fill in 4X- registration owners from airport-data.com into the shared owners file.

The ADS-B Exchange database (fetch_aircraft_db.py) carries an owner for almost no
Israeli registration. airport-data.com has an Owner + Address block per registration
page, so this walks every 4X- registration in the shared registry, one request about
every second, and keeps what it finds in ~/funwithdata-data/israeli_owners.json
(read by sky/israel.py for both apps).

Resumable: registrations already in the file are skipped unless --refresh is given
(pass a registration to refresh just that one). Missing pages (404) are recorded as
status "missing" and not retried. Run:
    python3.11 tools/fetch_owners.py            # fill in what is missing
    python3.11 tools/fetch_owners.py --refresh 4X-EKF   # re-fetch one registration
"""

from __future__ import annotations

import json
import random
import re
import sys
import time
import urllib.error
import urllib.request
from datetime import UTC, datetime
from pathlib import Path

URL = "https://www.airport-data.com/aircraft/{reg}.html"
UA = (
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/126 Safari/537.36"
)
SHARED = Path.home() / "funwithdata-data"
REGISTRY = SHARED / "israeli_registry.json"
OUT = SHARED / "israeli_owners.json"
GAP_S = 8.0  # seconds between requests (plus jitter); the site blocks bursts (429, then 403)
RETRY_S = 90  # wait after a 429/5xx before asking for the same registration again
BLOCK_WAIT_S = 900  # a 403 "Access denied" is a temporary block: pause, then try once more


def _cell(segment: str, label: str) -> str | None:
    m = re.search(rf">{label}</td>\s*<td>\s*(.*?)\s*</td>", segment, re.S)
    if not m:
        return None
    text = re.sub(r"\s+", " ", re.sub(r"<[^>]+>", " ", m.group(1))).strip(" ,")
    return text or None


def parse_page(page: str) -> dict | None:
    """Owner, operator and address from the registration page, or None if it has no owner block."""
    i = page.find("<!-- Owner Info -->")
    if i < 0:
        return None
    seg = page[i : i + 4000]
    owner = _cell(seg, "Owner")
    address = _cell(seg, "Address")
    country = None
    if address:
        parts = [p.strip() for p in address.split(",") if p.strip()]
        country = parts[-1] if parts else None
    return {"owner": owner, "address": address, "country": country}


def fetch(reg: str) -> dict:
    try:
        req = urllib.request.Request(URL.format(reg=reg), headers={"User-Agent": UA})
        with urllib.request.urlopen(req, timeout=30) as resp:
            return {"status": "ok", **(parse_page(resp.read().decode("utf-8", "replace")) or {})}
    except urllib.error.HTTPError as exc:
        if exc.code == 404:
            return {"status": "missing"}
        if exc.code == 403:
            return {"status": "blocked"}
        return {"status": f"http_{exc.code}"}
    except Exception:
        return {"status": "error"}


def load() -> dict:
    try:
        return json.loads(OUT.read_text(encoding="utf-8")).get("owners", {})
    except (FileNotFoundError, ValueError):
        return {}


def save(owners: dict) -> None:
    OUT.parent.mkdir(parents=True, exist_ok=True)
    tmp = OUT.with_suffix(".tmp")
    tmp.write_text(
        json.dumps(
            {
                "source": "airport-data.com registration pages",
                "updated": datetime.now(UTC).isoformat(timespec="seconds"),
                "count": len(owners),
                "with_owner": sum(1 for o in owners.values() if o.get("owner")),
                "owners": owners,
            },
            ensure_ascii=False,
            indent=1,
        ),
        encoding="utf-8",
    )
    tmp.replace(OUT)


def main() -> None:
    regs = [a["reg"] for a in json.loads(REGISTRY.read_text(encoding="utf-8"))["aircraft"]]
    owners = load()
    now = datetime.now(UTC).isoformat(timespec="seconds")
    refresh = sys.argv[2:] if len(sys.argv) > 2 and sys.argv[1] == "--refresh" else []
    todo = [
        r
        for r in regs
        if r in refresh or r not in owners or owners[r].get("status") not in ("ok", "missing")
    ]
    print(f"{len(todo)} of {len(regs)} registrations to fetch", flush=True)
    for n, reg in enumerate(todo, 1):
        res = fetch(reg)
        attempt = 0
        while res.get("status") not in ("ok", "missing") and attempt < 3:
            attempt += 1
            wait = BLOCK_WAIT_S if res.get("status") == "blocked" else RETRY_S * attempt
            print(f"  {reg}: {res.get('status')}, waiting {wait}s", flush=True)
            time.sleep(wait)
            res = fetch(reg)
        if res.get("status") == "blocked":
            print("still blocked: stopping, rerun later to resume", flush=True)
            save(owners)
            return
        res["fetched"] = now
        old = owners.get(reg) or {}
        # A missing page on re-check does not erase a known owner.
        owners[reg] = res if res.get("status") == "ok" or not old.get("owner") else old
        if n % 20 == 0 or n == len(todo):
            save(owners)
            got = sum(1 for o in owners.values() if o.get("owner"))
            print(
                f"{n}/{len(todo)} {reg} -> {res.get('owner') or res.get('status')} ({got} owners)",
                flush=True,
            )
        time.sleep(GAP_S * random.uniform(0.7, 1.4))
    save(owners)
    got = sum(1 for o in owners.values() if o.get("owner"))
    print(f"done: {got} registrations with an owner, of {len(owners)} checked", flush=True)


if __name__ == "__main__":
    main()
