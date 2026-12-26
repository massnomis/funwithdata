"""Fill in 4X- registration owners from airport-data.com into the shared owners file.

The ADS-B Exchange database (fetch_aircraft_db.py) carries an owner for almost no
Israeli registration. airport-data.com has an Owner block per registration page,
so this walks every 4X- registration in the shared registry, slowly, and keeps
owner and country only (never the address) in
~/funwithdata-data/israeli_owners.json (read by sky/israel.py for both apps).

Respect the source: the user agent identifies this tool, requests are paced
seconds apart, a 429 backs off, and a 403 is a stop signal — the run ends
instead of waiting and retrying. Check the site's terms/robots before running.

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
UA = "funwithdata-owners/1.0 (+https://planes.ziondata.link; owner lookup for Israeli registrations)"
SHARED = Path.home() / "funwithdata-data"
REGISTRY = SHARED / "israeli_registry.json"
OUT = SHARED / "israeli_owners.json"
GAP_S = 8.0  # seconds between requests (plus jitter); the site blocks bursts (429, then 403)
RETRY_S = 90  # wait after a 429/5xx before asking for the same registration again


def _cell(segment: str, label: str) -> str | None:
    m = re.search(rf">{label}</td>\s*<td>\s*(.*?)\s*</td>", segment, re.S)
    if not m:
        return None
    text = re.sub(r"\s+", " ", re.sub(r"<[^>]+>", " ", m.group(1))).strip(" ,")
    return text or None


def parse_page(page: str) -> dict | None:
    """Owner and country from the registration page, or None if it has no owner block.

    The address cell is read only to derive the country; the address itself is
    never returned or stored.
    """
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
    return {"owner": owner, "country": country}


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
        owners = json.loads(OUT.read_text(encoding="utf-8")).get("owners", {})
    except (FileNotFoundError, ValueError):
        return {}
    for entry in owners.values():  # drop addresses stored by older runs
        if isinstance(entry, dict):
            entry.pop("address", None)
    return owners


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
        if res.get("status") == "blocked":
            # 403 is the site saying stop. End the run; do not wait and retry.
            print("403 from airport-data.com: stopping. Do not rerun until allowed.", flush=True)
            save(owners)
            return
        attempt = 0
        while res.get("status") not in ("ok", "missing") and attempt < 3:
            attempt += 1
            wait = RETRY_S * attempt
            print(f"  {reg}: {res.get('status')}, waiting {wait}s", flush=True)
            time.sleep(wait)
            res = fetch(reg)
            if res.get("status") == "blocked":
                print("403 from airport-data.com: stopping. Do not rerun until allowed.", flush=True)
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
