"""Data-freshness check: is each site's data new, not only its process up?

Run every 3 minutes by ziondata-health.timer, after the process checks in
health_restart.sh. For every site in apps/hub/sites.json that publishes a
``data_url``, fetch that document from the site's local port and judge its age
with the hub's own ``interpret_data`` (one set of thresholds, shared with what
visitors see on the front page: buses 10 min, flights 20 min, supermarkets
36 h, property prices 30 days from archive retrieval and 120 days from the
visitor-visible deals-through date, mapping 120 days, planes 90 s, and the
feed/pipeline flags for bus2 and supermarket2).

A stale or degraded site alerts once, then again every
FRESHNESS_REPEAT_HOURS (default 6) while it stays stale, and once more when
it recovers. Alerts append to ~/run-logs/alerts.log and call
~/run-logs/alert-hook.sh if executable, exactly like health_restart.sh, with
the event as $1, the site id as $2, detail as $3, ALERT_* in the environment,
and a JSON payload (event, site, detail, age, data time, url, severity) in
ALERT_PAYLOAD and on standard input, ready for a phone channel.

Stale data never restarts anything: restarting a site does not fix an
upstream feed, and a restart loop would hide the real problem.

A site whose freshness document cannot be fetched, or carries no timestamp,
is "unknown": logged every run, and alerted once it has stayed unknown for
FRESHNESS_UNKNOWN_AFTER_MIN (default 30) minutes, then repeated like stale.
Brief unknowns stay silent (the process checks already alert when a site is
down), but a collector that stops publishing must page, not just log, and
"unknown" must never read as "fresh". Flapping is deduped: a recovery inside
FRESHNESS_FLAP_COOLDOWN_MIN (default 60) minutes of the stale alert sends no
recovery and no fresh stale alert if it flips back; the recovery is sent
once the site is still ok after the cooldown.

Standard library only. Usage:
    python3 ops/data_freshness.py            # one run, alerts on changes
    python3 ops/data_freshness.py --dry-run  # print only; no state, no alerts
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import subprocess
import sys
import time
import urllib.request
from datetime import UTC, datetime
from pathlib import Path
from urllib.parse import urlsplit

ROOT = Path(__file__).resolve().parent.parent
SITES_JSON = Path(os.environ.get("FRESHNESS_SITES_JSON", ROOT / "apps" / "hub" / "sites.json"))
STATE_PATH = Path(
    os.environ.get("FRESHNESS_STATE", Path.home() / "run-logs" / "freshness-state.json")
)
LOG_PATH = Path(
    os.environ.get("FRESHNESS_LOG", Path.home() / "run-logs" / "ziondata-freshness.log")
)
ALERT_LOG = Path(os.environ.get("ALERT_LOG", Path.home() / "run-logs" / "alerts.log"))
ALERT_HOOK = Path(os.environ.get("ALERT_HOOK", Path.home() / "run-logs" / "alert-hook.sh"))
REPEAT_HOURS = float(os.environ.get("FRESHNESS_REPEAT_HOURS", "6"))
TIMEOUT = float(os.environ.get("FRESHNESS_TIMEOUT", "8"))
# Local ports from ops/README.md. The data_url path is kept; only the origin
# changes, so the check does not depend on the tunnel. Sites missing here
# (new ones) are checked at their public data_url until added.
# A card can publish another site's document: the legacy buses card shows the
# core bus feed live on bus2. Follow the document's host, not the card's port.
HOST_PORTS = {"bus2.ziondata.link": 8795}
LOCAL_PORTS = {
    "buses": 8720,
    "supermarkets": 8730,
    "mappingaliya": 8740,
    "planes": 8750,
    "nadlan": 8760,
    "flights": 8770,
    "nadlan2": 8785,
    "hotstreets": 8785,  # same nadlan2 meta.json document (/#/streets view)
    "busmap": 8795,
    "supermarket2": 8800,
    "govmap": 8820,
    "weather": 8832,
    "nachalot": 8840,
    "mcp": 8815,
}
ALERTABLE = {"stale", "degraded"}
UNKNOWN_AFTER_MIN = float(os.environ.get("FRESHNESS_UNKNOWN_AFTER_MIN", "30"))
FLAP_COOLDOWN_MIN = float(os.environ.get("FRESHNESS_FLAP_COOLDOWN_MIN", "60"))


def _interpret_data():
    """The hub's interpret_data, loaded by path so thresholds never drift."""
    spec = importlib.util.spec_from_file_location("hub_serve", ROOT / "apps" / "hub" / "serve.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.interpret_data


def local_url(site: dict) -> str:
    url = site["data_url"]
    parts = urlsplit(url)
    host = (parts.hostname or "").lower()
    port = HOST_PORTS.get(host, LOCAL_PORTS.get(site.get("id", "")))
    if port is None or os.environ.get("FRESHNESS_BASE") == "public":
        return url
    return f"http://127.0.0.1:{port}{parts.path}" + (f"?{parts.query}" if parts.query else "")


def fetch(url: str, timeout: float = TIMEOUT) -> dict | None:
    req = urllib.request.Request(url, headers={"User-Agent": "ziondata-health-check/1.0"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            if resp.status != 200:
                return None
            doc = json.loads(resp.read(1_000_000).decode("utf-8"))
    except Exception:
        return None
    return doc if isinstance(doc, dict) else None


def classify(site: dict, doc: dict | None, now: datetime, interpret) -> dict:
    """One site's freshness: status ok|stale|degraded|unknown, plus detail."""
    url = local_url(site)
    if doc is None:
        return {"site": site["id"], "status": "unknown", "url": url,
                "detail": "freshness document did not answer", "age_s": None, "data_at": None}
    info = interpret(doc, now)
    age, note = info.get("data_age_s"), info.get("data_note") or ""
    if info.get("data_stale"):
        status = "stale"
    elif info.get("data_degraded"):
        status = "degraded"
    elif age is None and not info.get("data_label"):
        return {"site": site["id"], "status": "unknown", "url": url,
                "detail": f"no data timestamp ({note or 'unreadable'})",
                "age_s": None, "data_at": info.get("data_at")}
    else:
        status = "ok"
    detail = note or status
    if age is not None:
        detail = f"data age {age / 3600:.1f} h; {detail}" if age >= 3600 else \
            f"data age {max(age, 0) / 60:.0f} min; {detail}"
    return {"site": site["id"], "status": status, "url": url, "detail": detail,
            "age_s": age, "data_at": info.get("data_at")}


def decide(state: dict, results: list[dict], now: float,
           repeat_hours: float = REPEAT_HOURS) -> tuple[dict, list[dict]]:
    """Compare with the last run. Return (new state, alert payloads to send)."""
    sites = dict(state.get("sites", {}))
    alerts = []
    for r in results:
        prev = sites.get(r["site"], {})
        entry = {"status": r["status"], "since": prev.get("since", now),
                 "alerted": prev.get("alerted")}
        if r["status"] != prev.get("status"):
            entry["since"] = now
        alerted = prev.get("alerted")
        if r["status"] in ALERTABLE:
            due = not alerted or now - alerted >= repeat_hours * 3600
            # Flap dedupe: brief ok between stale runs does not re-page
            # inside the cooldown; the 6 h repeat still applies after it.
            if due and alerted and prev.get("status") == "ok" and \
                    now - alerted < FLAP_COOLDOWN_MIN * 60:
                due = False
            if due:
                entry["alerted"] = now
                alerts.append({**r, "event": "stale", "severity": "warning"})
        elif r["status"] == "unknown":
            persistent = now - entry["since"] >= UNKNOWN_AFTER_MIN * 60
            due = persistent and (not alerted or
                                  now - alerted >= repeat_hours * 3600)
            if due:
                entry["alerted"] = now
                alerts.append({**r, "event": "unknown", "severity": "warning",
                               "detail": f"freshness unknown for "
                                         f"{(now - entry['since']) / 60:.0f} min; "
                                         f"{r['detail']}"})
        elif r["status"] == "ok" and alerted:
            if now - alerted >= FLAP_COOLDOWN_MIN * 60:
                entry["alerted"] = None
                alerts.append({**r, "event": "recovery", "severity": "info",
                               "detail": f"data fresh again; {r['detail']}"})
            # else: keep alerted; recovery (or a deduped re-stale) is
            # decided on a later run once the cooldown has passed.
        sites[r["site"]] = entry
    return {"sites": sites, "last_run": now}, alerts


def send_alert(payload: dict, now: float) -> None:
    stamp = datetime.fromtimestamp(now, UTC).astimezone().strftime("%Y-%m-%d %H:%M:%S")
    body = {
        "event": payload["event"], "site": payload["site"], "detail": payload["detail"],
        "status": payload["status"], "age_s": payload["age_s"], "data_at": payload["data_at"],
        "url": payload["url"], "severity": payload["severity"], "time": stamp,
        "source": "ziondata-data-freshness",
    }
    text = json.dumps(body, ensure_ascii=False)
    try:
        ALERT_LOG.parent.mkdir(parents=True, exist_ok=True)
        with ALERT_LOG.open("a") as fh:
            fh.write(f"{stamp} ALERT {body['event']} unit={body['site']} "
                     f"detail=\"{body['detail']}\"\n")
    except OSError:
        pass
    if os.access(ALERT_HOOK, os.X_OK):
        env = {**os.environ, "ALERT_EVENT": body["event"], "ALERT_UNIT": body["site"],
               "ALERT_URL": body["url"], "ALERT_DETAIL": body["detail"],
               "ALERT_TIME": stamp, "ALERT_PAYLOAD": text}
        try:
            with (ALERT_LOG.parent / "alert-hook.log").open("a") as log_fh:
                subprocess.run([str(ALERT_HOOK), body["event"], body["site"], body["detail"]],
                               input=text.encode(), env=env, stdout=log_fh,
                               stderr=subprocess.STDOUT, timeout=10, check=False)
        except (OSError, subprocess.SubprocessError):
            pass  # a broken hook never breaks the health check


def log(line: str, now: float) -> None:
    stamp = datetime.fromtimestamp(now, UTC).astimezone().strftime("%Y-%m-%d %H:%M:%S")
    try:
        LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
        with LOG_PATH.open("a") as fh:
            fh.write(f"{stamp} {line}\n")
    except OSError:
        pass


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--dry-run", action="store_true", help="print only; no state, no alerts")
    parser.add_argument("--only", help="check one site id only")
    parser.add_argument("--now", type=float, help="epoch seconds to judge ages at (drills/tests)")
    args = parser.parse_args(argv)

    now = args.now if args.now is not None else time.time()
    now_dt = datetime.fromtimestamp(now, UTC)
    sites = [s for s in json.loads(SITES_JSON.read_text())["sites"] if s.get("data_url")]
    if args.only:
        sites = [s for s in sites if s["id"] == args.only]
    interpret = _interpret_data()
    results = [classify(s, fetch(local_url(s)), now_dt, interpret) for s in sites]

    bad = [r for r in results if r["status"] in ALERTABLE]
    if args.dry_run:
        for r in results:
            print(f"{r['status']:8} {r['site']:14} {r['detail']}  ({r['url']})")
        return 1 if bad else 0

    try:
        state = json.loads(STATE_PATH.read_text())
    except (OSError, ValueError):
        state = {}
    state, alerts = decide(state, results, now)
    STATE_PATH.parent.mkdir(parents=True, exist_ok=True)
    tmp = STATE_PATH.with_suffix(".tmp")
    tmp.write_text(json.dumps(state, indent=2))
    tmp.replace(STATE_PATH)
    for payload in alerts:
        send_alert(payload, now)
    summary = "; ".join(f"{r['site']}={r['status']}" for r in results)
    log(f"{summary}{' -> alerted ' + ','.join(a['site'] for a in alerts) if alerts else ''}", now)
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
