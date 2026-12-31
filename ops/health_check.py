"""Hourly health check for the ziondata.link sites, run hourly on the host.

Each run checks every app twice over: its local port on 127.0.0.1 (is the process up?)
and its public hostname through the Cloudflare tunnel (can visitors reach it?). A check
that fails is tried once more after a short pause, so one slow answer is not an alert.

Alerts go out only when something changes: a site goes down, or comes back. While a
site stays down, the alert repeats every REPEAT_HOURS. Every run writes one line to the
log. The state between runs is kept in STATE_PATH.

Alert routes (all optional except the Mac notification, which is always sent):
- a macOS notification with a sound (Notification Centre on this Mac);
- HEALTH_IMESSAGE_TO: an iMessage to this phone number or Apple ID, sent by Messages.app
  on this Mac with the account already signed in there, so it reaches the iPhone;
- HEALTH_ALERT_CMD: any command; the alert text arrives on its standard input.

Standard library only, Python 3.11 or newer.

Usage:
    python3.11 ops/health_check.py            # one run, alerts on changes
    python3.11 ops/health_check.py --dry-run  # print results, change nothing, alert nobody
    python3.11 ops/health_check.py --test-alert  # send a test alert through every route
"""

from __future__ import annotations

import argparse
import json
import os
import shlex
import subprocess
import sys
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

HOME = Path.home()
STATE_PATH = Path(
    os.environ.get(
        "HEALTH_STATE",
        HOME / "Library" / "Application Support" / "funwithdata-health" / "state.json",
    )
)
LOG_PATH = Path(os.environ.get("HEALTH_LOG", HOME / "Library" / "Logs" / "funwithdata-health.log"))
TIMEOUT = float(os.environ.get("HEALTH_TIMEOUT", "20"))
RETRY_PAUSE = float(os.environ.get("HEALTH_RETRY_PAUSE", "30"))
REPEAT_HOURS = float(os.environ.get("HEALTH_REPEAT_HOURS", "6"))
USER_AGENT = "ziondata-health-check/1.0"


@dataclass(frozen=True)
class Check:
    """One URL to fetch. `expect` is a byte string the body must contain (empty: any body)."""

    site: str
    kind: str  # "local" or "public"
    url: str
    expect: bytes = b""


# Ports and hostnames as in HANDOFF.md section 2. Streamlit apps answer /_stcore/health
# with "ok"; the plain servers (hub, planes, Sky Radar API, govmap) answer
# /api/health with {"ok": true}.
SITES = [
    # name, local port, local health path, public hostname
    ("Front page", 8790, "/api/health", "ziondata.link"),
    ("Buses", 8720, "/_stcore/health", "bus.ziondata.link"),
    ("Supermarkets", 8730, "/_stcore/health", "supermarkets.ziondata.link"),
    ("Mapping Aliyah", 8740, "/_stcore/health", "mappingaliya.ziondata.link"),
    # The title marker proves the served page is Mapping Aliyah's own (title,
    # first-screen shell, link preview), not bare Streamlit after a restart
    # with no session yet -- /_stcore/health answers "ok" either way. Local
    # only: the public page may be edge-cached and mask a fresh restart.
    ("Mapping Aliyah title", 8740, "/", None),
    ("Sky over Israel", 8750, "/api/health", "planes.ziondata.link"),
    ("Property prices", 8760, "/_stcore/health", "nadlan.ziondata.link"),
    ("Sky Radar", 8770, "/_stcore/health", "flights.ziondata.link"),
    ("Sky Radar API", 8765, "/api/health", "flights.ziondata.link"),
    # Canonical secondary sites: local ports/health paths from ops/systemd units.
    ("Nadlan", 8785, "/", "nadlan2.ziondata.link"),
    ("Basket Map", 8800, "/api/health", "supermarket2.ziondata.link"),
    ("Bus Map", 8795, "/healthz", "bus2.ziondata.link"),
    ("GovMap Explorer", 8820, "/api/health", "govmap.ziondata.link"),
    ("Other open data", 8810, "/_stcore/health", "other.ziondata.link"),
    ("Weather", 8832, "/api/health", "weather.ziondata.link"),
    ("Nachalot", 8840, "/api/health", "nachalot.ziondata.link"),
    ("Weather Streamlit", 8831, "/_stcore/health", "weather-app.ziondata.link"),
]


def expected_body(path: str) -> bytes:
    if path.endswith("/_stcore/health"):
        return b"ok"
    if path.endswith("/api/health"):
        # Basket Map answers {"status": "ok"}; hub/planes/flights/govmap {"ok": true}.
        return b'"ok"'
    if path.endswith("/healthz"):
        return b'"ok": true'
    return b"Nadlan"  # static Nadlan home page title/brand


def default_checks() -> list[Check]:
    checks = []
    for name, port, path, host in SITES:
        expect = expected_body(path)
        if name == "Mapping Aliyah title":
            # Title sits in <head>, inside probe's first 4096 bytes; the
            # shell marker itself is ~9k in. Bare Streamlit fails this.
            expect = b"<title>Mapping Aliyah</title>"
        if port is not None:
            checks.append(Check(name, "local", f"http://127.0.0.1:{port}{path}", expect))
        if host is None:
            continue  # local-only check (see SITES); no public twin
        # Through the tunnel: the same health path, so a cached front page can't hide a dead app.
        checks.append(Check(name, "public", f"https://{host}{path}", expect))
    return checks


def probe(check: Check, timeout: float = TIMEOUT) -> str | None:
    """Return None when the check passes, or a short reason when it fails."""
    req = urllib.request.Request(check.url, headers={"User-Agent": USER_AGENT})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:  # noqa: S310 (fixed URLs)
            body = resp.read(4096)
            if resp.status != 200:
                return f"HTTP {resp.status}"
    except urllib.error.HTTPError as err:
        return f"HTTP {err.code}"
    except urllib.error.URLError as err:
        reason = err.reason
        if isinstance(reason, ConnectionRefusedError):
            return "not running (connection refused)"
        return f"unreachable ({reason})"
    except TimeoutError:
        return f"no answer in {timeout:g}s"
    except OSError as err:
        return f"error ({err})"
    if check.expect and check.expect not in body:
        return "answered, but not as expected (another app on this port?)"
    return None


def run_checks(
    checks: list[Check], retry_pause: float = RETRY_PAUSE, timeout: float = TIMEOUT
) -> dict[str, str | None]:
    """Probe every check; retry the failures once after `retry_pause` seconds."""
    results = {c.url: probe(c, timeout) for c in checks}
    failed = [c for c in checks if results[c.url]]
    if failed and retry_pause > 0:
        time.sleep(retry_pause)
        for c in failed:
            results[c.url] = probe(c, timeout)
    return results


def site_failures(checks: list[Check], results: dict[str, str | None]) -> dict[str, list[str]]:
    """Group failures by site: {"Buses": ["public: HTTP 502"], ...}. Healthy sites are absent."""
    out: dict[str, list[str]] = {}
    for c in checks:
        reason = results.get(c.url)
        if reason:
            out.setdefault(c.site, []).append(f"{c.kind}: {reason}")
    return out


def load_state(path: Path = STATE_PATH) -> dict:
    try:
        return json.loads(path.read_text())
    except (FileNotFoundError, json.JSONDecodeError):
        return {"down": {}}


def save_state(state: dict, path: Path = STATE_PATH) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(state, indent=2, ensure_ascii=False))
    tmp.replace(path)


def decide(
    state: dict, failures: dict[str, list[str]], now: float, repeat_hours: float = REPEAT_HOURS
) -> tuple[dict, list[str]]:
    """Compare this run with the last one. Return the new state and the alert lines to send.

    state["down"] maps a site to {"since": epoch, "alerted": epoch}.
    """
    down = dict(state.get("down", {}))
    lines: list[str] = []
    for site, reasons in failures.items():
        why = "; ".join(reasons)
        if site not in down:
            down[site] = {"since": now, "alerted": now}
            lines.append(f"{site} is down: {why}")
        elif now - down[site]["alerted"] >= repeat_hours * 3600:
            hours = (now - down[site]["since"]) / 3600
            down[site] = {**down[site], "alerted": now}
            lines.append(f"{site} is still down after {hours:.0f} h: {why}")
    for site in list(down):
        if site not in failures:
            minutes = (now - down[site]["since"]) / 60
            took = f"{minutes / 60:.1f} h" if minutes >= 90 else f"{minutes:.0f} min"
            lines.append(f"{site} is back up (was down about {took})")
            del down[site]
    return {"down": down, "last_run": now}, lines


def notify_mac(title: str, text: str) -> None:
    # Text goes in as an argument, never into the AppleScript source.
    script = [
        "on run argv",
        'display notification (item 1 of argv) with title (item 2 of argv) sound name "Basso"',
        "end run",
    ]
    args = ["osascript"]
    for line in script:
        args += ["-e", line]
    subprocess.run([*args, text, title], check=False, timeout=30)


def notify_imessage(to: str, text: str) -> None:
    script = [
        "on run argv",
        'tell application "Messages"',
        "set svc to 1st account whose service type = iMessage",
        "send (item 1 of argv) to participant (item 2 of argv) of svc",
        "end tell",
        "end run",
    ]
    args = ["osascript"]
    for line in script:
        args += ["-e", line]
    subprocess.run([*args, text, to], check=False, timeout=60)


def notify_cmd(cmd: str, text: str) -> None:
    subprocess.run(shlex.split(cmd), input=text.encode(), check=False, timeout=60)


def send_alert(lines: list[str]) -> None:
    title = "ziondata.link"
    text = "\n".join(lines)
    routes = [("mac", lambda: notify_mac(title, text))]
    if to := os.environ.get("HEALTH_IMESSAGE_TO"):
        routes.append(("imessage", lambda: notify_imessage(to, f"{title}: {text}")))
    if cmd := os.environ.get("HEALTH_ALERT_CMD"):
        routes.append(("cmd", lambda: notify_cmd(cmd, f"{title}: {text}")))
    for name, send in routes:
        try:
            send()
        except (OSError, subprocess.SubprocessError) as err:
            log(f"alert via {name} failed: {err}")


def log(line: str) -> None:
    stamp = datetime.now(UTC).astimezone().strftime("%Y-%m-%d %H:%M:%S")
    LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    with LOG_PATH.open("a") as fh:
        fh.write(f"{stamp} {line}\n")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--dry-run", action="store_true", help="print only; no state, no alerts")
    parser.add_argument("--test-alert", action="store_true", help="send a test alert and stop")
    args = parser.parse_args(argv)

    if args.test_alert:
        send_alert(["Test alert from the hourly health check. Nothing is down."])
        print("test alert sent")
        return 0

    checks = default_checks()
    results = run_checks(checks)
    failures = site_failures(checks, results)

    if args.dry_run:
        for c in checks:
            print(
                f"{'FAIL' if results[c.url] else 'ok  '} {c.site:16} {c.kind:6} {c.url}"
                + (f"  -> {results[c.url]}" if results[c.url] else "")
            )
        return 1 if failures else 0

    state, lines = decide(load_state(), failures, time.time())
    save_state(state)
    if lines:
        send_alert(lines)
    summary = (
        "all ok"
        if not failures
        else "DOWN " + " | ".join(f"{site}: {'; '.join(r)}" for site, r in failures.items())
    )
    log(f"{summary} ({len(checks)} checks){' -> alerted' if lines else ''}")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
