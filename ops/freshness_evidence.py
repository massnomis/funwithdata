#!/usr/bin/env python3
"""Read-only freshness + health-cycle timing evidence capture.

Records, in plain words, how old each site's data is and how long a
health/freshness capture cycle takes, so "is it fresh, and is the check
itself keeping up?" can be answered from evidence instead of memory.

Honesty rules (the point of this tool):
- A site is called "fresh" only when a usable data timestamp exists AND
  a per-site freshness limit was supplied AND the age is within it.
- Missing, unparseable, or future-dated timestamps are "unknown",
  never fresh. No limit supplied is also "unknown" (age is still shown).
- Fetch failures are "unknown" with the error named, never fresh.
- Only loopback URLs may be fetched (127.0.0.1 / localhost / ::1), so a
  run on the PC measures the local services, not the public tunnel, and
  can never call an outside API. Redirects off loopback are refused.
- Nothing is written unless --output is given; nothing is restarted,
  deleted, or modified. Standard library only.

Input (--input sites.json): a list, or {"sites": [...]}, of entries:
  {"name": "example", "url": "http://127.0.0.1:8785/data/meta.json",
   "limit_hours": 24}
  {"name": "other", "timestamp": "2026-12-29T06:00:00Z",
   "limit_seconds": 900}
"url" entries are fetched (timed) and the data timestamp is read from
the JSON document; "timestamp" entries use the supplied value directly.
Set each limit from that site's real update cadence: without a limit
the tool reports the age but refuses to call the site fresh.

Exit codes: 0 = every site fresh and cycle within budget;
1 = any site stale/unknown or cycle over budget; 2 = bad input/usage.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime, timezone

TIMESTAMP_FIELDS = (
    "built_at", "generated_at", "updated_at", "data_as_of", "as_of",
    "timestamp", "last_updated", "refreshed_at",
)
LOOPBACK_HOSTS = {"127.0.0.1", "localhost", "::1"}
MAX_BYTES = 1_000_000
FUTURE_SKEW_SECONDS = 300  # small clock skew is clamped; beyond = unknown
DEFAULT_CYCLE_SECONDS = 180.0  # the existing 3-minute health cycle


# --- timestamps -----------------------------------------------------------

def parse_timestamp(value):
    """Return (aware datetime, note) or (None, reason). Never guesses."""
    if value is None or value == "":
        return None, "no timestamp"
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        try:
            return datetime.fromtimestamp(value, tz=timezone.utc), "epoch seconds"
        except (OverflowError, OSError, ValueError):
            return None, "epoch timestamp out of range"
    if not isinstance(value, str):
        return None, "timestamp is not text or a number"
    text = value.strip()
    try:
        parsed = datetime.fromisoformat(text.replace("Z", "+00:00"))
    except ValueError:
        return None, "timestamp %r is not ISO 8601" % text
    if parsed.tzinfo is None:
        note = "date only, read as midnight UTC" if len(text) == 10 \
            else "no timezone in timestamp, read as UTC"
        return parsed.replace(tzinfo=timezone.utc), note
    return parsed.astimezone(timezone.utc), ""


def extract_timestamp(payload, field=None):
    """Find a data timestamp in a fetched JSON document, or (None, why)."""
    if not isinstance(payload, dict):
        return None, "document is not a JSON object"
    scopes = [payload]
    for key in ("meta", "data"):
        if isinstance(payload.get(key), dict):
            scopes.append(payload[key])
    fields = (field,) if field else TIMESTAMP_FIELDS
    for scope in scopes:
        for name in fields:
            if name in scope:
                when, note = parse_timestamp(scope[name])
                if when is not None:
                    return when, ("from field %r" % name +
                                  (("; " + note) if note else ""))
                return None, "field %r: %s" % (name, note)
    return None, "no timestamp field (%s) in document" % "/".join(fields)


# --- classification + plain words -----------------------------------------

def human_age(seconds):
    seconds = max(0, int(round(seconds)))
    if seconds < 60:
        return "%d second%s" % (seconds, "" if seconds == 1 else "s")
    minutes = seconds // 60
    if minutes < 60:
        return "%d minute%s" % (minutes, "" if minutes == 1 else "s")
    hours = minutes // 60
    if hours < 48:
        return "%d hour%s" % (hours, "" if hours == 1 else "s")
    days = hours // 24
    return "%d day%s" % (days, "" if days == 1 else "s")


def classify(age_seconds, limit_seconds):
    """fresh / stale / unknown. Unknown is the default, never fresh."""
    if age_seconds is None:
        return "unknown"
    if limit_seconds is None or limit_seconds <= 0:
        return "unknown"
    return "fresh" if age_seconds <= limit_seconds else "stale"


def site_wording(result):
    name = result["name"]
    if result["status"] == "fresh":
        return "%s: updated %s ago - fresh (limit %s)." % (
            name, human_age(result["age_seconds"]),
            human_age(result["limit_seconds"]))
    if result["status"] == "stale":
        return "%s: updated %s ago - STALE (limit %s)." % (
            name, human_age(result["age_seconds"]),
            human_age(result["limit_seconds"]))
    if result["age_seconds"] is not None:
        return ("%s: updated %s ago - age known but no freshness limit "
                "set, so not called fresh." % (
                    name, human_age(result["age_seconds"])))
    return "%s: data age unknown (%s) - do not treat as fresh." % (
        name, result["reason"] or "no usable timestamp")


def cycle_wording(cycle):
    took = cycle["seconds"]
    budget = cycle["budget_seconds"]
    pct = (100.0 * took / budget) if budget > 0 else 0.0
    if took <= budget:
        return ("Health capture cycle took %.2fs of the %.0fs cycle "
                "(%.1f%%), leaving %.2fs headroom." % (
                    took, budget, pct, budget - took))
    return ("Health capture cycle took %.2fs, OVER the %.0fs cycle "
            "budget by %.2fs - checks are falling behind." % (
                took, budget, took - budget))


# --- fetching (loopback only) ----------------------------------------------

def validate_local_url(url):
    parts = urllib.parse.urlsplit(url)
    if parts.scheme not in ("http", "https"):
        raise ValueError("only http/https loopback URLs allowed: %r" % url)
    if (parts.hostname or "").lower() not in LOOPBACK_HOSTS:
        raise ValueError(
            "refusing non-loopback URL %r: this tool only measures "
            "local services" % url)
    return url


class _LoopbackRedirectHandler(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        validate_local_url(newurl)  # raises ValueError off loopback
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def fetch_json(url, timeout=10.0, opener=None):
    """GET a loopback JSON document. Returns (payload, elapsed_seconds)."""
    validate_local_url(url)
    request = urllib.request.Request(
        url, headers={"User-Agent": "freshness-evidence/1"})
    open_fn = opener.open if opener is not None else \
        urllib.request.build_opener(_LoopbackRedirectHandler()).open
    started = time.monotonic()
    with open_fn(request, timeout=timeout) as response:
        body = response.read(MAX_BYTES + 1)
    elapsed = time.monotonic() - started
    if len(body) > MAX_BYTES:
        raise ValueError("document larger than %d bytes" % MAX_BYTES)
    return json.loads(body.decode("utf-8")), elapsed


# --- capture ----------------------------------------------------------------

def _limit_seconds(entry):
    if entry.get("limit_seconds") is not None:
        return float(entry["limit_seconds"])
    if entry.get("limit_hours") is not None:
        return float(entry["limit_hours"]) * 3600.0
    return None


def capture_site(entry, now, fetcher=fetch_json, timeout=10.0):
    result = {"name": str(entry.get("name") or "(unnamed)"),
              "status": "unknown", "age_seconds": None,
              "limit_seconds": _limit_seconds(entry),
              "fetch_seconds": None, "reason": "", "source": ""}
    when, note = None, ""
    try:
        if entry.get("url"):
            payload, elapsed = fetcher(entry["url"], timeout=timeout)
            result["fetch_seconds"] = round(elapsed, 3)
            result["source"] = entry["url"]
            when, note = extract_timestamp(
                payload, entry.get("timestamp_field"))
        elif "timestamp" in entry:
            result["source"] = "supplied timestamp"
            when, note = parse_timestamp(entry["timestamp"])
        else:
            note = "entry has neither url nor timestamp"
    except Exception as exc:  # fetch/parse failure = unknown, never fresh
        note = "%s: %s" % (type(exc).__name__, exc)
    if when is None:
        result["reason"] = note or "no usable timestamp"
        return result
    age = (now - when).total_seconds()
    if age < -FUTURE_SKEW_SECONDS:
        result["reason"] = ("timestamp %s is in the future - clock or "
                            "data problem, age not trusted"
                            % when.isoformat())
        return result
    result["age_seconds"] = max(0.0, age)
    result["data_timestamp"] = when.isoformat()
    result["reason"] = note
    result["status"] = classify(result["age_seconds"],
                                 result["limit_seconds"])
    return result


def build_report(entries, now, cycle_seconds, budget_seconds,
                 fetcher=fetch_json, timeout=10.0):
    sites = [capture_site(e, now, fetcher=fetcher, timeout=timeout)
             for e in entries]
    for site in sites:
        site["wording"] = site_wording(site)
    cycle = {"seconds": round(cycle_seconds, 3),
             "budget_seconds": budget_seconds,
             "within_budget": cycle_seconds <= budget_seconds}
    cycle["wording"] = cycle_wording(cycle)
    ok = cycle["within_budget"] and all(
        s["status"] == "fresh" for s in sites)
    return {"captured_at": now.isoformat(), "sites": sites,
            "cycle": cycle, "ok": ok}


def render_text(report):
    lines = ["Freshness evidence captured %s" % report["captured_at"],
             report["cycle"]["wording"]]
    for site in report["sites"]:
        line = "- " + site["wording"]
        if site["fetch_seconds"] is not None:
            line += " (fetched locally in %.3fs)" % site["fetch_seconds"]
        if site["reason"] and site["status"] != "unknown":
            line += " [%s]" % site["reason"]
        lines.append(line)
    counts = {s: sum(1 for x in report["sites"] if x["status"] == s)
              for s in ("fresh", "stale", "unknown")}
    lines.append("Summary: %d fresh, %d stale, %d unknown." % (
        counts["fresh"], counts["stale"], counts["unknown"]))
    return "\n".join(lines) + "\n"


# --- CLI ----------------------------------------------------------------------

def load_entries(path):
    with open(path, encoding="utf-8") as handle:
        data = json.load(handle)
    entries = data["sites"] if isinstance(data, dict) else data
    if not isinstance(entries, list) or not entries:
        raise ValueError("input must be a non-empty list of sites")
    for entry in entries:
        if not isinstance(entry, dict) or not entry.get("name"):
            raise ValueError("every site entry needs a name: %r" % (entry,))
        if entry.get("url"):
            validate_local_url(entry["url"])
    return entries


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--input", required=True,
                        help="JSON file of sites (see module docstring)")
    parser.add_argument("--now", help="ISO 8601 capture time (default: now)")
    parser.add_argument("--cycle-seconds", type=float,
                        default=DEFAULT_CYCLE_SECONDS,
                        help="health cycle budget (default 180)")
    parser.add_argument("--health-started-at",
                        help="ISO 8601 start of a real health run to time")
    parser.add_argument("--health-finished-at",
                        help="ISO 8601 end of that health run")
    parser.add_argument("--timeout", type=float, default=10.0)
    parser.add_argument("--json", action="store_true")
    parser.add_argument("--output", help="also write the report here")
    args = parser.parse_args(argv)

    try:
        entries = load_entries(args.input)
        if args.now:
            now, note = parse_timestamp(args.now)
            if now is None:
                raise ValueError("--now: %s" % note)
        else:
            now = datetime.now(timezone.utc)
        cycle_seconds = None
        if args.health_started_at or args.health_finished_at:
            started, n1 = parse_timestamp(args.health_started_at)
            finished, n2 = parse_timestamp(args.health_finished_at)
            if started is None or finished is None:
                raise ValueError("health timing: %s %s" % (n1, n2))
            cycle_seconds = (finished - started).total_seconds()
            if cycle_seconds < 0:
                raise ValueError("health run ends before it starts")
    except (OSError, ValueError) as exc:
        print("error: %s" % exc, file=sys.stderr)
        return 2

    started = time.monotonic()
    report = build_report(entries, now, cycle_seconds or 0.0,
                          args.cycle_seconds, timeout=args.timeout)
    if cycle_seconds is None:  # time this capture itself as the cycle
        elapsed = time.monotonic() - started
        report["cycle"] = {"seconds": round(elapsed, 3),
                           "budget_seconds": args.cycle_seconds,
                           "within_budget": elapsed <= args.cycle_seconds}
        report["cycle"]["wording"] = cycle_wording(report["cycle"])
        report["ok"] = report["cycle"]["within_budget"] and all(
            s["status"] == "fresh" for s in report["sites"])

    text = json.dumps(report, indent=2) + "\n" if args.json \
        else render_text(report)
    sys.stdout.write(text)
    if args.output:
        with open(args.output, "w", encoding="utf-8") as handle:
            handle.write(text)
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
