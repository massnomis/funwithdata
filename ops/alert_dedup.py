"""Alert dedup decision harness (dry-run first, no network, stdlib only).

The health checker emits incident events; this module decides, per event,
whether an alert should be sent or suppressed, so one incident produces one
page, an hourly reminder while it persists, an immediate page on severity
escalation, and one resolved message. It never sends anything itself and
knows no destination: a sender consumes the decisions and must pass each
decision's idempotency_key to the receiving channel so a retried send is
recognised as the same alert.

State is a small JSON file written atomically (temp file + rename in the
same directory). A corrupt or unknown-version state file fails closed:
AlertStateError is raised and nothing is decided, rather than risking an
alert storm from a forgotten history.

Event shape (dict / JSON object):
    service     str, e.g. "ziondata-buses"
    check       str, e.g. "health-endpoint"
    severity    "warning" | "critical"
    status      "firing" | "resolved"
    observed_at int epoch seconds
    event_id    optional str; a replayed event_id is suppressed
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import tempfile

STATE_VERSION = 1
DEFAULT_COOLDOWN_S = 3600
DEFAULT_FLAP_WINDOW_S = 900
MAX_SEEN_EVENT_IDS = 1000
_SEVERITY_RANK = {"warning": 1, "critical": 2}


class AlertStateError(Exception):
    """State file is corrupt or of an unknown version; fail closed."""


class AlertEventError(ValueError):
    """An incoming event does not match the documented shape."""


def _empty_state() -> dict:
    return {"version": STATE_VERSION, "episodes": {}, "tombstones": {},
            "seen_event_ids": []}


def load_state(path: str) -> dict:
    if not os.path.exists(path):
        return _empty_state()
    try:
        with open(path, encoding="utf-8") as fh:
            state = json.load(fh)
    except (OSError, json.JSONDecodeError) as exc:
        raise AlertStateError(f"alert state unreadable: {path}: {exc}") from exc
    if (not isinstance(state, dict)
            or state.get("version") != STATE_VERSION
            or not isinstance(state.get("episodes"), dict)
            or not isinstance(state.get("tombstones"), dict)
            or not isinstance(state.get("seen_event_ids"), list)):
        raise AlertStateError(
            f"alert state has unknown shape/version: {path}; "
            "refusing to decide (fail closed, no alert storm)")
    return state


def save_state(path: str, state: dict) -> None:
    directory = os.path.dirname(os.path.abspath(path))
    os.makedirs(directory, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=directory, prefix=".alert-state-",
                               suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            json.dump(state, fh, indent=2, sort_keys=True)
            fh.write("\n")
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, path)
    except BaseException:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise


def _validate(event) -> dict:
    if not isinstance(event, dict):
        raise AlertEventError(f"event is not an object: {event!r}")
    out = {}
    for field in ("service", "check"):
        value = event.get(field)
        if (not isinstance(value, str) or not value.strip()
                or len(value) > 128
                or any(ord(c) < 32 for c in value)):
            raise AlertEventError(f"event {field} invalid: {value!r}")
        out[field] = value.strip()
    if event.get("severity") not in _SEVERITY_RANK:
        raise AlertEventError(f"event severity invalid: {event.get('severity')!r}")
    out["severity"] = event["severity"]
    if event.get("status") not in ("firing", "resolved"):
        raise AlertEventError(f"event status invalid: {event.get('status')!r}")
    out["status"] = event["status"]
    observed = event.get("observed_at")
    if not isinstance(observed, int) or isinstance(observed, bool) or observed < 0:
        raise AlertEventError(f"event observed_at invalid: {observed!r}")
    out["observed_at"] = observed
    event_id = event.get("event_id")
    if event_id is not None and (not isinstance(event_id, str)
                                 or not event_id or len(event_id) > 256):
        raise AlertEventError(f"event event_id invalid: {event_id!r}")
    out["event_id"] = event_id
    return out


def fingerprint(service: str, check: str) -> str:
    return hashlib.sha256(f"{service}\0{check}".encode()).hexdigest()[:16]


def _decision(event, fp, action, reason, episode=None, kind=None):
    first_seen = episode["first_seen"] if episode else None
    escalations = episode["escalations"] if episode else 0
    key = None
    if action == "send":
        key = f"{fp}:{first_seen}:{kind}:{escalations}"
    return {
        "action": action,
        "reason": reason,
        "service": event["service"],
        "check": event["check"],
        "severity": event["severity"],
        "status": event["status"],
        "observed_at": event["observed_at"],
        "fingerprint": fp,
        "idempotency_key": key,
        "episode_first_seen": first_seen,
        "episode_age_s": (event["observed_at"] - first_seen
                          if first_seen is not None else None),
        "escalations": escalations,
        "flap_count": episode["flaps"] if episode else 0,
    }


def decide(state: dict, raw_event, cooldown_s: int = DEFAULT_COOLDOWN_S,
           flap_window_s: int = DEFAULT_FLAP_WINDOW_S) -> dict:
    """Apply one event to state (in memory) and return the decision."""
    event = _validate(raw_event)
    fp = fingerprint(event["service"], event["check"])
    now = event["observed_at"]

    if event["event_id"] is not None:
        if event["event_id"] in state["seen_event_ids"]:
            ep = state["episodes"].get(fp)
            return _decision(event, fp, "suppress", "replay_event_id", ep)
        state["seen_event_ids"].append(event["event_id"])
        del state["seen_event_ids"][:-MAX_SEEN_EVENT_IDS]

    episode = state["episodes"].get(fp)

    if event["status"] == "resolved":
        if episode is None:
            reason = ("duplicate_resolved" if fp in state["tombstones"]
                      else "unknown_resolved")
            return _decision(event, fp, "suppress", reason)
        if now < episode["last_seen"]:
            return _decision(event, fp, "suppress", "stale_event", episode)
        decision = _decision(event, fp, "send", "resolved", episode,
                             kind="resolved")
        state["tombstones"][fp] = {"resolved_at": now,
                                    "flaps": episode["flaps"]}
        del state["episodes"][fp]
        return decision

    # status == "firing"
    if episode is None:
        tomb = state["tombstones"].pop(fp, None)
        flaps = 0
        if tomb is not None and now - tomb["resolved_at"] <= flap_window_s:
            flaps = tomb["flaps"] + 1
        episode = {"service": event["service"], "check": event["check"],
                   "severity": event["severity"], "first_seen": now,
                   "last_seen": now, "last_sent_at": now,
                   "escalations": 0, "flaps": flaps}
        state["episodes"][fp] = episode
        reason = "refire_flapping" if flaps else "first_firing"
        return _decision(event, fp, "send", reason, episode, kind="firing")

    if now < episode["last_seen"]:
        return _decision(event, fp, "suppress", "stale_event", episode)
    episode["last_seen"] = now

    if _SEVERITY_RANK[event["severity"]] > _SEVERITY_RANK[episode["severity"]]:
        episode["severity"] = event["severity"]
        episode["escalations"] += 1
        episode["last_sent_at"] = now
        return _decision(event, fp, "send", "severity_escalation", episode,
                         kind="escalation")
    if now - episode["last_sent_at"] >= cooldown_s:
        episode["escalations"] += 1
        episode["last_sent_at"] = now
        return _decision(event, fp, "send", "reminder_after_cooldown",
                         episode, kind="reminder")
    return _decision(event, fp, "suppress", "duplicate_within_cooldown",
                     episode)


def evaluate_events(events, state_path: str, dry_run: bool = False,
                    cooldown_s: int = DEFAULT_COOLDOWN_S) -> list:
    """Decide a batch. Validates all events before mutating anything.

    dry_run=True decides against a copy of the state and writes nothing:
    the state file (or its absence) is left exactly as found.
    """
    validated = [_validate(e) for e in events]
    state = load_state(state_path)
    decisions = [decide(state, e, cooldown_s=cooldown_s) for e in validated]
    if not dry_run:
        save_state(state_path, state)
    return decisions


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        description="Decide alert sends/suppressions for incident events. "
                    "Sends nothing itself; prints decisions as JSON.")
    parser.add_argument("--events", required=True,
                        help="JSON file containing a list of events")
    parser.add_argument("--state", required=True, help="state JSON path")
    parser.add_argument("--dry-run", action="store_true",
                        help="decide without persisting state")
    parser.add_argument("--cooldown", type=int, default=DEFAULT_COOLDOWN_S,
                        help="reminder cooldown seconds (default 3600)")
    args = parser.parse_args(argv)
    try:
        with open(args.events, encoding="utf-8") as fh:
            events = json.load(fh)
        if not isinstance(events, list):
            raise AlertEventError("events file must contain a JSON list")
        decisions = evaluate_events(events, args.state,
                                    dry_run=args.dry_run,
                                    cooldown_s=args.cooldown)
    except (OSError, json.JSONDecodeError, AlertEventError,
            AlertStateError) as exc:
        print(f"alert_dedup: {exc}", file=sys.stderr)
        return 2
    json.dump(decisions, sys.stdout, indent=2)
    sys.stdout.write("\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
