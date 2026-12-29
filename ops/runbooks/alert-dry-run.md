# Alert dedup dry-run + on-call/recovery checklist

`ops/alert_dedup.py` decides whether an incident event should page or be
suppressed. It sends nothing and knows no destination. Wiring a sender
(e.g. the phone alert channel) to its decisions is a separate, approved
step; until then this harness proves the behaviour on fixtures and can be
run in dry-run against recorded events.

## Contract

Input events (JSON list): `service`, `check`, `severity`
(`warning`|`critical`), `status` (`firing`|`resolved`), `observed_at`
(epoch seconds), optional `event_id`.

Decisions (JSON): `action` (`send`|`suppress`), `reason`, and for sends an
`idempotency_key`. A sender must pass that key to the receiving channel so
a retried send is recognised as the same alert.

Behaviour, all fixture-tested in `ops/tests/test_alert_dedup.py`:

- First firing of an episode: send once. Repeats inside the 1-hour
  cooldown: suppressed (`duplicate_within_cooldown`), including across
  checker restarts (state is persisted atomically).
- Still firing after the cooldown: one reminder, new idempotency key.
- Severity rises (warning -> critical): send immediately, cooldown ignored.
- Resolved: send once. Repeat/unknown resolved: suppressed.
- Refire within 15 minutes of resolving: send, marked `refire_flapping`
  with a flap count, so a flapping service is visible, not silent.
- Out-of-order (stale) events and replayed `event_id`s: suppressed, state
  not rewound.
- Corrupt/unknown-version state file: fail closed, exit 2, no decisions —
  a forgotten history must not become an alert storm. Fix by inspecting,
  then deliberately deleting the state file (next firing pages once).

Honest limit: this gives exactly-once *decisions* per episode and a stable
idempotency key per send. Delivery is still at-least-once if a sender
crashes after sending but before recording it; the key is what lets the
receiver dedupe that retry.

## Dry-run (safe anywhere, writes nothing)

```bash
python3 ops/alert_dedup.py --events events.json \
    --state /path/to/alert-state.json --dry-run
```

Without `--dry-run` the state file is updated atomically. Exit 0 = decisions
printed; exit 2 = bad events or corrupt state (message on stderr).

## 07:00 on-call checklist (until phone paging is wired)

1. Read the authoritative health path named in `ops/README` first; do not
   triangulate from dashboards.
2. For each firing episode: note service, check, first-seen age, flap count.
   Age over 1 hour with no reminder sent means the sender is not wired or
   is failing — that is itself the incident.
3. A `refire_flapping` episode: look for restart loops / resource pressure
   before restarting anything; record what you find.
4. After fixing, confirm one `resolved` decision; a second resolved is
   suppressed by design, not a missing message.
5. Log-only alerts are not paging. Until the phone channel is subscribed
   and a sender is wired, a night failure is found at 07:00, not at 03:00.

## Monthly recovery drill (read-only steps first)

1. Run the backup verification step (separate runbook) and record the date.
2. Dry-run this harness against last month's recorded events; confirm the
   send/suppress pattern matches what actually happened.
3. Confirm the state file parses and its episodes match currently-firing
   checks; a mismatch means the checker or the state path moved.
4. Reboot recovery and off-PC restore are separate drills and are NOT
   proven by this runbook; do not mark them done from these steps.
