# Status wording — one voice for chips, logs and phone alerts

`ops/status_text.py` is the single source for operations status sentences.
Use it instead of hand-writing status text in the hub, health check or
alert hook, so every surface says the same thing.

## Rules

- Words plus shape, never colour alone: OK / Needs attention / Down /
  Old data / Not checked.
- Always carry the age in plain words: "checked 5 minutes ago",
  "last updated 3 hours ago; treat times as out of date".
- Never show placeholder junk (`undefined`, `None`, `nan`): the module
  turns missing values into "no check yet" / "time unknown", and a
  future timestamp into "clock looks wrong".
- Phone alerts: short title (`Down: Bus Map`), one body sentence, one
  next step. Nothing else fits a lock screen.
- English and Hebrew strings live side by side in the module. Which
  language is the default is Samuel's decision (see the Hebrew/RTL
  decision packet); callers pass `lang=` explicitly until then.
  `text_direction(lang)` gives the `dir=` value; Latin site names are
  bidi-isolated inside Hebrew sentences automatically.

## Examples

- `OK — Bus Map, checked 2 minutes ago.`
- `Old data — Basket Map, last updated 3 hours ago; treat times as out of date.`
- `Not checked — Hub, no check yet.`
- Alert: title `Down: Hub`, body `Down — Hub, checked 5 minutes ago.
  Check the service status on the PC.`

## Wiring (after Samuel approves the PR)

1. Copy `ops/status_text.py` + `ops/tests/test_status_text.py` into a
   fresh worktree from current main; run
   `python -m pytest ops/tests/test_status_text.py -q` with the PC venv.
2. Point the alert hook at `alert_text(...)` and the hub/health log at
   `status_line(...)` in the same PR or a follow-up; no new dependency
   (standard library only), no restart needed for the module itself.
3. Verify on a phone-width capture that chips show words + age, and
   send one test alert to confirm lock-screen length.
