# Runbook: one site is down

Work in WSL on the PC. Replace `buses` / `ziondata-buses` / `8720` with the
site from the table in [README.md](README.md). Restart a site only through
its unit — a copy started by hand cannot take the port while the unit runs,
and a killed process comes back by itself.

## 1. Is it the app, or only the public route?

```bash
curl -fsS http://127.0.0.1:8720/_stcore/health   # local: is the process up?
curl -fsS https://bus.ziondata.link/_stcore/health  # public: can visitors reach it?
systemctl --user status ziondata-buses --no-pager
```

- Local fails, public fails → the app/unit. Continue below.
- Local works, public fails → the tunnel. Go to [tunnel-down.md](tunnel-down.md).
- Both work but the data is old → not a restart problem. Check
  `tail ~/run-logs/ziondata-freshness.log` and the upstream feed; restarting
  does not fix a stale feed.
- Basket Map / buses / sky data old or falling back → check core before
  restarting the site: `curl -fsS http://127.0.0.1:8805/health`, the
  import timers (`systemctl --user list-timers
  'ziondata-*-import.timer'`), and the site log for `shadow:`/fallback
  lines. The apps serve their file/Stride/legacy fallback while core is
  down, so this is degraded, not down; restarting the site does not fix
  core. Never paste the core token into a unit file to "fix" a 401 —
  it lives in `~/.config/funwithdata/core.env` (see
  [rotate-secret.md](rotate-secret.md)).

## 2. Read the log before restarting

```bash
tail -n 100 ~/run-logs/buses.log
journalctl --user -u ziondata-buses -n 100 --no-pager
tail -n 20 ~/run-logs/alerts.log
```

Note the first error, not the last: a traceback at startup (bad import,
missing file, port already in use) tells you whether a restart can help.

- "address already in use" → something else holds the port:
  `ss -ltnp | grep 8720`. Stop the stray process only if you recognise it
  as your own manual copy; never kill a process you cannot identify.
- Crash loop (unit restarting every few seconds) → the code or its config
  is broken. If this started right after a deploy, roll back (step 4)
  instead of restarting again.

## 3. Restart just that unit

```bash
systemctl --user restart ziondata-buses
sleep 5
curl -fsS http://127.0.0.1:8720/_stcore/health
curl -fsS https://bus.ziondata.link/_stcore/health
```

Streamlit sites can take tens of seconds to answer after a restart; retry
the local check a few times before declaring failure. The health timer
(`ziondata-health.timer`) also restarts a site after repeated failed
checks, so give it a few minutes if nobody is waiting.

## 4. If a deploy broke it, roll back

```bash
cd ~/funwithdata
ops/deploy.sh buses --rollback
```

This returns the checkout to the commit recorded before the last deploy,
restarts only that unit, and health-checks locally and publicly. Running
it again toggles forward. If it refuses because a `.pending` marker
exists in `~/.local/state/funwithdata-deploy/`, a previous deploy or
rollback did not settle: read the marker (it names the from/to commits),
check the checkout HEAD and the unit, fix what is wrong, and only then
remove the marker and re-run — do not delete it just to clear the error.
If the rollback is also unhealthy, the problem
is probably not the code: check disk space ([disk-full.md](disk-full.md)),
then the tunnel, then whether an upstream data file or database is
missing/corrupt ([restore-db.md](restore-db.md)).

## 5. Confirm and record

- Open the public page on a phone-width screen and check it shows real,
  current data — a health endpoint answering is not the same as the site
  working.
- Note what happened (time, site, cause, fix) wherever you keep ops notes,
  especially if the health timer restarted it before you looked.
