# Runbooks — running the sites on the PC

Everything here is for the home PC: Windows with WSL Ubuntu, one systemd
**user** unit per site, code in `~/funwithdata` (busmap: `~/bus-map-prototype`),
logs in `~/run-logs/`. Nothing here is for a Mac, and nothing here touches
the clinic/leahmass units or their tunnel — those have their own procedures
and are never restarted from these pages.

| Situation | Runbook |
|---|---|
| One site is down or erroring | [site-down.md](site-down.md) |
| The PC rebooted / Windows restarted | [pc-rebooted.md](pc-rebooted.md) |
| Disk full, writes failing | [disk-full.md](disk-full.md) |
| Sites work locally but not publicly | [tunnel-down.md](tunnel-down.md) |
| Restore a database from backup | [restore-db.md](restore-db.md) |
| Rotate a secret / API token | [rotate-secret.md](rotate-secret.md) |
| Rebuild everything on a new PC | [rebuild-new-pc.md](rebuild-new-pc.md) |
| Merge/deploy/port the bus race (web, Streamlit, iOS) | [bus-race-deploy.md](bus-race-deploy.md) |

## Deploy and roll back (the normal path)

```bash
cd ~/funwithdata
ops/deploy.sh buses            # fetch, fast-forward, restart only buses, health-check
ops/deploy.sh buses --dry-run  # show the plan, change nothing
ops/deploy.sh buses --rollback # back to the commit from before the last deploy
```

Sites: `hub buses busmap supermarkets supermarket2 mapping nadlan nadlan2
flights flights-api planes govmap other weather weather-streamlit nachalot`. The script refuses anything else, refuses a
dirty or diverged checkout (including assume-unchanged / skip-worktree
files, which hide changes from `git status`; cleanliness is re-checked
immediately before the merge and before every reset), restarts only that
site's unit, and rolls itself back if the health gate keeps failing. The
health gate is strict: exactly HTTP 200 locally and publicly (redirects
are not followed, so a 302 fails), the body must match that site's own
anchored marker (exact `ok` / `{"ok": true}`, the busmap and nadlan2 page
titles, supermarket2's `/api/pipeline` status object), and the restart
must be real — `MainPID` / `ActiveEnterTimestamp` must change, so the
health of the old process cannot pass the gate.

The rollback point (`~/.local/state/funwithdata-deploy/<site>.previous`)
is written only after HEAD actually changes: after a successful merge on
deploy, after a successful reset on rollback. A failed merge, a failed
reset, and a no-op deploy (already at `origin/main` — restart and health
check only) all leave the recorded rollback point untouched. Before HEAD
moves, the script writes a pending marker
(`~/.local/state/funwithdata-deploy/<site>.pending`) and clears it only
once the site is healthy or safely back where it started. If a run is
interrupted or leaves the site unhealthy, the marker stays and the next
deploy/rollback of that site refuses: check the checkout HEAD and the
unit yourself, fix what is wrong, then remove the marker and re-run. Do
not just delete it to make the error go away.

`DEPLOY_*` environment overrides (repo/state/lock/health timing) exist
for the stub tests and are refused unless `DEPLOY_TEST_MODE=1`, so a
stray variable can never silently redirect a real deploy.

One shared checkout serves every site except busmap, so a deploy — or a
rollback reset — also changes the code other units will load at their
next restart, whenever that happens: a manual restart, `Restart=always`
after a crash, or `ziondata-health.timer`, which checks every 3 minutes
and restarts a site after repeated failed checks. The deploy lock does
not stop the health timer, so during a deploy the timer can restart the
site being deployed, or another site straight onto the new shared code
before its own deploy and health gate. Deploy one site, watch it, then
move on — do not restart everything at once to "pick up" a change unless
you mean to. For a change you want to watch closely, stop the timer
first, deploy and verify, then start it again, and do not leave it
stopped:

```bash
systemctl --user stop ziondata-health.timer
ops/deploy.sh buses
systemctl --user start ziondata-health.timer
```

## The site table

| Site | Unit | Port | Local health | Public |
|---|---|---|---|---|
| hub | `ziondata-hub` | 8790 | `http://127.0.0.1:8790/api/health` | https://ziondata.link |
| buses | `ziondata-buses` | 8720 | `http://127.0.0.1:8720/_stcore/health` | https://bus.ziondata.link |
| busmap | `ziondata-busmap` | 8795 | `http://127.0.0.1:8795/` | https://bus2.ziondata.link |
| supermarkets | `ziondata-supermarkets` | 8730 | `http://127.0.0.1:8730/_stcore/health` | https://supermarkets.ziondata.link |
| supermarket2 | `ziondata-supermarket2` | 8800 | `http://127.0.0.1:8800/api/pipeline` | https://supermarket2.ziondata.link |
| mapping | `ziondata-mapping-aliyah` | 8740 | `http://127.0.0.1:8740/_stcore/health` | https://mappingaliya.ziondata.link |
| nadlan | `nadlan` | 8760 | `http://127.0.0.1:8760/_stcore/health` | https://nadlan.ziondata.link |
| nadlan2 | `ziondata-nadlan2` | 8785 | `http://127.0.0.1:8785/` | https://nadlan2.ziondata.link |
| flights | `ziondata-flights` | 8770 | `http://127.0.0.1:8770/_stcore/health` | https://flights.ziondata.link |
| flights-api | `ziondata-flights-api` | 8765 | `http://127.0.0.1:8765/api/health` | https://flights.ziondata.link/api/health |
| planes | `ziondata-planes` | 8750 | `http://127.0.0.1:8750/api/health` | https://planes.ziondata.link |
| other | `ziondata-other` | 8810 | `http://127.0.0.1:8810/_stcore/health` | https://other.ziondata.link |
| govmap | `ziondata-govmap` | 8820 | `http://127.0.0.1:8820/api/health` | https://govmap.ziondata.link |
| weather | `ziondata-weather` | 8832 | `http://127.0.0.1:8832/api/health` | https://weather.ziondata.link |
| weather-streamlit | `ziondata-weather-streamlit` | 8831 | `http://127.0.0.1:8831/_stcore/health` | https://weather-app.ziondata.link |
| nachalot | `ziondata-nachalot` | 8840 | `http://127.0.0.1:8840/api/health` | https://nachalot.ziondata.link |
| core api (not a site) | Docker compose, no unit | 8805 | `http://127.0.0.1:8805/health` | loopback only |

Quick status of everything:

```bash
systemctl --user list-units 'ziondata-*' 'nadlan*' --no-pager
tail -n 20 ~/run-logs/alerts.log
bash ~/funwithdata/ops/drift-check.sh   # installed units == repos, no drop-ins
```

Shared backend (B1–B7 state table in `ops/README.md`): Basket Map
(towns + stores), buses and the sky units read ziondata-core on
127.0.0.1:8805 with their old sources as fallback. The core import
timers (`ziondata-supermarkets-import.timer` hourly,
`ziondata-property-import.timer` daily) are units from the core repo;
`ziondata-other` runs `apps/other_open_data` and is not deployed by
`ops/deploy.sh` yet. Every setting lives in the base unit files — if you
find a `<unit>.d/*.conf` drop-in, that is drift, not configuration.
