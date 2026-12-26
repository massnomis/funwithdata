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

## Deploy and roll back (the normal path)

```bash
cd ~/funwithdata
ops/deploy.sh buses            # fetch, fast-forward, restart only buses, health-check
ops/deploy.sh buses --dry-run  # show the plan, change nothing
ops/deploy.sh buses --rollback # back to the commit from before the last deploy
```

Sites: `hub buses busmap supermarkets supermarket2 mapping nadlan nadlan2
flights flights-api planes`. The script refuses anything else, refuses a
dirty or diverged checkout, records the previous commit outside the repo
(`~/.local/state/funwithdata-deploy/<site>.previous`), restarts only that
site's unit, checks it on its local port and at its public hostname, and
rolls itself back if either check keeps failing.

One shared checkout serves every site except busmap, so a deploy also
updates the code other units will load at their next restart. Deploy one
site, watch it, then move on — do not restart everything at once to "pick
up" a change unless you mean to.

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

Quick status of everything:

```bash
systemctl --user list-units 'ziondata-*' 'nadlan*' --no-pager
tail -n 20 ~/run-logs/alerts.log
```
