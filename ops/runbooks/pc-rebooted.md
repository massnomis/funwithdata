# Runbook: the PC rebooted

The sites run in WSL Ubuntu on the Windows PC. After a Windows restart,
nothing serves until Windows is signed in and WSL has started; the
scheduled task "WSL keep-alive Ubuntu-24.04" starts Linux at sign-in and
the systemd user units start with it (lingering is enabled for the user).

## 1. Get WSL up

1. Sign in to Windows. If the sites are still down after a few minutes,
   open a terminal and start WSL by hand:

   ```powershell
   wsl -d Ubuntu-24.04
   ```

2. In WSL, confirm systemd user units are running:

   ```bash
   systemctl --user list-units 'ziondata-*' 'nadlan*' --no-pager
   loginctl show-user "$USER" -p Linger   # expect Linger=yes
   ```

## 2. Check every site, local then public

```bash
for u in \
  http://127.0.0.1:8790/api/health \
  http://127.0.0.1:8720/_stcore/health \
  http://127.0.0.1:8795/ \
  http://127.0.0.1:8730/_stcore/health \
  http://127.0.0.1:8800/api/pipeline \
  http://127.0.0.1:8740/_stcore/health \
  http://127.0.0.1:8760/_stcore/health \
  http://127.0.0.1:8785/ \
  http://127.0.0.1:8770/_stcore/health \
  http://127.0.0.1:8765/api/health \
  http://127.0.0.1:8750/api/health \
  http://127.0.0.1:8810/_stcore/health \
  http://127.0.0.1:8805/health
do printf '%s  ' "$u"; curl -fsS -o /dev/null -w '%{http_code}\n' --max-time 10 "$u" || echo FAIL; done

curl -fsS -o /dev/null -w '%{http_code}\n' https://ziondata.link/api/health
```

Streamlit sites may need a minute after boot. A unit that is `failed` or
keeps restarting: follow [site-down.md](site-down.md) for that site only.
Do not restart the whole set to fix one site.

## 3. Check the helpers came back too

```bash
systemctl --user status ziondata-tunnel ziondata-health.timer ziondata-backup.timer ziondata-osrm ziondata-osm-refresh.timer ziondata-supermarkets-import.timer ziondata-property-import.timer --no-pager
bash ~/funwithdata/ops/drift-check.sh   # expect drift=0 secret_flag=0
tail -n 20 ~/run-logs/alerts.log
tail -n 5 ~/run-logs/ziondata-backup.log
```

- Tunnel down but local checks pass → [tunnel-down.md](tunnel-down.md).
- A timer inactive → `systemctl --user enable --now ziondata-health.timer`
  (same for the backup and osm-refresh timers), then re-check. OSRM
  (`ziondata-osrm`) down → bus-planner routing fails while the sites
  still look up; check `journalctl --user -u ziondata-osrm -n 50`.
- Data looks stale after a long off period → collectors catch up on their
  own schedules; check `tail ~/run-logs/ziondata-freshness.log` before
  restarting anything.
- Core api (8805) down but sites up → the core-fed sites are on their
  fallbacks. Check Docker Desktop is running, then
  `cd /mnt/d/ziondata-core && docker compose ps`; start only what is
  stopped (`docker compose up -d api collector bus-positions aircraft`)
  and re-check `/health`. Do not restart the sites for this.

## 4. Prevent the next long outage

- Windows Update: set active hours / restart options so updates do not
  reboot unattended at a bad time, and sign back in promptly after one.
- Power: the PC must not sleep while it is the server (Windows power plan:
  sleep = Never when plugged in). Keep the machine on a UPS if you have one.
- Confirm the keep-alive scheduled task still exists after big Windows
  updates: Task Scheduler → "WSL keep-alive Ubuntu-24.04".
