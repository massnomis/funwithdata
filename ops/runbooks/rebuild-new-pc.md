# Runbook: rebuild everything on a new PC

Goal: a fresh Windows PC serving all ziondata sites through the same
hostnames, with no secret ever passing through git or chat. You need:
the GitHub repos, your password manager (env files / tunnel credentials),
and the newest backup set from the old PC or its backup drive. If the old
PC still runs, keep it serving until the new one passes every check —
then switch the tunnel over once.

## 1. Windows + WSL

1. Install WSL Ubuntu (24.04) and create the same username you use in the
   unit files' paths (`%h` expands to that user's home; the runbooks
   assume `~/funwithdata`).
2. In WSL, enable systemd if it is not already (`/etc/wsl.conf` with
   `[boot] systemd=true`, then `wsl --shutdown` from Windows and reopen).
3. Power plan: sleep = Never when plugged in. Create the "WSL keep-alive"
   scheduled task so WSL starts at Windows sign-in
   ([pc-rebooted.md](pc-rebooted.md)).

## 2. Code and Python

```bash
sudo apt update && sudo apt install -y git python3 python3-venv curl
git clone https://github.com/massnomis/funwithdata.git ~/funwithdata
git clone <bus-map-prototype repo> ~/bus-map-prototype   # private repo
cd ~/funwithdata && git checkout main
python3 -m venv ~/funwithdata/.venv
~/funwithdata/.venv/bin/pip install -r apps/buses/requirements.txt \
  -r apps/supermarkets/requirements.txt -r apps/nadlan_prices/requirements.txt \
  -r apps/mapping_aliyah/requirements.txt -r apps/flight_radar/requirements.txt
python3 -m venv ~/venvs/supermarket2
~/venvs/supermarket2/bin/pip install -r ~/funwithdata/apps/supermarket2/api/requirements.txt
python3 -m venv ~/bus-map-prototype/.venv
~/bus-map-prototype/.venv/bin/pip install -r ~/bus-map-prototype/requirements.txt
```

Check each unit's `ExecStart` in `ops/systemd/` (and
`apps/nadlan_prices/ops/systemd/`) against what you installed — the unit
files are the source of truth for interpreter paths, memory caps and
core switches (no drop-ins since B7). Install Docker: ziondata-core
(Postgres/Redis/api/owner jobs, checkout on `D:\ziondata-core`) and
OSRM both need it. Clone the core repo too, restore its `.env` from the
password manager (never git), restore the database
([restore-db.md](restore-db.md)), then `docker compose up -d` there and
check `http://127.0.0.1:8805/health` before starting the core-fed
sites. `~/other-open-data` (other.ziondata.link) is a separate checkout
with no repo of its own — copy it from the old PC.

## 3. Secrets and private config (from password manager / old PC only)

```bash
mkdir -p ~/.config/funwithdata ~/.cloudflared-funwithdata ~/run-logs
chmod 700 ~/.config/funwithdata ~/.cloudflared-funwithdata
# recreate each env file (osm.env, and core.env with ZIONDATA_CORE_URL /
# ZION_API_TOKEN for the core-fed units) by hand
# from the password manager, then:
chmod 600 ~/.config/funwithdata/*.env
```

Restore the tunnel config + credentials into
`~/.cloudflared-funwithdata/` from the old PC over a trusted local
transfer (never email/chat/git), `chmod 600` the files, and validate:

```bash
cloudflared --config ~/.cloudflared-funwithdata/config.yml tunnel ingress validate
```

If the old PC is gone, create a new tunnel in the Cloudflare dashboard
and update the DNS records to point at it; follow
`ops/cloudflared/README.md` for the ingress rules. Do not weaken
Cloudflare Access or expose site ports directly as a shortcut.

## 4. Data

- Restore databases from the newest verified backup set:
  [restore-db.md](restore-db.md). Copy the backup folder to the new PC's
  backup drive first and re-verify the `.sha256` files after copying.
- App caches/data folders that are not in git (collected data under
  `apps/*/cache`, `apps/*/data`) either copy from the old PC or let the
  collectors rebuild them — check each app's README for what regenerates
  and how long a cold start takes. A site serving empty data is not
  "rebuilt" yet; check freshness, not just health.

## 5. Units

```bash
mkdir -p ~/.config/systemd/user
cp ~/funwithdata/ops/systemd/ziondata-* ~/.config/systemd/user/
cp ~/funwithdata/apps/nadlan_prices/ops/systemd/nadlan*.service \
   ~/funwithdata/apps/nadlan_prices/ops/systemd/nadlan*.timer \
   ~/.config/systemd/user/
systemctl --user daemon-reload
loginctl enable-linger "$USER"
systemctl --user enable --now ziondata-{hub,buses,supermarkets,supermarkets-jobs,mapping-aliyah,planes,flights,flights-api,nadlan2,busmap,supermarket2,other}.service nadlan.service
systemctl --user enable --now ziondata-health.timer ziondata-backup.timer
cp /mnt/d/ziondata-core/ops/systemd/ziondata-{supermarkets,property}-import.{service,timer} ~/.config/systemd/user/
systemctl --user daemon-reload
systemctl --user enable --now ziondata-supermarkets-import.timer ziondata-property-import.timer
bash ~/funwithdata/ops/drift-check.sh   # expect drift=0 secret_flag=0
# ziondata-deps-audit stays template-only (not installed) until Samuel says so.
```

The bus planner's router is two more units, and they need their data
first: `ziondata-osrm.service` runs the OSRM container against
`~/osrm-build/live/israel.osrm`, and `ziondata-osm-refresh.timer` runs
the weekly OSM extract refresh (`~/osrm-build/refresh_pbf.sh`). Neither
`~/osrm-build/` nor the built extract is in git — copy `~/osrm-build/`
from the old PC (or rebuild the extract following the refresh script)
before enabling them, or OSRM will crash-loop on a missing dataset and
the refresh will fail on a missing script. With `~/osrm-build/` in
place and Docker installed:

```bash
ls ~/osrm-build/live/israel.osrm ~/osrm-build/refresh_pbf.sh
systemctl --user enable --now ziondata-osrm.service
systemctl --user enable --now ziondata-osm-refresh.timer
curl -fsS 'http://127.0.0.1:5000/nearest/v1/foot/34.78,32.08'
systemctl --user list-timers ziondata-osm-refresh.timer --no-pager
```
```

Start the tunnel unit **last**, and only once local checks pass — if the
old PC is still serving, starting the tunnel here moves public traffic.

```bash
systemctl --user list-units 'ziondata-*' 'nadlan*' --no-pager
```

Run the local health loop from [pc-rebooted.md](pc-rebooted.md) step 2.
Fix failures site by site ([site-down.md](site-down.md)) before cutover.

## 6. Cutover and prove it

```bash
systemctl --user enable --now ziondata-tunnel.service
sleep 10
curl -fsS https://ziondata.link/api/health
curl -fsS https://bus.ziondata.link/_stcore/health
curl -fsS https://flights.ziondata.link/api/health
curl -fsS https://supermarket2.ziondata.link/api/pipeline
```

- Open every public hostname once (phone width) and confirm real, fresh
  data — use the table in [README.md](README.md).
- Confirm the first backup on the new PC succeeds and lands on the
  backup drive; a rebuild without a working backup is unfinished.
- Only then retire the old PC: stop its tunnel unit first so two
  connectors do not share traffic, keep its disk/backup set until the new
  PC has run cleanly for a few days.
- Record what differed from this runbook and update it in the same PR
  spirit: the next rebuild should be boring.
