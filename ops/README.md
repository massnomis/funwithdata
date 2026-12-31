# Running the sites on the PC (WSL Ubuntu, systemd)

Live since 24 December 2026. One user unit per site, in `ops/systemd/`; nadlan has its own in
`apps/nadlan_prices/ops/`. Each comes back by itself 5 seconds after it stops.

| Unit | Site | Port | Log in `~/run-logs/` |
|---|---|---|---|
| `ziondata-hub` | ziondata.link | 8790 | `hub.log` |
| `ziondata-buses` | bus | 8720 | `buses.log` |
| `ziondata-supermarkets` | supermarkets | 8730 | `supermarkets.log` |
| `ziondata-supermarkets-jobs` | supermarkets background collection (meat & cheese, catalog, produce, …); runs from boot so collection never waits for a visitor — the app takes the loop over only if this unit is down | n/a | `supermarkets-jobs.log` |
| `ziondata-mapping-aliyah` | mappingaliya | 8740 | `mapping.log` |
| `ziondata-planes` | planes | 8750 | `planes.log` |
| `nadlan` | nadlan | 8760 | `nadlan.log` |
| `ziondata-flights` | flights | 8770 | `flights.log` |
| `ziondata-flights-api` | Sky Radar JSON API (`/api/`) | 8765 | `flights-api.log` |
| `ziondata-nadlan2` | nadlan2 | 8785 | `nadlan2.log` |
| `ziondata-busmap` | bus2 (runs from `~/bus-map-prototype`) | 8795 | `bus-map.log` |
| `ziondata-supermarket2` | supermarket2 | 8800 | `supermarket2-api.log` |
| `ziondata-other` | other.ziondata.link (`apps/other_open_data`) | 8810 | `other.log` |
| `ziondata-govmap` | govmap (stdlib server, `apps/govmap`) | 8820 | `govmap.log` |
| `ziondata-weather` | weather.ziondata.link (stdlib server, `apps/weather`); not 8830, which `ziondata-borsa-internal` holds | 8832 | `weather.log` |
| `ziondata-weather-streamlit` | weather-app.ziondata.link (`apps/weather_streamlit`) | 8831 | `weather-streamlit.log` |
| `ziondata-nachalot` | nachalot.ziondata.link (stdlib server, `apps/nachalot`) | 8840 | `nachalot.log` |
| `ziondata-tunnel` | the Cloudflare tunnel for all of them | n/a | `tunnel-funwithdata.log` |
| `ziondata-supermarkets-import.timer` | hourly: publish supermarket chains/stores/prices into ziondata-core (unit in the core repo) | n/a | journal |
| `ziondata-property-import.timer` | daily: publish property aggregates into ziondata-core (unit in the core repo) | n/a | journal |
| `ziondata-health.timer` | every 3 minutes: restarts a site after 3 failed checks in a row, and alerts when a site's data goes stale | n/a | `ziondata-health.log` |
| `ziondata-nadlan2-refresh.timer` | weekly Mon 06:17 Israel time: rebuild the nadlan2 snapshot into the `~/run-data/nadlan2` overlay when the Tax Authority archive grows (schema-total gate; script `apps/nadlan2/ops/refresh_nadlan2.sh`) | n/a | `nadlan2-refresh.log` |

```bash
systemctl --user list-units 'ziondata-*' 'nadlan*'    # what is running
systemctl --user restart ziondata-buses               # after updating the code
systemctl --user stop ziondata-buses                  # stop it; it stays stopped until the next restart
```

**Restart a site only through its unit.** A copy started by hand cannot take the port while the unit runs,
and a killed one comes back by itself.

Install, or update after editing a unit:

```bash
cp ~/funwithdata/ops/systemd/ziondata-* ~/.config/systemd/user/
systemctl --user daemon-reload
systemctl --user enable --now ziondata-{hub,buses,supermarkets,supermarkets-jobs,mapping-aliyah,planes,flights,flights-api,nadlan2,busmap,supermarket2,other,govmap,weather,weather-streamlit,nachalot,tunnel}.service ziondata-health.timer
loginctl enable-linger "$USER"
```

**Warning — that wholesale copy also stages units that need preparation
first.** `ziondata-osrm.service` (image pinned by digest, container capped at
1g), `ziondata-logrotate.{service,timer}`, the backup/R2/health timers and
the template-only `ziondata-deps-audit.{service,timer}` all match the
`ziondata-*` glob, so the copy above installs them alongside the site units.
Copying is not enabling — none of those is in the `enable --now` list — but
the next restart of `ziondata-osrm` would switch to the pinned image and
the 1g cap (pre-pull the digest first; see the unit's comments), starting
`ziondata-logrotate` before its config is installed with the real home
directory substituted for `/home/USER` will fail by design (its
`ExecStartPre` guard refuses the placeholder config), and
`ziondata-deps-audit` must stay uninstalled until Samuel says so (see
`ops/deps/README.md`). Stage those deliberately, in their own steps below;
for a routine site-unit update, copy the named unit files instead of the glob.
Since B7 every setting (memory caps, core switches) lives in the base unit
files — there are no drop-ins; `ops/drift-check.sh` proves installed ==
repo and flags any drop-in that reappears.

The supermarket units (site, jobs companion, supermarket2) read `OSM_API_TOKEN` from `~/.config/funwithdata/osm.env` (mode 600, never in git). Deploying supermarkets with `ops/deploy.sh supermarkets` restarts the jobs companion too, so the collection loop never keeps running the previous commit.

`ziondata-flights-api` is the Sky Radar JSON API beside the unchanged Streamlit site. The tunnel sends
`flights.ziondata.link/api/` to 8765 and every other path on that hostname to the Streamlit site on 8770.
The real tunnel config is private on the PC; the tracked template and exact go-live and undo steps are in
[`ops/cloudflared/README.md`](cloudflared/README.md).

After a Windows restart, the scheduled task "WSL keep-alive Ubuntu-24.04" starts Linux when the user signs in
to Windows, and the units start with it. The leahmass sites and their tunnel are not covered here.

## Shared backend state (B1–B7, as of 2026-12-28)

ziondata-core (separate private repo, checkout `D:\ziondata-core` on the PC)
is live on loopback `127.0.0.1:8805`: Postgres + Redis + FastAPI + owner
jobs in Docker, one collector probing the sites. Apps read it through the
vendored `shared/ziondata_client.py` with the token in
`~/.config/funwithdata/core.env` (mode 600, never in git); every app keeps
its previous source as fallback, so a core outage degrades to the old
behaviour instead of taking a site down.

| Step | What | State |
|---|---|---|
| B1 | Separate DB logins (migrator/writer/api), numbered migrations, `runs` table | live |
| B2 | Data owners doc, meta envelope on `/v1`, shared client, Redis cache helper | live |
| B3 | Town areas (`/v1/towns` + boundaries) | live; Basket Map serves core |
| B4 | Supermarket chains/stores/prices, hourly import timer | live; Basket Map serves core |
| B5 | Live bus positions, 20s Stride poll in core | live; buses app serves core, Stride fallback |
| B6 | Aircraft live snapshot + property aggregates | live; planes/flights/flights-api serve core, legacy fallback; world snapshot metadata-only |
| B7 | Drop-ins folded into base unit files, drift check clean, docs/runbooks current | this state |

Still Samuel's call (do not do these unasked): publishing OpenSky
world rows from core (licence terms unverified), enabling
`ziondata-deps-audit`, opening the R2 off-PC upload gate, the reboot
drill / auto sign-in, and Mapping Aliyah's geometry source. The old
8745 shared server was retired in B7 (nothing listened, no unit
referenced it); bus2 positions flipped to core after a clean shadow compare (below).

## Town areas from ziondata-core (B3)

The supermarket maps' municipal areas can come from ziondata-core
(`/v1/towns` + `/v1/osm/geojson/cities`, joined and validated by
`shared/towns.py` through the vendored `shared/ziondata_client.py`)
instead of `apps/supermarkets/assets/areas.geojson`. The switch is
`ZIONDATA_TOWNS_SOURCE`:

- `file` (default everywhere): the file, exactly as before; core is
  never called.
- `shadow`: serve the file, compare with core at most hourly, log the
  diff (`towns shadow: ...` in the unit log).
- `core`: serve core after validation (non-empty, not truncated, every
  `town_areas.json` reference covered); on any core failure serve the
  last good core document, else the file. `/api/geo/areas` names the
  answer in its `X-Towns-Source` header (`core`, `core+file-fill`,
  `last-good`, `file`).

Core misses one referenced area today (r3118471, Shomron Regional
Council; 255 of 256 covered, 23 extra core areas filtered out), so that
one outline is filled from the file and logged until the core import
includes it. If core ever covers under 95% of the references the whole
core document is rejected for the file. Core boundaries are
unsimplified: the served document is about 3.9 MB raw / 1.1 MB gzip
against the file's 0.63 / 0.17 MB, cached for an hour.

Basket Map is the only unit switched to core:
`ZIONDATA_TOWNS_SOURCE=core` is set in
`ops/systemd/ziondata-supermarket2.service` itself (B7; it was a drop-in
before), with the token read from `~/.config/funwithdata/core.env`
(mode 600, outside git: `ZIONDATA_CORE_URL`, `ZION_API_TOKEN`; the
client's last-good cache dir is set in the unit too). Roll back by
setting the value to `file` in the unit, reinstalling it and restarting
that one unit.
Supermarkets (Streamlit) and Mapping Aliyah stay on the file; Mapping
Aliyah only shadow-compares names in shadow/core mode, because its
1,708 localities carry data core does not have and no osm_id join key —
that geometry decision is still Samuel's.

Compare on demand, read-only, token never printed:

```bash
python3 ops/compare_towns.py --env-file /mnt/d/ziondata-core/.env
# exit 0 clean, 2 missing/name diffs to look at, 1 core unreadable
```

## Supermarket chains, stores and prices from ziondata-core (B4)

Basket Map's chains/stores/prices can come from ziondata-core
(`/v1/supermarkets/chains|stores|prices`, validated by `shared/stores.py`)
instead of the supermarkets collector's cache files. The switch is
`ZIONDATA_STORES_SOURCE` (`file` default, `shadow` compare-only, `core`
serve-core-with-file-fallback), set to `core` in
`ops/systemd/ziondata-supermarket2.service` since B7, token from
`~/.config/funwithdata/core.env` as for towns. Core is fed hourly by
`ziondata-supermarkets-import.timer` (unit in the core repo's
`ops/systemd/`), which publishes the collector's cache read-only and
records a `runs` row; if that timer stops, core prices freeze and the
meta goes stale, so check `systemctl --user list-timers
ziondata-supermarkets-import.timer` when prices look old. Search,
catalogue and meat documents are still file-served; only the
chains/stores/prices seam switched. Roll back like towns: value to
`file`, reinstall the unit, restart supermarket2 only.

## Live bus positions from ziondata-core (B5)

The buses app's live positions (`_fetch_live`/`fetch_live_pings`,
`fetch_live_pings_near`, `fetch_line_pings`) can come from ziondata-core
(`/v1/buses/positions`, validated and reshaped to the Stride record
shape by `shared/buses.py` through the vendored
`shared/ziondata_client.py`) instead of the Stride API. The switch is
`ZIONDATA_BUSES_SOURCE`:

- `stride` (default everywhere): Stride, exactly as before; core is
  never called.
- `shadow`: serve Stride, also fetch core at most once a minute per
  query shape, log counts and median latest-report age for both
  (`buses shadow: ...` in the unit log).
- `core`: serve core after validation; on any core error, stale/
  failed/partial meta, a cached answer or an empty answer, fall back
  to the Stride fetch. Ages always come from each ping's `recorded_at`,
  never from when core answered, and the adaptive look-back widening is
  unchanged. The full-window history (`fetch_live_window`) stays on
  Stride in every mode: the core contract is a positions snapshot.

The buses unit serves core: `ZIONDATA_BUSES_SOURCE=core` is set in
`ops/systemd/ziondata-buses.service` itself (B7; it was a shadow
drop-in first, flipped after a clean shadow compare), token from
`~/.config/funwithdata/core.env` (mode 600, outside git:
`ZIONDATA_CORE_URL`, `ZION_API_TOKEN`). The Stride feed itself often
runs many minutes late; core and the app both judge freshness on the
vehicles' own report times, so a late feed reads as late/partial and
the app falls back to Stride rather than calling stale data fresh.
bus2 is staged separately in shadow (next section).

## Aircraft and property from ziondata-core (B6)

Live aircraft for the sky apps (planes, Sky Radar page + API) can come
from ziondata-core (`/v1/aircraft/live`, validated and reshaped to the
adsb.lol record shape by `shared/aircraft.py`) instead of each app
spending the shared adsb.lol quota. The switch is
`ZIONDATA_AIRCRAFT_SOURCE`:

- `file` (default everywhere): direct adsb.lol + the OpenSky snapshot
  file, exactly as before; core is never called.
- `shadow`: serve legacy, fetch core throttled, log `aircraft shadow:`
  / `world shadow:` compares (counts, hex overlap, source age).
- `core`: serve core's snapshot disc after validation (meta not
  stale/failed/partial, not truncated, source_time within the unit's max age (600 s, see below), disc
  fits core's snapshot disc, non-empty, not a cached copy); on any
  rejection fall back to the legacy tiles/direct call, still under the
  shared quota guard, so a core outage adds one timeout (30 s backoff),
  never a burst. A wider disc than core's snapshot (Sky Radar radius
  past 250 NM) stays on legacy tiles. The military layer, adsbdb
  routes, registry, schedules and landing log are not switched: the
  military toggle still spends adsb.lol quota in core mode.

The world snapshot stays on the shared OpenSky file in every mode
today: core's `/v1/aircraft/world` is metadata-only (meta `partial`,
zero rows) until the OpenSky licence terms are verified, and the
adapter rejects it by design, falling back to the file. If core ever
publishes validated rows newer than the file's, the same switch
serves them in the identical document shape and the OpenSky refresh
stops.

All three sky units serve core: `ZIONDATA_AIRCRAFT_SOURCE=core` is set
in `ops/systemd/ziondata-{planes,flights,flights-api}.service`
themselves (B7; they were shadow drop-ins first, flipped one unit at a
time after clean shadow compares), token from
`~/.config/funwithdata/core.env` as for buses. Each also sets
`ZIONDATA_AIRCRAFT_LIVE_MAX_AGE_S=600`: core's quota-paced poll cadence
lets `source_time` reach ~400 s between polls while meta stays fresh,
and the old 300 s bar made units alternate core/legacy on the same
tile; 600 s still rejects truly stale data.

Property (`shared/property.py`, `ZIONDATA_PROPERTY_SOURCE=file|shadow|
core`, default `file`): core serves nadlan crawl summaries/series
aggregates (357 settlements, ~130 priced), not raw deals and not
nadlan2's static documents (982 towns, median price per m²), so the
static nadlan2 site keeps serving `data/*.json` in every mode — there
is no nadlan2 switch, and materialising the files from core would
change what visitors see. The switch acts at the one shape-matching
seam, `apps/nadlan2_service` place search (core summaries search,
validated, SQLite fallback on partial/truncated/stale/empty; parcel,
comps and address routes stay on SQLite because core has no raw
deals), plus shadow compares. The service has no systemd unit and
`NADLAN_API` is empty, so this changes nothing for visitors today.
Compare on demand, read-only, token never printed:

```bash
python3 ops/compare_property.py --env-file ~/.config/funwithdata/core.env
# exit 0 core validated (diff printed; a coverage gap is expected),
# 1 core unreadable
```

## Bus Map positions from ziondata-core, and the retired 8745 server (B7)

Bus Map (bus2) live positions can come from ziondata-core through the same
`shared/buses.py` adapter as the buses app (B5): same
`ZIONDATA_BUSES_SOURCE=stride|shadow|core` switch, same validation, Stride
fallback on any core error/stale/partial/empty answer, ages from each ping's
`recorded_at`. The seam is `fetch_position_rows` in the private
bus-map-prototype `server.py`; the window widening (6, then 15, then 30
minutes while sparse) and the positions deadline are unchanged, and core
rows carry no scheduled-start/distance, so the single-ping late-at-start
check stands down in core mode and the 30-minute delays scan (still Stride,
like GTFS routes/stops/shapes and trips) provides the late flags. The switch
is set in `ops/systemd/ziondata-busmap.service` itself at `core`
(folded in at B7, flipped from shadow 2026-12-28 after a clean shadow
compare, with `~/funwithdata` on `PYTHONPATH` so the private checkout
can import the adapter; the funwithdata checkout must be current before
busmap restarts); roll back by setting it to `stride` and restarting
busmap only. Live bus2 code
is uncommitted on the PC and diverged from both repos' main: record its
hashes and back it up before patching it, and do not deploy bus2 from a
repo main until that code is committed and reviewed.

The in-repo shared geo server design (`server/` on 127.0.0.1:8745,
`shared/geo_client.py`/`geostore.py`/`build_geo_store.py` and their helpers)
was retired in B7 after verifying nothing listened on 8745, no unit or
drop-in referenced it, and no `geo.sqlite` existed on the PC. Mapping Aliyah
and Supermarkets read their own files again (Supermarkets areas still core
when `ZIONDATA_TOWNS_SOURCE` says so). Nothing should be started on 8745;
new shared data goes in ziondata-core with an adapter in `shared/`, old
source kept as fallback. See HANDOFF.md section 0 for the fallback list.

## Memory limits (in the unit files, one unit at a time)

Each site unit carries its `MemoryMax` in its own unit file
(`MemoryHigh` at 80% of it; folded in from drop-ins at B7, values
unchanged). Past `MemoryHigh` the kernel reclaims from that unit
first; past `MemoryMax` a process in the unit is OOM-killed and the unit's
`Restart=` brings the site back. One runaway site can no longer take the whole
PC's memory with it.

### How the caps were sized (measurements)

Snapshot taken 2026-12-26 20:49 IST on the PC with
`systemctl --user show <unit> -p MemoryCurrent -p MemoryPeak`. **That night's
peaks understate real use**: several units had been restarted earlier that
evening, and `MemoryPeak` only covers the current run, so a unit restarted an
hour before the snapshot shows an hour's peak, not its worst. The caps are
therefore not fitted to that snapshot alone — they keep clear headroom over it,
and over the longer-run peaks recorded on 2026-12-24 where those exist
(nadlan, supermarkets and mapping-aliyah below). Re-measure after a few days
of uptime under the caps (`MemoryPeak` against `MemoryMax`) before tightening
any of them.

| Unit | `MemoryHigh` | `MemoryMax` | Measured peak |
|---|---|---|---|
| `nadlan` | 2458M | 3G | 1.92G on 2026-12-24 |
| `ziondata-supermarkets` | 1024M | 1280M | 0.90G on 2026-12-24 |
| `ziondata-buses` | 614M | 768M | 2026-12-26 snapshot only (understated, see above) |
| `ziondata-busmap` | 614M | 768M | 2026-12-26 snapshot only (understated) |
| `ziondata-supermarket2` | 614M | 768M | 2026-12-26 snapshot only (understated) |
| `ziondata-mapping-aliyah` | 410M | 512M | 0.28G on 2026-12-24 |
| `ziondata-flights` | 205M | 256M | 2026-12-26 snapshot only (understated) |
| `ziondata-flights-api` | 205M | 256M | 2026-12-26 snapshot only (understated) |
| `ziondata-nadlan2` | 205M | 256M | 2026-12-26 snapshot only (understated) |
| `ziondata-planes` | 205M | 256M | 2026-12-26 snapshot only (understated) |
| `ziondata-govmap` | 205M | 256M | not measured yet (stdlib server, planes sizing) |
| `ziondata-weather` | 205M | 256M | not measured yet (stdlib server, planes sizing) |
| `ziondata-weather-streamlit` | 410M | 512M | not measured yet |
| `ziondata-nachalot` | 205M | 256M | not measured yet (stdlib server, planes sizing) |
| `ziondata-hub` | 102M | 128M | 2026-12-26 snapshot only (understated) |
| `ziondata-tunnel` | 102M | 128M | 2026-12-26 snapshot only (understated) |
| `ziondata-osrm` (the `docker run` client only) | 102M | 128M | 2026-12-26 snapshot only (understated) |
| OSRM container (Docker `--memory`, in the unit's ExecStart) | — | 1g, no swap headroom (`--memory-swap=1g`) | 489MiB measured 2026-12-26 |

The OSRM container measured 489MiB, so its 1g cap is roughly twice observed
use: room for a larger graph or a busy routing burst, still a hard stop well
before it can pressure the PC, and `--memory-swap=1g` denies it swap headroom
past the cap. Its image is pinned to
`osrm/osrm-backend@sha256:af5d4a83fb90086a43b1ae2ca22872e6768766ad5fcbb07a29ff90ec644ee409`
(image id `6e654e0e`, created 2021-07-21). That is the image already running,
so pinning changes nothing today — but it also freezes a 2021 image: no
upstream fixes arrive until someone deliberately pulls a newer image, tests
routing against it, and updates the digest. Treat that as scheduled
maintenance, not something a restart should ever do silently.

To change a cap, edit that one unit file, then install and restart
only that unit, in a quiet window, and watch it before the next:

```bash
cp ~/funwithdata/ops/systemd/ziondata-hub.service ~/.config/systemd/user/
systemctl --user daemon-reload
systemctl --user restart ziondata-hub.service
systemctl --user show ziondata-hub -p MemoryCurrent -p MemoryPeak -p MemoryHigh -p MemoryMax
bash ~/funwithdata/ops/drift-check.sh   # installed == repo, no drop-ins
```

Installing a unit file without restarting changes nothing for the
running process: limits apply at the unit's next restart, not on install. **Crash-loop
warning:** if a cap is too tight, the site OOM-kills, `Restart=` brings it
back, it OOM-kills again — and after enough rapid starts systemd's start
limit (`StartLimitBurst`/`StartLimitIntervalSec`) refuses further starts and
leaves the unit `failed` ("start request repeated too quickly"), so the site
stays down instead of blipping. Watch each unit after its first capped
restart (`systemctl --user status <unit>`, `NRestarts` in
`systemctl --user show <unit> -p NRestarts`) before moving to the next one.
If a site starts OOM-restarting, raise `MemoryMax` in its unit file
(or remove the two lines), reinstall that unit, daemon-reload, then
`systemctl --user reset-failed <unit>` (clears the start-limit refusal) and
restart the unit.

**Verify the cap is actually enforced, not just configured.** `systemctl
--user show` reporting `MemoryMax` only proves systemd parsed the unit; if
the memory controller is not delegated to the user slice (a real risk under
WSL), the limit silently does nothing. After the first capped restart, check
the unit's cgroup directly:

```bash
cg=$(systemctl --user show ziondata-hub -p ControlGroup --value)
cat "/sys/fs/cgroup${cg}/memory.high" "/sys/fs/cgroup${cg}/memory.max" \
    "/sys/fs/cgroup${cg}/memory.current" "/sys/fs/cgroup${cg}/memory.peak"
```

`memory.max` must be the cap in bytes (134217728 for 128M), not `max`, and
`memory.high` likewise, not `max`. If either reads `max`, the controller is
not delegated and no cap is in force — fix delegation for the user slice
before rolling out further units, and do not trust `MemoryPeak` headroom
readings until this passes.

The osrm unit's `MemoryHigh`/`MemoryMax` only cap the `docker run`
client; the container itself is capped by `--memory=1g` in
`ziondata-osrm.service`, whose image is pinned by digest (pre-pull it
before restarting that unit; see the comments in the unit).

## Log rotation (daily)

`~/run-logs/*.log` grow without bound until rotated. `ops/logrotate/ziondata-run-logs.conf`
is an explicit allowlist of the ziondata/nadlan logs above (no globs, so clinic logs
are never touched): daily, keep 14, rotate sooner past 10M, compressed after a day.
Install once on the PC — substitute your home for `/home/USER`, copy the
`ziondata-logrotate.{service,timer}` units, enable the timer — the exact commands,
plus a `--debug` dry-run, are in the header of the logrotate config. Do not
enable the timer (or start the service) from the wholesale copy above before
that substitution: the service's `ExecStartPre` guard fails the unit if the
installed config is missing or still contains `/home/USER` placeholder paths,
rather than letting `missingok` hide a config that rotates nothing.

## Data freshness and alerts (PC, every 3 minutes)

The process checks above only prove a site answers. `ops/data_freshness.py`
runs in the same timer and checks the data itself: for every site that
publishes a `data_url` in `apps/hub/sites.json` it fetches that document from
the site's local port and judges its age with the hub's own thresholds (buses
10 min, flights 20 min, supermarkets 36 h, property prices 30 days from
archive retrieval and 120 days from the visitor-visible deals-through date
(a fresh retrieval of an unmoving archive still alerts; standalone drill:
`python3 apps/nadlan2/tools/check_freshness.py`), mapping 120 days,
planes 90 s; bus2's feed flags and supermarket2's pipeline status
count too). Stale or degraded data alerts once, repeats every 6 hours while
it stays stale, and alerts again on recovery. It never restarts anything:
restarting does not fix an upstream feed. A freshness document that does not
answer is logged as `unknown`, never treated as fresh and never alerted (the
process checks already cover a site being down).

```bash
python3 ~/funwithdata/ops/data_freshness.py --dry-run   # ages now, nothing saved or sent
tail ~/run-logs/ziondata-freshness.log                  # one line per run
tail ~/run-logs/alerts.log                              # every alert event
```

Every alert (process or freshness) appends to `~/run-logs/alerts.log` and, if
`~/run-logs/alert-hook.sh` is executable, calls it with the event, site and
detail as arguments, `ALERT_*` in the environment, and a JSON payload in
`ALERT_PAYLOAD` and on standard input. No phone channel is wired yet; the
options (ntfy, Telegram bot, Pushover, WhatsApp) are listed in
`ops/alert-hook.sh.example`. Until one is chosen, alerts reach only the log
and the hook on the PC itself.

**This PC path is the authoritative health check.** The systemd
`ziondata-health.timer` above runs every 3 minutes: it restarts a site
after 3 failed process checks in a row, judges data freshness, and
appends every alert to `~/run-logs/alerts.log` (plus the optional hook).
When a site looks down or stale, trust this timer's log first. The Mac
launchd checker below is retired and kept only as a rollback/manual
fallback; it is not authoritative and its alerts do not replace the PC
timer's.

# Hourly health check (macOS launchd) — retired, rollback only

> **Retired.** The authoritative health path is the PC systemd
> `ziondata-health.timer` (every 3 minutes; see "Data freshness and
> alerts" above). This Mac launchd checker is kept only as a
> rollback/manual fallback if the PC path itself is unavailable. Do not
> treat its hourly result as the live health state, and do not install
> it as a second always-on checker alongside the PC timer.

When run manually as that fallback, `health_check.py` checks every
ziondata.link site once an hour, two ways:

- **local**: the app's own port on `127.0.0.1` (is the process running?);
- **public**: the same health path at its hostname, through the Cloudflare tunnel
  (can visitors reach it?).

| Site | Port | Health path | Hostname |
|---|---|---|---|
| Front page | 8790 | `/api/health` | ziondata.link |
| Buses | 8720 | `/_stcore/health` | bus.ziondata.link |
| Supermarkets | 8730 | `/_stcore/health` | supermarkets.ziondata.link |
| Mapping Aliyah | 8740 | `/_stcore/health` + local `/` title marker | mappingaliya.ziondata.link |
| Sky over Israel | 8750 | `/api/health` | planes.ziondata.link |
| Property prices | 8760 | `/_stcore/health` | nadlan.ziondata.link |
| Sky Radar | 8770 | `/_stcore/health` | flights.ziondata.link |
| Sky Radar API | 8765 | `/api/health` | flights.ziondata.link |
| Nadlan | 8785 | `/` | nadlan2.ziondata.link |
| Basket Map | 8800 | `/api/health` | supermarket2.ziondata.link |
| Bus Map | 8795 | `/healthz` | bus2.ziondata.link |
| GovMap Explorer | 8820 | `/api/health` | govmap.ziondata.link |
| Weather | 8832 | `/api/health` | weather.ziondata.link |
| Weather Streamlit | 8831 | `/_stcore/health` | weather-app.ziondata.link |
| Nachalot | 8840 | `/api/health` | nachalot.ziondata.link |

Every site is checked locally and publicly, and the body must match that app's health
reply (or, for static Nadlan, its brand), so a wrong app on a port fails the check.

The list is `SITES` in `health_check.py`; keep it in step with `HANDOFF.md` section 2.
A check also fails when the port answers with something other than that app's health reply,
so another app taking the port (for example a rebuild started on 8790) is caught too.

A failed check is tried once more after 30 seconds. Alerts go out only on a change: a site
goes down, or comes back up. While a site stays down the alert repeats every 6 hours.
If the Mac itself is off or asleep, nothing runs, so nothing alerts.

## Alert routes

- **Mac notification** (always on): Notification Centre, with a sound. The first one may ask
  to allow notifications for Script Editor / osascript.
- **iMessage** (optional): set `HEALTH_IMESSAGE_TO` to a phone number or Apple ID in the plist.
  Messages.app on the Mac sends it with the account already signed in there, so it reaches
  the iPhone. The first send asks to allow controlling Messages.
- **Any command** (optional): set `HEALTH_ALERT_CMD`; the alert text arrives on its standard input.

## Install on the Mac (once)

```bash
cd ~/funwithdata
python3.11 ops/health_check.py --dry-run      # see every check, nothing saved or sent
python3.11 ops/health_check.py --test-alert   # check the notification shows
cp ops/com.funwithdata.health.plist ~/Library/LaunchAgents/
launchctl bootstrap gui/501 ~/Library/LaunchAgents/com.funwithdata.health.plist
tail ~/Library/Logs/funwithdata-health.log
```

## Operate

- Log: `~/Library/Logs/funwithdata-health.log`, one line per run (`all ok`, or `DOWN` with the
  reasons, and `-> alerted` when an alert went out).
- State between runs: `~/Library/Application Support/funwithdata-health/state.json`.
- Status: `launchctl print gui/501/com.funwithdata.health | grep -E "state|last exit"`.
- Run now: `launchctl kickstart gui/501/com.funwithdata.health`.
- After editing the plist: `launchctl bootout gui/501/com.funwithdata.health`, then `bootstrap`.
- Turn off: `launchctl bootout gui/501/com.funwithdata.health` and delete the plist.
- Tests: `python3.11 -m pytest ops/tests -q` from the repository root.
