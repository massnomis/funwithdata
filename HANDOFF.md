# HANDOFF: funwithdata / ziondata.link

Last updated 27 December 2026. Read this before changing anything that is live.

## 0. Shared server, shared store and shared client

Merged on 23 December 2026. **Not running yet:** the agent is not loaded and no site has been restarted;
both wait for Leah's yes. Until then the sites read their own files, as before. Leah's ask: shared
services between the sites, including a shared cache and store of the polygons.

Paths of the apps in this section are relative to `apps/`; `shared/` and `server/` are at the repo root.

**Layout (repo root)**

- `shared/`: the code the sites share.
  - `names.py`: the one Hebrew place-name normaliser. `match_key` folds names for matching and
    replaces `nadlan_prices.urban.normalize`, `geo.normalize` and `mapping_aliyah.build.normalize_name`;
    `city_form` is the old supermarkets `norm_city` key, output unchanged; `TOWN_ALIASES` is the one alias list.
  - `geom.py` (shapely helpers), `layers.py` (file-to-layer converters), `cache.py` (memory, Redis
    when `REDIS_URL` is set; a Redis error turns it off for 30 s and memory answers).
  - `geostore.py` (read side of the store), `build_geo_store.py` (builds it), `geo_client.py` (the sites' reader).
  - `freshness.py` and `site_polish.py`: the canonical copies. See the Docker note below.
- `server/`: the one FastAPI server. `python3 -m server` serves on **127.0.0.1:8745** (`FW_GEO_PORT`).
  `routers/geo.py` mounts `/geo/health`, `/geo/layers`, `/geo/layer?name=[&minx&miny&maxx&maxy]`,
  `/geo/feature?layer&id`, `/geo/lookup?lat&lon[&layers]`, `/geo/names?q[&layer&limit]`.
  `routers/__init__.py` lists the routers; the other APIs join there (see its docstring).
- `server/launchd/com.funwithdata.server.plist`: written, **not loaded**. It points at the venv
  `~/venvs/funwithdata-server`, which does not exist yet (see "Needs a yes").

**The store**

`~/funwithdata-data/geo.sqlite` (212 MB), built by `python3 -m shared.build_geo_store` (about 75 s).
One table per source layer, so no site's output changes:

| Layer | Source file |
|---|---|
| `mapping_aliyah_localities` | `mapping_aliyah/data/localities.geojson.gz` |
| `supermarkets_areas` | `supermarkets/assets/areas.geojson` |
| `supermarkets_city_shapes` | `supermarkets/assets/city_shapes.json` (one feature per id) |
| `nadlan_municipalities` | `nadlan_prices/sources/municipalities.geojson` |
| `nadlan_neighbourhoods` | `nadlan_prices/sources/neighbourhoods.geojson` |
| `nadlan_hood_prices` | `nadlan_prices/history_data/hood_prices_1y.geojson.gz` |
| `nadlan_parcels` | `nadlan_prices/history_data/parcels/*_parcels.geojson.gz` (160,761 features) |
| `nadlan_blocks` | `nadlan_prices/history_data/parcels/*_blocks.geojson.gz` |

Geometry is WKB with indexed bbox columns. Each file's SHA-256 is in `layers`. The build re-reads
every layer and compares it with its source; any mismatch fails the build and writes nothing.
Last build: all 8 layers, 0 mismatches.

**Client fallback**

`geo_client.layer(name, fallback)` tries the server, then `geo.sqlite`, then the site's own file.
After one failure the server is skipped for 60 s. A map never breaks because the server is down.
`geo_client.served_by(name)` says which source answered. Each site passes its own file as `source`, and
the server and the store are used only while they were built from exactly that file. So after updating a
shape file, rebuild the store; until then the site reads the new file.

**Sites switched**

- mapping_aliyah: `mapdata.load()` reads the localities layer. `build.normalize_name` delegates to `match_key`.
- supermarkets: `supermarkets/shapes.py` serves the areas and city outlines. `data._area_data` and
  `store_locations` read through it. `config.norm_city` delegates to `city_form`.
- Checked: the server, sqlite and file paths each return exactly the source files for all three loaders.

**Not switched, on purpose**

- nadlan_prices: no edits while the sales refresh runs. Its `urban.normalize`, `geo.normalize` and
  `geo.town_key` are still local, and its layers are in the store for when it switches.
- buses: has no place-name code, so there is nothing to switch. `geo_client.names()` is ready for it.

**Matching change (measured on the real names)**

Old and new keys were compared over every name in the shape files. No existing join is lost. The only
new matches are the `TOWN_ALIASES` pairs: 2 in supermarkets area joins and 4 in municipality joins
(e.g. כסרא-סמיע ↔ כסרה - סמיע). Yafo (יפו) is now dropped only as a suffix; a bare יפו stays.

**Ports**

- **8740 is taken.** It is the live mapping_aliyah agent (`com.funwithdata.mappingaliya`). The server uses 8745: free at the time of writing, and no LaunchAgent plist or cloudflared config uses it.
- nadlan2's optional service (`nadlan2_service/`) would use 8780, clear of the hub on 8790.
  It is dormant and not deployed; see `apps/nadlan2_service/README.md`.
- Bus map (private `massnomis/bus-map-prototype` repo, `~/bus-map-prototype/server.py`
  on the PC) and Basket Map (`supermarket2/api`) are read, not moved. The stale in-repo
  copy at `apps/bus_map_prototype/` is stale and not live; live bus2 code changes go in
  the private repo. Delete the copy only after porting unported work such as /api/area.

**Docker**

Every site's Dockerfile uses its own folder as the build context, so `shared/` is not in the image.
The sites import `shared` behind a guarded import. The map loader (`mapping_aliyah/mapdata.py`) and the
supermarkets shape and name code fall back to their own files. The one local copy of a normaliser is
`supermarkets/config.py` `_norm_city_local`, because the supermarkets app runs it in the container;
`shared/tests/test_site_fallbacks.py` checks it agrees with `shared/names.city_form`. `mapping_aliyah/build.py`
calls `shared/names.match_key` directly, since only the build tool imports it. The sites' own
`freshness.py` and `site_polish.py` stay as byte-identical copies, and `shared/tests/test_copies.py` fails if any
copy drifts from `shared/`. Removing the duplicates needs the compose build contexts moved to the repo root,
which is a deploy decision.

**Running it**

```bash
cd ~/funwithdata
python3 -m shared.build_geo_store        # rebuild geo.sqlite; verifies every layer
python3 -m server                        # 127.0.0.1:8745, needs fastapi, uvicorn, shapely in the active venv
```

**Needs a yes (Leah)**

1. Install into a new venv `~/venvs/funwithdata-server`: `fastapi`, `uvicorn`, `shapely`. Nothing was installed.
   The server tests (6) ran in the existing `~/venvs/supermarket2` venv, with the framework's shapely
   on `PYTHONPATH` from a scratch folder. That is a test-only path, not an install.
2. Update `~/funwithdata` (see "Moving a live checkout to `apps/`"), then load the plist. Loading it starts the server on 8745.
3. Restart mapping_aliyah and supermarkets on the merged code. Their live checkouts still run the old files.
4. The Docker build-context change, if the duplicates should go.

## 1. What this is

One repository (`massnomis/funwithdata`) of small Israeli open-data projects, one folder
each. The live ones are served from the Mac `Sams-MacBook-Pro-2` through a Cloudflare tunnel under
**ziondata.link**.

| Project | Folder | Live at | State |
|---|---|---|---|
| Zion Transport (buses) | `buses/` | https://bus.ziondata.link | Live (older primary; bus2 is canonical, see below) |
| Supermarket Explorer | `supermarkets/` | https://supermarkets.ziondata.link | Live (older primary; supermarket2 is canonical, see below), includes the new Meat & cheese page (`/meat`) |
| Live aircraft radar | `flight_radar/` | https://flights.ziondata.link | Live, runs from a separate checkout (see 2) |
| Sky over Israel | `planes/` | https://planes.ziondata.link | Live (not Streamlit: `server.py` plus a static page) |
| Israel property prices | `nadlan_prices/` | https://nadlan.ziondata.link | Live on port 8760, from a separate worktree (older primary; nadlan2 is canonical, see below). Absorbed `israel_real_estate/`, `katzrin_real_estate/` and `tel_aviv_real_estate/` on 10 Dec (see 6) |
| Mapping Aliyah | `mapping_aliyah/` | https://mappingaliya.ziondata.link | Founding years of every locality on a map |
| Hub (front page) | `hub/` | https://ziondata.link | Live. `www` is the same server; `serve.py` redirects it to the apex |
| Nadlan 2 | `nadlan2/`; runs from `~/nadlan2` | https://nadlan2.ziondata.link | Live, static files. **Canonical** property site and iOS Nadlan template |
| Basket Map | `supermarket2/`; runs from `~/supermarket2` | https://supermarket2.ziondata.link | Live, supervised by `com.funwithdata.supermarket2`. **Canonical** supermarket site and iOS Basket Map template |
| Bus Map | private `massnomis/bus-map-prototype` repo; runs from `~/bus-map-prototype` | https://bus2.ziondata.link | Live; reports its feed health at `/api/status`. **Canonical** bus site and iOS Bus2 template. Stale in-repo copy at `apps/bus_map_prototype/` is not live; delete after porting unported work |
| Car TCO | removed | n/a | Removed on purpose; code is in history at commit `deab236` |

**The apps moved into `apps/` on 23 December 2026** (`buses/` is now `apps/buses/`, and so on). Folder
names below that start with an app's name are relative to `apps/`. The paths in the launchd table in
section 2 are where the Mac runs each app **today**, in checkouts from before the move. **Do not
fast-forward a live checkout past the move without the steps in section 3, "Moving a live checkout to
`apps/`": the agents would point at folders that no longer exist.**

### Canonical sites, banner and redirect plan

**Decision (December 2026):** the secondary sites are canonical — **bus2** (Bus Map,
private `massnomis/bus-map-prototype` repo), **supermarket2** (Basket Map, `apps/supermarket2/`) and
**nadlan2** (Nadlan 2, `apps/nadlan2/`). They are also the templates for the iOS apps
(Bus2, Basket Map, Nadlan respectively; see `ios/README.md`): feature, design and data
parity is judged against them, not against the Streamlit primaries. New work goes to the
canonical site first; a fix to a primary is for keeping it correct and safe while it lives,
not for growing it.

**The primaries are not redirected or retired.** bus, supermarkets and nadlan stay live at
their current hostnames, with their units, data pipelines and collectors running as today.
Nothing in this decision authorises a DNS change, a Cloudflare redirect rule, stopping a
unit, or deleting code or data. Each of those needs Samuel's separate, explicit approval
for that site (see the checklist below) — approval for one site is not approval for the
others, and approving a redirect is not approving retirement.

**Banner (done in code, live on next restart/deploy of each primary):** each primary app
shows one banner at the top linking to its canonical site ("New main version: … — try it.
This site stays available for now."). It is a single `st.info(...)` line in
`apps/buses/app.py`, `apps/supermarkets/app.py` and `apps/nadlan_prices/app.py`, right
after `site_polish.apply(...)`; search for "Canonical-site banner". It was deliberately
not put in `shared/site_polish.py`: that file exists as byte-identical copies in five
Streamlit apps (buses, supermarkets, nadlan_prices, flight_radar, mapping_aliyah — guarded
by `shared/tests/test_copies.py` and `apps/buses/tests/test_site_polish.py`), and flights
and mapping aliyah have no canonical successor, so a shared banner would change five apps
to serve three. The per-app line is the contained mechanism; if a fourth pair ever needs
one, copy the line. To remove a banner, delete its line and restart that app. The banner
wording must not promise a redirect date or say the primary is closing while neither has
been approved.

**Redirect criteria — all of these, evidenced, before asking Samuel:**

1. **Parity:** the canonical site covers the primary's core visitor tasks, or Samuel has
   explicitly accepted each named gap. Check against the primary as it is, not as
   remembered: pages, search, maps/polygons, downloads, Hebrew/RTL, phone layout.
2. **Data:** canonical data is at least as fresh and complete as the primary's, its
   collectors run unattended, and freshness/health is visible (hub status, `/api/status`
   or equivalent) and alerting. No silent stale-data failure mode.
3. **Dependencies:** nothing else depends on the primary being up — or the dependency has
   moved. In particular, check collectors and caches the canonical site reads from the
   primary (e.g. Basket Map reads supermarket cache files), shared stores, and the iOS
   apps' API endpoints. Retiring a primary must not starve its successor.
4. **Links:** old URLs are mapped — deep links, page paths and query parameters either land
   somewhere equivalent on the canonical site or are listed as accepted breakage. The hub
   (`apps/hub/sites.json`), README and this file point at the canonical site as the main
   link before any redirect.
5. **Banner period:** the banner has been live long enough to observe real use (traffic to
   both sites, complaints, broken-link reports) — a period Samuel agrees when approving,
   not assumed here.
6. **Rollback:** the primary unit and its data stay intact and restartable through the
   redirect trial, so undoing is removing the redirect and restarting, not a rebuild.

**Redirect/retirement checklist (per site, in order):**

- [ ] Evidence for criteria 1–6 written down where Samuel can see it (PR or tracker).
- [ ] Samuel's explicit approval naming the site, the hostname, and whether it is a
      redirect, a retirement, or both — recorded, not inferred from this plan.
- [ ] Redirect implemented as a reversible step first (e.g. temporary redirect / tunnel or
      Cloudflare rule that can be removed in minutes); permanent (301) only after the trial
      Samuel agreed to. No DNS record deleted during the trial.
- [ ] Verify from outside: old hostname and representative deep links land correctly,
      canonical site healthy, hub status green, iOS app still works.
- [ ] Watch traffic/errors for the agreed period; report back before going further.
- [ ] Retirement, only if separately approved: stop and disable the unit, archive or
      delete code/data per Samuel's instruction, remove hub/monitoring entries, and update
      README, this file and `apps/README.md` in the same change.
- [ ] If anything fails: remove the redirect, restart the primary, and say so plainly.

## 2. How the live site is served

**Since 23 December 2026 the sites run on the PC** (`DESKTOP-5TFIFOG`, WSL Ubuntu-24.04, user `sam`), all from
one checkout, `~/funwithdata`, on branch `live/basket-cache`, with its `.venv` (the bus map runs from
`~/bus-map-prototype`). Every site and the tunnel is a systemd user unit that comes back by itself: see
`ops/README.md`, and `apps/nadlan_prices/ops/README.md` for nadlan and its daily data refresh. Restart a site
with `systemctl --user restart ziondata-<site>`, never by hand. Sky Radar is two units: `ziondata-flights`
(Streamlit, port 8770) and `ziondata-flights-api` (the read-only JSON API on port 8765, served only under
`flights.ziondata.link/api/`).
The rest of this section describes the Mac setup from before that.

Everything runs on the Mac (`/Users/massnomis`) as launchd agents, with `/usr/local/bin/python3.11`
(Python 3.11.3). Cloudflare tunnel `funwithdata` (config `~/.cloudflared-funwithdata/config.yml`)
maps each hostname to a local port.

| Hostname | Port | launchd agent | Runs | Log |
|---|---|---|---|---|
| bus.ziondata.link | 8720 | `com.funwithdata.buses` | `~/funwithdata/buses/app.py` (cwd `buses/`) | `~/Library/Logs/funwithdata-buses.log` |
| supermarkets.ziondata.link | 8730 | `com.funwithdata.supermarkets` | `~/funwithdata/supermarkets/app.py` | `~/Library/Logs/funwithdata-supermarkets.log` |
| planes.ziondata.link | 8750 | `com.funwithdata.planes` | `~/funwithdata/planes/server.py` | `~/Library/Logs/funwithdata-planes.log` |
| mappingaliya.ziondata.link | 8740 | `com.funwithdata.mappingaliya` | `~/funwithdata-aliyah/mapping_aliyah/app.py` | `~/Library/Logs/funwithdata-mappingaliya.log` |
| (internal, not public) | 8745 | `com.funwithdata.server` (written, not loaded) | `~/funwithdata/server` (`python3 -m server`) | `~/Library/Logs/funwithdata-server.log` |
| flights.ziondata.link | 8770 | `com.funwithdata.flights` | `~/funwithdata-flights/flight_radar/app.py` | `~/Library/Logs/funwithdata-flights.log` |
| nadlan.ziondata.link | 8760 | `com.funwithdata.nadlan` | `~/funwithdata-nadlan/nadlan_prices/app.py` (worktree on branch `nadlan-prices`, cwd `nadlan_prices/`) | `~/Library/Logs/funwithdata-nadlan.log` |
| (daily deals refresh, 05:15) | n/a | `com.funwithdata.nadlan-refresh` | `~/funwithdata-nadlan/nadlan_prices/ops/refresh_deals.sh` (`over_deals.py --recent 90`; see `nadlan_prices/ops/README.md`) | `~/Library/Logs/funwithdata-nadlan-refresh.log` |
| nadlan2.ziondata.link | 8785 | `com.funwithdata.nadlan2` | `python3 -m http.server` in `~/nadlan2/nadlan2` | `~/Library/Logs/funwithdata-nadlan2.log` |
| supermarket2.ziondata.link | 8800 | `com.funwithdata.supermarket2` | `~/venvs/supermarket2/bin/uvicorn app.main:app` in `~/supermarket2/api`, serving `web/dist` | `~/Library/Logs/supermarket2-api.log` |
| bus2.ziondata.link | 8795 | `com.funwithdata.busmap` | `~/bus-map-prototype/server.py` | `~/Library/Logs/funwithdata-busmap.log` |
| ziondata.link, www | 8790 | `com.funwithdata.hub` | `~/funwithdata/hub/serve.py` | `~/Library/Logs/funwithdata-hub.log` |
| (hourly health check) | n/a | `com.funwithdata.health` | `~/funwithdata/ops/health_check.py`: every site's port and hostname, alerts on a change (see `ops/README.md`) | `~/Library/Logs/funwithdata-health.log` |
| (the tunnel itself) | n/a | `com.funwithdata.tunnel` | `cloudflared --config ~/.cloudflared-funwithdata/config.yml tunnel run` | `~/Library/Logs/funwithdata-tunnel.log` |

- The Basket Map plist sets the `SUPERMARKETS*` paths only. The OSM token stays in
  `supermarkets/.streamlit/secrets.toml`. Building in `~/supermarket2/web` changes the live site at once.
- `ziondata.link` and `www` serve the hub (`hub/serve.py`), not a redirect to the bus site.
  `www` is redirected to the apex by `serve.py` when the request `Host` is `www.ziondata.link`.
  If a Cloudflare Redirect Rule still sends the apex to `bus.ziondata.link`, remove it: it is not
  what the site does now.
- `nadlan.ziondata.link` is the property-prices app (`nadlan_prices/`), live.
- **Four checkouts on the Mac.** Buses, supermarkets and planes run from `~/funwithdata`.
  Nadlan, flights and Mapping Aliyah each run from their own worktree:
  - `~/funwithdata` on `main`: buses, supermarkets, planes.
  - `~/funwithdata-aliyah`, a detached worktree at the reviewed commit: mapping aliyah only.
    To update it, fetch, review the new commit, then `git -C ~/funwithdata-aliyah checkout --detach <sha>`
    and `launchctl kickstart -k gui/501/com.funwithdata.mappingaliya`.
  - `~/funwithdata-flights` on branch `flights-live`, which tracks `origin/main`: flight radar only.
  - `~/funwithdata-nadlan` on branch `nadlan-prices`: nadlan only. Its agent runs
    `streamlit run app.py --server.port 8760` with cwd `nadlan_prices/`. Data lives in
    `nadlan_prices/data/nadlan.sqlite` there (checked 10 Dec: crawl complete, 2169 indexes;
    579,070 deals; the over.org.il download ran to 2026-12-08, its newest sale was 2026-09-17; plus the 2022
    and 2023 history CSVs).
    This change does not move the hostname, the port, or the entry file.
- `planes` and `flight_radar` share the worldwide OpenSky snapshot through
  `~/funwithdata-data/world_aircraft.json`, refreshed at most every 15 minutes (OpenSky's free limit).
- A separate tunnel and agent (`~/.cloudflared/config.yml`, `com.cloudflare.cloudflared`) serves
  `targetedrlf.space` from the unrelated `leahmass` project. **Don't mix the two.**

**Stale, kept as rollback — not used today:** `docker-compose.yml`, `deploy/Caddyfile`, the
Dockerfiles and the launchd plists (`ops/com.funwithdata.health.plist`,
`apps/nadlan_prices/ops/com.funwithdata.nadlan-refresh.plist`,
`server/launchd/com.funwithdata.server.plist`, the last written and never loaded) describe
superseded setups. Live is PC systemd (top of this section, `ops/README.md`): the health
plist is replaced by `ziondata-health.timer`, the nadlan-refresh plist by
`nadlan-refresh.timer`, and the Mac launchd table above by the `ziondata-*` units. The
compose/Caddy stack has not been started, covers only the older hostnames (`bus.`,
`supermarkets.`, `flights.`, `planes.`, `nadlan.`, `mappingaliya.`, hub on the apex — no
bus2/supermarket2/nadlan2), and its paths predate the `apps/` move. None of these files is
deleted, in case a rollback is ever wanted, but do not deploy or install from them without
re-checking every hostname, port and path first.

## 3. Operating it

Restart one app, which also picks up new code:

```bash
launchctl kickstart -k gui/501/com.funwithdata.supermarkets
```

Health check (any Streamlit app):

```bash
curl -s -o /dev/null -w "%{http_code}\n" http://127.0.0.1:8730/_stcore/health
```

After changing a `.plist` (path, args, cwd), `kickstart` is **not** enough: launchd keeps the
old definition until the agent is reloaded with `launchctl bootout gui/501/<label>`, then
`launchctl bootstrap gui/501 ~/Library/LaunchAgents/<label>.plist`.

Updating a checkout from GitHub (no `git pull`; review first):

```bash
git -C ~/funwithdata fetch --no-tags origin main
```

Then look at `git -C ~/funwithdata diff --stat HEAD origin/main`, run
`git -C ~/funwithdata merge --ff-only origin/main`, and restart the affected agents.

### Moving a live checkout to `apps/`

Needed once for each checkout, one app at a time:

1. Fetch and review as above, but do not merge yet. Stop the agent
   (`launchctl bootout gui/501/<label>`).
2. Merge. Git moves only the files it tracks, so move that app's own data by hand from the old folder to
   the new one: `buses/data/`, `supermarkets/cache/` (unless `SUPERMARKETS_CACHE_DIR` is set),
   `supermarkets/.streamlit/secrets.toml`, `planes/data/`, `nadlan_prices/data/` and
   `hub/sites.private.json`.
3. In `~/Library/LaunchAgents/<label>.plist`, put `apps/` before the app's folder in the program path and
   the working directory. The nadlan refresh agent and Basket Map's `SUPERMARKETS*` paths need the same.
4. Start it again (`launchctl bootstrap gui/501 ~/Library/LaunchAgents/<label>.plist`) and run its health
   check.

Secrets, never commit or paste these:
- `supermarkets/.streamlit/secrets.toml` holds the Open Israeli Supermarkets API token
  (or the `OSM_API_TOKEN` env var).
- `~/.cloudflared-funwithdata/funwithdata.json` holds the tunnel credentials.
- `HUB_OWNER_TOKEN` (env on the hub process) and `hub/sites.private.json` (gitignored). The public
  `sites.json` no longer lists anything outside ziondata.link. To keep an owner-only view, copy
  `hub/sites.private.example.json` to `hub/sites.private.json` on the Mac, fill in the sites, set
  `HUB_OWNER_TOKEN`, and open `https://ziondata.link/?token=...`. `?all=1` does nothing now.
  The old hostnames remain in git history.

## 4. Repository and git workflow

- One folder per project. Nothing imports across projects. Each has its own `requirements.txt`
  and, where it has them, `tests/`. Tests run locally; there is no GitHub Actions workflow.
  From the repository root: `python -m pytest apps/hub/tests apps/planes/tests -q`, then `cd apps/buses && python -m pytest -q`
  (buses needs pandas and numpy). Other projects: `python -m pytest` inside that folder.
- Lint and format with ruff from the root: `ruff format . && ruff check .` (settings in `ruff.toml`).
- **Several Claude sessions push to `main` on the same day.** Always `git fetch` before pushing,
  merge rather than rebase or force, and expect `main` to have moved.
- Branches on GitHub besides `main`: `claude/intelligent-ramanujan-t90bji` (its one commit, israel_real_estate UI fixes, is in `nadlan_prices/longrun.py` since 10 Dec),
  `claude/flights-israeli-routes` (merged as PR #1), `claude/awesome-meitner-8gkoxk`, and
  `refactor-streamlit-app` (old, unreviewed).
- Commit messages: don't put a model id in them.

## 5. Open items on the Mac right now

1. **Uncommitted edits by another session** in `~/funwithdata/buses/modes/suspicious_activity.py`
   (about +105 lines, not on GitHub). Leave them to that session. Don't stage, stash or discard them.
2. ~~Old bus cache~~ **Done 9 Dec:** the unused 168 MB `~/funwithdata/data/` was removed. The bus
   app caches in `buses/data/`, and `planes/` uses `planes/data/`.
3. ~~Stash~~ **Done 9 Dec:** the stale `stash@{0}` (old domain names, already in section 7) was dropped.
4. ~~Backup plist~~ **Done 9 Dec:** `com.funwithdata.buses.plist.bak-20261207` was deleted.
5. ~~Unpushed local history~~ **Done 9 Dec:** the diverged local `main` was merged with origin
   (`ddf4067`, which includes PR #2, Israel real estate) and pushed. Every commit from this Mac is on
   GitHub. Before the next change, `git fetch` and check `git status -sb`.

## 6. Per-project status and notes

**Buses** (`buses/`)
- Moved from the repo root into `buses/` on 7 Dec. The agent and plist were updated.
- The suspicious-activity page crashed because pandas 3.0.6 needs `jinja2` 3.1.5 or newer, and the
  Mac has 3.1.2. The fix uses no `df.style`: severity shows as 🔴 critical and 🟠 warning.
  Upgrading `jinja2` on the Mac would also work.
- The Mac's pandas warns that `numexpr` 2.8.4 is older than it wants. This is harmless for now.

**Supermarkets** (`supermarkets/`)
- New **Meat & cheese** page (`meat_cheese.py`, `views/meat_cheese.py`, tests in `tests/`):
  - beef and cheese per kilo;
  - banners compared on the same products (index 100 = national median per kilo);
  - a banner needs at least 3 products to be ranked.
- After the first live load, 14 product lookups returned "Not found" and were skipped. Check that
  `/meat` lists real beef and cheese products. The search and exclusion words are in `AISLES` in
  `meat_cheese.py`.

**Flight radar** (`flight_radar/`) and **Sky over Israel** (`planes/`)
- Flight radar: Israel view, Israeli airlines in gold, routes, and a worldwide layer from OpenSky.
- Planes: its own HTTP server and a static page. See `planes/README.md` for its features and limits.

**Mapping Aliyah** (`mapping_aliyah/`)
- A map of every locality coloured by founding era (Old Yishuv, the five aliyot, statehood,
  1967 onward). Hover cards show the settlement movement, Wikidata's "founded by", population and
  the CBS socioeconomic cluster (the "wealth" measure). Main industry is not shown: no open
  per-locality source exists.
- Data is prebuilt into `data/localities.geojson.gz` (0.7 MB, committed), so the app needs only
  Streamlit, pandas, pydeck and Altair. Rebuild with `tools/build_data.py`
  (needs shapely, pyproj and requests); see `mapping_aliyah/README.md`.
- Sources: CBS localities 2023 and socioeconomic clusters (data.gov.il datastore API; the
  e.data.gov.il file links return 403), CBS dictionary API for code labels, OpenStreetMap through
  public Overpass mirrors (only `maps.mail.ru` answered reliably; `overpass-api.de` did not),
  Wikidata's `wbgetentities` API (the SPARQL endpoint timed out).
- 559 of 1,708 places have no founding year, mostly Arab and Palestinian towns that are
  centuries old. 254 have a circle instead of a real outline.

**Real estate** (`nadlan_prices/`)
- On 10 Dec the four real-estate folders became one. `israel_real_estate/` moved in as the Long-run
  history tab (`longrun.py`, `pipeline/`, committed aggregates in `history_data/`). `katzrin_real_estate/`
  (its data.gov.il ID was a 404) and `tel_aviv_real_estate/` (odata.org.il copy, ends Sep 2024) were
  deleted; Resale deals → Recent deals now downloads any town's deals as CSV.
- Deal records come from over.org.il's copy of the Tax Authority's public gov.il search. The owner
  confirmed (10 Dec) this is public government data and individual deals may be shown.
- nadlan.gov.il's live deal feed (`api.nadlan.gov.il/deal-data`) needs a signed token and reCAPTCHA per
  request. That is bot protection: don't build a scraper around it.
- Live at `nadlan.ziondata.link` on port 8760, now from the PC as `nadlan.service`
  (`apps/nadlan_prices/ops/README.md`); the rest of this item is the old Mac setup. The launchd agent ran
  `streamlit run app.py --server.port 8760` with cwd `nadlan_prices/` from the nadlan worktree.
  This change keeps that command, that port and that hostname. After merging, update that worktree
  and restart the agent. No plist or tunnel edit. The Long-run history tab reads the committed
  `history_data/` files, so it does not need a new crawl. Refreshing Resale deals is unchanged:
  `python3.11 crawl.py` and `python3.11 over_deals.py` in that worktree. New deals arrive daily
  through the `com.funwithdata.nadlan-refresh` agent (`nadlan_prices/ops/`), which re-fetches the
  last 90 days because deals are published weeks after signing.

## 7. Supermarket Explorer: design and traps (from the earlier supermarket handoff)

Design:
- **Maps:** OSM admin_level=8 town polygons (256 areas) as pydeck choropleths. Store counts use a
  sequential log ramp; prices use a diverging ramp.
- **Categories:** keyword-based, because the API has no category field. The earliest keyword in
  the name wins; on a tie, the longer keyword.
- **Produce:**
  - discovery is a weekly store-scoped search of 18 grocery chains × about 70 produce words;
  - prices refresh every 6 h via `/products/compare-prices?current_only=false`;
  - the everyday variety is the cheapest one carried at least 40% as widely as the chain's most
    common one;
  - the "moving" signal (`net_move`) is stores cutting vs raising the price over 3 weeks.
- **Deals:** the catalog job runs every 12 h. It searches aisle terms, prices products
  cross-chain, and checks promotions for the top 60 products × 6 chains.
- **Basket:** items are a product, "any of these", or produce by kilo. The basket is mirrored in
  `?b=`, and there's a two-store split per town.

Traps:
- **Search:** the API search is an alphabetical substring match, capped at 300 global results.
  Common words can miss the canonical product, so prefer barcodes or names that start with the term.
- **Hebrew final letters** (ן ם ף ץ ך) differ from their mid-word forms. Patterns need both.
- **Number formats:** Altair/d3 formats can't contain "₪". Put ₪ in titles or precompute labels.
- **Job locks:** `cache/.produce.lock` and `cache/.catalog.lock`. A lock younger than 3 h makes the
  app skip that job. A crashed manual run leaves a stale lock; delete it.
- **Concurrency:** jobs use their own client with `max_parallel=4`. Raising it makes the API slow
  down and return 504s.
- **Eilat** stores are VAT-free, so they top "cheapest" lists. A caption explains this.
- **Overpass:** the main server fails. `tools/build_areas.py` tries the maps.mail.ru mirror first.
- `supermarkets/cache/` is gitignored and rebuilt by the jobs.

## 8. Accounts and access

- **DNS and redirects** are in Cloudflare (zone `ziondata.link`). Tunnel routes are in the config
  file above.
- **Response headers Cloudflare should add** on the Streamlit hostnames (`bus`, `supermarkets`,
  `flights`, `mappingaliya`, `nadlan`), which this repo cannot set from Python:
  `X-Content-Type-Options: nosniff`, `Referrer-Policy: strict-origin-when-cross-origin`,
  `Strict-Transport-Security: max-age=31536000; includeSubDomains`, and
  `Content-Security-Policy: frame-ancestors https://ziondata.link https://www.ziondata.link`
  so the hub can still embed them and other sites cannot. The hub and planes send these themselves.
  Streamlit's `_streamlit_xsrf` cookie is set without `Secure` because the tunnel speaks HTTP to
  localhost; a Cloudflare transform can add `Secure` to that `Set-Cookie`.
- Cloudflare currently replaces a missing `robots.txt` with its AI content-signals file. The hub
  and planes now serve their own. In the dashboard, prefer the origin file if the managed one
  still wins.
- A Cloudflare API token saved for cloud sessions returned `401 Invalid API Token`. Until a working
  token (Zone DNS Edit) is set, DNS changes are made in the dashboard by hand.
- Cloud sessions can reach the Mac only after the owner attaches it (Claude app → Remote Control).
  Changing launch agents or deleting files there can be refused by the Mac's own safety rules; in
  that case the owner runs the command.

## 9. Suggested next steps

1. ~~Check `/meat`~~ **Done 9 Dec:** beef and cheese lists were checked by name. Exclusions added for
   ready meals, dumplings, snacks, pasta and plant-based strips. A banner now needs 5 products to rank.
2. ~~Delete `~/funwithdata/data` and drop the old stash~~ **Done 9 Dec** (section 5).
3. ~~Nadlan deploy~~ **Already live** on port 8760 from `nadlan_prices/app.py`. After this merges,
   update the nadlan worktree and restart its agent. No plist, port or hostname change.
4. ~~Katzrin~~ **Done 10 Dec:** folded into `nadlan_prices/` with the other real-estate apps.
5. ~~Serve the hub, or delete it~~ **Done:** the apex serves `hub/`. `www` redirects to the apex
   from `serve.py`.
6. ~~Bring Docker and the README in line with the live hostnames~~ **Done in the repo.** Katzrin
   and Tel Aviv routes were removed with those apps. The Mac tunnel is still what is live.
