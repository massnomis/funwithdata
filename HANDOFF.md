# HANDOFF: funwithdata / ziondata.link

Last updated 10 December 2026. Read this before changing anything that is live.

## 1. What this is

One repository (`massnomis/funwithdata`) of small Israeli open-data projects, one folder
each. The live ones are served from the Mac `Sams-MacBook-Pro-2` through a Cloudflare tunnel under
**ziondata.link**.

| Project | Folder | Live at | State |
|---|---|---|---|
| Stride Explorer (buses) | `buses/` | https://bus.ziondata.link | Live |
| Supermarket Explorer | `supermarkets/` | https://supermarkets.ziondata.link | Live, includes the new Meat & cheese page (`/meat`) |
| Live aircraft radar | `flight_radar/` | https://flights.ziondata.link | Live, runs from a separate checkout (see 2) |
| Sky over Israel | `planes/` | https://planes.ziondata.link | Live (not Streamlit: `server.py` plus a static page) |
| Israel property prices | `nadlan_prices/` | https://nadlan.ziondata.link | Live on port 8760, from a separate worktree. The only real-estate app; absorbed `israel_real_estate/`, `katzrin_real_estate/` and `tel_aviv_real_estate/` on 10 Dec (see 6) |
| Mapping Aliyah | `mapping_aliyah/` | https://mappingaliya.ziondata.link | Founding years of every locality on a map |
| Hub (front page) | `hub/` | https://ziondata.link | Live. `www` is the same server; `serve.py` redirects it to the apex |
| Nadlan 2 | branch `nadlan2` | https://nadlan2.ziondata.link | Live, static files |
| Basket Map | `massnomis/supermarket2` (separate repository) | https://supermarket2.ziondata.link | Live, supervised by `com.funwithdata.supermarket2` |
| Bus Map prototype | branch `feat/bus-map-prototype`; runs from `~/bus-map-prototype` | https://bus2.ziondata.link | Live prototype; reports its feed health at `/api/status` |
| Car TCO | removed | n/a | Removed on purpose; code is in history at commit `deab236` |

**The apps moved into `apps/` on 23 December 2026** (`buses/` is now `apps/buses/`, and so on). Folder
names below that start with an app's name are relative to `apps/`. The paths in the launchd table in
section 2 are where the Mac runs each app **today**, in checkouts from before the move. **Do not
fast-forward a live checkout past the move without the steps in section 3, "Moving a live checkout to
`apps/`": the agents would point at folders that no longer exist.**

## 2. How the live site is served

Everything runs on the Mac (`/Users/massnomis`) as launchd agents, with `/usr/local/bin/python3.11`
(Python 3.11.3). Cloudflare tunnel `funwithdata` (config `~/.cloudflared-funwithdata/config.yml`)
maps each hostname to a local port.

| Hostname | Port | launchd agent | Runs | Log |
|---|---|---|---|---|
| bus.ziondata.link | 8720 | `com.funwithdata.buses` | `~/funwithdata/buses/app.py` (cwd `buses/`) | `~/Library/Logs/funwithdata-buses.log` |
| supermarkets.ziondata.link | 8730 | `com.funwithdata.supermarkets` | `~/funwithdata/supermarkets/app.py` | `~/Library/Logs/funwithdata-supermarkets.log` |
| planes.ziondata.link | 8750 | `com.funwithdata.planes` | `~/funwithdata/planes/server.py` | `~/Library/Logs/funwithdata-planes.log` |
| mappingaliya.ziondata.link | 8740 | `com.funwithdata.mappingaliya` | `~/funwithdata-aliyah/mapping_aliyah/app.py` | `~/Library/Logs/funwithdata-mappingaliya.log` |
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
    579,070 deals, over.org.il deals through 2026-12-08 plus the yearly history CSVs).
    This change does not move the hostname, the port, or the entry file.
- `planes` and `flight_radar` share the worldwide OpenSky snapshot through
  `~/funwithdata-data/world_aircraft.json`, refreshed at most every 15 minutes (OpenSky's free limit).
- A separate tunnel and agent (`~/.cloudflared/config.yml`, `com.cloudflare.cloudflared`) serves
  `targetedrlf.space` from the unrelated `leahmass` project. **Don't mix the two.**

**Not used today:** `docker-compose.yml`, `deploy/Caddyfile` and the Dockerfiles describe an
alternative single-server deployment. Hostnames match the live ones (`bus.`, `supermarkets.`,
`flights.`, `planes.`, `nadlan.`, `mappingaliya.`, hub on the apex). Katzrin and Tel Aviv routes
are gone because those apps were folded into `nadlan_prices/`. The stack has not been started;
the Mac tunnel is what is live.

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
- Already live at `nadlan.ziondata.link` on port 8760. The launchd agent runs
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
