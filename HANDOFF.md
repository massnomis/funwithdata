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
| Katzrin real estate | `katzrin_real_estate/` | not served | Blocked: needs a data.gov.il dataset ID |
| Tel Aviv real-estate heatmap | `tel_aviv_real_estate/` | not served | Works since 8 Dec on the Tax Authority's nadlan dataset (odata.org.il); not deployed |
| Mapping Aliyah | `mapping_aliyah/` | https://mappingaliya.ziondata.link | Founding years of every locality on a map |
| Israel real estate | `israel_real_estate/` | not served | Merged in PR #2; registered home sales by locality and year. No hostname yet |
| Hub (front page) | `hub/` | not served | The apex redirects to the bus site instead |
| Car TCO | removed | n/a | Removed on purpose; code is in history at commit `deab236` |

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
| (the tunnel itself) | n/a | `com.funwithdata.tunnel` | `cloudflared --config ~/.cloudflared-funwithdata/config.yml tunnel run` | `~/Library/Logs/funwithdata-tunnel.log` |

- `ziondata.link` and `www` are 301-redirected to `bus.ziondata.link` by a **Cloudflare Redirect
  Rule** (in the dashboard, not in the tunnel config).
- `nadlan.ziondata.link` (planned port 8760) has DNS but answers 404 until something is deployed.
- **Three checkouts on the Mac:**
  - `~/funwithdata` on `main`: buses, supermarkets, planes.
  - `~/funwithdata-aliyah`, a detached worktree at the reviewed commit: mapping aliyah only.
    To update it, fetch, review the new commit, then `git -C ~/funwithdata-aliyah checkout --detach <sha>`
    and `launchctl kickstart -k gui/501/com.funwithdata.mappingaliya`.
  - `~/funwithdata-flights` on branch `flights-live`, which tracks `origin/main`: flight radar only.
- `planes` and `flight_radar` share the worldwide OpenSky snapshot through
  `~/funwithdata-data/world_aircraft.json`, refreshed at most every 15 minutes (OpenSky's free limit).
- A separate tunnel and agent (`~/.cloudflared/config.yml`, `com.cloudflare.cloudflared`) serves
  `targetedrlf.space` from the unrelated `leahmass` project. **Don't mix the two.**

**Not used today:** `docker-compose.yml`, `deploy/Caddyfile` and the Dockerfiles describe an
alternative single-server deployment. Since 10 Dec they use the live hostnames (`bus.`,
`supermarkets.`, `flights.`, `planes.`, `mappingaliya.`, plus `nadlan.`), redirect the apex and `www`
to `bus.` like the Cloudflare rule, and leave out Katzrin, Tel Aviv and the hub, which are not served live. Israel real estate is
routed on a placeholder, `realestate.ziondata.link`: pick its real hostname before deploying.
`planes` and `flight_radar` share the OpenSky snapshot through a `world_data` volume. The compose
file passes `docker compose config`, but the stack has never been run.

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

Secrets, never commit or paste these:
- `supermarkets/.streamlit/secrets.toml` holds the Open Israeli Supermarkets API token
  (or the `OSM_API_TOKEN` env var).
- `~/.cloudflared-funwithdata/funwithdata.json` holds the tunnel credentials.

## 4. Repository and git workflow

- One folder per project. Nothing imports across projects. Each has its own `requirements.txt`
  and, where it has them, `tests/` (run `python -m pytest` inside the folder).
- Lint and format with ruff from the root: `ruff format . && ruff check .` (settings in `ruff.toml`).
- **Several Claude sessions push to `main` on the same day.** Always `git fetch` before pushing,
  merge rather than rebase or force, and expect `main` to have moved.
- Branches on GitHub besides `main` (10 Dec):
  - `claude/intelligent-ramanujan-t90bji`: one unmerged commit, `b9d95b8` (Israel real estate UI fixes).
  - `nadlan-prices`: three commits not on `main` (property prices: resale deals from the SQL console
    export, last known price, filter and hover fixes).
  - `claude/flights-israeli-routes`, `claude/awesome-meitner-8gkoxk` and `refactor-streamlit-app`
    are gone.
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

**Katzrin real estate** (`katzrin_real_estate/`)
- The ID in the original script returns 404. No real-estate deal dataset exists on data.gov.il
  (searched in Hebrew and English, and under the Tax Authority, Finance Ministry, Lands Authority
  and CBS organisations). The app needs a real resource ID before it does anything.

**Tel Aviv real-estate heatmap** (`tel_aviv_real_estate/`)
- Since 8 Dec it reads the Tax Authority's **nadlan dataset on odata.org.il** (CKAN datastore,
  CC BY, sales 1998 to Sept 2024) and places deals at street centres from a committed geocoding
  file. See `tel_aviv_real_estate/README.md`. It is not deployed.
- It used to call the old `nadlan.gov.il/Nadlan.REST/Main/GetAssestAndDeals` endpoint, which now
  redirects.
- The current nadlan.gov.il site loads deals from `POST https://api.nadlan.gov.il/deal-data`. That call needs a
  signed token plus a reCAPTCHA Enterprise token per request, and it returns 403 or 405 when
  refused. This is bot protection, so don't build a scraper around it.
- The official data is also incomplete: about half of homes are missing (State Comptroller, 2025).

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
- A Cloudflare API token saved for cloud sessions returned `401 Invalid API Token`. Until a working
  token (Zone DNS Edit) is set, DNS changes are made in the dashboard by hand.
- Cloud sessions can reach the Mac only after the owner attaches it (Claude app → Remote Control).
  Changing launch agents or deleting files there can be refused by the Mac's own safety rules; in
  that case the owner runs the command.

## 9. Suggested next steps

1. ~~Check `/meat`~~ **Done 9 Dec:** beef and cheese lists were checked by name. Exclusions added for
   ready meals, dumplings, snacks, pasta and plant-based strips. A banner now needs 5 products to rank.
2. ~~Delete `~/funwithdata/data` and drop the old stash~~ **Done 9 Dec** (section 5).
3. Decide the real-estate route: an exported file from the official service, or a request to the
   Tax Authority. Then deploy on `nadlan.ziondata.link` (port 8760, already reserved in the tunnel).
4. Find the Katzrin dataset ID, or fold Katzrin into the real-estate app above.
5. Either serve `hub/` on the apex instead of the redirect, or delete `hub/`.
6. ~~Bring the Docker files and README hostnames in line with the live setup~~ **Done 10 Dec**
   (section 2). Still open: a real hostname for Israel real estate.
