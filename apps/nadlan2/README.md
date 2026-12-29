# Nadlan 2

> **Status: canonical** — Nadlan 2, nadlan2.ziondata.link. See `REGISTRY.md`.

A static site showing what homes in Israel sold for, by town and neighbourhood. It is the redesigned front end for the figures built by `nadlan_prices/`.

No server is needed to run it: `index.html` loads small JSON files from `data/` and draws the maps with MapLibre GL over OpenFreeMap's dark basemap.

## Pages

- **Hot streets** (`#/streets`): dearest streets by median ₪/m² over 24 months (8+ sales), fitted lines + sale-parcel dots + top-10 rank badges on a zoomable map, top-50 nationwide toggle, and Sexy Neighbourhoods (ranked hoods, 5+ sales, solid green→red heat underlay, grey = too few sales). Street data is built on the PC by `tools/build_streets.py` into gitignored `data/streets/`; until then the page says so and still shows Sexy Neighbourhoods.
- **Map** (home): national figures, a map of towns coloured by ₪/m², highest prices, biggest five-year rises.
- **Town** (`#/town/<code>`): headline figures, price history against the national line, neighbourhood map with a detail panel, all years.
- **Rankings** (`#/rankings`): towns with a reliable figure, filterable by district and sortable.
- **Compare** (`#/compare?c=<code>,<code>`): up to four towns on one chart.
- **Estimate a home price** (`#/estimate`): a rough figure from the town median, scaled for size, age and new builds with the price-model coefficients.
- **Sales on one plot** (`#/parcel`): the residential sales recorded on one parcel, by block (gush) and parcel number (helka). The address search holds one index per town in memory and suggests street names from the register (Hebrew only; the register gives no English street names) and matches the town name in Hebrew and English; each parcel shows its 10 most recent reported deals. The place search offers towns in Hebrew and English and neighbourhoods in Hebrew.
- **Town, Last 12 quarters**: quarterly median ₪/m² with a chart and a table. Quarters with fewer than 10 sales are left out.
- **Town, By number of rooms**: median price and ₪/m² by room band for the latest full year.
- **Town, Rent and yield**: average monthly rent for the last 12 months, its change on the year before, 3/4/5-room averages and rental yield.
- **Town, Nearby section**: counts of parks, schools, kindergartens and viewpoints within 1 km and 3 km of the town centre (OpenStreetMap points).
- **Neighbourhood panel**: average rent where the name matches the map, and nearby points within 1 km and 3 km of the neighbourhood centre.
- **Estimate, comparable sales**: filters for rooms, build year and a 3, 6 or 12-month window, the median ₪/m² of the matches, and a confidence count.
- **Saved search and live parcel history** (`#/saved?k=`): only when `assets/config.js` points at the service below.
- **Investment analysis** (`#/analyst?tab=analyse|compare|watch`): deal calculator (cap rate, cash-on-cash, IRR, break-even rent/price, rent × rate sensitivity), comparable closed sales with explicit user-set adjustments, a green→red yield view gated at n ≥ 30, momentum with sample sizes, a risk card that labels unknowns, buy-vs-rent and 2–4 property compare, and a local-only watchlist with CSV export. Maths lives in `assets/analyst-core.js` (pure, node-tested); every figure shows source, period and sample, and asking-price data is never invented.
- **About the data** (`#/about`): sources, what is counted, reliability rules, limits.

## Source, licence and attribution

Every sale figure comes from deal records published by the Israel Tax
Authority (gov.il), copied for public use by over.org.il; the official
source is nadlan.gov.il. Declared closed sale prices only — asking
prices are never used, and a median is not an appraisal. Town names,
codes and outlines follow the Central Bureau of Statistics; the
socio-economic cluster is the CBS 2019 list via data.gov.il. The base
map is OpenFreeMap built from OpenStreetMap data (© OpenStreetMap
contributors, © OpenMapTiles), and nearby-amenity counts are
OpenStreetMap points. Floor bands come from the GovMap deal layer as
served on over.org.il. The About page (`#/about`) carries the same
credits for visitors.

Reuse terms, checked against the official sources on 2026-12-29:

- **Sale and rent figures:** Israel Tax Authority deal records,
  published on gov.il (official source: nadlan.gov.il) and copied for
  public use by over.org.il, which places no terms on reuse. No reuse
  licence for the underlying deal records is published by the Tax
  Authority; figures here are aggregates computed by this site — credit
  the Tax Authority and link back if you reuse them, and check with the
  official source for bulk or commercial reuse of the records
  themselves.
- **Town names, outlines and clusters:** Central Bureau of Statistics,
  via data.gov.il, used under the data.gov.il licence (commercial use
  and derivatives allowed; source credited here):
  https://data.gov.il/he/terms-of-use. The cluster list is the CBS
  dataset "אשכול כלכלי חברתי של מועצות מקומיות ויישובים לשנת 2019"
  (socio-economic cluster of localities and local councils, 2019) on
  data.gov.il, fetched by `tools/build_socioeconomic.py`; the access
  date is not recorded in this repository.
- **Base map and nearby places:** OpenFreeMap © OpenMapTiles, data
  © OpenStreetMap contributors, available under the Open Database
  License: https://www.openstreetmap.org/copyright

Floor bands come from the GovMap deal layer as served on over.org.il;
no reuse terms for that layer are stated here, so check with the
official source before reusing it. No licence file covers this folder.

Freshness is data, not prose: `data/meta.json` holds
`deals_through`, `latest_full_year`, `archive_retrieved`, `built_at`
and the town counts, and the page's trust line is built from those
fields. The static shell in `index.html` repeats the national
headline (median ₪/m², clean sales, reliable towns, deals-through
date) so the first paint and the no-script view already answer;
`tests/test_provenance_contract.py` fails if shell and data drift
apart, so a refresh must update both in the same change.

## Reliability gates

Figures are labelled, never silently ranked, below these counts:

- Town or neighbourhood headline: reliable at **at least 5 clean sales**
  in the year (neighbourhoods: 5+ sales in the last 12 months; below
  that, grey on the map and no figure).
- Hot streets: at least 8 sales per street over 24 months; street
  lines are fitted through sale-parcel centres, not surveyed
  centrelines.
- Rankings that compare places (analyst yield/momentum, comparable
  change): **n ≥ 30** clean sales, current year; five-year town
  change needs 20+ sales in both years and a similar typical home
  size, else it is shown greyed and unranked.
- Quarters, room bands and size bands: written only with at least
  10 sales (`min_sales` in the bundled file); the newest quarter is
  partial and says so.
- Comparable-sales confidence: High at 10+, Medium at 5–9, Low below
  5 matches. It describes how much the figure rests on, not accuracy.

## Rebuild the data

The data is exported from the existing history files in `apps/nadlan_prices/history_data` and `apps/nadlan_prices/sources`. Nothing is recomputed here.

```bash
python3 apps/nadlan2/tools/build_data.py
python3 apps/nadlan2/tools/build_amenities.py
NADLAN_DB=/path/to/nadlan.sqlite python3 apps/nadlan2/tools/build_rooms.py   # rooms table, small, committed
NADLAN_DB=/path/to/nadlan.sqlite python3 apps/nadlan2/tools/build_quarters.py   # quarterly figures, small, committed
NADLAN_DB=/path/to/nadlan.sqlite python3 apps/nadlan2/tools/build_parcels.py   # parcel lookup files, ~36 MB, not in git
NADLAN_DB=/path/to/nadlan.sqlite NADLAN_PRICES=/path/to/nadlan_prices python3 apps/nadlan2/tools/build_extras.py   # rent, yield, neighbourhood rent and amenities
NADLAN_DB=/path/to/nadlan.sqlite python3 apps/nadlan2/tools/build_comps.py   # comparable sales, ~7 MB, not in git
NADLAN_DB=/path/to/nadlan.sqlite python3 apps/nadlan2/tools/build_streets.py # hot streets + sexy neighbourhoods, not in git; needs the nadlan_prices env (Streamlit/pydeck) and history_data parcels
cd apps/nadlan2 && python3 -m pytest -q tests
```

Parcel and comparable files are gitignored: they are rebuilt from the deal database, which is not in this repository. Tests that need the database skip without `NADLAN_DB`.

Refresh order matters: `build_data.py` first (it writes `meta.json`,
`towns.json`, `national.json` from the pipeline history exports),
then the database-backed builders (`build_rooms.py`,
`build_quarters.py`, `build_extras.py`, `build_parcels.py`,
`build_comps.py`, `build_streets.py`), then `build_amenities.py`
(it reads the new `towns.json`). `build_floors.py` and
`build_socioeconomic.py` are independent of the deal database.
After any refresh, update the headline numbers in the `index.html`
shell to the new `meta.json`/`national.json` values and run the
tests — `test_provenance_contract.py` checks shell against data, so
a stale shell fails the suite instead of reaching visitors. There
is no scheduled refresh in this folder: freshness is whatever
`meta.json` says, and the trust line shows that date on every page.

## Service (optional)

`apps/nadlan2_service/` is a read-only FastAPI app over the deal database. It is outside the public site folder, so its source is not served. The site works without it.

```bash
cd apps/nadlan2_service
python3 -m venv .venv && .venv/bin/pip install -r requirements-dev.txt
NADLAN_PRICES=/path/to/nadlan_prices NADLAN_DB=/path/to/nadlan.sqlite \
NADLAN_REDIS_URL=redis://127.0.0.1:6379/0 NADLAN_CORS_ORIGINS=https://nadlan2.ziondata.link \
.venv/bin/uvicorn api.app:app --host 127.0.0.1 --port 8780
.venv/bin/python -m pytest -q tests
```

| Setting | Default | Meaning |
|---|---|---|
| `NADLAN_DB` | `apps/nadlan_prices/data/nadlan.sqlite` | Deal database, opened read-only |
| `NADLAN_PRICES` | `apps/nadlan_prices` | Pipeline folder, for its business rules |
| `NADLAN_REDIS_URL` | unset | Turns on the response cache, rate limits and saved searches |
| `NADLAN_CACHE_TTL` | 3600 | Seconds a response is cached |
| `NADLAN_RATE_LIMIT`, `NADLAN_RATE_WINDOW` | 60 per 60 s | Requests per client per window; 0 turns it off |
| `NADLAN_TRUST_PROXY` | unset | Set to 1 behind a tunnel, to read `CF-Connecting-IP` |
| `NADLAN_CORS_ORIGINS` | unset | Comma-separated origins allowed to call the API from a browser |
| `NADLAN_SAVED_DAYS` | 180 | Lifetime of a saved search |

Endpoints: `GET /v1/health`, `GET /v1/parcels/{code}/{gush}/{helka}`, `GET /v1/comps`, `GET /v1/search`, `GET /v1/search/addresses`, `POST /v1/saved`, `GET /v1/saved/{token}`, `GET /v1/saved/{token}/changes`. Interactive docs at `/docs`.

Saved searches have no accounts and no email. The random token in the link is the only key. Anyone with the link can see the search, and the service sends nothing. To connect the site, set `window.NADLAN_API` in `apps/nadlan2/assets/config.js`.

## Run locally

```bash
cd apps/nadlan2
python3 serve.py --port 8781
```

Then open http://127.0.0.1:8781/

## Hosting

When you change `assets/app.js`, update its `?v=` value in `index.html` (the first ten characters of `shasum -a 256 assets/app.js`). Cloudflare caches the script for up to four hours otherwise.

Any static host works. The site is a folder of plain files. In
production it is served at `nadlan2.ziondata.link` by `serve.py`
(standard library only, the `ziondata-nadlan2` unit on 127.0.0.1:8785
behind the Cloudflare tunnel), following the sibling servers
(`apps/govmap/server.py`, `apps/planes/server.py`, `apps/hub/serve.py`).
It reads the working folder directly, so a saved change is public at
once, and it serves only the public site: the shell, `assets/*.js|css`
and `data/**/*.json|geojson`. Tests, tools, this README and the server
itself answer 404.

Every response carries the sibling security headers
(`X-Content-Type-Options`, `Referrer-Policy`, `Permissions-Policy`,
`Strict-Transport-Security`) and a `Content-Security-Policy` matching
what the page loads: code only from unpkg (MapLibre, pinned with SRI
hashes), map tiles from OpenFreeMap, no inline script, and
`frame-ancestors` allowing the hub to embed the page.
`test_provenance_contract.py` pins the origin allowlist and
`tests/test_serve_headers.py` pins the headers. If the optional
service above is ever wired in via `assets/config.js`, its origin must
be added to the CSP `connect-src` in `serve.py` in the same change.

Cache policy: the shell and `data/meta.json` revalidate on every load
(ETag, so unchanged is a cheap 304), assets requested with their
`?v=<hash>` version are cached for a year as immutable (a changed
asset gets a new URL from the shell), and other data files cache for
an hour before revalidating — the archive is rebuilt by hand on a
monthly-ish cadence, so a refresh still lands the same day.

Freshness: `python3 tools/check_freshness.py` reads
`data/meta.json` and exits 1 when `deals_through` is more than 120
days old (the records lagged 82 days at the last retrieval, plus the
30-day snapshot limit the hub uses, plus margin), 2 when the meta
file is unreadable. It prints one JSON line for health monitoring;
no scheduler or alert channel is wired to it here.
