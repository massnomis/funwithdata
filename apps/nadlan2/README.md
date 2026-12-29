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
- **Plot lookup** (`#/parcel`): the residential sales recorded on one parcel, by block (gush) and parcel number (helka). The address search holds one index per town in memory and suggests street names from the register (Hebrew only; the register gives no English street names) and matches the town name in Hebrew and English; each parcel shows its 10 most recent reported deals. The place search offers towns in Hebrew and English and neighbourhoods in Hebrew.
- **Town, Last 12 quarters**: quarterly median ₪/m² with a chart and a table. Quarters with fewer than 10 sales are left out.
- **Town, By number of rooms**: median price and ₪/m² by room band for the latest full year.
- **Town, Rent and yield**: average monthly rent for the last 12 months, its change on the year before, 3/4/5-room averages and rental yield.
- **Town, Nearby section**: counts of parks, schools, kindergartens and viewpoints within 1 km and 3 km of the town centre (OpenStreetMap points).
- **Neighbourhood panel**: average rent where the name matches the map, and nearby points within 1 km and 3 km of the neighbourhood centre.
- **Estimate, comparable sales**: filters for rooms, build year and a 3, 6 or 12-month window, the median ₪/m² of the matches, and a confidence count.
- **Saved search and live parcel history** (`#/saved?k=`): only when `assets/config.js` points at the service below.
- **Investment analysis** (`#/analyst?tab=analyse|compare|watch`): deal calculator (cap rate, cash-on-cash, IRR, break-even rent/price, rent × rate sensitivity), comparable closed sales with explicit user-set adjustments, a green→red yield view gated at n ≥ 30, momentum with sample sizes, a risk card that labels unknowns, buy-vs-rent and 2–4 property compare, and a local-only watchlist with CSV export. Maths lives in `assets/analyst-core.js` (pure, node-tested); every figure shows source, period and sample, and asking-price data is never invented.
- **About the data** (`#/about`): sources, what is counted, reliability rules, limits.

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
python3 -m http.server 8781 --bind 127.0.0.1
```

Then open http://127.0.0.1:8781/

## Hosting

When you change `assets/app.js`, update its `?v=` value in `index.html` (the first ten characters of `shasum -a 256 assets/app.js`). Cloudflare caches the script for up to four hours otherwise.

Any static host works. The site is a folder of plain files. It is served at `nadlan2.ziondata.link` by a local static server behind a Cloudflare tunnel. That server reads the working folder directly, so a saved change is public at once; Cloudflare caches assets for up to four hours, so a purge is needed for an immediate update.
