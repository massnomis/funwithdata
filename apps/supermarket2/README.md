# Supermarket2

> **Status: canonical** — Basket Map, supermarket2.ziondata.link. See `REGISTRY.md`.

Israel's grocery prices, in the open: one product, every chain, every store. A second
take on the Streamlit app in `apps/supermarkets/`, built as a proper web app.

- `api/`: FastAPI service, read-only. It reads the data layer and cache of the Streamlit app
  (`apps/supermarkets`), which alone holds the Open Israeli Supermarkets API token and keeps the cache
  current. This app never calls that API: it shapes the cached answers and serves the built web app.
- `web/`: React and TypeScript (Vite). Client-side routes, Hebrew-first text, dark palette
  carried over from the Streamlit app.

## Run it

Needs Python 3.11+ and Node 22+. Secrets are never committed.

The API reads the Streamlit app's data layer, so it needs a checkout of the supermarkets app
(`apps/supermarkets` in [funwithdata](https://github.com/massnomis/funwithdata)) and the cache that app
keeps current. No API token is needed here: the Streamlit app holds it.

```bash
export SUPERMARKETS_SRC="$HOME/funwithdata/apps/supermarkets"   # the Streamlit app's code
export SUPERMARKETS_CACHE_DIR="$HOME/Library/Application Support/supermarkets/cache"
python3.11 -m venv ~/venvs/supermarket2 && ~/venvs/supermarket2/bin/pip install -r api/requirements.txt
cd web && npm install && npm run build && cd ..
~/venvs/supermarket2/bin/uvicorn app.main:app --app-dir api --port 8800
```

Open http://localhost:8800. For hot reload during development, run `npm run dev` in `web/`
(http://localhost:5173 proxies `/api` to port 8800).

The API never runs the data pipeline and never calls the upstream API. Keep the Streamlit service (or
its refresh jobs) running so the cache stays current. A page whose data is not in that cache shows an
error saying the app is read-only, until the cache has it.

Tests use a stub of the data layer and need no token or cache:
`~/venvs/supermarket2/bin/python -m pytest -q api/tests`. Map and place-search tests: `npm test` in `web/`.

## Pages

Every section of the Streamlit app has a page. Tables and bar or line charts replace the Streamlit
visuals; the maps and some charts are not built yet (see "Not yet" below).

| Section | Page | Status |
| --- | --- | --- |
| Prices | Overview (`/`) | Done |
| Prices | Compare prices (`/search`, `/products/{barcode}`) | Done: banners, towns, every store, deals on demand. Price-spread chart and map not yet. |
| Prices | Staples index (`/index`) | Done: table with bars as numbers. Diverging chart not yet. |
| Prices | Deals (`/deals`) | Done: bargains, banner deals, promotions. Featured cards and map not yet. |
| Prices | Price history (`/history`) | Done: shelf timelines from over.org.il, staples series. Tzrifin history is on the Wholesale page. |
| Produce & meat | In season (`/season`) | Done: items, typical and cheapest brand, item history, brands, varieties. Calendar chart not yet. |
| Produce & meat | Exotic fruit (`/exotic`) | Done: prices, chains, market markup, who carries what. Trend charts and store map not yet. |
| Produce & meat | Wholesale (`/wholesale`) | Done: latest survey, index, movers, shelf markup, item history. Board chart not yet. |
| Produce & meat | Meat & cheese (`/meat`) | Done: banner index, products, towns. Map not yet. |
| Shop & stores | Chains (`/chains`, `/chains/{brand}`) | Done: banners, towns list, staples index. Town map not yet. |
| Shop & stores | Store finder (`/stores`, `/stores/{id}`) | Done: filters, directory, store price and rank. Map and in-store search not yet. |
| Shop & stores | Who sells what (`/who-sells-what`) | Done: tiers, plain-language differences, aisle grid, store profiles |
| Shop & stores | Basket (`/basket`) | Done: list kept in the browser, store totals, banner totals, two-store split. Map not yet. |
| Data | Pipeline (`/pipeline`) | Done: status, stale feeds, feeds table. Timeline charts are unavailable: the upstream returns 403 for them. |

## Speed of Meat & cheese

A cold build is mostly product-name searches upstream, which can take minutes. The API keeps each
finished answer for 30 minutes, then serves it while rebuilding behind the reader; a failed or partial
rebuild never replaces a complete answer. Two optional settings:

- `SUPERMARKETS2_CACHE_DIR`: a folder of this app's own, so finished answers survive a restart (up to a day old).
- `SUPERMARKETS2_WARM=1`: build both aisles at start-up (this calls the upstream at every start).

## Not yet

- Maps use OpenStreetMap street tiles from tile.openstreetmap.org, so the browser contacts that host.
  OSM's tile policy asks for light use; a busy public site should switch to a tile provider or a proxy.
- Charts that are still tables: staples and wholesale diverging bars, the season calendar, exotic trends.
- Testing: the API has stub-based tests (`api/tests`); the web tests cover map maths and the pure helpers,
  not the components.

## API

| Path | What it returns |
| --- | --- |
| `GET /api/overview` | Coverage counts and pipeline status |
| `GET /api/search?q=&offset=&limit=` | Product name search, 60 at a time |
| `GET /api/products/{barcode}` | Price per banner and store, typical price |
| `GET /api/products/{barcode}/deals` | Current promotions for the product |
| `GET /api/stores/{id}/price?barcode=` | One store's price for a product and its rank |
| `GET /api/index?min_stores=` | Staples index per banner |
| `GET /api/deals?min_off=&kind=&area=&hood=&q=&sort=&max_age_days=&offset=&limit=` | Bargains, banner deals, promotions |
| `GET /api/brands`, `GET /api/brands/{brand}` | Chains and their banners, towns, index |
| `GET /api/stores?town=&brand=&q=&area=&hood=` | Store directory |
| `GET /api/pipeline` | Feed freshness and processing status |
| `POST /api/basket` | A shopping list priced per store: see [docs/api.md](docs/api.md) |
| `GET /api/health` | Liveness |
