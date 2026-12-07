# HANDOFF: Supermarket Explorer (supermarkets.targetedrlf.space)

## 1. Goal & decisions
- Streamlit app on the Open Israeli Supermarkets API, served via the Cloudflare tunnel at
  `supermarkets.targetedrlf.space` (LaunchAgent `com.funwithdata.supermarkets`, port 8730).
- User asked for:
  - town polygons shaded instead of dots
  - a much more flexible basket
  - product categories
  - an "In season" page (fruit by price per kg)
  - a "crazy deals" page
  - any other improvements
- Decisions:
  - **Maps:** OSM admin_level=8 polygons (256 areas) drawn as pydeck PolygonLayer choropleths.
    - Store counts use a sequential navy→pale-blue log ramp; prices use diverging blue/gray/red.
  - **Categories:** keyword-based (the API has no category field). The earliest keyword in the name wins; on a tie, the longer keyword.
  - **Produce:**
    - Discovery: weekly store-scoped search of 18 grocery chains × about 70 produce words.
    - Pricing: every 6 hours via `/products/compare-prices?current_only=false`, which also gives previous prices.
    - Everyday variety per chain = the cheapest among varieties carried at least 40% as widely as the chain's most common one.
    - "Moving" signal = stores that cut vs raised the price in the last 3 weeks (`net_move`). The 30-day median was almost always 0.
  - **Deals:** the catalog job runs every 12 h:
    - search terms per aisle, keeping names that start with the term first;
    - cross-chain prices for each product;
    - promotions for the top 60 products × 6 chains.
  - **Basket items:** product, "any of these" (several barcodes), or produce by kg.
    - The basket is mirrored to `?b=`; presets, CSV import/export, and a two-store split per town.
  - **Staples swapped:** bread, canola, tahini and Turkish coffee replaced by tortillas 7290107974073, chickpeas 7290017105895,
    hummus 7290104061417 and Nescafé 8801055724284.

## 2. Files modified / added (all under ~/funwithdata/supermarkets/)
- **New:**
  - `categories.py`, `produce.py`, `catalog.py`, `jobs.py`
  - `views/season.py`, `views/deals.py`
  - `tools/build_areas.py`
  - `assets/areas.geojson`, `assets/town_areas.json`
  - `README.md`, `HANDOFF.md`
- **Changed:**
  - `config.py`: AREAS_FILE, TOWN_AREAS_FILE, staples.
  - `osm_client.py`: `compare_prices`; `max_parallel` constructor argument; `accept=(503,)` for pipeline.
  - `data.py`:
    - area loaders and `area_summary`/`area_prices`;
    - `prices_from_raw`; `product_promotions(fetch=, workers=)`;
    - new `compute_basket` and `BasketResult.lines`, `best_store_pairs`;
    - removed `city_summary`/`city_prices`.
  - `ui.py`: `choropleth`, `seq_rgb`, `SEQ_DARK_TO_LIGHT`, `cards`, CSS (.note/.card), `range_chart` color args, footer OSM credit.
  - `nav.py`: rewritten (item schema, encode/decode, `sync_url`).
  - `app.py`: `jobs.start()`; In season and Deals pages.
  - `views/basket.py`: rewritten.
  - `views/overview.py`, `views/price_check.py`, `views/chains.py`, `views/stores.py`: maps, aisles, teasers.
- **Outside the repo:** cache files in `supermarkets/cache/` (gitignored); scratch scripts in
  `/private/tmp/claude-501/s/247763427858/scratchpad/scripts/` (`run_produce.py`, `run_catalog.py`).

## 3. Status & next steps
- **Done:**
  - Both background builds finished:
    - produce: 198k store prices;
    - catalog: 334 products, 9.6k store deals, 1.3k promotions.
  - Lock files removed. The app was restarted after the last edits and the health check returned ok.
  - Basket verified in the browser: staples, presets, share link, two-store split.
  - Overview choropleth verified.
- **Not yet verified in the browser:**
  - In season page (after the `net_move` change)
  - Deals page
  - Overview teasers
  - Price check "By town" map and aisle pills
  - Stores and Chains maps
  - Data pipeline page
- **Next exact step:** open http://127.0.0.1:8730/season, then /deals, /, /prices?barcode=7290004131074, /stores, /chains,
  /pipeline. For each, check console and `~/Library/Logs/funwithdata-supermarkets.log` for tracebacks, then fix.
- **Then:**
  - Run `python3.11 -m pyflakes *.py views/*.py tools/*.py`.
  - Commit ONLY `supermarkets/` (and `.gitignore` if changed). Message ends with
    `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`. Do not push unless asked.
- **Restart:**
  - `launchctl kickstart -k gui/$(id -u)/com.funwithdata.supermarkets`
  - `curl -s --retry 20 --retry-connrefused --retry-delay 1 -m 5 http://127.0.0.1:8730/_stcore/health`

## 4. Known traps / don't touch
- **Bus app:** another session has uncommitted edits in ~/funwithdata (`data_processor.py`, `ui_components.py`,
  `gtfs_feed.py`, `config.py`, `modes/*`, root `README.md`). Never stage or commit those, and never switch branches.
- **Secrets:** never commit `supermarkets/.streamlit/secrets.toml` (API token) or `supermarkets/cache/`.
- **Python:** use `/usr/local/bin/python3.11`.
- **Number formats:** Altair/d3 formats can't contain "₪". Put ₪ in titles, or precompute label strings.
- **Hebrew final letters:** ן/ם/ף/ץ/ך differ from their mid-word forms. Patterns and search queries need both forms.
- **Search:** the API search is alphabetical substring, at most 300 global results. Common words ("חלב") can miss the
  canonical product, so prefer known barcodes or names that start with the term.
- **Job locks:** files `cache/.produce.lock` and `cache/.catalog.lock`. A lock younger than 3 h makes the app skip that job.
  A crashed manual run leaves a stale lock; delete it.
- **Concurrency:** jobs use their own client with `max_parallel=4`. Don't raise it: the API slows down and returns 504s.
- **Eilat:** stores are VAT-free, so they top "cheapest" lists. A caption explains this on the Basket page.
- **Overpass:** the main Overpass server fails. `tools/build_areas.py` uses the maps.mail.ru mirror first.
- **Agent rules:** don't put the model id in commits. Keep the API token server-side.
