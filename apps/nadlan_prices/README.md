# Israel property prices

Streamlit app at **nadlan.ziondata.link**, the legacy explorer for property prices (canonical site: Nadlan 2, `apps/nadlan2/`, nadlan2.ziondata.link; see `REGISTRY.md`): a map, rankings
and a place explorer for average sale prices and rents by number of rooms (3, 4, 5, all) in every town
and neighbourhood, the cost of moving up a room, individual resale deals (with a CSV download for any
place), medians by place and year since 1998, and the CBS district price indices.

It absorbed three earlier apps on 10 Dec 2026: `israel_real_estate/` (now the Long-run history tab,
`longrun.py`, `pipeline/`, `history_data/`), `katzrin_real_estate/` (its data.gov.il dataset no longer
existed; Katzrin is a town here, and Resale deals → Recent deals downloads any town's deals) and
`tel_aviv_real_estate/` (its odata.org.il copy ended in 2024). Their code is in git history.

## What is and is not here

Source: the static JSON files behind the town and neighbourhood pages of nadlan.gov.il (Israel Tax
Authority). They carry the last-12-month average price/rent by rooms, quarterly history, change,
rental yield and coordinates.

**Not in the town and neighbourhood averages: price per square metre, balcony, land.** The public
nadlan.gov.il pages do not include them. Per-m² medians are in Long-run history and in the individual
resale deals. The "extra room" figure is derived (4-room average minus 3-room average in the same
place) and bundles extra area.

**Published average versus recorded deals.** The Town card's headline is the Authority's published
average sale price for all apartments (the same series as the map and rankings), not the mean of the
recorded resale deals listed below it. The two cover different sales: for Tel Aviv in the October 2026
data snapshot the
published 12-month average was ₪3.53M, while recorded resale deals averaged ₪4.93M (median ₪4.09M).
The card labels the headline "published average" and, when the published all-sizes figure sits below
the 3-room figure (as in Tel Aviv), shows a note with both measures. The collected place files carry
no sales count behind the published average, so the app says that count is not published; the
"recorded sales in a year" chip is the separate recorded-deals count, not the average's sample size.
Beside each recorded-deal list the app states that recorded deals and the published averages cover
different sales, with the deal count and median together.

## Sources, licence and reuse

Terms below were checked against the publishers' own pages on 29 December 2026; where no open
licence was found, that is stated rather than guessed.

| Source | Used for | Licence / reuse terms |
| --- | --- | --- |
| Israel Tax Authority, nadlan.gov.il public pages | Town/neighbourhood average prices and rents, quarterly series | No open reuse licence found on nadlan.gov.il (checked 29 Dec 2026); general gov.il terms reserve copyright to the State of Israel, allow fair-use quotation with the source stated, and require prior written approval to copy or publish protected material — no licence claimed, source credited beside the figures |
| over.org.il (Tax Authority deal records, long-run archive, neighbourhood layer, lookup/tenders endpoints) | Resale deals, deal counts, history medians | Its docs say use is open for any purpose and high-volume use should keep a local copy (this app does); no named licence stated |
| Tax Authority GovMap deal layer | Raw/gap deal rows after the processed feed ends | GovMap terms reserve copyright and require prior written consent to copy, distribute or publish protected material beyond fair use; no such consent is recorded here |
| OpenStreetMap (Geofabrik extract) | Town outlines, neighbourhood amenities, English neighbourhood names, part of town names | ODbL, © OpenStreetMap contributors |
| Israel Mapping Center neighbourhood layer (GovMap layer 22, via over.org.il) | Neighbourhood outlines | Source says for information only, no legal standing. GovMap terms reserve copyright to the Israel Mapping Center and partner ministries, require prior written consent to copy, distribute or publish protected material beyond fair-use quotation with the source stated, and bar commercial or non-personal use without approval; no such consent is recorded here |
| mitar.co.il city file | Urban renewal by city | CC BY 4.0, attribution in the app |
| Ministry of Construction and Housing via data.gov.il | Discounted-lottery prices per m² | Licence as published on data.gov.il for that dataset |
| Central Bureau of Statistics (api.cbs.gov.il, locality list) | District price indices, town names | CBS open licence (version 2.1, 3 Jan 2016): copy, distribute, publish and make derivative works, commercial or not, with the source acknowledged in the licence's format and no suggestion of CBS endorsement — https://www.cbs.gov.il/en/Pages/Enduser-license.aspx |

## Collect the data

```bash
python crawl.py                  # ~2,100 requests at 5 s each, about 3 hours; resumable
python crawl.py --only settlements --max 20   # small trial
```

One request at a time with the 5 s delay in the site's robots.txt, an honest User-Agent, stops if the
site refuses a run of requests. Pages fetched in the last 25 days are skipped; the data changes
about monthly. Output: `data/nadlan.sqlite` (git-ignored; override with `NADLAN_DB`).

## Run

```bash
pip install -r requirements.txt
python serve.py   # installs the static shell/link preview first, then runs Streamlit
python -m pytest tests          # includes the long-run history tests
```

## Urban renewal

`sources/mitar_cities.json` is mitar.co.il's city file (CC BY 4.0, attribution in the app). Refresh it
from https://mitar.co.il/data/cities.json. It is joined to towns by name, so only about a tenth match so far.

## Polygons

Towns with an outline are drawn as polygons. `sources/municipalities.geojson` is built from
OpenStreetMap admin_level 8 boundaries, plus `place=village` (and town, hamlet) areas for villages
that have no municipal boundary of their own (ODbL, © OpenStreetMap contributors). A last pass gives
`landuse=residential` areas to towns that still have no outline: an area named after the town (within
3 km of its point), or else the nearest unnamed area holding the point (within 250 m, under 2 km²). Each
area goes to one town; admin and place outlines always win. Such shapes carry `"source": "residential"`:

```bash
python extract_osm.py israel-and-palestine-latest.osm.pbf osm_admin8.geojson   # needs: pip install osmium
python build_boundaries.py osm_admin8.geojson
```

Source extract: Geofabrik, `israel-and-palestine`. `build_boundaries.py` reads the town points from
`data/nadlan.sqlite`. Towns without a polygon stay as points (no population-sized circles: a made-up circle
would pass for a real outline on a price map). Matching is by Hebrew name.

### Neighbourhood polygons

`sources/neighbourhoods.geojson` is built from the Israel Mapping Center neighbourhood layer
(over.org.il, dataset f6a7046f-921d-4fe2-b82d-b4eadc9c8a9b; GeoJSON download):

```bash
python3.11 build_neighbourhoods.py neighbourhoods.geojson
```

Matching to nadlan neighbourhoods is by normalised town and neighbourhood name (about 61% match).

### Neighbourhood amenities

`sources/amenities.csv` holds OSM-mapped schools, kindergartens, parks/playgrounds and viewpoints
(ODbL, © OpenStreetMap contributors), used for straight-line proximity from each neighbourhood's
centre. Rebuild it from the Geofabrik extract:

```bash
python extract_osm_amenities.py israel-and-palestine-latest.osm.pbf sources/amenities.csv
```

Distances are straight-line, not walking routes; viewpoints are a proxy for an outlook, not an
apartment view.

Modules: `source.py`, `urban.py`, `geo.py`, `build_boundaries.py` (fetch + parse), `db.py` (SQLite + tables), `crawl.py`, `cbs.py`, `colors.py`, `longrun.py` (Long-run history tab), `pipeline/` (its build), `app.py`.

## Discounted lotteries

`lotteries.py` reads "נתונים תקופתיים - תכנית דירה בהנחה" (Ministry of Construction and Housing) from the
data.gov.il datastore API, resource `7c8255d0-49ef-49db-8904-4cf917586031`. It has the published price per m²
for subsidised new-build lotteries. These are not resale prices. The app caches the fetch for a day.

## Resale deals (over.org.il)

`over_deals.py` downloads the Tax Authority's resale deal records through the public API of
over.org.il (dataset `fd06f5ae-8a4f-4120-b275-8a514ad23499`), in weekly windows, into the `deals` table.
The site's docs say use is open for any purpose and that high-volume use should keep a local copy, so the
app reads only from that copy. The API returns 200 rows per request and reports at most 10,000 per query; a
capped week is split into days. The download is resumable.

```bash
python over_deals.py --from 2024-01-01 --to today   # about 150 weekly windows, roughly 1.5 to 2 hours
python over_deals.py --recent 90                    # re-fetch the last 90 days and replace them
```

Deals reach the source weeks after they are signed, so on the Mac a launchd agent runs
`--recent 90` every day at 05:15 (`ops/refresh_deals.sh`, install steps in `ops/README.md`).

**Sales after the processed feed's last date (raw layer).** The processed feed stops at 17 September 2026
and is thin for July to September, while the Tax Authority's GovMap deal layer (the same deals, unprocessed)
has them. `pipeline/govmap_window.py` reads that layer one week at a time, by `date_from`/`date_to` and
`property_type`, and writes JSON lines. `pipeline/govmap_ingest.py` loads apartment rows into their own table,
`govmap_deals`, with the same columns as `deals`, so the nightly refresh never touches them. Caveats: each row
is treated as a whole flat (`portion_fraction` = 1, so a part-share sale is understated), `year_built` is empty,
and rows whose settlement name has no processed match carry no settlement code. Rows on or before the processed
feed's newest date are retired by the ingest, so the processed feed wins once it publishes those dates.

The same layer also fills the gap from 1 July to 17 September 2026: sales with no match in `deals`
on gush, parcel, deal date and amount (the crosscheck_govmap.py key) are loaded with `--source gap`.
Gap rows are retired once the processed feed holds the same sale.

The app reads both tables through the `sales` view (`deals` plus `govmap_deals`) wherever recent sales and
12-month medians are shown, and falls back to `deals` alone where the raw layer is not loaded. The Places
and town figures still come from over.org.il's own summary tables, so they remain processed-only.

```bash
python -m pipeline.govmap_window 2026-09-18 2026-12-21 data/govmap_window.jsonl
python -m pipeline.govmap_ingest data/govmap_window.jsonl data/nadlan.sqlite --from 2026-09-18 --to 2026-12-21
python -m pipeline.govmap_window 2026-07-01 2026-09-17 data/govmap_gap.jsonl
python -m pipeline.govmap_ingest data/govmap_gap.jsonl data/nadlan.sqlite --from 2026-07-01 --to 2026-09-17 --source gap
```

Earlier years come from the site's SQL console, one full-table export per year, saved as
`data/over_deals_csv/over_deals_YYYY.csv` (git-ignored). `over_history.py` loads them into the same `deals`
table, one transaction per year, and replaces a year's rows when run again. The app loads the full
history, from 1998 on; 2024 and later are skipped because the API covers them. Exports before 1998
stay on disk but are not loaded:

```bash
python over_history.py                  # 1998–2023 files (about 35 seconds)
python over_history.py --from-year 2019 # only the later years
```

Don't run `over_deals.py` with a `--from` before 2024 after this, or those years will be stored twice.

The Trend tab's quarterly series comes from data.nadlan.gov.il and starts only at 2021-03.
`build_series_history.py` fills the earlier years from the deals table (median apartment sale price per
town and quarter, 1998 on, for all rooms and 3, 4 and 5 rooms, with the national median) and splices them
to the published series' level: a per-town ratio over the quarters both cover, so the line meets without
a step. The rows go into `series_history`; `db.series_table` shows the published `series` rows where they
exist and these elsewhere (about 30 seconds). The Sales breakdown's hedonic model is fitted from the whole
deals table, 1998 on, and written to `sources/hedonic.json` (`--since` trims the start; about 2 minutes):

```bash
python build_series_history.py
python build_hedonic.py
```

`deals.py` holds the filters and medians. Price per m² is the source's normalised figure.
Resale deals → Recent deals shows the newest 300 deals for a place and downloads all of them as CSV
(UTF-8 with a byte-order mark, so Hebrew opens in Excel).

## Long-run history (since 1998)

The Long-run history tab (`longrun.py`) shows medians by locality, district and year from the **full**
over.org.il archive (about 3.2 million rows, 1998 to now), parcel maps by town, and an audit of the
source. It reads only the small tables in `history_data/`, which are committed; the raw archive (about
520 MB) stays in `.cache/` (git-ignored). The individual deals above (1998 on) live in the SQLite
database; the two views share the source but not the storage.

```bash
pip install -r requirements-build.txt
python -m pipeline.fetch     # download the archive and the CBS localities file (about 10 min)
python -m pipeline.build     # rebuild history_data/ and the audit (add --fetch to download again)
```

Each home sale is either **clean** or excluded by the first rule it fails, in this order, so the counts
add up: not a home type; partial share (`portion` below 1); deal date invalid; no settlement code;
area outside 10–1,000 m²; amount below ₪10,000; price per m² outside ₪1,000–200,000. The limits are in
`pipeline/clean.py`, and the audit reports each one. Prices are nominal ₪. A locality median is shown as
reliable with at least 5 clean sales. Settlement codes are joined to CBS by code, not by name. The latest,
partial year is counted but not used for medians.

Parcel maps are built per town into `history_data/parcels/`, and the Parcels sub-tab offers every town
that has one. Shapes come from two open over.org.il sources: `pipeline/parcels.py` (one call per parcel,
few shapes) and `pipeline/parcel_shapes.py` (the Survey of Israel parcel layer, about 1.09 million
parcels, fetched in bulk by small map boxes outward from the town centre). `pipeline/parcel_deals.py`
uses the first source's polygon where there is one and the layer's otherwise.

```bash
python -m pipeline.parcel_towns --top 12     # the 12 towns with the most clean sales: shapes, then deals
python -m pipeline.parcel_towns 9000 4000    # or name the towns

python -m pipeline.parcel_shapes 5000 3000   # the two steps on their own: resumable, about 27 calls a minute
python -m pipeline.parcel_deals 5000         # then once per town
```

Block (gush) and parcel (helka) numbers are matched as whole numbers, so `06111` and `6111` are the same
block. A sale is placed on the per-parcel shape if there is one, else on the layer parcel filed under the
town, else on a parcel the layer files under a neighbouring locality inside the boxes walked for the town
(kept in `.cache/parcel_shapes/{code}.others.jsonl`; `python -m pipeline.parcel_shapes --others 5000`
backfills it for a town walked before this was saved). Once a town's walk finishes, `parcel_shapes`
writes `.cache/parcel_shapes/{code}.done.json`, and every clean sale left off the map gets a reason in
`{code}_coverage.json` (`clean_sales_unplaced_by_reason`): `parcel_not_in_layer` (the block is there, the
parcel number isn't, as after a re-division), `block_not_in_layer`, or `no_block_number`.
`{code}_gaps.json` lists the blocks with the most unplaced sales for each reason. The map warns about a
partial map only while shapes are still being fetched. Sales with `parcel_not_in_layer` are still drawn,
on their whole block: `{code}_blocks.geojson.gz` holds one outline per block (the union of the block's
layer parcels) with those sales' statistics, and the Parcels map shades it lighter under the parcels
(`clean_sales_on_block_outline` counts them). In Tel Aviv and Jerusalem these are sales on parcel numbers
that the parcel register itself no longer has, so no parcel match can place them.

## Neighbourhoods, property lookup and land tenders (over.org.il)

- **Neighbourhoods** (`hoods.py`): every neighbourhood polygon in Israel coloured by median ₪ per m² of
  apartment sales in the last 12 months, and by the change on the year before. Build it with
  `python -m pipeline.hood_prices` (about 600 map tiles, one a second, about 10 minutes) into
  `history_data/hood_prices_1y.geojson.gz`. Until then the tab says it has not been built.
- **Look up a property** (`lookup.py`): an address or a gush and helka gives the parcel's shape, every
  recorded sale on it, its CBS statistical area and any Land Authority tender that included it.
- **Land tenders** (`tenders.py`): a town's state land tenders by year, land cost per home beside the
  town's median home sale, lots open for bids now. Winner and bidder names are left out.

The lookup and tenders tabs call over.org.il's open GET endpoints from the Streamlit server when a
visitor types something, never from the visitor's browser, and cache each answer for a day.
`pipeline/overapi.py` is the shared polite client (paced, honours Retry-After on 429).

## Pro analysis

`pro.py` adds a **Pro analysis** tab built from the same resolved-deal table as Sales breakdown:

- **Valuation & comps:** time- and attribute-adjusted comparable sales, a central estimate, an
  80% range, and a last-12-months accuracy check. The model uses the hedonic coefficients in
  `sources/hedonic.json` for area/rooms/age/new status and the town's quarterly ₪/m² trend. A trust
  strip (sales in 12m, freshness, missing build year/rooms, outlier share, grade) sits above the
  result, followed by a hedonic driver decomposition and a characteristics-adjusted fair-value gap
  versus comparable towns.
- **Indices & momentum:** quarterly medians with approximate 95% bands, a CPI-adjusted (real ₪)
  toggle, seasonal adjustment, a same-address repeat-sales index, a hedonic mix-adjusted town index,
  a latest-complete-year momentum table, a transaction-activity proxy (quarterly volume and
  new-build share), and a rebased multi-town comparison basket.
- **Investment:** levered cash-flow/IRR model with editable growth, cost, purchase-tax and exit
  assumptions, a price-growth sensitivity table and a simple rent-vs-buy comparison.
- **Portfolio & credit:** multiple properties with value, loan, rent and opex; aggregate LTV,
  equity, cap rate, DSCR and cash flow; town concentration/HHI; a price/rate stress grid; CSV export.
- **Expensive streets map** (`street_map.py`, Expensive streets tab): each ranked street drawn as a
  line coloured by its median ₪/m², with a small dot on each parcel its sales fall on (gush and
  helka, matched to `history_data/parcels/`). There is no street centreline in the data, so the line
  is fitted through the sale parcels' centres (a principal curve: averaging plots on both sides
  settles it near the middle of the street) and breaks across gaps over 450 m with no sales; the
  caption under the map says so. A street whose sales have no parcel outline is counted under the
  map instead of drawn. Streets in one town that share a name are told
  apart when at least 2 km without a sale lies between them (`street_ranks.split_same_name`).
- **Risk & micro-location:** street-level premiums parsed from addresses, urban-renewal context,
  and a live parcel risk screen (shelters, airport noise, zoning, police cases, tenders).
- **Watchlist:** town baselines, new-deal and price-move alerts. The list stays
  in the visitor's own session — other visitors cannot see or change it — with
  JSON download/upload to keep it between visits. `ops/watchlist_check.py`
  still reads the owner's offline `data/pro_watchlist.json` for a scheduler;
  the public page no longer reads or writes that file.
- **Saved views & notes:** named town/threshold views and notes. The site is public and has no accounts, so
  they stay in the visitor's own page and are never written to disk; JSON export and import keep them
  between visits. `NADLAN_SHARED_WORKSPACE=1` keeps one shared file instead (`data/pro_workspace.json`, or
  `NADLAN_WORKSPACE`), which every visitor can change: only for a private deployment.
- **Trust & data:** per-town trust table (exportable), per-town audit, anomaly flags (₪/m² bounds,
  non-positive amount/area, suspect duplicates, partial latest quarter), a versioned dataset manifest
  (JSON) with schemas/source lineage/limitations, model card, methodology notes and CSV/JSON exports.

The supporting modules are plain pandas/numpy and tested without Streamlit:

- `quality.py` — trust grades, missingness/outliers, freshness, partial-quarter detection,
  transaction-activity proxy, anomalies and the dataset manifest. No listings/DOM/asking-price data
  exists in the Tax Authority archive, so activity is explicitly labelled transaction-side only.
- `macro.py` — CBS consumer price index snapshot `sources/cpi.json` (series 120010, monthly % changes
  chained across base years) and real-terms helpers. Refresh with `python macro.py`.
- `analytics.py` — seasonal adjustment, hedonic mix-adjusted index (quarter + area/rooms/age/new
  regression), driver decomposition, fair-value gap regression and rebased comparison baskets.
- `portfolio.py` — portfolio aggregation, leverage/yield/DSCR, stress grid and concentration.
- `workspace.py` — local saved views/notes/export/import.

These are statistical screening tools built from declared sale prices, not formal appraisals. An
authenticated API, push notifications and vector tiles are not included; the public site exposes
downloads and a scheduler-friendly alert script instead.

## Display notes

- `present.py` formats money, counts, dates ("17 Sep 2026") and names. Hebrew is wrapped in Unicode isolates
  so numbers next to it keep their order. English town names are in `sources/locality_names_en.json`
  (rebuild with `python build_names.py ../mapping_aliyah/data/localities.geojson.gz`).
- Town and district names are shown in English and Hebrew wherever a place is labelled (maps, tooltips,
  tables, charts); neighbourhood names stay Hebrew only. Every quantitative map shares the green (low) to
  red (high) ramp in `colors.py`; `longrun.py` uses the same ramp for its quintile bands.
- Rankings and Top 5 only include places with at least `deals.MIN_DEALS` resale deals in the last 12 months.
- Map tooltips are filled from plain-text properties (`present.tooltip`). `app.py` carries a small CSS fix so
  Streamlit's map tooltips appear next to the pointer instead of off screen.
- `tests/test_app_combinations.py` runs the whole app on a synthetic database for every Market x Level x
  size x colour choice.
