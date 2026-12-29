# Supermarket Explorer

> **Status: legacy explorer** — still live at supermarkets.ziondata.link and the price-collection pipeline; canonical site is Basket Map (supermarket2.ziondata.link). See `REGISTRY.md`.

Israel's grocery prices, in the open. A Streamlit app on top of the
[Open Israeli Supermarkets](https://www.openisraelisupermarkets.co.il) API: the
prices, stores and promotions that every Israeli food chain must publish daily
under the Food Industry Competition Law (2014).

Hosting and the domain are described in the repository's root README.

## Pages

| Page | What it answers |
| --- | --- |
| Overview | The market at a glance: stores, chains, 16 staples' typical prices, what's in season, today's biggest bargains, and a map of where the stores are. |
| Compare prices | Any product by Hebrew name or barcode: every banner's and store's price, a map by town, current promotions, and the price spread. |
| Popular items | Collected everyday products stocked by the most stores first (widely stocked, not best-selling: there are no sales figures), with typical/cheapest/dearest prices, add-to-basket, and neighbourhood costs for the same basket. |
| Price history | One product's shelf price over time at the 33 chains over.org.il tracks, as far back as each product goes, today's price by chain, the cheapest stores in a town, and current promotions; plus longer-term Tzrifin wholesale charts and staple-item monthly histories (from 2020 where coverage allows). Calls over.org.il's open API from the server and caches answers for 6 hours (`over_prices.py`). |
| In season | Fresh fruit and vegetables priced per kilo at every store: what's cheap, which prices are falling (a crop coming into season), the harvest calendar, the cheapest chain for each, and each item's price history beside its wholesale market price. |
| Exotic fruit | Dragon fruit, mango, passion fruit, lychee and 11 more: each chain's and store's price, the wholesale price at the Tzrifin and Jerusalem markets and the markup to the shelf, which chains carry which fruit, the price trend and season, and where each is cheapest right now. Dragon fruit is always featured; a fruit missing from the chains' files is listed as not on sale rather than left out. |
| Wholesale | The Ministry of Agriculture's daily wholesale prices at the Tzrifin market (and weekly at Jerusalem): each fruit and vegetable's wholesale price beside its typical supermarket price, a wholesale produce index, today's full price board, the month's biggest moves, and any item's price history (daily past year, monthly two years, or yearly about six). |
| Deals | The deepest discounts, filterable by aisle, town and chain: single stores far under a product's typical price, the chains' biggest promotions, and banners that are cheapest across the board. |
| Basket | A shopping list priced at every store. Items can be single products, "any of these" groups, or produce by the kilo. Start from ready-made baskets, browse by aisle, filter by towns and chains, split the list between two stores, share it as a link, or import and export CSV. |
| Staples index | The 16 staples across banners, ranked. |
| Meat & cheese | Beef and cheese per kilo at every banner, compared on the same products. Products come from searching the chains for beef and cheese words, kept only when the pack size is known. |
| Stores | Store finder with a per-store shelf search. |
| Chains | One retail group's banners, footprint and feed freshness. |
| Who sells what | A stores-by-items matrix: which banners sell which of the compared products, aisle by aisle and item by item, and a profile of every banner (discount, mid-priced or premium; how wide its range is; aisles it is strong, thin, cheap or dear in) and every store (its prices against typical and against the rest of its banner). Built from the catalogue and produce prices, with no API calls of its own (`assortment.py`). |
| Data freshness | How fresh each chain's feed is and what was processed lately. |

Maps shade municipalities and regional councils (OpenStreetMap boundaries) by
the number of stores or by price against the national typical.

## How it works

* `osm_client.py`: a pooled, retrying API client. The token stays on the server.
* `data.py`: one process-wide TTL cache (stale-while-revalidate) for all
  visitors. Reference data and the staples' prices are also kept on disk in
  `cache/`, so restarts and API outages don't leave the app empty.
* `categories.py`: sorts products into 15 aisles by their Hebrew names (the API
  has no category field) and defines the fresh-produce catalogue and season
  calendar.
* `produce.py`: loose produce has no shared barcode, so the app searches one
  store of each big chain for every fruit and vegetable weekly. It prices those
  products at every store every 6 hours, recording each store's previous price
  and a daily snapshot. Each run also rebuilds the days before the first snapshot
  from the older price records the chains' files still hold (each store's price on
  a day is the last one it set by then), up to a year back, wherever at least half of
  today's stores already had a price on record.
* `fresh_names.py`: the search also finds pickles, salads, tins and frozen bags
  named after the item ("מלפפון במלח", "חציל במיונז"). A product counts as fresh
  only if every word after the item's name is one fresh produce is described
  with (colour, size, variety, origin, pack, grower, chain), so anything else is
  left out of every produce price.
* `catalog.py`: twice a day, finds the most widely sold products in every aisle
  and prices them everywhere. It also checks the big chains' promotions on the
  most popular ones. This feeds Deals and the basket's aisle browser.
* `assortment.py`: the "Who sells what" page's matrix and profiles, from the
  catalogue's store prices (`catalog_store_prices.parquet`, written by every
  catalogue build) and the produce prices. A banner sells an item when at least
  half its stores list it. `python assortment.py` prints the profiles and a
  summary of how the chains differ.
* `exotic.py`: the Exotic fruit page's figures, built from the produce and wholesale
  frames above (no extra collection run).
* `wholesale.py`: the Ministry of Agriculture's wholesale market survey
  ([מחירי תוצרת הארץ](https://prices.moag.gov.il)), from the JSON API behind
  that site. It checks for a new survey every half hour, keeps about 13 months
  of daily Tzrifin prices (backfilled on the first run, in seconds), and sets a
  supermarket shelf price beside each item: across stores, the median of each
  store's cheapest plain, fresh version, by exact plain-name match, so pickled,
  prepared or packaged-salad products don't count.
* `store_locations.py`: the chains' store files give a town name, never
  coordinates, and a store whose town is blank, misspelt, abbreviated ("ת\"א"),
  a CBS locality number or a village the town list lacks used to get no map
  point. Once a day this fills those stores in, from open data only: the town in
  another spelling or its CBS code, a town named in the address or the store's
  name, the CBS locality list (`assets/localities.json`, built by
  `tools/build_localities.py` from Mapping Aliyah's locality layer), and last, a
  capped, cached address lookup on OpenStreetMap's Nominatim (one request a
  second). Neighbourhoods mean their city ("רמות" in a store name is Jerusalem,
  not the Golan moshav), regions like "קריות" fill nothing, and when the file's
  town and the address name different places the address wins (a store name that
  names any town far from the file's leaves the store blank; everyday words that
  are also villages, like "מסעדה", don't count, and hidden right-to-left marks are
  ignored). A store its file already places is never
  changed; filled stores are marked on the Stores page. `python3.11 store_locations.py` prints the counts
  per chain before and after, with examples; `--show TEXT` lists every missing
  store whose name, town or address contains TEXT, with what it was given.
* `jobs.py`: runs these in a background thread, with a lock file so two
  processes never build the same thing at once.
* `views/`: one module per page; `ui.py` holds shared widgets, maps and charts.

## Run

Use a virtual environment. A default system Python can fail to import Streamlit
and pandas, and the tests need the dev requirements:

```bash
python3.12 -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt
export OSM_API_TOKEN="<your token>"     # or put OSM_API_TOKEN = "..." in .streamlit/secrets.toml
streamlit run app.py
```

Tests: `pip install -r requirements-dev.txt && python -m pytest -q tests`

Get a token at https://www.openisraelisupermarkets.co.il/api-tokens. The first
produce and deals scans take about 15 minutes each in the background; every
other page works immediately.

## Rebuilding the map assets

```bash
python3 tools/build_city_coords.py --stops path/to/stops.json   # locality points
python3 tools/build_areas.py                                    # municipal boundaries (Overpass)
```

`stops.json` is a list of stops with `city`, `lat` and `lon` fields, for example a
dump of the bus stops from the [Stride API](https://open-bus-stride-api.hasadna.org.il/).

Map data © OpenStreetMap contributors, ODbL.
