# Supermarket Explorer

Israel's grocery prices, in the open. A Streamlit app on top of the
[Open Israeli Supermarkets](https://www.openisraelisupermarkets.co.il) API: the
prices, stores and promotions that every Israeli food chain must publish daily
under the Food Industry Competition Law (2014).

Live at **https://supermarkets.targetedrlf.space**.

## Pages

| Page | What it answers |
| --- | --- |
| Overview | The market at a glance: stores, chains, 16 staples' typical prices, what's in season, today's biggest bargains, and a map of where the stores are. |
| Price check | Any product by Hebrew name or barcode: every banner's and store's price, a map by town, current promotions, and the price spread. |
| In season | Fresh fruit and vegetables priced per kilo at every store: what's cheap, which prices are falling (a crop coming into season), the harvest calendar, and the cheapest chain for each. |
| Deals | The deepest discounts, filterable by aisle, town and chain: single stores far under a product's typical price, the chains' biggest promotions, and banners that are cheapest across the board. |
| Basket | A shopping list priced at every store. Items can be single products, "any of these" groups, or produce by the kilo. Start from ready-made baskets, browse by aisle, filter by towns and chains, split the list between two stores, share it as a link, or import and export CSV. |
| Price index | The 16 staples across banners, ranked. |
| Stores | Store finder with a per-store shelf search. |
| Chains | One retail group's banners, footprint and feed freshness. |
| Data pipeline | How fresh each chain's feed is and what was processed lately. |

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
  and a daily snapshot.
* `catalog.py`: twice a day, finds the most widely sold products in every aisle
  and prices them everywhere. It also checks the big chains' promotions on the
  most popular ones. This feeds Deals and the basket's aisle browser.
* `jobs.py`: runs both in a background thread, with a lock file so two
  processes never build the same thing at once.
* `views/`: one module per page; `ui.py` holds shared widgets, maps and charts.

## Run

```bash
pip install streamlit pandas altair pydeck pyarrow requests
echo 'OSM_API_TOKEN = "<your token>"' > .streamlit/secrets.toml   # or export OSM_API_TOKEN
streamlit run app.py
```

Get a token at https://www.openisraelisupermarkets.co.il/api-tokens. The first
produce and deals scans take about 15 minutes each in the background; every
other page works immediately.

## Rebuilding the map assets

```bash
python3.11 tools/build_city_coords.py   # locality points, from ../stops.json
python3.11 tools/build_areas.py         # municipal boundaries from OpenStreetMap (Overpass)
```

Map data © OpenStreetMap contributors, ODbL.
