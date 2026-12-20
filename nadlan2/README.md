# Nadlan 2

A static site showing what homes in Israel sold for, by town and neighbourhood. It is the redesigned front end for the figures built by `nadlan_prices/`.

No server is needed to run it: `index.html` loads small JSON files from `data/` and draws the maps with MapLibre GL, on a plain background (no third-party map tiles).

## Pages

- **Map** (home): national figures, a map of towns coloured by ₪/m², highest prices, biggest five-year rises.
- **Town** (`#/town/<code>`): headline figures, price history against the national line, neighbourhood map with a detail panel, all years.
- **Rankings** (`#/rankings`): towns with a reliable figure, filterable by district and sortable.
- **Compare** (`#/compare?c=<code>,<code>`): up to four towns on one chart.
- **Estimate a flat** (`#/estimate`): a rough figure from the town median, scaled for size, age and new builds with the price-model coefficients.
- **Parcel lookup** (`#/parcel`): the residential sales recorded on one parcel, by block (gush) and parcel number (helka).
- **Town, Last 12 quarters**: quarterly median ₪/m² with a chart and a table. Quarters with fewer than 10 sales are left out.
- **Town, By number of rooms**: median price and ₪/m² by room band for the latest full year.
- **Town, Nearby section**: counts of parks, schools, kindergartens and viewpoints within 1 km and 3 km of the town centre (OpenStreetMap points).
- **About the data** (`#/about`): sources, what is counted, reliability rules, limits.

## Rebuild the data

The data is exported from the existing history files in `nadlan_prices/history_data` and `nadlan_prices/sources`. Nothing is recomputed here.

```bash
python3 nadlan2/tools/build_data.py
python3 nadlan2/tools/build_amenities.py
NADLAN_DB=/path/to/nadlan.sqlite python3 nadlan2/tools/build_rooms.py   # rooms table, small, committed
NADLAN_DB=/path/to/nadlan.sqlite python3 nadlan2/tools/build_quarters.py   # quarterly figures, small, committed
NADLAN_DB=/path/to/nadlan.sqlite python3 nadlan2/tools/build_parcels.py   # parcel lookup files, ~36 MB, not in git
cd nadlan2 && python3 -m pytest -q tests
```

## Run locally

```bash
cd nadlan2
python3 -m http.server 8781 --bind 127.0.0.1
```

Then open http://127.0.0.1:8781/

## Hosting

Any static host works. The site is a folder of plain files. To serve it under a new hostname such as `nadlan2.ziondata.link`, a DNS record and a route in the Cloudflare tunnel config are needed; neither is set up yet.
