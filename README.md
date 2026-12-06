# Stride Explorer: Israel's buses, live

A Streamlit app that shows where Israel's buses are right now, looks up any
line, and maps the busiest corridors in the planned timetable. Data comes from
the [Open Bus Stride API](https://open-bus-stride-api.hasadna.org.il/docs) by
[Hasadna (The Public Knowledge Workshop)](https://www.hasadna.org.il/).

## Pages

| Page | What it shows |
|---|---|
| **Live map** | Every bus in an area (or the whole country), coloured by speed with a short trail. Headline count, lines running, share moving, typical speed, busiest lines and operators. Click a bus, or pick a line, to highlight it and draw its route. Refreshes every 30 seconds and keeps your pan and zoom. |
| **Lines** | Type a line number (or open `/lines?line=480`). Pick the operator and direction, then see the route and stops on a map, the buses on it right now, today's departures by hour, the next departures and the full stop list. |
| **Busiest corridors** | For a city and a time window, the stop-to-stop segments and stops with the most scheduled buses per hour. |

## Run it

```bash
pip install -r requirements.txt
streamlit run app.py
```

Set `STRIDE_ADMIN=1` to also list two developer pages: the on-disk cache and a
raw API explorer.

## How it stays fast

* All API calls go through cached functions in `ui_components.py`, shared by
  every visitor: live positions are fetched at most once per 25 seconds per
  area, timetables once an hour.
* A background thread keeps today's route list in `data/<date>/routes.json`,
  so no visitor waits for the daily download.
* Live queries carry an explicit time window, which keeps them fast and drops
  the feed's few pings stamped years in the future.
* Each bus is counted once (its latest ping), not once per GPS report.
* The corridors page asks only for the stops inside the area, in parallel
  batches, instead of downloading the country's timetable.

## Code layout

```
app.py             page setup and navigation
config.py          endpoints, cache times, places, operator names, colours
api_client.py      pooled, retrying HTTP client for the Stride API
data_processor.py  pure pandas transforms (no Streamlit)
ui_components.py   cached data access + shared widgets (maps, charts, tiles)
modes/             one module per page
```

`buspp.py`, `main_.py`, `supermarket.py` and `live.html` are earlier
stand-alone experiments and aren't part of the app.

## Caveats

* Buses report about once a minute, so the map runs a minute or two behind.
* Route lines join the stops in order; they are not the exact streets driven.
