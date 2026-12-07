# Stride Explorer: Israel's buses, live

A Streamlit app that shows where Israel's buses are right now, looks up any
line, and maps the busiest corridors in the planned timetable. Data comes from
the [Open Bus Stride API](https://open-bus-stride-api.hasadna.org.il/docs) by
[Hasadna (The Public Knowledge Workshop)](https://www.hasadna.org.il/).

## Pages

| Page | What it shows |
|---|---|
| **Live map** | Every bus in an area (or the whole country), coloured by speed with a short trail. Headline count, lines running, share moving, typical speed, busiest lines and operators. Click a bus, or pick a line, to highlight it and draw its route. Refreshes every 30 seconds and keeps your pan and zoom. **Near me** (after *Use my location*) shows the buses within 2.5 km of you and a departures board for every line stopping within a short walk, with how far away the next bus is when it's live. |
| **Lines** | Type a line number (or open `/lines?line=480`). When several lines share the number, each is listed with its kind (city, regional or intercity bus, light rail, train, cable car...), where it runs and, with your location on, how far it is from you, nearest first, on a list and a clickable map. Then see the route and stops on a map, the vehicles on it right now, your nearest stop and when the next one is due there, today's departures by hour and the full stop list. |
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
* Timetable queries for stops also filter on the stop's date, which lets the
  API use its index (about 0.2 s instead of 10 s for the stops near you).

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

## Your location

*Use my location* asks the browser for its position (the page must be served
over https). The position is kept only in the visitor's session on the server
while the page is open, rounded to about 100 m for lookups, and is used to ask
the Stride API for the buses and stops around it. It isn't written anywhere.
On a phone the button keeps following you, but only re-runs the page after you
have moved about 150 m, so it doesn't redraw constantly.

## Caveats

* Buses report about once a minute, so the map runs a minute or two behind.
* Route lines join the stops in order; they are not the exact streets driven.
* In the line chooser, the closest few lines are measured to their nearest
  stop; the rest are estimated from where they start and end ("about").
