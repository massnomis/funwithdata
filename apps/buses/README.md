# Zion Transport: Israel's buses, live

> **Status: legacy explorer** — still live at bus.ziondata.link; canonical bus site is Bus Map (bus2.ziondata.link). See `REGISTRY.md`.

A Streamlit app that shows where Israel's buses are right now, looks up any
line, and maps the busiest corridors in the planned timetable. Live positions
come from the [Open Bus Stride API](https://open-bus-stride-api.hasadna.org.il/docs) by
[Hasadna (The Public Knowledge Workshop)](https://www.hasadna.org.il/)
(or, when the server sets `ZIONDATA_BUSES_SOURCE=core`, from the shared
ziondata-core service, with Stride as the fallback on any core failure);
street shapes, English names and the timetable come from the Ministry of
Transport's official GTFS feed (see below).

## Pages

| Page | What it shows |
|---|---|
| **Live map** | Every bus in an area (or the whole country), coloured by speed with a short trail. Headline count, lines running, share moving, typical speed, busiest lines and operators. Click a bus, or pick a line, to highlight it and draw its route. Refreshes every 15 seconds and keeps your pan and zoom. **Near me** (after *Use my location*) shows the buses within 2.5 km of you and a departures board for every line stopping within a short walk, with how far away the next bus is when it's live. A **Traffic speed from buses** toggle shades 300 m cells by the median speed of moving buses (green fast, red slow). |
| **Lines** | Type a line number (or open `/lines?line=480`). When several lines share the number, each is listed with its kind (city, regional or intercity bus, light rail, train, cable car...), where it runs and, with your location on, how far it is from you, nearest first, on a list and a clickable map. Then see the route and stops on a map, the vehicles on it right now, your nearest stop and when the next one is due there, today's departures by hour and the full stop list. |
| **Transfer** | Two or three lines on one map, in the order you ride them (or open `/transfer?leg1=480&leg2=405`). Each route has its own colour, with its live buses going your way (numbered with their line) and your location. It lists where each line comes within 350 m of the next after you get on, lets you pick the change, then gives the next connection by the timetable (with time to walk over) and how far the live buses are from your stops. Refreshes every 15 seconds. At most three lines, because a fourth colour can't be told apart reliably on the map. |
| **Race** | Two trips side by side (A→B and C→D), both leaving at the same minute: who arrives first, and by how much. Leaving now is judged on live-adjusted arrivals (the vehicles on both lines, one shared fetch, the planner's delay maths) with a confidence score per racer; a fixed future start is judged on the timetable and says so. An optional head start levels the race (with a fair-handicap suggestion), rematch swaps/reverses/re-runs it, a map shows each route with arrows pointing the way the bus travels (GTFS street shapes where the store has them, straight stop-to-stop and labelled where it does not), each ride names its terminus and next stops in order, a live vehicle shows its position and heading, and alerts are in-page only while the tab stays open — no push. Walking is a straight-line estimate. The link (`/race?race=…`) reopens the same race, head start included; live times are worked out again when it opens. |
| **Route planner** (prototype) | A to B by bus (today or tomorrow): type a stop or town for A (or *Use my location*) and for B, choose *Now*, *Leave at* or *Arrive by*, then see direct lines and rides with one change from the timetable, with when to leave, travel time, changes and walking, drawn along the streets. A second tab gives the *Live traffic ETA* for the option you picked. See [Route planner (prototype)](#route-planner-prototype). |
| **Busy corridors** | The morning stretches where scheduled service piles up, ranked for trip planning (`/busy-corridors`, under *Plan a trip* after Route planner and Race): top stop-to-stop corridors for an area and a morning window (default 07:00–09:00), the lines on each, scheduled departures in the window, departures per hour, the combined-directions gap, and a corridor score (70% frequency, 30% line choice, scaled against the best in the list), with a map and a highlight picker. Scheduled GTFS timetable only, both directions combined — not live buses, passengers or traffic, and the page says so. It reads bus2's `/api/corridors` when that answers with usable scheduled rows (`BUS2_CORRIDORS_URL=off` skips it), otherwise counts the same local timetable store as Busiest corridors, with the Stride stop-by-stop fallback for a city while the store builds. |
| **Busiest corridors** | For a city and a time window, the street segments between stops and the stops with the most scheduled buses per hour. Stops with the same name on both sides of a street count as one. |
| **Busiest stations** | The stops that see the most scheduled service for an area and a time window: buses per hour, stop visits, how many lines call there and the busiest line, in a sortable table and on a map. The five busiest lines in the window are drawn along their street routes. Uses the same timetable store as Busiest corridors. |
| **Unusual delays** | Live buses that look unusual over a look-back window: late starts, long stops mid-route, buses off their route, buses running ahead of their timetable (5+ min early) and bunched buses (same line, within 2 min and 800 m of each other). |

Routes are drawn along the streets they actually use, and stop and city names
are in English, both from the Ministry of Transport's official GTFS feed (see
below).

## Run it

From this folder:

```bash
pip install -r requirements.txt
streamlit run app.py
```

Set `STRIDE_ADMIN=1` to also list two developer pages: the on-disk cache and a
raw API explorer.

On first start the app builds `data/gtfs/` (street shapes and English names,
about 25 seconds, see below); until then routes are drawn stop to stop and
names are in Hebrew. To build it by hand: `python gtfs_feed.py`.

## Street shapes and English names

The Stride API has no route shapes and no English names, so `gtfs_feed.py`
reads them from the Ministry's GTFS zip
(`https://gtfs.mot.gov.il/gtfsfiles/israel-public-transportation.zip`). It
fetches only `shapes.txt`, `trips.txt` and `translations.txt` out of the
157 MB zip with HTTP range requests (about 65 MB), picks each route's most
common shape, simplifies it to within 4 m, and saves compact numpy arrays
(about 20 MB) plus a Hebrew → English name table. GTFS `route_id` is the same
number as Stride's `line_ref`, which joins the two. The background thread
checks the feed's version every three hours and rebuilds in a separate
process when it changes, so the web server never holds the large CSVs.
Trains have no shapes in the feed and are drawn station to station.
`data/gtfs/meta.json` records the feed version (its Last-Modified date) and
when the copy was built; the site's *About this data* shows both, or says
plainly when no date is available yet.

## Sources and terms

Live positions: [Open Bus Stride API](https://open-bus-stride-api.hasadna.org.il/docs)
by Hasadna. Routes, stops, shapes, English names and the timetable store:
the Ministry of Transport's GTFS feed
(<https://gtfs.mot.gov.il/gtfsfiles/>). Each source sets its own reuse
terms, held with its documentation; this repo credits and links to both
and does not restate their terms, so check the source before reusing its
data.

## How it stays fast

* All API calls go through cached functions in `ui_components.py`, shared by
  every visitor (TTLs in `config.py`): live positions at most once per
  10 seconds per view, route shapes and timetables once an hour, the stops
  reference list once per 12 hours. A repeat load inside a window is served
  from the shared cache, not a new upstream fetch.
* A background thread keeps today's route and stop lists in
  `data/<date>/routes.json` and `stops.json` (three days kept on disk), so
  no visitor waits for the daily download; right after midnight yesterday's
  list is served until today's lands.
* Live queries carry an explicit time window, which keeps them fast and drops
  the feed's few pings stamped years in the future.
* Each bus is counted once (its latest ping), not once per GPS report.
* The corridors page asks only for the stops inside the area, in parallel
  batches, instead of downloading the country's timetable.
* Timetable queries for stops also filter on the stop's date, which lets the
  API use its index (about 0.2 s instead of 10 s for the stops near you).
* Street shapes and names are local files, so drawing a route or measuring
  how far a line is from you needs no API call at all.

## Code layout

```
app.py             page setup and navigation
config.py          endpoints, cache times, places, operator names, colours
api_client.py      pooled, retrying HTTP client for the Stride API
realtime.py        Ministry GTFS-Realtime trip delays/alerts (env-configured, off by default)
freshness.py       writes static/freshness.json so the hub can report data age
trust.py           the "About this data" provenance strip
gtfs_feed.py       street shapes + English names from the official GTFS feed
gtfs_timetable.py  the day's timetable store built from the GTFS feed
service_calendar.py Israeli public holidays for the planner's notes
data_processor.py  pure pandas transforms (no Streamlit)
trip_planner.py    A-to-B options from the timetable store + live delay maths (no Streamlit)
transfer.py        where two lines come within walking distance (no Streamlit)
predict.py         projected arrival times (method + backtest below)
traffic_speed.py   median bus speed per map cell
unusual.py         late starts, long stops, off-route and bunched buses
favourites.py      saved lines/stops in the browser only (localStorage; not yet wired into a page)
site_polish.py     link-preview tags and phone fixes, shared with sibling sites
ui_components.py   cached data access + shared widgets (maps, charts, tiles)
modes/             one module per page
tests/             pytest suite; run `python -m pytest tests` from this folder
```


## Route planner (prototype)

The **Route planner** page (`/planner`, `modes/route_planner.py`, with the
logic in `trip_planner.py`) scopes out an A-to-B planner. It has two tabs over
one set of inputs (A, B, day *Today* or *Tomorrow*, and *Now*, *Leave at* or
*Arrive by*):

* **Trip options**: A and B are set by typing a stop or town (English or Hebrew,
  or a stop code), by *Use my location* (offered for both A and B; it shows the
  stop or place it resolved to and the accuracy), or by **Pick A or B on the
  map** (click a bus stop). It lists up to six ways to go from the timetable
  store behind *Busiest corridors*: direct lines and rides with one change
  (within 300 m on foot), each on the first bus you can catch after walking to
  its stop. Each shows when to leave, when the bus leaves, arrival, door-to-door
  travel time (walking included), changes, walking and a confidence badge, and
  is drawn on the map along the street shapes. A **Sort by** control re-ranks
  the list live: *Best overall*, *Fastest / earliest arrival*, *Fewest
  transfers*, *Highest confidence*.
* **Walking legs.** Each walk (A to the first stop, between stops at a change,
  last stop to B) gets its distance and minutes (5 km/h over the route length).
  The route comes from the public OpenStreetMap foot router
  (`routing.openstreetmap.de/routed-foot`; it is sent the two end points of each
  walk and nothing else, can be switched off with *Walk on real streets*, and
  lookups are cached in the process). If it is off, unreachable, or answers
  nonsense, the walk falls back to the straight line × 1.3 and is labelled
  *(est.)*. Walks are drawn as dashed lines with their time on the map. With
  *Walk on real streets* on, the street-walk minutes to the nearest few stops
  are also used when choosing which stops and buses to consider (not just
  when displaying the result).
* **Multiple hops** (off by default) also looks for trips with two changes:
  the best first stops by time plus distance still to go are used as hubs and
  joined to a fresh direct/one-change search to B. Up to two such options are
  shown next to the simpler ones, and the search takes a second or two longer.
  **⇄ Switch A and B** swaps the two ends, keeping whatever was chosen.
* **Confidence.** A 0-100 score per option, shown as 🟢 High (75+), 🟡 Medium
  (50-74) or 🔴 Low, and sortable. It starts at 100 and loses: 10 when only
  other buses on the line are live, 25 when there is no live bus (timetable
  only); 5 or 15 when the freshest bus report is older than 5 or 15 min; 8, 20
  or 35 when a change has under 10, 5 or 2 min to spare after the street walk; 5
  for estimated walks; 30 when the street walk to the first stop is longer than
  the time before the bus. The page's *Why this confidence?* lists the reasons.
  *Best overall* ranks by arrival + 8 min per change + 0.2 min per missing
  confidence point.
* **Live traffic ETA**: for the chosen option, the scheduled arrival at B next
  to a live-adjusted one, marked *Prototype estimate*, refreshed every 15
  seconds, with the delay of each ride and what it rests on. Where the buses
  on the line are moving slower than the timetable's pace, a congestion
  adjustment is added from their observed speeds (see below).

**Live-traffic assumption.** There is no keyless road-traffic feed for Israel,
so "live traffic" here means the buses themselves. Each bus on a line
reports its GPS position (Stride `siri_vehicle_locations`). It is matched to
the timetable trip that starts when its ride was scheduled to, placed between
the two stops it is on, and compared with the scheduled time there: that is
how many minutes it is behind. That delay is added to the scheduled times of
the ride (the bus on the very trip you'd take if it is on the road, else the
median of the line's other buses, else nothing). If the first bus gets in too
late to walk to the second, the second ride becomes that line's next trip.
No new API keys are needed.

**Traffic speed from buses (prototype).** Buses already report how fast they
are moving (`velocity`). The live map can shade 300 m cells by the median speed
of at least 3 moving buses in the cell. In the planner's ETA, the median speed
of buses on a leg's line is compared with the leg's average speed from the
timetable; if it is at least 8% slower, up to 80% is added to that leg's
remaining scheduled time and the ride's basis says `+ congestion`. This is a
prototype signal, not a road-traffic feed: a bus stopped at a stop or a red
light counts as stopped, reports arrive about once a minute, and coverage is
only as good as the number of buses on the road. The *Based on* column on the
ETA tab says what was used.

**Limitations.**

* **Map picking is stop-based.** The pydeck map component only reports clicks on
  objects (stops), not on empty ground, so *Pick A or B on the map* shows the
  stops around a centre (a town you type, or A, B or you) and a click picks
  one. An address that is not a stop is reached by typing it or by *Use my
  location*. A component that returns free map clicks would lift this.
* Walking routes depend on a third-party service; without it the walks are
  estimates and the page says so. The plan itself (which stops and buses) is
  still chosen with the estimate, so a long street detour can shift the leave
  time but not the choice of stops.
* Confidence rests on bus GPS reports and the timetable; it is a heuristic
  (weights above), not a measured probability.
* It assumes a bus keeps the delay it has now to the end of the ride, plus the
  optional congestion adjustment from the buses' observed speeds; it knows
  nothing about traffic lights or congestion ahead where no bus has driven yet.
* Early buses count as on time. A trip far in the future has no bus on the
  road yet, so its estimate is the line's current delay or none at all (the
  page says which).
* Matching a bus to a trip uses its scheduled start time, so two trips of the
  same line variant starting the same minute can be confused. A bus more than
  600 m from its route's stops is ignored.
* Today's and tomorrow's timetable, buses only (no trains or light rail), one
  change at most (two with **Multiple hops** on), no fares, no walking-only trips, and trips that run past
  midnight are left out. *Arrive by* looks at a few departure leads (1–5 hours
  before the target) and keeps options that arrive on time. Live data is shown
  for today only; tomorrow is timetable-only. Stops within walking distance
  are tried, not every street.

## Your location

*Use my location* asks the browser for its position (the page must be served
over https). The position is rounded to about 100 m in the browser, before it
is sent anywhere; the server rounds it again and keeps only the rounded
coordinates, their accuracy and the time, only in the visitor's session
while the page is open. Nothing about the visitor is written to disk or a
database, and Streamlit usage-stats gathering is off
(`.streamlit/config.toml`). A trip that starts or ends at your location is never written into the
address bar; the share box can still make a link, with that end rounded to
about 100 m, when the visitor asks for one. Saved trips likewise stay in the
visitor's own session — there is no shared list other visitors can see.
Walking routes ask this site's own router first and the public OpenStreetMap
walking router only if that is down; your own location is rounded either way.
On a phone the button keeps following you, but only re-runs the page after you
have moved about 150 m, so it doesn't redraw constantly.

## Caveats

* Buses report about once a minute, so the map runs a minute or two behind.
* Early in the day the API knows today's trips before it fills in their start
  times, so departures are read from the timetable at each line's first stop.
* In the line chooser, distances from you are to the line's street route.
  Lines without a shape (trains) are estimated from where they start and end
  ("about").

## Projected arrival times: method and backtest

The departures board's **Expected** column (and the **Typical range** beside it) comes
from `predict.py`. It answers one question: a bus was last reported part-way along its
route, so when will it reach a stop further on?

* **Method.** The timetabled time still to go is stretched by a factor fitted to real
  trips, plus an allowance for how slow this trip has been so far:

  `seconds to go = BASE + STRETCH * timetabled + SLOW_TRIP * timetabled * (pace - 1)`

  where `pace` is the trip's time so far divided by the timetabled time to the same
  point. The bus is also moved forward over the seconds since its report, at a little
  under timetable speed.
* **Fit.** The constants (`BASE_S`, `STRETCH`, `SLOW_TRIP`) were fitted to 45,000
  arrivals of 36 lines (18 and 22-23 December 2026).
* **Backtest.** On lines left out of the fit, the median miss was **2.3 minutes**,
  against **3.7 minutes** for timetable plus lateness. The **Typical range** column is
  that median miss either side of the estimate - typical, not a guarantee, and never
  before now.
* **Limits.** Trains and light rail were not tested, so callers use this for buses only.
  No estimate is shown past an hour ahead, for a bus that may not have left yet, for a
  stop behind the bus, or without a live report.
* **Honesty badge.** These times are *Estimated*: worked out from the timetable and the
  last known positions, not reported. The map's tap card shows the age of the report it
  rests on ("reported N min ago").
