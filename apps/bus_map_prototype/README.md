# Bus map prototype — stale copy, not live

> **Status: prototype/stale copy** — not deployed; do not edit to change the live site. See `REGISTRY.md`.

> **Do not edit this copy to change bus2.ziondata.link.** The live Bus Map is the
> private `massnomis/bus-map-prototype` repo, checked out at `~/bus-map-prototype`
> on the PC (see the root `README.md`, "Canonical sites"). This in-repo copy is
> stale and kept only until any unported work in it (for example `/api/area`) is
> ported to the private repo, after which it should be deleted. Fixes made here
> do not reach visitors and will drift from the live code.

A live map of Israel's buses in the stack proposed for a public showcase instead of
Streamlit: a small API in front of the open-bus data, and a MapLibre GL front end.

## Run it

```bash
python3 -m venv .venv && .venv/bin/pip install -r requirements-dev.txt
.venv/bin/python server.py                        # open http://127.0.0.1:8080
PORT=9000 .venv/bin/python server.py              # another port
.venv/bin/python -m unittest tests.test_server tests.test_backends
```

Caching: with `REDIS_URL` set (for example `redis://127.0.0.1:6379/0`) the caches live in Redis.
Without it they live in memory in the server process. If Redis is not reachable at startup, the
server logs that and uses memory. If Redis fails later, requests still work without the cache.
The Redis tests need a server: `TEST_REDIS_URL=redis://127.0.0.1:6379/15 .venv/bin/python -m unittest tests.test_backends`.
Without `TEST_REDIS_URL` they are skipped.

Dependencies (`requirements.txt`, all pinned): FastAPI and Uvicorn for the web layer, the Redis
client, `certifi` for TLS certificates on python.org builds of macOS, and `tzdata` for Israel
time. Without `tzdata` the server uses UTC for the day boundary. `requirements-dev.txt` adds
`httpx` (for the FastAPI test client) and `pip-audit`.

Street geometry: route lines follow the streets from the GTFS shapes store
the buses app builds (`apps/buses/gtfs_feed.py`: `data/gtfs/*.npy`, keyed by
line_ref = GTFS route_id). The server looks in `$GTFS_SHAPES_DIR`, then
`./data/gtfs`, `../buses/data/gtfs`, `../funwithdata/apps/buses/data/gtfs`
(the PC layout: `~/bus-map-prototype` beside `~/funwithdata`), then
`~/funwithdata/apps/buses/data/gtfs`. Expected on the PC:
`~/funwithdata/apps/buses/data/gtfs`. No numpy needed (stdlib `.npy` reader,
memory-mapped). When the store or a route's shape is missing, geometry is
labelled `missing` and no line is drawn — straight stop-to-stop lines are
never drawn as a route. `/api/status` reports `gtfs_shapes` coverage
(available, routes, feed version).

Alert webhook: set `ALERT_WEBHOOK_URL` to an endpoint that accepts JSON POSTs (see the alert
bullet below).

Admin page: set `ADMIN_TOKEN` to a password and open `/admin`. Sign in with any user name and that
password (HTTP Basic). With no `ADMIN_TOKEN` set, `/admin` does not exist.

Docker (built and run locally, with a Redis container on the same network):

```bash
docker build -t bus-map .
docker network create bus-net
docker run -d --name bus-redis --network bus-net redis:7-alpine
docker run --rm --name bus-map --network bus-net -e REDIS_URL=redis://bus-redis:6379/0 -p 8080:8080 bus-map
```

Start Redis before the app: if the app starts first and Redis is not up yet, it uses memory for
that run.

## What it does

- **Live positions.** Every bus with a fix in the last two minutes (ten minutes when the feed
  lags), one dot each, coloured by speed: stopped, moving, fast. Refreshes every 30 s.
- **Line numbers and operator names.** From the day's Ministry of Transport routes.
- **Filters.** Line number and operator, with live counts.
- **Bus details.** Line, operator, trip ends, speed, report time. "Show this route" draws the
  line's street path and stops.
- **Running late (port of the delay rules in `modes/unusual.py`).** Three of the rules:
  "left its first stop late", "still at its first stop after its scheduled start", and
  "first seen late" (only when seen near the start). The "left late" rule reads 30 minutes of
  pings, fetched in two-minute slices and cached for two minutes. Up to two hours late.
- **Other unusual cases (`unusual` in `/api/delays`, a separate list).** Bunched buses (two of a
  line within 800 m and 2 min of each other) and long stops (standing more than 10 min in one
  place mid-route; the last-stop check runs only when that route's shape is already cached).
  The page lists them under "Unusual right now"; selecting one flies the map to it.
  Off-route is ported and tested but not wired. Live buses span at least 2,319 routes (one
  10-minute check, which hit the 15,000-row cap, so the real count is higher). Each route shape
  costs two upstream calls, about 0.26 s per shape measured here, so a cold call would take
  minutes. Wiring it needs a different approach, such as a shape budget or a precomputed shape
  store.
- **Stop search** with From and To picks.
- **Trip planner.** Choose a start (A) and destination (B): "Use my location", "Pick on map"
  (click the map; Escape cancels), or search a stop and pick "From here" or "To here". It lists
  direct rides and rides with one change, soonest first, with departure, arrival, and total time.
  Walks from your own point to the stop are estimates (straight line × 1.3 at about 5 km/h),
  labelled as estimates and counted in the total. Not ported: walking routes along real streets,
  two or more changes, and the Streamlit planner's ranking.
- **Stop boards.** Next 90 minutes of departures from a selected stop, with minutes until each.
- **Shareable links.** The address bar carries the line, operator, stops, trip and route, so a
  link opens the same view.
- **Last good data.** If the live feed is down, the map keeps the last good positions and says
  so ("showing positions from HH:MM").
- **Status.** `/api/status` reports uptime, feed age, request and upstream-error counts, and
  whether the feed is marked stopped.
- **Feed-stopped alert.** A background check runs every 60 s, whether or not anyone has the page
  open. The feed counts as unhealthy when a check finds fewer than 200 position rows (even after
  the 10-minute look-back). After 10 minutes unhealthy, the server logs "ALERT feed stopped" once
  and POSTs `{"event": "feed_stopped", ...}` to `ALERT_WEBHOOK_URL` if that is set. A second
  event, `feed_recovered`, follows when the feed returns. The destination is a webhook: point
  `ALERT_WEBHOOK_URL` at an email, chat or pager bridge that accepts JSON. Night-time quiet may
  look unhealthy: not checked yet.
- **Rate limit.** 120 requests a minute per client address on `/api/` and `/admin`, then HTTP 429.
- **Off-route.** Buses that leave their route's shape on two or more recent pings are listed
  under Unusual. The check uses only route shapes already in the cache. A background warmer
  fetches missing shapes for routes with buses, 60 per minute at most and one second apart, so
  coverage builds up over about an hour after a cold start. Warmer progress is on `/admin`.
- **Hits and admin.** `/admin` (password, see `ADMIN_TOKEN`) shows the status counters and the
  number of hits per route since the process started. Nothing is stored between restarts, and
  visitor addresses are not kept.
- **Languages.** English, Hebrew and Arabic. The picker sits at the top of the panel and is
  remembered in the browser; Hebrew and Arabic switch the layout to right-to-left. The map's
  own labels stay in the map style's language (English). Hebrew and Arabic were written for this
  page and need a native-speaker check.
- **Install.** A web manifest, so the page can be added to a home screen.
- **Phone.** The panel becomes a bottom sheet that can be hidden.

## What is not in it yet

- Alert destination. The webhook is in; the URL itself is not set yet.
- Analytics is in-memory hit counts only, shown on `/admin`. There is no third-party analytics
  service and nothing is written to disk.
- Admin is a single shared password, not per-person accounts.
- Offline mode with a service worker (the install manifest is in; cached shell is not).
- Screen-reader testing (an automated name check passes; no assistive technology run).

- Delay rules are not shown on the page yet: the `unusual` list is API-only.
- Trip planner: two or more changes, real street walking routes (`modes/route_planner.py`, `trip_planner.py`).
- Stop boards (which lines call at a stop, and when).
- Operator logos, screen-reader testing, load testing.

## Layout

- `server.py` — the API, a FastAPI app served by Uvicorn with one worker (the rate limiter and
  status counters live in that process). `/api/buses`, `/api/operators`, `/api/stops?q=`,
  `/api/line?line_ref=&operator_ref=`, `/api/trips?from=&to=` (direct and one-change), `/api/race?from1=&to1=&from2=&to2=` (two trips, who arrives first by the timetable; add `live=1` for estimated ETAs from matched bus positions — delay is `null` when unknown, never faked as zero — plus `head_start1_min`/`head_start2_min` handicaps and a `rematch_of` label), `/api/race/events?...` (the same live race pushed over server-sent events; `interval_s` 5–60, `once=1` for one event). The page races live, streams updates, and offers head starts, a rematch link and opt-in Notification alerts (lead change, leave now, approaching, finish). Direction: each racer leg carries `directions` (route polyline, direction arrows, next stops, heading/compass); the polyline is the GTFS street shape (`geometry: gtfs_shape`) sliced between the leg's stops; with no street shape it is labelled `missing` with an empty polyline — no straight line is drawn. Planner trips/legs carry the same sliced `direction`, corridors draw the street slice between their end stops, and `/api/traces` serves street paths by line_ref. The map also draws heading arrows on moving buses with a reported bearing, and arrows along shown routes and line-filter shapes (`/api/shapes`, `/api/line`, `/api/traces` carry `geometry`/`arrows`). This copy is stale (see top): the live race still needs porting to the private bus-map repo, `/api/corridors?lat=&lon=&radius=&limit=` (busy corridors: shared stop-to-stop segments near a centre, scored 0–10 by scheduled morning-peak 07:00–09:00 departures/hour counted at the first stop, plus the current hour; basis `scheduled`, never live; seeded from routes with a live bus nearby and cached shapes, warming in the background), `/api/nearby?lat=&lon=&radius=&limit=`, `/api/delays`, `/api/stop-board?stop_id=`, `/api/status`, `/healthz`. Upstream answers
  are cached: positions 30 s, routes and stops 6 h (per Israel date), route shapes 1 h,
  trips 60 s, delay windows 2 min. Upstream errors are logged on the server and shown to the browser as a short
  message.
- `public/index.html` — the page: MapLibre map, summary panel, filters, stop search, trip
  planner, route card.
- `tests/fixtures/siri_sample.json` — 400 real position rows, used by tests against real data.
- **Route shapes.** Typing a line number in the filter draws the street path of every operator's
  route variant for that line (up to 20), in yellow under the buses, via `/api/shapes?line=`.
  Showing every route on the map at once would mean thousands of upstream shape fetches, so it
  is limited to the typed line.
- `cache.py` — the caches: Redis (JSON values, expiry by TTL) or memory. Redis errors are logged
  once and answered without the cache.
- `tests/test_backends.py` — Redis cache round trips (needs `TEST_REDIS_URL`), the Redis-down
  fallback, the route table through Redis, and the HTTP layer (404, 400, 429, 502 with no
  detail, cache headers) through FastAPI's test client.
- `tests/test_server.py` — 66 unit tests: route and operator names, de-duplication, bounding
  box, stop search, route shape order, cache behaviour (including a deadlock guard), the delay
  rules (late, bunched, long stop, off-route), path geometry, direct trips.
- `Dockerfile`, `.dockerignore` — a container on `python:3.12-slim`, a non-root user, and a
  health check on `/healthz`. Pass `REDIS_URL` to use Redis.

## Production notes

- The basemap is a free style (OpenFreeMap). Use a paid or self-hosted style if traffic grows.
- Put the API behind a CDN or reverse proxy. The caches already keep upstream load low.
- Memory caches hold one lock while they load, so the first request after an expiry waits for
  the upstream. Redis caches take no lock: after a cold start two processes may fetch the same
  key once. Only one uvicorn worker is used, because the rate limiter and status counters are
  per process.
- Only small derived results go to Redis (positions, routes, stops, shapes, trips, boards, the
  delay lists). The 30-minute raw position window (about 130,000 rows, tens of MB of JSON) is
  fetched per refresh and never stored.
- The feed sometimes lags. Positions then look older than the clock says; each bus shows its
  own report time.
- Served over plain HTTP here. Put it behind HTTPS in production.
