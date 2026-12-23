# Handoff: Israel bus map prototype

**Updated:** 2026-12-20 (supersedes handoff #1 from the same day)
**Folder:** `/Users/massnomis/bus-map-prototype` (not a git repo)
**Goal:** a professional-style live bus map for Israel (small API + MapLibre page), as a prototype to compare against the Streamlit app. The Streamlit app is not changed by this work.

## Run and check

```bash
cd /Users/massnomis/bus-map-prototype
python3 -m venv .venv && .venv/bin/pip install -r requirements-dev.txt
.venv/bin/python -m unittest tests.test_server tests.test_backends   # 93 tests; the Redis ones are skipped unless TEST_REDIS_URL is set
.venv/bin/python server.py                 # http://127.0.0.1:8080 (uvicorn, one worker)
REDIS_URL=redis://127.0.0.1:6379/0 .venv/bin/python server.py       # Redis caches
docker network create bus-net && docker run -d --name bus-redis --network bus-net redis:7-alpine
docker build -t bus-map . && docker run --rm --name bus-map --network bus-net -e REDIS_URL=redis://bus-redis:6379/0 -p 8080:8080 bus-map   # built and checked locally
```

## State

| Area | State |
|---|---|
| `server.py` (API) | FastAPI on Uvicorn (one worker). Positions, routes, stops, shapes, direct trips, stop boards, `/api/delays` with late and unusual lists, status, rate limit, feed watch |
| `cache.py` | Redis caches when `REDIS_URL` is set (JSON values, TTL expiry); memory otherwise. Redis errors fall back to loading |
| `public/index.html` (map) | Line and operator filter, stops, From/To trip, route, stop board, shareable links, Unusual list (flies to a bus) |
| Delay rules | Late: 3 of 5 ported. Unusual: bunched, long stop and off-route, the last using cached shapes only (a background warmer fills them) |
| Feed-stopped alert | Built: background check every 60 s, alert after 10 min unhealthy, webhook optional |
| Docker | Built and `/healthz` checked locally, with a Redis container on the same network; not deployed |
| Dependencies | Pinned in `requirements.txt`: FastAPI 0.168.3, Uvicorn 0.58.0, redis 8.2.1, certifi, tzdata (plus their dependencies). Dev: httpx, pip-audit. pip-audit clean. This replaces the earlier stdlib-only choice, at the owner's request |

## Decisions and open items

1. **Alert destination:** webhook chosen. Still needed: the endpoint URL (email, chat or pager bridge), set as `ALERT_WEBHOOK_URL`. Until then the alert only logs. Verified against a local receiver: one `feed_stopped` event, then `feed_recovered`, no repeats.
2. **Off-route:** wired. Uses cached route shapes only, so coverage builds up through a background warmer (60 fetches a minute, one second apart). Shapes are not fetched during a delay check.
3. **Admin:** built as a single shared password (`ADMIN_TOKEN`, HTTP Basic) at `/admin`. Per-person accounts are not built.
4. **Analytics:** in-memory hit counts per route, shown on `/admin`. No third-party service; nothing persisted.
5. **Localisation:** English, Hebrew and Arabic, with a picker and right-to-left layout. Hebrew and Arabic need a native-speaker check. The map's own labels stay in the style's language.
6. **Git:** committed on `feat/bus-map-prototype` in massnomis/funwithdata (draft PR). The standalone copy has its own local history.
7. **Screen-reader testing:** an automated label check passes (every control named, every image has alt text, `lang="en"`). No assistive technology run. Needs a person.

## Known limits

- A cold `/api/buses` or `/api/delays` waits for a 30-minute, two-minute-slice fetch: about 44 s measured with 128,676 rows. Cached after that.
- Bunching and long-stop results are from single checks, not compared with what buses did.
- Long-stop last-stop check only runs when that route's shape is already cached.
- The feed-stopped threshold is 200 rows. Night-time quiet may look unhealthy. Not checked.
- The page was not checked visually after the Unusual list was added unless noted in the final report.
- Upstream returned HTTP 500 once during testing; the server retries once.
- A dropped upstream response (`IncompleteRead`) used to crash positions; now retried. Covered by a test.
- One full test run failed once, not reproduced in seven later runs. The failing test name was not captured.
- `/api/shapes` once returned 502 after 41 s on a cold container; the retry returned 200 in 2.3 s.

## Endpoints

`/api/buses`, `/api/operators`, `/api/stops?q=`, `/api/shapes?line=` (route shapes for a line number), `/api/line?line_ref=&operator_ref=`, `/api/trips?from=&to=`, `/api/stop-board?stop_id=`, `/api/delays` (`delays` late list plus `unusual` list), `/api/status` (includes `feed_stopped`), `/healthz`.

## Corrections made so far (keep)

- Basemap must work without an API key (OpenFreeMap, not CARTO).
- Keep every bus, including rows without a vehicle id (fall back to ride id, then row id).
- Widen the position window to 10 minutes when the feed lags.
- Trip queries need the arrival window (1 h back, 12 h forward).
- Upstream errors shown to the browser are generic; detail is logged on the server only.
- Stat tiles wrap; four columns on a phone.
