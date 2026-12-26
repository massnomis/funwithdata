# Stride Explorer (bus.ziondata.link) — Phase 1 audit

> Historical audit. The app was renamed Zion Transport on 2026-12-26; findings below use the old name.

Read-only audit. No code was changed. Scope: `funwithdata/buses/` (Streamlit app, ~13.5k lines in app code), the live site at https://bus.ziondata.link/ (desktop view, Live map page), and the test suite run in a scratch venv (Python 3.12, deps from `requirements.txt`).

Second pass (see "Coverage added in the second pass" below) covered the dependency scan, all seven pages in a browser, phone-width layout and contrast.

## Test and build status

| Check | Result |
|---|---|
| `tests/test_lines.py` | 6 passed |
| `tests/test_siri.py` | 3 passed |
| `tests/test_snap.py` | 3 passed |
| `tests/test_traffic_speed.py` | 4 passed |
| `tests/test_transfer.py` | 13 passed |
| `tests/test_trip_planner.py` | 18 passed |
| `tests/test_unusual.py` | 7 passed |
| `tests/test_site_polish.py` | Hung in the first pass (H1); fixed on `fix/buses-audit`, now 12 pass |
| Build | Not run; the Dockerfile is `python:3.12-slim` + `pip install -r requirements.txt` |

## Findings

### High

**H1 — Test suite hangs indefinitely** (`tests/test_site_polish.py:14-30`, `:88`)
- The `_serve` helper's `receive()` always returns `http.request`, never `http.disconnect`. Starlette's `FileResponse` waits on disconnect, so the test never finishes. No pytest timeout is configured, so a full `pytest` run never completes.
- Impact: CI or a pre-deploy check that runs the full suite will stall. Developers will stop trusting the suite.

**H2 — Dependencies are unpinned, with no lockfile** (`requirements.txt`, `Dockerfile:9`)
- Only lower bounds (`streamlit>=1.65`, `pandas>=2.1`, ...). The Docker image resolves whatever is newest on each build.
- Impact: a breaking Streamlit or pandas release can change or break the live site on the next rebuild with no code change. Builds are not reproducible.

**H3 — Withdrawn after code review.** The GTFS rebuild does not run on a visitor's request. It runs in the background `routes-warmer` thread (`ui_components.py:243-273`), so the page never waits on it. The original finding was wrong; no change needed. (It still runs a 1 GB CSV build in a subprocess every service day, which is worth knowing about for memory, but it does not block users.)

### Medium

**M1 — Small-sample stats shown as facts** (`modes/live_traffic.py:254-262`, stat tiles "Moving right now", "Typical speed", "Operators")
- Live on the site (Dec 20, 18:32 Israel time): the Tel Aviv–Yafo view shows **1** bus, "Moving right now **100%**", "Typical speed **25 km/h**", "Operators **1**", "Lines running **1**". These are computed from one vehicle, with no sample-size caveat.
- Impact: users read a single bus as a city-wide trend. Data accuracy problem.

**M2 — Dockerfile runs as root, no health check** (`Dockerfile`, no `USER` or `HEALTHCHECK`)
- Impact: a compromise of the Streamlit process has root in the container.

**M3 — `unsafe_allow_html` used ~30 times** (`ui_components.py` ~979–1328, `modes/transfer_planner.py:191, 564, 571`, `modes/route_explorer.py:347, 617`, `modes/route_planner.py`, `modes/busiest_stations.py:279`)
- Transfer planner escapes stop and line values with `esc()`, which is good. I did not verify each site. Any site that interpolates a value from the API (stop names, route names) or from the URL (`?leg1=`, `?line=`, `?area=`) without `esc()` is an XSS vector.
- Impact: unknown until each site is checked. Rated medium pending that check.

**M4 — Shared trip links are decoded without validation** (`modes/route_planner.py:118-127`, `_apply_trip` at ~`:190-200`)
- `?trip=` is base64 → JSON. Only `"a"` and `"b"` keys are checked. `float(p["lat"])` and `p["label"]` are used with no range or length check, and any exception is swallowed by `except Exception: pass`.
- Impact: a crafted link can put arbitrary coordinates and long labels into the planner. Errors give no feedback to the user.

**M5 — Unbounded or long-lived caches** (`ui_components.py:275-779`, 28 `st.cache_*` decorators; 18 have `ttl=`, but many have no `max_entries`)
- Impact: memory grows with distinct query arguments (lines, stops, areas). Under public traffic this is a slow memory leak.

**M6 — Accessibility gaps in custom HTML** (4 `aria-`/`role=`/`alt=` occurrences across the codebase)
- Map-style hero tiles, legends (`ui_components.py:1126`), and the colored leg markers (`transfer_planner.py:~560`) carry meaning through color or text fragments without ARIA labels. Button focus styling is present (`ui_components.py:1360`), which is good.
- Impact: screen-reader users get fragmented or missing information. Not measured with an assistive tool.

**M7 — Broad exception handling hides failures** (23 broad `except Exception` clauses; 3 bare `except:`)
- Example: `route_planner.py` `_decode_trip`. Impact: silent failures and empty states that look like "no data".

**M8 — External API payloads are not schema-validated** (`api_client.py`, `data_processor.py`) — *partly addressed*: `list_all` now drops rows that are not JSON objects and logs how many (`api_client.py`, commit on `fix/buses-audit`). Required columns are still not checked; that needs a per-endpoint column list and a decision on how strict to be.
- Responses are read into pandas frames and used by column name. Missing columns fail at use time, not at ingest.
- Impact: an upstream schema change produces confusing errors or wrong numbers, with no clear alert.

### Low

**L1 — Copy bug: "1 buses on the road"** (`modes/live_traffic.py:260`)
- The noun is not pluralized from the count.

**L2 — Possible truncation in pagination** (`config.py:27-28`: `BATCH_SIZE = 10_000`, `HARD_PAGE_LIMIT = 50`) — *no code change*: `list_all` already logs a warning when the limit is hit (`api_client.py:193`). Raising instead would break pages that work with partial data today.
- Not verified against real data volume. If the upstream has more than 500k rows for a query, results are silently cut.

**L3 — Admin tools gated only by an environment variable** (`app.py:111`, `modes/api_explorer.py`, `modes/data_manager.py`) — *no code change*: the repo sets no `STRIDE_ADMIN`, and the Dockerfile does not set it. Confirm the live server's environment does not set it.
- Correct for a server-side env flag, but the pages are not protected if the flag is set on a public instance.

**L4 — `iterrows()` used 33 times** (`grep` count, not profiled) — *open*: needs profiling on real data before any change.
- Likely fine for current sizes; worth profiling the Lines and Corridors pages before any change.

**L5 — Top navigation overflow** (live site) — *open*: a navigation design choice, not a bug fix.
- The top nav shows "2 more" for the hidden Unusual delays and Live map aliases. Works, but the two hidden pages are a surprise to users who look for them.

## Positives (keep)

- Server flags are set safely in the Dockerfile: CORS off, XSRF protection on.
- `site_polish.py` escapes every head-tag value (covered by a test).
- Saved-trip writes are atomic (`route_planner.py:~84`, temp file + `os.replace`).
- Upstream HTTP calls have timeouts (`api_client.py`, `gtfs_feed.py`).
- Live page is clear: strong hierarchy, plain-language copy, a visible "updated" timestamp, and a footer that explains data provenance.

## Coverage added in the second pass

**Dependency scan:** `pip-audit -r requirements.txt` (pinned set, transitive packages included) reports **no known vulnerabilities**.

**All pages in a browser (local run of the branch, 1211 px wide):**
- Live map, Lines, Transfer, Route planner, Busiest corridors, Busiest stations and Unusual delays all render with content and no page errors.
- Unusual delays, after pressing Scan on "All of Israel", checked 6,644 buses in 20 minutes and flagged 910 (66 large, 496 moderate, 348 minor). The counts add up.
- **L6 (low, new): 404 noise in the browser console.** On nested pages (for example `/transfer`), Streamlit's own health and host-config requests go to `/transfer/_stcore/health` and return 404. Pages work. Fix belongs in the Streamlit frontend or a reverse-proxy rule; no app code change.

**Phone width (375 px):** Live map and Transfer (with `?leg1=480&leg2=405`) are readable and nothing overflows horizontally in the top half. Lower sections were not checked.

**Contrast (WCAG 2.x, computed from `config.py` colours on the page background `#0b0b0b`):**

| Colour | Use | Ratio | Result |
|---|---|---|---|
| `INK` `#efefef` | headings, values | 17.1:1 | pass (text) |
| `INK_2` `#9c9c9c` | sub-text, help text | 7.2:1 | pass (text) |
| `MUTED` `#5c5c5c` | "Other buses" legend dot, de-emphasised map lines | 2.9:1 | **fails 3:1 for non-text graphics (WCAG 1.4.11)** |

- **M9 (medium, new): `MUTED` is too dim for meaningful graphics.** The "Other buses" legend item and some map lines use it, so their meaning is hard to see on a dark screen. Fix is a design choice: lift `MUTED` to about 3:1 on the page, or add a second cue such as shape or label. Not changed in this pass because it alters the map's look.

**Still not covered:** a full screen-reader pass, all of the mobile page below the fold, and performance measurements (load time, bundle size).

## Open questions for you (Phase 2 decisions)

1. Should small-sample stats (M1) be hidden below a threshold, or shown with a "based on N buses" label?
2. OK to pin dependencies to tested versions (H2)? That changes deploy behavior when you next rebuild.

## Status after the fix-all pass

| Item | Status |
|---|---|
| H1 hanging test | fixed |
| H2 unpinned deps | fixed (pinned) |
| H3 GTFS on request path | withdrawn (background thread) |
| M1 small-sample stats | fixed |
| M2 Docker root | fixed (non-root + health check) |
| M3 unescaped HTML | fixed for transfer departures and busiest-stations legend; other sites reviewed by pattern, not line by line |
| M4 trip link input | fixed (validated) |
| M5 unbounded caches | fixed for `cache_data` (128 entries); the two `cache_resource` decorators are singletons, left as they are |
| M6 ARIA on custom HTML | fixed for the custom HTML: legends labelled, decorative swatches hidden, `aria-live` removed from the location button (the status line already announces). Map graphics have text alternatives on the same pages ("All N buses as a table"). Full screen-reader testing is still not done. |
| M7 swallowed errors | fixed: every broad `except Exception` in the app now logs, or re-raises, or is an intentional default (checked by AST scan) |
| M8 payload schema | fixed for the reference payloads: non-object rows dropped; route and stop files refused if any row lacks a field the tables index by name. Ride payloads read fields with `.get`, so they are tolerant and were left as they are. |
| M9 dim MUTED colour | fixed (#5c5c5c → #6e6e6e, 3.5:1) |
| L1 plural | fixed |
| L2 pagination | logged; not changed (raising would break working pages) |
| L3 admin tools | repo sets no STRIDE_ADMIN; live server environment not checked |
| L4 iterrows | profiled: iterrows ~0.1 s per 6.6k rows; the real cost was per-row timestamp parsing in unusual delays, now fixed |
| L5 nav overflow | fixed on phones: the page menu listed only six pages, so Unusual delays was missing; it now lists all seven. On desktop, Streamlit's top bar still folds two pages into "2 more"; that is Streamlit's own overflow menu, and it does list both. |
| L6 nested-page 404s | not fixed in app code. Cause, from Streamlit 1.68.0's frontend: the health and host-config URLs are built from the current page path (`/transfer/_stcore/health`), so every non-home page requests a path that does not exist. 1.68.0 is the newest release on PyPI. Fixes: a Streamlit release, or serving the app so the page path is `/` (a larger redesign). Pages and data work normally. |

## Next step

Fixes for the first-pass findings are on branch `fix/buses-audit` (PR #42), not yet merged. Still open after the second pass: M9 (dim `MUTED` colour), L4 (`iterrows` profiling), L5 (navigation overflow), L6 (404 noise from nested-page health checks), and the M8 column checks.

## Verification of the three items left unverified

**Docker build — not run (Docker is not installed on this machine). Checked by reading and by running the health check:**
- `Dockerfile` reads correctly: non-root user `app` (uid 10001) is created before `USER app`; only `/app/data` is chowned; the health check command is the one run below.
- `.dockerignore` excludes `data/` (363 MB of cached feeds) and `__pycache__/`, so the image does not carry the cache.
- The health check command was run against a live server: exit 0 when the app answers, exit 1 when nothing listens on the port.
- Still needed on a machine with Docker: `docker build`, then `docker run` with a volume on `/app/data`, and a check that the volume is writable by uid 10001.

**Screen reader — not run (no screen reader here). Checked with the browser's accessibility tree:**
- Every interactive control on the Live map and Lines pages has a name: links, the page menu, filters, the line buttons, and the location button. The map is a labelled region named "Map".
- Two kinds have no specific name: Streamlit's dropdown "Open" buttons. There are several, so they cannot be told apart out of context. This comes from Streamlit's component, not the app (L7, low).
- Keyboard focus order and VoiceOver/NVDA announcements were not tested.

**Lower half of the phone layout (375 px) — checked in screenshots:**
- Live map: stat tiles, filters, the company legend, the map and the "Busiest lines" chart all lay out without overflow.
- Transfer: the route map and text under it are readable. Two cosmetic faults (L8, low, not an app bug): the "480" marker sits on the "TEL AVIV" label, and place names at the map edges are clipped (for example "yat Malachi"). Both are the base map's own labels, drawn under the app's layers; the app cannot change them without changing the map style.
- Route planner: the footer and the help panel lay out correctly.
- Unusual delays, after a scan on a phone: the tabs (Late starts, Off route, Long stops) scroll sideways, and the results table scrolls sideways so the Line column is partly off-screen (L9, low; Streamlit's standard table behaviour). Nothing overlaps.

**Status of the loose ends:** L7 (Streamlit dropdown buttons) and L9 (wide table) are Streamlit behaviour, left as they are. L8 is the base map's labels, left as they are. Docker build and screen-reader testing still need a machine with Docker and a screen reader.
