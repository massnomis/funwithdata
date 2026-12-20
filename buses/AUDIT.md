# Stride Explorer (bus.ziondata.link) — Phase 1 audit

Read-only audit. No code was changed. Scope: `funwithdata/buses/` (Streamlit app, ~13.5k lines in app code), the live site at https://bus.ziondata.link/ (desktop view, Live map page), and the test suite run in a scratch venv (Python 3.12, deps from `requirements.txt`).

Not covered: mobile layout, the Lines / Transfer / Route planner / Corridors / Stations / Delays pages on the live site, a full WCAG contrast measurement, dependency vulnerability scan (no `pip-audit` run), and a line-by-line review of every `unsafe_allow_html` site.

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
| `tests/test_site_polish.py` | **Hangs** after 11 tests (see H1) |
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

## Open questions for you (Phase 2 decisions)

1. Should small-sample stats (M1) be hidden below a threshold, or shown with a "based on N buses" label?
2. OK to pin dependencies to tested versions (H2)? That changes deploy behavior when you next rebuild.

## Next step

Phase 2 (revamp plan) waits for your approval. Nothing in this repo was modified by this audit. `AUDIT.md` is the only new file; it is untracked, and the `funwithdata` repo already has unrelated uncommitted changes that I did not touch.
