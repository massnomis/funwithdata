# Supermarket Explorer: audit (Phase 1, read-only)

Live app: https://supermarkets.ziondata.link/ · Code: `funwithdata/supermarkets/` (Streamlit, 14 pages, ~9.8k lines of Python)
Scope: code read, live site probed, one screen inspected in the browser, test suite run. Not done: full keyboard/screen-reader pass, load testing, per-page visual review of all 14 pages, line-by-line read of `data.py`, `categories.py`, `ui.py`.

## Verified baseline

- Tests: **201 passed** in a clean venv (`requirements.txt` + pytest, 43 s). Not runnable from the machine's default `python3` (see M2).
- Live: all 8 routes probed return 200 in 0.3–0.5 s. Browser console: no errors on Overview.
- Overview renders clean: counts are labelled ("Counts leave out 7 feeds…"), contrast of grey helper text (#9c9c9c on #0b0b0b) is about 6.9:1.

## Findings

### High

| # | Area | File:line | What's wrong | User impact |
|---|---|---|---|---|
| H1 | Error handling | `over_prices.py:46` | `float(r.headers.get("Retry-After", 5))` crashes if the header is an HTTP date (RFC 7231 allows it). The `ValueError` is not caught by the retry loop. | A 429 with a date-form Retry-After breaks the price-history page for that visitor. |
| H2 | Dependencies | `requirements.txt:1-6`, `Dockerfile:1-19` | All deps use `>=` with no lock file; base image `python:3.12-slim` is unpinned; pytest is not declared anywhere. | Builds are not reproducible; a breaking streamlit or pandas release can change the live app on the next image build. |

### Medium

| # | Area | File:line | What's wrong | User impact |
|---|---|---|---|---|
| M1 | Input validation | `nav.py:41-48`, `nav.py:127-131` | Shared-basket `?b=` decoding passes quantities through `float()` with no bounds. `nan`, `inf` and huge values are accepted. | A crafted or garbled link shows NaN or infinite totals in the Basket page. |
| M2 | Dev environment | system `python3` (3.12.0) | `import streamlit, pandas` fails on the default interpreter (`TypeError: type 'typing.TypeVar' is not an acceptable base type`). Tests do not run without a venv. | New contributors cannot run the app or tests from a default setup. README does not say to use a venv. |
| M3 | Error states | 18 `except Exception` blocks; e.g. `views/price_history.py:40-41` | Broad catches return an empty result without telling the visitor. | Empty charts or tables look like "no data", not "service unavailable". |
| M4 | Information architecture | `nav.py` / `app.py` (14 pages) | The top bar shows 9 pages and collapses the rest into "9 more". Names overlap: "Price check", "Price history", "Price index". | Half the product is behind a menu on desktop; users have to guess which price page they need. |
| M5 | Caching / memory | `data.py:84`, `data.py:119` | `key_locks` in `cached()` gains an entry for every distinct argument tuple and is never pruned. `maxsize` only bounds `store`. Background refreshes ignore `maxsize`. | Memory grows with the number of distinct barcodes and searches over the life of the process. |
| M6 | Hardening | `Dockerfile:19` | Container runs as root (no `USER`). | A compromise of the Streamlit process has root inside the container. |

### Low

| # | Area | File:line | What's wrong | User impact |
|---|---|---|---|---|
| L1 | Routing | Cloudflare / `app.py` | Unknown paths (e.g. `/nonexistent`) return 200 with the app shell. | Broken links and crawlers see a valid page; no real 404. |
| L2 | Background jobs | `data.py:1539-1558`, `jobs.py:74-87` | Warmer and job threads are guarded per process only. A Streamlit reload or a second worker starts duplicates. | Duplicate upstream calls; no visible failure today. |
| L3 | Repo hygiene | `tests/test_deal_units.py` (untracked); parent repo has uncommitted edits in `flight_radar/`, `sky/`, `ruff.toml` | Work in progress is mixed into a shared git repo. | Harder to review or ship this app on its own. |
| L4 | Accessibility | Nav icons use Material ligature names (`storefront`, `sell`, …) | If the icon font fails to load, the raw names show as text. | Minor visual noise on slow or blocked connections. Not reproduced. |
| L5 | Cache layout | `cache/` (13 MB, runtime, gitignored) | Runtime data lives in the app folder. | Backups and deploys can sweep it in or out by accident. |

## Positives (keep)

- **XSS guard**: `ui.render_html` accepts only `Markup`; raw strings raise (`ui.py:67-71`). Interpolations use `esc()`.
- **Secrets**: the OSM token is read from env or a gitignored `secrets.toml` and never reaches the browser (`osm_client.py:37-49`).
- **Headers**: HSTS, `nosniff`, referrer policy, and a CSP `frame-ancestors` limited to ziondata.link.
- **Honest counts**: stale feeds are excluded and the exclusion is shown on the page.
- **Resilience**: stale-while-revalidate cache, disk-backed reference data, and per-key locks.

## Not changed yet

Phase 1 is read-only. Only `AUDIT.md` was written. No code, config or data was changed. Nothing was committed.

## Status after fixes (final check)

Checked on `main` at 3e0365d and live on the same code, 2026-12-20.

| Item | Status | Where |
| --- | --- | --- |
| H1 Retry-After crash | Fixed, tested | `over_prices.py`, PR #41 |
| H2 unpinned deps | Fixed; pinned, dev deps split | `requirements*.txt`, PR #41 |
| M1 basket quantities | Fixed, tested, verified live | `nav.py`, PR #41 |
| M2 default Python can't run the app | Documented; live service uses pinned venv `~/venvs/supermarkets` | `README.md` |
| M3 silent empty states | Partly fixed (two history charts); rest deliberate background code | `views/price_history.py`, `views/wholesale.py` |
| M4 overlapping page names | Fixed: Compare prices, Staples index; nav grouped | PR #41, PR #43 |
| M5 lock map growth | Fixed, tested | `data.py`, PR #41 |
| M6 root in container | Fixed; image builds and runs as `app` (verified with Docker on Colima) | `Dockerfile`, PR #45 |
| Container cache not writable (found by build test) | Fixed: `/data/cache` volume, writable `/app/static` | PR #45 |
| L1 unknown paths return 200 | Not fixed: Streamlit serves its shell for any path. Accepted; a fix needs a Cloudflare rule | — |
| L2 duplicate background threads | Accepted: one process only | — |
| L3 untracked test file | Fixed: merged as PR #44 | `tests/test_deal_units.py` |
| L5 cache inside code folder | Fixed: `SUPERMARKETS_CACHE_DIR`, live cache moved out of the code | `config.py`, PR #45 |
| Console 404s on deep links | Explained: Streamlit's health probe tries a relative path first, then the root (200). Not an app fault | — |

Verified on the final state: 215 tests pass in the pinned venv; all 14 pages return 200 live; no in-page exceptions on the pages checked.
