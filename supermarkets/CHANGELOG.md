# Changelog

All notable changes to the Supermarket Explorer. Newest first.

## Unreleased

### Added
- Basket: "Sales near you" panel for every visitor: deals and low prices for the basket's items (or an aisle's best sellers) at stores in the chosen Towns, with an Aisles filter. The Towns filter now sits in this panel (`views/basket.py`, `alerts.py`).
- Basket price alerts (owner only): with `alerts_owner_key` in `.streamlit/secrets.toml` and `?owner=<key>` in the URL, a basket can be saved as a watch (towns, municipal areas or a radius, optional aisles, minimum saving). An hourly job checks watches and lists new chain deals, prices well under typical and price drops on the Alerts page (`alerts.py`, `views/alert_list.py`, `jobs.py`). Nothing is sent. Watches and alert state live in `cache/alerts/`.

### Fixed
- Price history: a 429 whose `Retry-After` is an HTTP date no longer crashes the fetch; the wait is parsed, capped at 10 s, and defaults to 5 s when unreadable (`over_prices.py`).
- Basket: shared links and CSV files can no longer put `nan`, `inf` or huge quantities into the totals; quantities are clamped to the basket's 0.25–50 limits and bad values become 1 (`nav.py`).
- Shared TTL cache: per-key locks for keys no longer cached are pruned, so memory no longer grows with every distinct argument (`data.py`).
- Dependencies pinned to the versions the suite passes with; `requirements-dev.txt` adds pytest for the tests. README gives venv and test steps.
- Container runs as a non-root user (`Dockerfile`). Rebuild the image before deploying; the `cache/` folder must be writable by that user.
- Navigation: the 14 pages are grouped into four menus (Prices, Produce & meat, Shop & stores, Data) instead of nine visible tabs plus a "more" menu. Page titles and URLs are unchanged (`app.py`).
- Price history and Wholesale: when the long-term history service fails, the page says it isn't responding instead of "No history for this item yet". Failures are not cached, so the next visit asks again (`views/price_history.py`, `views/wholesale.py`).
- Page names: "Price check" is now "Compare prices" and "Price index" is now "Staples index", so the three price pages no longer overlap. URLs are unchanged (`app.py`, `views/`, `README.md`).
- Container: the image builds and runs (health 200, root 200) as user `app`. Its cache and static folders are now writable (`/data/cache` volume, `/app/static`). The previous image had no writable cache folder, so it would have failed at the first refresh.
- Runtime cache folder can be moved out of the code with `SUPERMARKETS_CACHE_DIR` (`config.py`). Defaults to `cache/` as before.
