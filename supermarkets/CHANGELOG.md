# Changelog

All notable changes to the Supermarket Explorer. Newest first.

## Unreleased

### Added
- Basket price alerts (Leah's request, 22 Dec): the Basket page shows **Sales near you** for every visitor, live, filtered by the Towns picker and an aisle picker. Chain deals of at least 10% on an item, and prices 15% under the national typical, checked against the same sanity rules as the deals page (`views/basket.py`, `alerts.py`). With an empty basket, picking an aisle shows that aisle's 40 best-selling products' sales. A chain's deals on several basket items in one area make one line that names the items.
- Owner only (owner key from `secrets.toml`, `alerts_owner_key`, in the page URL): save a basket as a watch with an area (towns, municipal areas or within km of a town), optional aisles and a threshold. An hourly job (`jobs.py`) checks saved watches and lists each new sale once on the Basket page, newest first, with new ones marked and a mark-as-seen button. Alerts are shown on the site only; nothing is sent anywhere.

### Changed
- Aisle sales on an empty basket load from prepared snapshots, not live: a background job (every 3 h, `jobs.py`) prices each aisle's 40 best sellers and checks their promotions at the 8 biggest chains. The page reads the saved snapshot and says when an aisle is still being prepared. A run where most prices fail keeps the previous snapshot.

### Fixed
- Basket: with an empty basket, Sales near you (and the owner's Basket alerts list) now show before the empty-basket note returns, so picking an aisle shows its best sellers' sales (`views/basket.py`).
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
