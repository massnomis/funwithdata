# nadlan2_service — dormant, not deployed

> **Status: dormant/optional** — not deployed. Do not delete. See `REGISTRY.md`.
> This optional FastAPI service is kept for the parcel, comparable-sales
> (comps) and saved-search features it implements. It is not part of the
> live nadlan2 site today, and nothing in production calls it.

Why it counts as not deployed (checked 27 December 2026):

- The live `ziondata-nadlan2` systemd unit on the PC serves only the static
  files in `apps/nadlan2/` (`serve.py`, port 8785), which has no `/v1/`
  routes, so `/v1/health` on the public site answers 404. There is no
  systemd unit, tunnel route or other deployment for this service (it would
  listen on port 8780).
- The site is not wired to it: `window.NADLAN_API` in
  `apps/nadlan2/assets/config.js` is empty (`""`), so the saved-search /
  live parcel-history page stays off. The parcel and comps pages that are
  live read the static JSON files built by `apps/nadlan2/tools/`, not this
  API.
- The site works without it, by design.

## Routes

As implemented in `api/app.py`, for when the service is run. `{code}` / `code`
is the town (settlement) code. Interactive docs are at `/docs` on a running
server.

| Route | Parameters | Returns |
| --- | --- | --- |
| `GET /v1/health` | none | Service state |
| `GET /v1/parcels/{code}/{gush}/{helka}` | `gush`, `helka`: 1–9 digits; `limit` 1–200, default 200 | Sales on one parcel, newest first |
| `GET /v1/comps` | `code` (required); `area` m² 20–400 (required); `window` months 3, 6 or 12, default 12; `rooms` 1–10; `built` year 1900 to next year; `limit` 1–200, default 50 | Comparable sales, newest first |
| `GET /v1/search` | `q` 2–60 characters (required); `limit` 1–50, default 20 | Places |
| `GET /v1/search/addresses` | `code` (required); `q` 3–60 characters (required) | Sales whose recorded address contains `q`, newest first, at most 50 |
| `POST /v1/saved` | JSON body: `code` ≥ 1 and `area` 20–400 (required); `window` (default 12); `rooms` 1–10; `built` 1900 to next year | `201` and a token |
| `GET /v1/saved/{token}` | none | The saved search with its current count and median |
| `GET /v1/saved/{token}/changes` | none | Sales since the last check. **This GET writes**, see below |

`/v1/comps` matches sales in the town within the window, with area within
±15%. If `rooms` is given it also requires rooms within ±0.5, and if `built`
is given, a build year within ±10. A sale with no rooms or build year is left
out when that filter is used. The window is counted back from the newest sale
date in the database (`deals_through`), not from today.

`POST /v1/saved` does not check that `window` is 3, 6 or 12 (unlike
`/v1/comps`): another whole number is stored as sent.

### Responses

**This service returns individual sale rows, not only aggregates.** Parcel,
comps, address search and saved-change answers list single transactions.

A sale row has these fields (`null` where not recorded):

| Field | Meaning |
| --- | --- |
| `date` | Sale date, `YYYY-MM-DD` |
| `price` | Price, ₪ |
| `area` | Area, m² |
| `rooms` | Number of rooms |
| `built` | Year built |
| `ppm` | Price per m², ₪, as normalised by the pipeline |
| `parcel` | `"gush-helka"` |

Only whole-unit sales of residential property are returned (the pipeline's
rules in `nadlan_prices/deals.py`).

| Route | Response fields |
| --- | --- |
| health | `ok`, `database`, `deals_through`, `redis`, `redis_error`, `cache_errors` |
| parcels | `code`, `gush`, `helka`, `count` (all matches), `shown`, `sales` (rows), `deals_through`, `rule`. A parcel with no sales answers 200 with `count` 0 |
| comps | `code`, `area`, `area_range`, `window_months`, `since`, `rooms`, `built`, `deals_through`, `total` (all matches), `median_ppm` (over all matches, with no minimum sample; `null` if none), `rows` |
| search | `q`, `results`: `kind`, `id`, `name`, `town_code`, `town`, `lat`, `lon` |
| search/addresses | `code`, `q`, `results`: sale rows with `address` added |
| `POST /v1/saved` | `token`, `expires_in_days`, `search` |
| `GET /v1/saved/{token}` | `search`, `created`, `last_checked`, `total`, `median_ppm`, `deals_through` |
| changes | `search`, `since`, `new_sales` (count), `new` (up to 20 rows), `deals_through` |

A made-up sale row, to show the shape only (**fake values, not a real sale**):

```json
{"date": "2000-01-01", "price": 1000000, "area": 80.0, "rooms": 3.0,
 "built": 1990, "ppm": 12500, "parcel": "1-2"}
```

`/v1/saved/{token}/changes` returns sales dated after `last_checked` and then
moves `last_checked` to `deals_through`, so the same sales are not reported
again. It looks only at the newest 200 matches. `created` and `last_checked`
are data dates (`deals_through`), not the time of the request, so a sale that
reaches the database late with an earlier date is not reported as new.

A saved search is kept for `NADLAN_SAVED_DAYS` (default 180); reading it does
not extend that.

### Errors

Errors carry a `detail` field: a string, or a list for parameter validation.

| Status | When |
| --- | --- |
| `404` | Saved-search token malformed, unknown or expired (also if reading it from Redis fails), or an unknown route |
| `422` | A parameter or body value is invalid, including a non-numeric `gush`/`helka` or a `window` other than 3, 6 or 12 on `/v1/comps` |
| `429` | Rate limit reached. `Retry-After` is the window length in seconds. `/v1/health` is exempt |
| `503` | Deal database missing (or empty, for parcels, comps and saved searches), Redis unreachable for saved searches, or a search could not be saved |

### Redis and caching

- Redis (`NADLAN_REDIS_URL`) is needed for saved searches, rate limits and
  the response cache. Without it, or if it fails during a request, reads are
  served uncached and unlimited, and saved searches are unavailable. If Redis
  is down when the service starts, restart the service once Redis is back.
- The parcel, comps and search GETs are cached for `NADLAN_CACHE_TTL`
  seconds (default 3600).
- The cache is bypassed when `ZIONDATA_PROPERTY_SOURCE` is `shadow` or
  `core` (default `file`). Only `/v1/search` can then be answered by
  ziondata-core (in `core` mode); sales routes stay on SQLite.
- The default limit is 60 requests per client per 60 seconds.

## Source, licence and attribution

The sale rows come from deal records published by the Israel Tax Authority
(gov.il), copied for public use by over.org.il, which places no terms on
reuse; the official source is [nadlan.gov.il](https://www.nadlan.gov.il). No
reuse licence for the underlying deal records is published by the Tax
Authority: credit the Tax Authority and link back if you reuse them, and check
with the official source for bulk or commercial reuse of the records. See
[`../nadlan2/README.md`](../nadlan2/README.md#source-licence-and-attribution)
for the other sources.

## Run, test, deploy

Run and test instructions, settings (`NADLAN_DB`, `NADLAN_PRICES`,
`NADLAN_REDIS_URL`, `NADLAN_CORS_ORIGINS`, `NADLAN_SAVED_DAYS`, …) and how
to connect the site are in
[`../nadlan2/README.md`](../nadlan2/README.md#service-optional).
Tests: `cd apps/nadlan2_service && python3.11 -m pytest -q`.

Deploying it (a unit on the PC, a tunnel route, setting `NADLAN_API`, and
running Redis for saved searches) is a separate decision — ask Samuel
first. Until then, keep its dependencies pinned and its tests passing so
it stays revivable; Dependabot still watches `requirements.txt` here.
