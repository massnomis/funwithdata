# GovMap Explorer (govmap.ziondata.link)

> **Status: canonical** — govmap.ziondata.link. See `REGISTRY.md`.

Israel's open cadastral map layers — parcels, blocks (gushim), local
authorities, streams and more — on a fast phone map. Tap the map to see a
parcel's block, number, registered area and status, or search by
gush + parcel. English/Hebrew toggle; shareable URL state
(`?lat=&lon=&z=&layers=&lang=`, plus `?gush=&helka=` which reopens the parcel
card on the open `parcel_all` layer). The single search box takes either an
address (OSM Nominatim, submit-triggered) or a gush/parcel like `6904/106`
or `גוש 6904 חלקה 106`; picking an address then looks up the parcel under
that point on the open WFS and shows its card, or says none was found there.

Not Streamlit: one stdlib Python server (`server.py`, port 8820,
`GOVMAP_PORT` overrides) serving one static page (`index.html`, MapLibre GL
5.24.2 from unpkg with SRI, OpenFreeMap positron basemap). No dependencies,
no venv: `/usr/bin/python3 server.py`.

## Which GovMap services this uses — and which it does not

Tested live 2026-12-28:

| Service | Route | State here |
|---|---|---|
| Open GeoServer WMS `www.govmap.gov.il/api/data/mapi/wms` | No CORS header (the old `open.govmap.gov.il` URL 301-redirects here), so raster tiles are proxied by `server.py` at `/api/wms` (one allowlisted layer, EPSG:3857 bbox and tile size bounded, cached) | **Live** — the 15 layer toggles |
| Open GeoServer WFS `www.govmap.gov.il/api/data/mapi/wfs` | No CORS header (same 301 from the old `open.govmap.gov.il` URL), so proxied by `server.py` at `/api/wfs` (allowlisted layers, bbox or gush/parcel only, capped, cached) | **Live** — tap-to-identify + gush/parcel search |
| Official REST (autocomplete / entities / catalogue) | Rejects foreign `Origin`/`Referer` (403/401); supported route is a domain-bound `apiToken` + JS SDK | **Token pending** — not used, and the server never spoofs Origin/Referer |
| GovMap basemap tiles (streets / ortho / English) | Same domain-bound token | **Token pending** — OpenFreeMap/OSM basemap meanwhile |
| Place search | OpenStreetMap Nominatim via `/api/search` (labelled, cached, ≤1 req/s with a short bounded queue, identifying User-Agent; submit-triggered only — Enter or the Search button, never as-you-type autocomplete, which the OSMF policy forbids on the public service) | **Live**, clearly credited to OSM, not GovMap |

The open service charges no fees. The 15 open layers (bare lowercase names;
`opendata:PARCEL_ALL` 404s): `parcel_all`, `sub_gush_all`,
`layer_237294` (unregistered parcels), `sheet_k_new` (unregistered
blocks), `add_parcel_3d`, `cadaster_notes`, `regional_authorities`,
`water_flow`, `tazars`, `layer_240014` (parcel boundary points),
`layer_240040` (cadastre process boundaries), `layer_243011` (קמ"ק),
`layer_243012` (תת"ג), `layer_272440` (2D parcels in process),
`layer_272445` (boundary points in process).

Parcel fields shown: `gush_num`, `parcel`, `legal_area`, `status_text`,
`shape_area`. Internal identifiers (`globalid`, `owner`, …) are stripped
by the proxy. Every parcel card and the About panel carry the disclaimer:
graphic reference only, the registered area is not legal proof of area,
not for boundary restoration. Attribution: המרכז למיפוי ישראל / GovMap,
plus the per-layer owner as published; basemap © OpenStreetMap
contributors / OpenFreeMap.

Deep links out to the official map use
`https://www.govmap.gov.il/?c=<lon,lat>&z=<zoom>&b=0&lay=PARCEL_ALL`
(`b`: 0 streets, 1 ortho, 2 combined, 15 English streets).

## Health and status: what each endpoint actually means

- `GET /api/health` returns `{"ok": true}`. It proves only that this
  server process is up and answering; it does not probe GovMap, OSM or
  any other upstream, so a green health check never proves the layers
  work.
- `GET /api/status` is the hub freshness document plus per-service check
  results, cached for 5 minutes (one prober at a time, 5s probe
  timeout). The open WMS is probed for a real PNG tile and the open WFS
  for a real GeoJSON `FeatureCollection`; each reports `live`, `down`,
  or `rate_limited` (upstream 429 — a hard stop: the proxy backs off
  for 5 minutes instead of retrying). Tiles/search/catalogue are not
  probed and honestly report `token_pending` until a token exists.
- Read the fields, not the HTTP code: `/api/status` answers
  HTTP 200 even when the open services are down.
  `ok` is true only when both open WMS and open WFS answered live.
  `checked_at` is when
  the probes ran; `at` is the last time both open services answered
  live (if they never have since this process started, `at` is set
  already stale, so the hub cannot show a fresh card on no evidence).
  `stale_after_s` is 900: the hub marks the card stale when `at` is
  older than that.
  Neither timestamp is a layer update date — the open feed publishes
  none, and the page says so. The trust strip carries an explicit
  freshness label (EN/HE) in three states plus a threshold note: it
  reads `layer_update_dates` only if the status document carries one
  (today always null → "missing · as of: not published"), and it only
  calls a dated layer fresh/stale when a confirmed age threshold
  (`layer_update_threshold_s`) is published — absent, it says "unknown"
  with the threshold marked unknown rather than borrowing the probe
  time.

## API

These are the page's own same-origin proxy routes, as implemented in
`server.py`. They exist for this site and are not a supported public API:
they can change with the page, and no CORS header is sent, so browser
code on another origin cannot read the answers.

| Route | Parameters | Success answer | `Cache-Control` |
|---|---|---|---|
| `GET`/`HEAD /api/health` | none | `{"ok": true}` | `no-store` |
| `GET`/`HEAD /api/layers` | none | `{layers: [{name, en, he, min_zoom, default?}], wms: "/api/wms"}` (15 layers) | `public, max-age=3600` |
| `GET /api/status` | none | `{ok, at, stale_after_s, note, checked_at, layer_update_dates, cache_ttl_s, services, layers, attribution}` | `no-store` |
| `GET /api/wms` | `layers`, `bbox`, `width`, `height` | PNG tile, with `X-Cache` | `public, max-age=3600` |
| `GET /api/wfs` | `layer`, `limit`, `bbox` or `gush` (+ `parcel`) | GeoJSON `FeatureCollection`, with `X-Cache` and `X-Upstream-Fetched-At` | `public, max-age=60` |
| `GET /api/search` | `q` | `{results: [{name, lat, lon}]}`, with `X-Cache` | `public, max-age=60` |

`X-Cache` is `hit` or `miss` and describes this server's in-memory cache.
`HEAD` on `/api/status`, `/api/wms`, `/api/wfs` or `/api/search` answers
405 with `Allow: GET`.

### Parameters

- `/api/status`: `layer_update_dates` is always `null`. With upstream
  down it still answers HTTP 200 with `ok: false`. The official basemap,
  search and catalogue report `token_pending`. See
  [Health and status](#health-and-status-what-each-endpoint-actually-means).
- `/api/wms`: `layers` is exactly one layer name from `/api/layers`.
  `bbox` is `min_x,min_y,max_x,max_y` in EPSG:3857 metres, inside a
  generous box around Israel, each side spanning at most 400 km. `width`
  and `height` are whole numbers 1–512 (default 256).
- `/api/wfs`: `layer` defaults to `parcel_all`. `limit` defaults to 50
  and is clamped to 1–200. Give exactly one of `bbox` or `gush`.
  `bbox` is `min_lon,min_lat,max_lon,max_lat` inside a generous box
  around Israel, each side spanning at most 0.5°. `gush` works only on
  `parcel_all`; `parcel` needs `gush`; both are whole numbers 1–999999.
  Feature properties `globalid`, `blockuniqueid`, `blockid`, `owner` and
  `objectid` are removed (any letter case), as are `legal_area` and
  `shape_area` values that are not positive numbers. A feature's
  top-level GeoJSON `id`, if upstream sends one, is passed through.
  Parcel features carry the fields the card reads, such as `gush_num`,
  `parcel`, `legal_area` and `status_text`; upstream decides which are
  present.
- `/api/search`: `q` is 2–120 characters after whitespace is collapsed.
  Returns up to 5 places, Israel only, from OpenStreetMap Nominatim
  (credit: © OpenStreetMap contributors). The page calls it only on
  submit; the server cannot enforce that for other callers.

`/api/wms`, `/api/wfs` and `/api/search` reject unknown or repeated
parameters.

### Errors and limits

Errors are JSON `{error: string}` with `Cache-Control: no-store`:

- 400: bad, unknown or repeated parameter
- 404: unknown route
- 405: wrong method (a method the server does not recognise gets 501)
- 429: per-IP rate limit, with `Retry-After: 60`
- 500: internal error
- 502: upstream failed or sent an unusable answer
- 503: upstream backoff, or the place-search queue is full, with
  `Retry-After`

Per IP, `/api/wfs` and `/api/search` share 120 requests per minute;
`/api/wms` has its own 600 per minute. A 429 from any upstream becomes a
503 and starts a 300 s backoff shared by all outbound calls, so a
Nominatim 429 also blocks uncached `/api/wms` and `/api/wfs` requests.
Cached answers are still served.

Results are a graphic reference only: the registered area is not legal
proof of a parcel's area, and the data must not be used to restore
boundaries. The page opens in English by default and has a Hebrew toggle.

## The official token: requested, pending approval

The token would unlock the real GovMap basemap (including orthophoto),
the official place/address search and the full layer catalogue. Domain
token requests for `govmap.ziondata.link` and `ziondata.link` were
submitted at <https://api.govmap.gov.il> on 2026-12-28 and are pending
approval; no token has been issued or viewed, and nothing here uses
one. Do not spoof `Origin`/`Referer` while waiting — the open layers
above are the supported route meanwhile. When approval lands:

1. Retrieve the domain-bound `apiToken` from the GovMap API management
   page, re-reading the terms for the JS SDK + REST services there.
2. Put the token in the PC's private config (never in git, never in
   chat), e.g. `~/.config/funwithdata/govmap.env` as
   `GOVMAP_API_TOKEN=…`, and wire it into the unit with
   `EnvironmentFile=` when the SDK integration lands. The token is
   domain-bound, so the browser will see it — that is how the supported
   route works; the domain binding is the protection.
3. Then a follow-up change swaps the basemap/search/catalogue to the
   SDK and flips the three `token_pending` statuses to live checks,
   updating this section and the page's About text in the same change.

Licence caveats: the open GeoServer layers are published as open data
with no fees, but no specific licence for the open layers is named in
this repo or on the page, so none is claimed — do not label them with
a licence name until one is verified from an official source. The
page links the official API documentation and token-registration
terms at <https://api.govmap.gov.il> beside its citation; keep the
attribution and disclaimer above regardless. The official services'
terms (what the token registration agrees to) govern basemap, search
and catalogue use once a token exists — check redistribution/caching
limits there before mirroring anything. Basemap credit links
<https://www.openstreetmap.org/copyright> on the page. Nominatim use
follows the OSMF usage policy: identifying User-Agent, results cached, at most one request
per second server-side (a queue longer than a few seconds is refused with
a 503 rather than parked), and searches fire only on submit — the policy
forbids autocomplete-style use of the public service, so typing sends
nothing. If traffic grows, move place search to the GovMap token service
or a self-hosted geocoder.

## Run, test, deploy, verify

```bash
cd apps/govmap && python3 server.py            # http://127.0.0.1:8820
cd apps/govmap && python3 -m unittest discover -s tests -v
```

Tests mock the upstream opener — no live network, no installs. On the
PC the site runs as `ziondata-govmap.service` (see `ops/README.md` for
the unit's systemctl route) and govmap.ziondata.link has been live
since 2026-12-28; deploy with `ops/deploy.sh govmap`.

Restart rules: `server.py` reads `index.html` from disk on every
request, so for a page-only change no restart is needed — but the page
is served with `max-age=300`, so allow up to 5 minutes (or hard-reload)
before judging the live page. A `server.py`, unit or environment
change needs a restart of `ziondata-govmap.service` to take effect;
the in-memory caches (WFS/WMS/search/status) and any 429 backoff reset
with the process.

Verify after a deploy, in this order:

1. `curl -s http://127.0.0.1:8820/api/health` → `{"ok": true}` (process
   up only — see above).
2. `curl -s http://127.0.0.1:8820/api/status` → `ok: true`,
   `open_wms`/`open_wfs` live, the other three `token_pending` (that
   stays correct until a token exists), `checked_at` recent. This
   probes the real upstream once and then serves the 5-minute cache,
   so do not hammer it.
3. `curl -s http://127.0.0.1:8820/api/layers` → 15 layers.
4. Like a visitor: load govmap.ziondata.link at phone width (390px),
   confirm the layer list populates with no feed banner, tap a parcel
   and read its card, open About & data (status badges, citation,
   terms link, disclaimer), and toggle עברית to confirm the same
   strings switch. A 200 alone does not prove any of that.
