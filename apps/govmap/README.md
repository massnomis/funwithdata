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
  none, and the page says so.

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
