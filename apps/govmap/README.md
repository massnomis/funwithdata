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

`/api/status` is the hub freshness document (`at`, `stale_after_s`, `note`)
plus per-service check results, cached for 5 minutes: open WMS/WFS are
probed for real; tiles/search/catalogue honestly report `token_pending`.
A 429 from upstream is a hard stop: the proxy backs off for 5 minutes
instead of retrying.

## Getting the official token (Samuel's step)

The token unlocks the real GovMap basemap (including orthophoto), the
official place/address search and the full layer catalogue:

1. Register at <https://api.govmap.gov.il> (developer registration /
   הרשמה) and read the terms for the JS SDK + REST services.
2. Register the domain `govmap.ziondata.link` (add `ziondata.link` too if
   the hub embed needs it) and create the domain-bound `apiToken`.
3. Put the token in the PC's private config (never in git, never in chat),
   e.g. `~/.config/funwithdata/govmap.env` as `GOVMAP_API_TOKEN=…`, and
   wire it into the unit with `EnvironmentFile=` when the SDK integration
   lands. The token is domain-bound, so the browser will see it — that is
   how the supported route works; the domain binding is the protection.
4. Then a follow-up change swaps the basemap/search/catalogue to the SDK
   and flips the three `token_pending` statuses to live checks.

Licence caveats: the open GeoServer layers are published as open data with
no fees, but keep the attribution and disclaimer above. The official
services' terms (what the token registration agrees to) govern basemap,
search and catalogue use once registered — check redistribution/caching
limits there before mirroring anything. Nominatim use follows the OSMF
usage policy: identifying User-Agent, results cached, at most one request
per second server-side (a queue longer than a few seconds is refused with
a 503 rather than parked), and searches fire only on submit — the policy
forbids autocomplete-style use of the public service, so typing sends
nothing. If traffic grows, move place search to the GovMap token service
or a self-hosted geocoder.

## Run and test

```bash
cd apps/govmap && python3 server.py            # http://127.0.0.1:8820
cd apps/govmap && python3 -m unittest discover -s tests -v
```

Tests mock the upstream opener — no live network. On the PC the site runs
as `ziondata-govmap.service` (see `ops/README.md`); deploy with
`ops/deploy.sh govmap` once the DNS/tunnel hostname exists.
