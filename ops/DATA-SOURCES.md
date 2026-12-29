# Data sources register — ziondata shared server

Staged 2026-12-29. One row per upstream source. Licence status is honest:
**verified** only where a licence is named in repo evidence read for this
register; **unverified** where no licence document was seen; **blocked**
where use/redistribution is deliberately held pending a licence or token.
Nothing here asserts a licence that was not seen. `meta.source` naming is
the attribution mechanism in core (DATA-OWNERS rule 6).

Evidence shorthand: DO = `docs/DATA-OWNERS.md` in the ziondata-core
repo; SEAMS / REPORT = internal audit notes from 2026-12-29 (not in
this repo).

| Source | Collected what | Cadence | Redistribution surface | Attribution | Licence status | Evidence |
|---|---|---|---|---|---|---|
| Hasadna SIRI raw requester | Live bus positions, one snapshot/minute, latest report per vehicle only, no history | Owner job checks every 20s, 15m window; unchanged snapshot heartbeats | Core `GET /v1/buses/positions`, bus sites via core | `meta.source` names source (DO rule 6) | unverified — no licence/terms document seen in evidence read | DO bus-positions row |
| Stride | Bus positions (fallback when raw SIRI stale/failing); GTFS-adjacent trip/delay data in apps | Same cycle fallback; app-side polling where still direct | Core positions fallback; bus app pages | `meta.source`; upstream credit kept on bus site rename (per DO rule 6 mechanism) | unverified — no terms document seen | DO bus row; SEAMS 18f/19 live samples |
| Ministry of Transport (MOT) GTFS | Stops, routes, schedules (feed log `gtfs_feeds` exists; importer planned) | Planned importer; no live core route yet | Planned `/v1` routes; apps meanwhile | To be recorded by owner before route lands (DO "Adding a source") | unverified — planned row, terms not seen | DO GTFS row (planned) |
| adsb.lol | Aircraft positions, 250NM live cell over Israel; worldwide military layer `/v2/mil` in flight app | Core owner polls only when shared tile stale, through shared quota pacing/flock (500/day/IP unkeyed); military toggle default-on, paced | Core `GET /v1/aircraft/live`; flights/planes pages | `meta.source` | unverified — quota behaviour evidenced, licence/terms not seen | DO aircraft row; SEAMS 18g |
| adsbdb | Flight route lookup by callsign (`api.adsbdb.com/v0/callsign/…`), cached in two apps | On demand; TTL 1h (flights) / 6h hit, 1h miss (planes), capped lookups per refresh | Planes + flights pages (route from/to) | Not evidenced in app copy read | unverified — unmetered use evidenced, terms not seen | SEAMS 18f |
| OpenSky Network | Aircraft world snapshot (15-minute shared snapshot in sky apps); core records metadata only (age/count), does not poll or copy rows | Apps' existing 15m snapshot; core world route metadata-only `partial`/`failed` | `GET /v1/aircraft/world` metadata only; world rows NOT published from core | "The OpenSky Network" (DO aircraft-world row) | blocked — licence stated by Samuel, terms not sighted; world rows held until sighting (reminder 2027-01-02) | DO world row; REPORT task 15 (401 unauth, 0 OpenSky log mentions 24h) |
| OpenStreetMap (via Geofabrik extract) | Town/city boundaries, neighbourhoods, routing extract (OSRM) | Weekly OSM import (Sun 04:17 timer), gated promote; OSRM extract refresh separate | Core `GET /v1/osm/geojson/{layer}`, `/v1/towns`, tiles via Martin proxy; OSRM internal | © OpenStreetMap contributors, ODbL 1.0 (DO rule 6) | verified — ODbL 1.0 named in repo doc; share-alike duties apply to derived databases | DO boundaries + routing rows, rule 6 |
| CBS (Central Bureau of Statistics) via data.gov.il | Official town names/codes (planned core importer); Mapping Aliyah locality attributes (population, socio cluster, founding) in file | Planned core importer; locality file rebuilt by hand, weekly mapping refresh Mon 05:47 | Planned `/v1` towns route; mappingaliya pages from file today | Source named in app/docs per DO rule 6 mechanism; exact credit line not evidenced | unverified — gov open-data terms not sighted in evidence read | DO CBS row (planned); SEAMS task 20 |
| Open Israeli Supermarkets API / chain feeds | Chains, stores, latest price per needed product per store; search/catalogue/meat discovery files app-side | Hourly core import from collector cache; search TTL 6h; catalogue parquet 12h refresh | Core `GET /v1/supermarkets/{chains,stores,prices}`; supermarket sites; search/catalogue file-served | `meta.source`; chain names shown as data | unverified — sole-token-holder arrangement evidenced, licence/terms not seen; price history (~181M rows) deliberately not copied into core | DO supermarket rows; SEAMS 18a–18c |
| nadlan.gov.il | Property crawl aggregates (places/series/summary/indexes/rent); raw deals stay in nadlan SQLite (~3.2M deals), never copied to core | Daily property import (04:40) of aggregates read-only from SQLite | Core `GET /v1/property/summaries`, `/v1/property/series`; nadlan pages; nadlan2 static 982-town docs (different metric, not core) | `meta.source` | unverified — crawl terms/licence not seen in evidence read | DO property rows; SEAMS 18e |
| over.org.il | Property deals input to nadlan collector (with GovMap, data.gov.il) | Collector-side; migrates last, raw deals stay SQLite | Nadlan app only; not core `/v1` | Not evidenced | unverified — terms not seen; do not scale collection on assumption | DO property-deals row (planned) |
| GovMap (govmap.il) | Cadastral WMS overlays, parcel identify/search via allowlisted proxy; property-deals input | On-demand proxy; no bulk collection evidenced | govmap site; nadlan collector input | GovMap named as service source on site (exact credit not evidenced) | blocked — official basemap/search/catalogue need a domain token (requested, awaiting approval per programme state); open WMS overlays only until then | SEAMS 18d/DO deals row; REPORT task 1 (govmap up) |
| Israel Mapping Center polygons | Neighbourhood polygons + store points (manual geocode tool output) | Manual file rebuild; no timer evidenced | supermarket2 `/api/geo/hoods` file-served (2.5MB), supermarkets hoods | Not evidenced in files read | unverified — polygon licence not seen | SEAMS 18d |
| Wikidata / OSM nodes (Mapping Aliyah localities) | 1,708 locality outlines (1,264 CBS-keyed, 444 OSM-node-keyed), names EN/HE/AR, founding/population attributes | Hand-built file (`build.py`); weekly mapping refresh | mappingaliya pages; core shadow-only name overlap, never served | Outline source recorded per feature (`outline` property) | unverified — per-feature source recorded, licence roll-up not evidenced (OSM-derived parts would be ODbL; not asserted per feature here) | SEAMS task 20 |

## Rules that travel with this register

1. A source moves from unverified/blocked only when the licence document
   itself is sighted and recorded here with date + scope (redistribution
   via `/v1`, attribution wording, rate limits). Samuel stating a licence
   exists is recorded as a claim, not verification (OpenSky row).
2. Blocked sources stay metadata-only / token-gated; no new collection,
   copying, or publication surface until unblocked (DO rule 6: serve only
   within licence terms).
3. New source = new row in the same PR as its owner job (DO "Adding a
   source"), with cadence + fresh/late thresholds + visitor failure mode.
4. `validate_register.py` in this folder fails if any row has a blank cell
   or a licence status outside verified/unverified/blocked.
