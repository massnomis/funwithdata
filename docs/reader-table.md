# Per-site data readers

Who reads what, from where, and what happens when that source fails.
Checked against the code and the systemd units in this repository.
Line references are `path:line` in this tree.

How to read the "primary source" column: several domains have a
source switch (`file`/`shadow`/`core`, or `stride`/`shadow`/`core` for
buses). The code default is the old source; core is only served where
a unit sets the switch to `core`. Both are named, because changing a
unit changes the answer without changing code. In `shadow` mode the
old source is served and core is only compared and logged
(`shared/towns.py:14`, `shared/stores.py:14`, `shared/buses.py:17`,
`shared/property.py:23`, `shared/aircraft.py:15`).

Shared seams, once:

- Core is reached only through the vendored client
  `shared/ziondata_client.py`. It keeps a last-good copy (memory, plus
  disk when a cache dir is set) of complete, non-failed envelopes and
  serves it on outage, downgraded from fresh to late/stale with the
  reason and age attached; a 4xx raises instead, and with no
  last-good copy it raises rather than inventing data
  (`shared/ziondata_client.py:13`).
- Towns: `shared/towns.py` joins core `GET /v1/towns` with
  `GET /v1/osm/geojson/cities` into the file-shaped areas document
  (`shared/towns.py:8`, `shared/towns.py:568`). In core mode a
  validated core document is served, then the last good core
  document, then the file; a few missing referenced areas are filled
  from the file and reported as `core+file-fill`
  (`shared/towns.py:16`, `shared/towns.py:611`).
- Stores: `shared/stores.py` builds the collector's cache-file shapes
  from core `GET /v1/supermarkets/chains`, `/stores` and `/prices`
  (`shared/stores.py:29`, `shared/stores.py:540`). In core mode:
  validated core, then last good, then the file
  (`shared/stores.py:16`).
- Buses: `shared/buses.py` reads core `GET /v1/buses/positions` and
  reshapes rows to the Stride record shape (`shared/buses.py:30`,
  `shared/buses.py:326`). Cached, stale, partial, failed or empty
  core answers are rejected and the caller falls back to Stride;
  last-good positions are deliberately not served
  (`shared/buses.py:20`).
- Property: `shared/property.py` reads core
  `GET /v1/property/summaries` and `/series`
  (`shared/property.py:38`, `shared/property.py:333`). Core holds
  aggregate summaries, not raw deals and not the static site's
  documents, so the only serving seam is place search in the dormant
  service; everything else stays file/SQLite in every mode
  (`shared/property.py:3`, `shared/property.py:20`).
- Aircraft: `shared/aircraft.py` reads core `GET /v1/aircraft/live`
  and `/world` (`shared/aircraft.py:32`, `shared/aircraft.py:391`).
  Live answers that are cached, stale, partial, truncated, empty or
  wider than core's snapshot disc are rejected and the legacy
  adsb.lol path serves; the world route is metadata-only today, so
  the shared OpenSky snapshot file always serves that layer
  (`shared/aircraft.py:18`, `shared/aircraft.py:39`).
- Names: `shared/names.py` is matching helpers only
  (`city_form`, `match_key`); it reads no data
  (`shared/names.py:39`, `shared/names.py:60`).
- Freshness files: `shared/freshness.py` `publish()` writes
  `static/freshness.json` (`at`, `note`, `stale_after_s`) so the hub
  can report data age; identical copies live in the Streamlit apps
  (`shared/freshness.py:1`, `shared/freshness.py:14`,
  `REGISTRY.md:32`).
- Map drawing: `shared/map/polygons.js` is the shared choropleth
  layer component; apps keep their own colours and data, and static
  apps ship a byte-identical copy (`shared/map/README.md:32`).
- Not wired: `shared/provenance.py` and
  `shared/shape_fingerprint.py` are not in this tree, and no app,
  shared module or ops script in this tree imports them. Every
  provenance line below is therefore each site's own wording, and no
  site compares boundary documents by fingerprint.

| Site | Domain(s) read | Primary source (exact) | Fallback | Shape / geometry path | Boundary version / as-of | Provenance / freshness shown to visitor |
|---|---|---|---|---|---|---|
| Hub (`apps/hub/`, ziondata.link) | Site catalog; per-site status and data age | Catalog file `apps/hub/sites.json`, read by `serve.py:load_config` (`apps/hub/serve.py:290`); status by probing each site's `url` and `data_url` from that catalog (`apps/hub/serve.py:197`, `apps/hub/serve.py:217`, `apps/hub/sites.json:12`) | Last probe snapshot is served while a background refresh runs; a cold cache answers "unknown" per site (`apps/hub/serve.py:359`). The page also works on a static host with no live status (`apps/hub/serve.py:8`). A failed `data_url` reads "freshness not published" / age unknown, or degraded when `health_required` (`apps/hub/serve.py:197`) | None: no map polygons (`apps/hub/index.html:165`) | None found: no boundary dataset; catalog vintage is the committed file (`apps/hub/index.html:204`) | Trust strip: "Source: each project's own public status endpoint … Data as of: the live check shown beside each project … 'Age unknown' means a project published no age, not that its data is fresh" (`apps/hub/index.html:166`); per-card `source` line comes from the catalog (`apps/hub/sites.json:9`) |
| Zion Transport (`apps/buses/`, bus.ziondata.link, legacy explorer) | Live bus positions; routes/stops/timetables; street shapes | Positions: core `GET /v1/buses/positions` via `shared/buses.py:fetch_positions`, called from `ui_components._fetch_live`/`fetch_line_pings`, because the unit sets `ZIONDATA_BUSES_SOURCE=core` (code default `stride`) (`apps/buses/ui_components.py:657`, `ops/systemd/ziondata-buses.service:24`, `shared/buses.py:15`). Routes/stops: Stride `gtfs_routes/list` and `gtfs_stops/list` via `StrideClient` (`apps/buses/ui_components.py:200`, `apps/buses/config.py:19`). Timetable/shapes: Ministry of Transport GTFS zip (`apps/buses/gtfs_feed.py:44`) | Any core error, stale/partial/failed meta, cached or empty answer falls back to the Stride `siri_vehicle_locations/list` fetch in the same function (`apps/buses/ui_components.py:665`, `apps/buses/ui_components.py:684`). Route/stop lists are kept as dated disk files, newest available served (`apps/buses/ui_components.py:286`). No shared package also means Stride (`apps/buses/ui_components.py:100`) | GTFS `shapes.txt` boiled into `data/gtfs/*.npy` by `gtfs_feed.py`, keyed by `line_ref`; missing geometry is not drawn as a street line (`apps/buses/gtfs_feed.py:1`, `apps/buses/ui_components.py:266`) | GTFS feed version is the zip's `Last-Modified`/`ETag`, stored in `data/gtfs/meta.json` and used to decide rebuilds; not shown to visitors (`apps/buses/gtfs_feed.py:120`, `apps/buses/gtfs_feed.py:312`). No town-boundary dataset | Trust strip pattern "Source: X - Data as of: Y - Coverage: Z - Caveat: …" with source "Open Bus Stride API (Hasadna…)" and timetable source "Ministry of Transport GTFS feed", plus a ping-age chip ("Live - newest report … ago" / "Delayed - …") (`apps/buses/trust.py:10`, `apps/buses/trust.py:37`, `apps/buses/trust.py:46`). Note: the strip still names Stride even when positions were served from core; core is only named in the hub freshness note (`apps/buses/ui_components.py:624`) |
| Bus Map prototype copy (`apps/bus_map_prototype/`, stale, not live) | Live positions; routes/stops; route street shapes | This copy: Stride directly, `stride_get`/`stride_list_all` against `https://open-bus-stride-api.hasadna.org.il` (`apps/bus_map_prototype/server.py:51`, `apps/bus_map_prototype/server.py:147`). It is a stale copy; the live bus2 code is a private checkout outside this tree, so its reader is UNVERIFIED here except that the unit sets `ZIONDATA_BUSES_SOURCE=core` and `ops/README.md` describes the same `shared/buses.py` seam with Stride fallback (`apps/bus_map_prototype/README.md:1`, `ops/systemd/ziondata-busmap.service:26`, `ops/README.md:255`) | In this copy: stale-while-revalidate positions cache (last answer served marked stale while one background refresh runs), Redis when configured else memory (`apps/bus_map_prototype/server.py:1642`, `apps/bus_map_prototype/README.md:20`) | GTFS shapes store built by the buses app, read by `street_shapes.py` from `$GTFS_SHAPES_DIR` or known relative paths; missing store/shape is labelled `missing` and no line is drawn (`apps/bus_map_prototype/street_shapes.py:1`, `apps/bus_map_prototype/server.py:1106`) | Store `meta.json` carries feed version/build time/counts and `/api/status` reports it; not a visitor line in this copy (`apps/bus_map_prototype/street_shapes.py:8`, `apps/bus_map_prototype/README.md:33`) | Note: "Positions and routes come from the Open Bus Stride API (Hasadna) and the Ministry of Transport timetable. Buses report about once a minute…" plus "Updated {time} Israel time" / "The live feed is unavailable. Showing positions from {time}…" (`apps/bus_map_prototype/public/index.html:298`, `apps/bus_map_prototype/public/index.html:373`) |
| Supermarket Explorer (`apps/supermarkets/`, supermarkets.ziondata.link, legacy explorer and collector) | Chain/store directory; prices; promotions; pipeline feed times; town areas | Open Israeli Supermarkets API at `https://data.openisraelisupermarkets.co.il` via `osm_client.OSMClient`, through `data.cached`/`_with_disk` (`apps/supermarkets/config.py:17`, `apps/supermarkets/data.py:350`, `apps/supermarkets/data.py:587`). Town areas: file `assets/areas.geojson` — no unit sets `ZIONDATA_TOWNS_SOURCE` for this app, so the code default `file` applies (`apps/supermarkets/shapes.py:31`, `apps/supermarkets/config.py:48`, `ops/README.md:134`) | Disk last-good: fresh disk copy, else API saved to disk, else stale disk copy, else raise; in-memory stale-while-revalidate on top (`apps/supermarkets/data.py:4`, `apps/supermarkets/data.py:80`, `apps/supermarkets/data.py:356`). Areas: file is the last resort in every mode (`apps/supermarkets/shapes.py:1`) | Municipal polygons from `assets/areas.geojson` (OSM admin_level=8, built by `tools/build_areas.py`), optionally replaced per area by `assets/city_shapes.json` outlines; neighbourhood polygons from cache `neighbourhoods.geojson` (Israel Mapping Center) (`apps/supermarkets/tools/build_areas.py:1`, `apps/supermarkets/data.py:423`, `apps/supermarkets/hoods.py:1`) | None found: `areas.geojson` and `city_shapes.json` carry no version/as-of field (features start directly), and the builder stamps none (`apps/supermarkets/tools/build_areas.py:1`). If core towns were enabled, the adapter returns only a source string, no boundary date (`shared/towns.py:566`) | Footer: median-feed price-age line from `data.price_age_label()` ("Median chain feed still counted was published …; feeds silent for over 7 days are left out") plus "Data: the chains' own files, collected by Open Israeli Supermarkets … Boundaries © OpenStreetMap contributors (ODbL)" (`apps/supermarkets/data.py:830`, `apps/supermarkets/ui.py:598`). Pipeline page shows per-feed newest-file ages (`apps/supermarkets/views/pipeline.py:124`) |
| Basket Map (`apps/supermarket2/`, supermarket2.ziondata.link, canonical) | Chains/stores/prices; search and catalogue documents; town areas; neighbourhoods | Chains/stores/prices: core via `shared/stores.py` `StoresAdapter`, reached through the read-only bridge `ReadOnlyClient.chains/cross_chain/pipeline`, because the unit sets `ZIONDATA_STORES_SOURCE=core` and `ZIONDATA_TOWNS_SOURCE=core` (code defaults `file`) (`apps/supermarket2/api/app/bridge.py:57`, `apps/supermarket2/api/app/bridge.py:129`, `ops/systemd/ziondata-supermarket2.service:25`). It never calls the upstream API itself (`apps/supermarket2/api/app/bridge.py:27`). Search/catalogue/meat documents: collector cache files only (`ops/README.md:159`) | Core failure: last good core document, then the collector cache file (`chains.json`, `xchain_<barcode>.json`) (`shared/stores.py:16`, `apps/supermarket2/api/app/bridge.py:129`). A barcode/search never collected answers "Not collected yet…" rather than a guess (`apps/supermarket2/api/app/bridge.py:113`). Areas: core, then last-good, then file, with the answering source in the `X-Towns-Source` header (`apps/supermarket2/api/app/routers/maps.py:41`) | Town areas via the supermarkets seam `shapes.areas_doc_with_source()` (core cities layer or `areas.geojson`); neighbourhood outlines from cache `neighbourhoods.geojson`, empty collection with `available: false` when the file is missing (`apps/supermarket2/api/app/routers/maps.py:24`, `apps/supermarket2/api/app/routers/maps.py:189`, `apps/supermarket2/api/app/logic/hoods.py:1`) | None found for boundaries: only the `X-Towns-Source` value (`core`/`core+file-fill`/`last-good`/`file`) identifies where outlines came from, with no boundary version or as-of date (`apps/supermarket2/api/app/routers/maps.py:48`, `shared/towns.py:566`) | Footer "Prices and stores from the chains' own published files, via the Open Israeli Supermarkets API" (`apps/supermarket2/web/src/components/Layout.tsx:152`); basket/product lines "Source: Open Israeli Supermarkets chain price feeds, collected by the Supermarket Explorer app · Prices as of: …" with age wording that escalates past a day/three days and admits unknown collection time (`apps/supermarket2/web/src/pages/Basket.tsx:334`, `apps/supermarket2/web/src/lib/age.ts:28`). The visitor line does not name core when core served the prices |
| Mapping Aliyah (`apps/mapping_aliyah/`, mappingaliya.ziondata.link) | Localities (founding, population, outlines); CBS town facts; per-theme extra facts | Built files only: `data/localities.geojson.gz` via `mapdata.load`, joined with `data/cbs_town_info.json` and `data/extra/*.json` (`apps/mapping_aliyah/mapdata.py:14`, `apps/mapping_aliyah/mapdata.py:999`). Core towns are shadow-compared only in shadow/core mode and never served; no unit sets the switch, so by default core is not called at all (`apps/mapping_aliyah/mapdata.py:1002`, `shared/towns.py:48`) | Missing/bad town-info or extra files are skipped and the map still works with founding-era facts; two weekly-refreshed themes may come from a runtime overlay only when shape-valid and not older than the shipped file, else the shipped file serves (`apps/mapping_aliyah/mapdata.py:104`, `apps/mapping_aliyah/mapdata.py:351`, `apps/mapping_aliyah/mapdata.py:368`). No fallback if `localities.geojson.gz` itself is missing/corrupt: `_read` raises (`apps/mapping_aliyah/mapdata.py:79`) | Outlines baked into `localities.geojson.gz` at build time from OSM place/municipal/residential outlines matched to CBS localities (`apps/mapping_aliyah/build.py:1`, `apps/mapping_aliyah/tools/build_data.py:1`) | Localities file build time is read from the gzip header stamp (`mapdata.built_at`) and shown; per-theme files carry `meta` source/pull dates used by the catalogue (`apps/mapping_aliyah/mapdata.py:70`, `apps/mapping_aliyah/mapdata.py:318`). No boundary-dataset version as such | Caption "Localities file built {date}; every figure carries its own source vintage — see the data catalogue below" and trust line "Source: Mapping Aliyah held localities file (CBS localities, CBS Census 2022 and the datasets named in the data catalogue) - Page data built: {date}; each figure's year is shown - Caveat: a dash means not published…" (`apps/mapping_aliyah/app.py:154`, `apps/mapping_aliyah/app.py:737`); catalogue expander lists source and vintage/freshness per dataset (`apps/mapping_aliyah/app.py:836`) |
| Israel Property Prices (`apps/nadlan_prices/`, nadlan.ziondata.link, legacy explorer) | Town/neighbourhood average prices and rents; resale deals; history; urban renewal; indices | Local SQLite `data/nadlan.sqlite` (`NADLAN_DB` override) read via `db.Store.places_table` and direct sqlite queries in `app.py` (`apps/nadlan_prices/db.py:14`, `apps/nadlan_prices/app.py:116`, `apps/nadlan_prices/app.py:154`). The database is filled out of band: `crawl.py`/`source.Client` from `https://data.nadlan.gov.il/api` page JSON, resale deals via over.org.il (`apps/nadlan_prices/source.py:25`, `apps/nadlan_prices/crawl.py:1`, `apps/nadlan_prices/over_deals.py:33`). No core switch is read by this app | The SQLite copy is the serving copy: a failed crawl leaves the previous database in place, and an empty database shows "There is no data to show yet…" and stops (`apps/nadlan_prices/app.py:330`). Individual optional fetches degrade alone (for example lotteries: "data.gov.il down: the rest of the app still works") (`apps/nadlan_prices/app.py:189`) | Municipality polygons `sources/municipalities.geojson` and neighbourhood polygons `sources/neighbourhoods.geojson`, loaded by `geo.load`/`geo.load_neighbourhoods`; towns with no polygon stay points (`apps/nadlan_prices/geo.py:1`, `apps/nadlan_prices/geo.py:22`, `apps/nadlan_prices/app.py:127`) | Price data version: latest `fetched.version` in SQLite, shown as the release date; boundary files carry no version/as-of found (`apps/nadlan_prices/db.py:210`, `apps/nadlan_prices/app.py:360`) | Trust line "Source: Israel Tax Authority (nadlan.gov.il), resale deals via over.org.il · Data as of: {newest deal} (figures release {release}) · Coverage: … · Caveat: declared closed sale prices and reported rents, not asking prices; an average is not an appraisal" (`apps/nadlan_prices/app.py:401`); About names OSM town outlines and Israel Mapping Center neighbourhood outlines via over.org.il (`apps/nadlan_prices/app.py:1952`) |
| Nadlan 2 (`apps/nadlan2/`, nadlan2.ziondata.link, canonical, static) | Median price per m² by town/neighbourhood; series; rent; amenities; streets/comps/parcels files | Static files under `data/` fetched by `assets/app.js:load` (`meta.json`, `towns.json`, `series.json`, `national.json`, `hoods.geojson`, `town_shapes.geojson`, …), built by `tools/build_data.py` from the nadlan_prices history exports (`apps/nadlan2/assets/app.js:1`, `apps/nadlan2/assets/app.js:148`, `apps/nadlan2/tools/build_data.py:1`). Optional service API is off: `window.NADLAN_API = ""` (`apps/nadlan2/assets/config.js:1`). Core cannot serve these documents in any mode (`shared/property.py:3`) | Required files: retry up to 3 times, then an error page ("Sale prices did not load"); optional extras (`rent.json`, `hood_extra.json`, `socioeconomic.json`, `floors.json`) missing just leave their block out (`apps/nadlan2/assets/app.js:129`, `apps/nadlan2/assets/app.js:2488`). No last-good copy beyond browser/HTTP caching | Town polygons `data/town_shapes.geojson`, built by joining `nadlan_prices/sources/municipalities.geojson` to settlement codes; neighbourhood polygons `data/hoods.geojson` (`apps/nadlan2/tools/build_data.py:292`, `apps/nadlan2/assets/app.js:148`) | `data/meta.json` carries `deals_through`, `archive_retrieved`, `built_at`, `latest_full_year` — for the figures, not the boundaries; the shape files themselves carry no version/as-of (`apps/nadlan2/tools/build_data.py:338`). Wording conflict to fix: the About page says "Town outlines come from the Central Bureau of Statistics municipality boundaries" while the builder reads `municipalities.geojson`, which the legacy app describes as OSM admin_level=8 — which is correct is UNVERIFIED from code alone (`apps/nadlan2/assets/app.js:2434`, `apps/nadlan2/tools/build_data.py:311`, `apps/nadlan_prices/app.py:6`) | Trust strip "Source: Israel Tax Authority deal records (gov.il), via over.org.il · Data as of: {deals_through} (latest full year …) · Coverage: … · Caveat: declared closed sale prices, not asking prices; a median is not an appraisal" plus "Deals recorded through … · site rebuilt … (N days ago)" (`apps/nadlan2/assets/app.js:30`, `apps/nadlan2/assets/app.js:44`) |
| Nadlan2 service (`apps/nadlan2_service/`, dormant, not deployed) | Parcel sales; comparable sales; place/address search; saved searches | Read-only SQLite deal database (`mode=ro`) via `api/store.py:Store`; place search only may switch to core summaries via `shared/property.py:search_places` when `ZIONDATA_PROPERTY_SOURCE=core` (default `file`) (`apps/nadlan2_service/api/store.py:1`, `apps/nadlan2_service/api/store.py:185`, `apps/nadlan2_service/README.md:1`) | Core search rejection (partial/truncated/stale/empty) falls back to the SQLite search; parcel/comps/address routes stay SQLite in every mode (`apps/nadlan2_service/api/store.py:185`, `shared/property.py:26`). Redis response cache is optional and bypassed outside file mode so a fallback answer is never cached as a core answer (`apps/nadlan2_service/api/app.py:89`, `apps/nadlan2_service/api/cache.py:1`). Missing database: health/need-db path, no substitute data (`apps/nadlan2_service/api/app.py:85`) | None: no polygons served; places carry lat/lon only (`apps/nadlan2_service/api/store.py:205`) | None found: no boundary dataset. Data vintage is `MAX(date)` from the deals table (`deals_through`) (`apps/nadlan2_service/api/store.py:129`) | None: it is an API with no visitor page, and nothing in production calls it (`apps/nadlan2_service/README.md:1`) |
| Sky over Israel (`apps/planes/`, planes.ziondata.link) | Live aircraft near Israel; worldwide snapshot; Israeli registry; routes; Airports Authority timetable; landing log | Live: core `GET /v1/aircraft/live` via `shared/aircraft.py:fetch_live` in `feeds.fetch_live`, because the unit sets `ZIONDATA_AIRCRAFT_SOURCE=core` (code default `file` = direct adsb.lol) (`apps/planes/feeds.py:63`, `ops/systemd/ziondata-planes.service:24`). World: shared OpenSky snapshot file via `sky/world_feed.py` (`sky/world_feed.py:1`, `apps/planes/server.py:330`). Registry: shared `israeli_registry.json` file; routes: adsbdb; timetable: data.gov.il datastore (`apps/planes/server.py:32`, `apps/planes/feeds.py:60`, `apps/planes/timetable.py:19`) | Core rejection falls through to the paced adsb.lol call; if that fails or pacing says wait, the server keeps serving its last good snapshot marked stale (`apps/planes/feeds.py:77`, `apps/planes/server.py:1`, `apps/planes/server.py:186`). World snapshot: failed/implausible OpenSky answers keep the last snapshot file (`sky/world_feed.py:215`). Timetable: last good copy kept (`apps/planes/server.py:145`) | None: aircraft points on an OSM basemap; no boundary polygons (`apps/planes/web/index.html:257`) | None found: no town/boundary dataset; registry vintage is file mtime, used only to reload (`apps/planes/server.py:104`) | Trust line "Source: adsb.lol live positions (worldwide snapshot: OpenSky Network) · Updated/data as of: {time} · Coverage: 250 nm … · Caveat: volunteer ADS-B receivers, so gaps are normal…" with STALE wording when the feed has not answered (`apps/planes/web/index.html:257`, `apps/planes/web/index.html:1125`). Note: the line still names adsb.lol when core served the positions |
| Sky Radar (`apps/flight_radar/`, flights.ziondata.link) | Live aircraft disc; worldwide snapshot; military layer; routes; registry; schedule | Live: `sky/adsb.py` `LiveCells`, which serves core `GET /v1/aircraft/live` via `shared/aircraft.py` when the disc fits, because the page and API units set `ZIONDATA_AIRCRAFT_SOURCE=core` (code default `file`) (`sky/adsb.py:318`, `sky/adsb.py:334`, `ops/systemd/ziondata-flights.service:24`, `ops/systemd/ziondata-flights-api.service:24`). Wider discs, the military layer and routes stay on adsb.lol/adsbdb in every mode (`shared/aircraft.py:74`, `apps/flight_radar/app.py:972`). World: shared OpenSky snapshot file (`apps/flight_radar/app.py:260`, `sky/world_feed.py:170`) | Core rejection falls back to legacy adsb.lol tiles; tiles are kept per cell (shared tiles file) and stale cells are counted and shown (`sky/adsb.py:318`, `sky/adsb.py:376`). World: last snapshot file kept on any OpenSky failure (`sky/world_feed.py:215`). Schedule fetch failure leaves the live map working without the schedule (`apps/flight_radar/app.py:654`) | None: aircraft points/icons; no boundary polygons (`apps/flight_radar/trust.py:46`) | None found: no town/boundary dataset | Trust strip "Source: adsb.lol live positions; OpenSky Network worldwide snapshot; Israel Airports Authority via data.gov.il (schedule). Updated / data as of: newest live tile …; worldwide snapshot taken … Coverage: … Caveat: …" plus a Stale sentence naming old tiles/snapshot (`apps/flight_radar/trust.py:46`). Per-row source column: "OpenSky Network snapshot" or "adsb.lol" (`apps/flight_radar/app.py:1176`). Note: core-served live rows still read as adsb.lol |
| GovMap Explorer (`apps/govmap/`, govmap.ziondata.link) | Cadastral layers (parcels, blocks, local authorities, …); parcel lookup; place search | Outside only, proxied: GovMap open GeoServer WMS/WFS at `https://www.govmap.gov.il/api/data/mapi/{wms,wfs}` and Nominatim search, through `server.py:Upstream.fetch` (`apps/govmap/server.py:1`, `apps/govmap/server.py:37`, `apps/govmap/server.py:188`). No core reader | Short TTL cache only (WFS 600 s, WMS 1800 s, search 3600 s); an expired entry is not served on upstream failure — the visitor gets an upstream error, and a 429 starts a hard-stop backoff (`apps/govmap/server.py:43`, `apps/govmap/server.py:188`). No last-good/file fallback | The layers themselves: WMS raster tiles for drawing, WFS features for parcel lookup, over an OpenFreeMap/OSM basemap (`apps/govmap/server.py:68`, `apps/govmap/index.html:432`) | None, and said so: "Updated / data as of: not published by the open layer service — no per-layer update date exists, so none is shown" (`apps/govmap/index.html:203`) | Trust strip "Source: Survey of Israel / GovMap open GeoServer (WMS/WFS)" + the not-published line above + coverage/caveat; parcel card shows fetch time labelled "retrieval time only, not the layer's update date" (`apps/govmap/index.html:203`, `apps/govmap/index.html:239`); status list shows live/token-pending/down per service (`apps/govmap/index.html:741`) |
| Other open data (`apps/other_open_data/`, other.ziondata.link) | One live tab per outside resource (data.gov.il, CBS, Bank of Israel, IMS, Knesset, Open Budget, Stride, alerts, municipal CKANs, GIS/planning) plus a catalogue | Outside only, fetched at view time per tab via `fetch_json`/`fetch_text` (15-minute Streamlit cache); catalogue tab reads local `catalogue.json` (`apps/other_open_data/app.py:83`, `apps/other_open_data/app.py:287`, `apps/other_open_data/app.py:804`). No core reader | None per tab: `safe()` turns a dead source into an error message on that tab and the rest of the app keeps working; no last-good copy is served past the cache (`apps/other_open_data/app.py:97`) | Almost none: weather points on `st.map` from IMS lat/lon; GIS/planning tabs list layers, they do not draw their polygons (`apps/other_open_data/app.py:545`, `apps/other_open_data/app.py:713`) | None found: no boundary dataset; the catalogue carries no date, publisher or licence fields and the static index says so (`apps/other_open_data/build_index.py:1`) | Every tab: "Source: {named source} · Licence: {licence} · Checked {time} (our fetch time, cached ≤15 min — not the source's publication date)", with the same honesty in the trust summary (`apps/other_open_data/app.py:105`, `apps/other_open_data/app.py:128`) |

## Gaps

Still file-served (no core reader, or core exists but is not the
serving path):

- Mapping Aliyah localities and all its theme files: file only, by
  design until the geometry question is decided; core is at most a
  shadow compare (`apps/mapping_aliyah/mapdata.py:999`,
  `shared/towns.py:48`).
- Nadlan 2 static documents: file only in every mode; core summaries
  are a different metric and cannot materialise them
  (`shared/property.py:3`).
- Israel Property Prices serving data: local SQLite filled by its
  own crawl; no core switch in the app
  (`apps/nadlan_prices/app.py:116`).
- Supermarket Explorer town areas: file, because only the Basket
  Map unit sets `ZIONDATA_TOWNS_SOURCE=core`
  (`ops/README.md:127`, `ops/README.md:134`). The two supermarket
  maps can therefore draw different town boundaries.
- Basket Map search/catalogue/meat documents: collector cache files;
  only chains/stores/prices switched (`ops/README.md:159`).
- Worldwide aircraft layer on both sky sites: shared OpenSky
  snapshot file; core world route is metadata-only and always
  rejected (`shared/aircraft.py:39`, `sky/world_feed.py:136`).
- GovMap and Other open data: direct outside reads, no core reader
  at all (`apps/govmap/server.py:37`,
  `apps/other_open_data/app.py:83`).
- Hub catalog: committed `sites.json`; core's site registry route
  exists in the client (`sites()`) but the hub does not call it
  (`shared/ziondata_client.py:279`, `apps/hub/serve.py:290`).

Consumers with no fallback (or only a short cache):

- GovMap: TTL cache only; upstream failure after expiry is an error
  to the visitor (`apps/govmap/server.py:188`).
- Other open data: a dead source is an error tab; nothing stale is
  served (`apps/other_open_data/app.py:97`).
- Nadlan 2 required static files: retries, then an error page; no
  last-good copy (`apps/nadlan2/assets/app.js:129`).
- Mapping Aliyah core locality file: missing/corrupt file raises;
  only the joined extras degrade (`apps/mapping_aliyah/mapdata.py:79`).
- Nadlan2 service (dormant): missing SQLite database has no
  substitute (`apps/nadlan2_service/api/app.py:85`).

No boundary version / as-of:

- Town areas everywhere: the core adapter returns a source string
  (`core`/`core+file-fill`/`last-good`/`file`) but drops the core
  meta times, and `areas.geojson`/`city_shapes.json` carry no
  version field, so no supermarket map can date its boundaries
  (`shared/towns.py:566`, `apps/supermarket2/api/app/routers/maps.py:48`).
- Nadlan 2 town/neighbourhood shapes and Israel Property Prices
  municipality/neighbourhood files: no version/as-of in the shape
  files; only the price figures are dated
  (`apps/nadlan2/tools/build_data.py:338`,
  `apps/nadlan_prices/geo.py:22`).
- GovMap layers: upstream publishes no per-layer update date; the
  site says so instead of inventing one
  (`apps/govmap/index.html:203`).
- Bus street shapes are the exception: GTFS feed version is stored
  in the shapes store meta, but it is operator-facing only
  (`apps/buses/gtfs_feed.py:120`).

No provenance line, or a line that does not name the actual reader:

- Nadlan2 service: no visitor surface at all (dormant API)
  (`apps/nadlan2_service/README.md:1`).
- Core-served surfaces still name the old source to visitors: buses
  and Bus Map name Stride, Basket Map names the collector/Open
  Israeli Supermarkets, both sky sites name adsb.lol. The actual
  reader (core, last-good, or fallback) is visible only in logs, the
  `X-Towns-Source` header, or the hub freshness note
  (`apps/buses/trust.py:10`, `apps/buses/ui_components.py:624`,
  `apps/supermarket2/web/src/pages/Basket.tsx:334`,
  `apps/planes/web/index.html:257`,
  `apps/flight_radar/trust.py:46`,
  `apps/supermarket2/api/app/routers/maps.py:48`).
- There is no shared provenance wording yet: each site words source,
  age and caveat itself, and the staged shared provenance/shape
  fingerprint helpers are not in this tree and not imported by any
  consumer (see "Not wired" above).
