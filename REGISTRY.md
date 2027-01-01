# Canonical / legacy registry

One table for "which copy is the real one". Status labels used across the
repo: **canonical** (main version; new work goes here first), **legacy
explorer** (older primary site, still live, not redirected), **dormant**
(not deployed; kept on purpose), **prototype/stale copy** (not live; do
not edit to change the live site), **optional** (rollback alternative,
not the live setup).

Nothing in this table authorises retiring, redirecting or deleting
anything. Redirecting or retiring a legacy site needs Samuel's explicit
approval for that site (see `README.md`, "Canonical sites", and
`HANDOFF.md`, "Canonical sites, banner and redirect plan"). Until then
legacy sites stay live at their addresses with their data pipelines and
their banner linking to the canonical site.

| Topic | Canonical copy (live) | Legacy / other copy (live) | Deployed from | Duplicate modules | Retire / redirect status | Approval state |
|---|---|---|---|---|---|---|
| Buses | Bus Map, private `massnomis/bus-map-prototype` repo — bus2.ziondata.link | Zion Transport, `apps/buses/` — bus.ziondata.link (legacy explorer) | `ziondata-busmap` runs `~/bus-map-prototype` on the PC; `ziondata-buses` runs `apps/buses/` | `apps/bus_map_prototype/` is a stale in-repo copy of Bus Map (prototype/stale, not live; port-then-delete, do not edit for bus2) | Legacy stays live; stale copy deletion only after porting anything unported | Redirect/retire: not approved. Stale-copy delete: not approved |
| Supermarkets | Basket Map, `apps/supermarket2/` — supermarket2.ziondata.link | Supermarket Explorer, `apps/supermarkets/` — supermarkets.ziondata.link (legacy explorer; also the collection pipeline Basket Map reads) | `ziondata-supermarket2` runs `apps/supermarket2/`; `ziondata-supermarkets` (+ `-jobs`) runs `apps/supermarkets/` | `hoods.py` in `apps/supermarkets/` and `apps/supermarket2/api/app/logic/` (different code, same name); `cache.py` in `apps/supermarket2/api/app/` | Legacy stays live; it is not just a front end, its jobs collect the prices | Redirect/retire: not approved |
| Property prices | Nadlan 2, `apps/nadlan2/` — nadlan2.ziondata.link (static front end) | Israel property prices, `apps/nadlan_prices/` — nadlan.ziondata.link (legacy explorer; builds the figures Nadlan 2 shows) | `ziondata-nadlan2` serves `apps/nadlan2/`; `nadlan.service` serves `apps/nadlan_prices/` | `hoods.py` in `apps/nadlan_prices/` (third same-name copy, different code); `apps/nadlan2_service/` is a dormant service copy (not deployed, do not delete) with its own `api/cache.py` and `api/config.py` | Legacy stays live; dormant service kept | Redirect/retire: not approved. Dormant delete: not approved |
| Aircraft | Sky over Israel, `apps/planes/` — planes.ziondata.link, and Sky Radar, `apps/flight_radar/` — flights.ziondata.link (two different projects, neither is the other's legacy) | — | `ziondata-planes` runs `apps/planes/`; `ziondata-flights` (+ `-api`) runs `apps/flight_radar/` | Shared aircraft code lives in `shared/aircraft.py` | Both live | No retire/redirect proposed |
| Mapping Aliyah | `apps/mapping_aliyah/` — mappingaliya.ziondata.link | — | `ziondata-mapping-aliyah` runs `apps/mapping_aliyah/` | — | Live | No retire/redirect proposed |
| GovMap | `apps/govmap/` — govmap.ziondata.link | — | `ziondata-govmap` runs `apps/govmap/` | — | Live | No retire/redirect proposed |
| Other open data | `apps/other_open_data/` — other.ziondata.link | — | `ziondata-other` runs `apps/other_open_data/` | — | Live | No retire/redirect proposed |
| Weather | `apps/weather/` — weather.ziondata.link, and its Streamlit version `apps/weather_streamlit/` — weather-app.ziondata.link | — | `ziondata-weather` runs `apps/weather/`; `ziondata-weather-streamlit` runs `apps/weather_streamlit/` | Both import `apps/weather/weather_core.py` | Built, not deployed; DNS pending | DNS: awaiting Samuel |
| Nachalot | `apps/nachalot/` — nachalot.ziondata.link | — | `ziondata-nachalot` runs `apps/nachalot/` | — | Canonical | — |
| Hub | `apps/hub/` — ziondata.link | — | `ziondata-hub` runs `apps/hub/`; catalog in `apps/hub/sites.json` | — | Live | No retire/redirect proposed |
| iOS apps | `ios/` (Bus2, BasketMap, Nadlan, Sky Radar templates judged against the canonical sites above) | — | Phone installs from Samuel's Mac, not a server deploy; which builds are on the phone is UNKNOWN until checked, the only record is `ios/INSTALLS.md` | — | Code live in repo; publishing is a separate decision | Apple publishing: not approved here |

## Duplicate same-name modules

Same name does not mean same code. Verified by checksum 2026-12-28:

- `site_polish.py` and `freshness.py`: canonical in `shared/`, byte-identical
  copies in `apps/buses/`, `apps/flight_radar/`, `apps/mapping_aliyah/`,
  `apps/nadlan_prices/`, `apps/other_open_data/`, `apps/supermarkets/`, `apps/weather_streamlit/` (each app's build context is
  its own folder). Drift is guarded by `shared/tests/test_copies.py`.
  Edit `shared/` and re-copy; never edit one copy alone.
- `cache.py` ×3, all different: `apps/supermarket2/api/app/cache.py`,
  `apps/bus_map_prototype/cache.py` (stale copy),
  `apps/nadlan2_service/api/cache.py` (dormant).
- `hoods.py` ×3, all different: `apps/supermarkets/hoods.py`,
  `apps/nadlan_prices/hoods.py`, `apps/supermarket2/api/app/logic/hoods.py`.
- `config.py` ×3, all different: `apps/buses/config.py`,
  `apps/supermarkets/config.py`, `apps/nadlan2_service/api/config.py` (dormant).

The differing copies are per-app code that happens to share a name; they
are not drift to be unified without a behavioural comparison first.

## Dormant and optional pieces

- `apps/bus_map_prototype/` — prototype/stale copy of Bus Map, not live.
- `apps/nadlan2_service/` — dormant, not deployed. Do not delete.
- `docker-compose.yml` and `deploy/Caddyfile` — optional rollback
  alternative; live is PC systemd units behind the tunnel (`ops/README.md`).
- Mac launchd health plist (`ops/com.funwithdata.health.plist`) — optional
  fallback; the PC systemd health timer is authoritative.
