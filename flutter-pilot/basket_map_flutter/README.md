# Basket Map — Flutter pilot

One-codebase iOS+Android pilot of the Swift BasketMap, judged against
Swift + the OG Streamlit site. Pilot, not migration: Swift keeps
shipping, this lives in its own directory, nothing is published.

Backend: same as Swift — https://supermarket2.ziondata.link
(`/api/overview`, `/api/search`, `/api/products/{barcode}`,
`POST /api/basket`, `/api/deals`, `/api/geo/areas`, `/api/map/areas`,
`/api/map/stores`). Defensive decoding throughout; prices dated by
`prices_as_of`, addresses shown only where known, town pins labelled.

Map: flutter_map + OpenStreetMap raster tiles (attributed, no key, no
billing). 256 town polygons / ~22k vertices shaded green→red by store
count, 2,437 store markers grid-clustered in pure Dart. MapLibre is
the candidate if Bus2's live map needs native GL; for BasketMap's
static choropleth flutter_map keeps one Dart codebase testable on
Linux with no native plugin risk.

## Testing stack (Samuel, 2026-12-30)

1. `flutter test` — unit + widget + golden on Linux. Goldens pinned to
   Linux (font rendering differs per platform); regenerate with
   `flutter test --update-goldens` on Linux only.
2. Patrol (`patrol_test/`) — E2E backbone wrapping integration_test,
   native dialogs/permissions/location available. Same suite on
   Android emulator (Linux VM) and iOS simulator (Mac / GitHub mac
   runner): `patrol test` per platform.
3. Maestro (`.maestro/*.yaml`) — two smoke flows, same files both
   platforms: `maestro test .maestro/`.

Firebase Test Lab: later option only, no signup.
