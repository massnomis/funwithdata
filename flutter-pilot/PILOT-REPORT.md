# Flutter pilot report — BasketMap (2026-12-30)

Samuel approved a pilot, not a migration. Swift keeps shipping; this
directory is the whole pilot. Nothing installed on a phone, nothing
published, no spending, no Google Maps key.

## What was built

`basket_map_flutter/` — Flutter 3.50.4 / Dart 3.14.4, one codebase,
bundle id `link.ziondata.basketmap.flutter`, ~1,700 lines of Dart
(lib) + ~800 lines of tests. Tabs: Home, Basket, Search, Deals,
Stores map. Hebrew first with EN toggle; RTL automatic from locale.
Same backend as Swift (`supermarket2.ziondata.link`), defensive
decoding, prices dated by `prices_as_of`, street addresses only where
known, town pins labelled, unplaced stores counted not pinned.

Map: flutter_map + OpenStreetMap raster tiles (attributed on-map, no
key/billing). Chosen over MapLibre for the pilot: pure Dart, so the
map screen widget-tests on Linux and there is no native plugin risk;
256 town polygons / 22,218 vertices and 2,437 markers are light.
Markers grid-cluster in pure Dart (59 clusters at country zoom,
computed in 7ms on live data). Town tap hit-test is point-in-polygon
with holes, smallest-area town wins. MapLibre stays the candidate if
Bus2's live map needs native GL — that is a different workload.

Live smoke (pilot's own client, real API, 2026-12-30): overview
2,488 stores/280 towns; search חלב and milk both 241 results; product
typical ₪14.70, cheapest ₪12.30 Rami Levy Eilat, 1,184 stores; basket
compare 149 town areas; geo 256 towns/22,218 vertices; stores 2,437
(1,629 street pins, 808 town pins, 51 unplaced); deals grouped.

## Testing stack — what actually ran where

1. `flutter test` on this Linux VM: **17/17 passed** (10 unit:
   decoding, GeoJSON/holes/hit-test, clustering, honest labels;
   5 widget: RTL home, חלב search→product→basket→compare, language
   toggle, offline error+retry, empty basket; 2 golden, Hebrew home +
   search at 390px). Goldens pinned to Linux, bundled Noto Sans
   Hebrew loaded in tests so they show real text. `flutter analyze`:
   no issues. Test run ~15–25s on shared CPU.
2. Patrol: suite written (`patrol_test/app_test.dart`, 2 tests,
   fixture-backed, native automator available for dialogs/
   permissions/location). **Not run**: no Android emulator here
   (no /dev/kvm, no Android SDK until today) and iOS simulator needs
   the Mac (gated; Bus2 job was in flight). Same suite is ready for
   Android emulator on the GCP VM and iOS simulator on Mac/GitHub
   mac runner.
3. Maestro: 2 smoke flows written (`.maestro/`), same files both
   platforms. **Not run**: no device/emulator to run them against.
4. Web release build on Linux: succeeded, 2m32s on shared CPU,
   main.dart.js 3.2MB + canvaskit.wasm 7.0MB (42MB total output).
   Android APK: SDK/JDK installed locally but the SDK package
   download approval timed out, so no APK size/time yet. iOS build:
   not attempted (Mac gate).

Firebase Test Lab: later option only, no signup (per Samuel).

## Parity vs Swift BasketMap (~4,352 LOC + kit share)

Present: Overview counts/stale-feed honesty/deals, search (חלב/milk),
product stats/cheapest/by-chain, add to basket, basket compare with
honest addresses + Eilat VAT note + clear, deals with % slider and
grouping, stores map town choropleth + clustering + town/store sheets,
Hebrew/RTL + English, empty/error/offline states, collecting state.

Missing (Swift has, pilot does not): basket town/neighbourhood picker
and basket-cost choropleth, neighbourhood shading/costs, store
directory + store detail/shelf search, staples index, chains,
pipeline, popular, season/exotic/meat/wholesale, price history,
assortment, barcode scan, saved basket persistence (pilot basket is
in-memory), cool 3D map. That is most of the "More" menu — the pilot
proves the core slice and the stack, not full parity.

## Easier / harder than Swift

Easier: one codebase for iOS+Android; tests run on cheap Linux in
seconds (Swift needs the Mac); RTL/Hebrew is locale-driven and just
worked; hot-reload-style iteration; clustering/hit-test as pure Dart
unit tests. Harder: app size (Flutter engine ~ several MB before
code; Swift app is far smaller), map is raster OSM not Apple Maps
(no 3D, tile policy to respect at scale), plugin/version churn
(material_ui split already bit once), golden tests pinned to one
platform, iOS still needs a Mac to build/test, Patrol/Maestro still
need real emulator/simulator infrastructure to mean anything.

## Recommendation

Do not migrate the other three yet. Finish the proof first: Patrol
green on Android emulator (GCP VM) + iOS simulator (Mac), APK/IPA
size measured, map pan/zoom FPS on a real device. If those pass,
BasketMap is the right first migration (static data, no live
tracking) and Nadlan second (same choropleth shape). Bus2 last and
only after a MapLibre-vs-flutter_map live-map spike — 15s polling,
street animation and direction clarity are exactly where native
still earns its keep. SkyRadar is small (1,907 LOC) and could go
either way; no reason to touch it while it works.

## PR note

Pushed as a text-only snapshot: binary files (font, icons, goldens,
gradle wrapper jar) are not in this commit. Run
`basket_map_flutter/tool/fetch_font.sh` for the font; icons/goldens
need one binary push from a real checkout.
