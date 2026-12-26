# iPhone apps for ziondata.link

Native SwiftUI apps (iOS 17+, MapKit, Swift Charts, no third-party packages). English and Hebrew,
right-to-left included. Build only: nothing here is signed, installed on a phone or sent to Apple.

| App | Bundle id | Reads |
|---|---|---|
| Sky over Israel | `link.ziondata.skyisrael` | planes.ziondata.link |
| Bus2 | `link.ziondata.bus2` | bus2.ziondata.link |
| Basket Map | `link.ziondata.basketmap` | supermarket2.ziondata.link |
| Sky Radar | `link.ziondata.skyradar` | `apps/flight_radar/api.py`, at flights.ziondata.link/api/ |

## Templates (decision, 26 Dec 2026)

The secondary websites are the templates for the iPhone apps: **bus2** for
Bus2, **supermarket2** for Basket Map, and **nadlan2** for a Nadlan app
(not built yet — it is the next app; its static `data/*.json` needs no new
backend for a first version with map, rankings, town detail and estimate).
Feature, design and data parity is judged against those sites, not the
Streamlit primaries. Sky has no secondary site and needs none: planes and
flights already pair each app with a thin JSON API beside the primary site.

Parity state after the Dec 2026 alignment: Bus2 has a stop-to-stop trip planner (no GPS/map pick or walk times yet),
web colour semantics with legend, a share-out line link and cool map mode;
still missing Arabic and in-app deep-link receiving (universal links need
signing). Basket Map has staples index, chains, pipeline, season, exotic, wholesale, meat,
price-history and who-sells-what screens (read-only subsets of the web pages, under
More) and the basket split in the default flow. Produce and who-sells-what answers
carry no collection date from the server, so those screens say so; wholesale shows
its survey date and meat its prices-as-of date. Cool map
mode (pitched 3D at city zoom, realistic elevation, 2D toggle, remembered,
flat at country zoom; the dark basemap is always on) is shared in
ZiondataKit and on the Bus2 live map, Basket Map stores map and both Sky
main maps; MapKit cannot
reproduce the websites' custom dark basemap exactly.

`ZiondataKit/` is the shared package: API client that keeps the last good answer on disk and shows
"as of" its time, the dark theme, Hebrew/English text, the map, and empty and error states.

## Run in Xcode

1. Open `ios/Ziondata.xcodeproj`.
2. Pick a scheme (`SkyIsrael`, `Bus2`, `BasketMap`, `SkyRadar`) and an iPhone simulator.
3. Run (⌘R). Test with ⌘U.

The shared schemes pass `-CFNetworkHTTP3Override 0`: on the iOS 18.4 simulator HTTP/3 requests to
these hosts hang. It applies only to runs from Xcode.

From a shell, if Xcode is not the selected developer directory:

```bash
cd ios
DEVELOPER_DIR=/Applications/Xcode.app/Contents/Developer xcodebuild -project Ziondata.xcodeproj -scheme Bus2 -destination 'platform=iOS Simulator,name=iPhone 16' test
```

The package has its own tests: run the same command in `ios/ZiondataKit` with `-scheme ZiondataKit`.

## Sky Radar

The website is Streamlit and has no JSON API, so there is a small read-only one beside it, published at
`https://flights.ziondata.link/api/`. To run it yourself:

```bash
cd apps/flight_radar
python3 api.py --port 8765
```

It listens on 127.0.0.1 only. For the simulator, add `-api http://127.0.0.1:8765` to the SkyRadar
scheme's launch arguments (debug builds only).

## What the live servers do not give today (23 Dec 2026)

- planes: `/api/fleets` is empty (register not loaded on the server).
- Basket Map: `/api/search` only answers words already searched on the website, `/api/deals` is
  empty and `/api/season` is still building (so no fruit and vegetables in the basket).
- Bus2: the position feed reports itself behind; the apps say so. `/api/area` can take over 10 s.

## Not built yet

Nadlan app, Arabic (Bus2), produce in the basket, widgets, notifications, iPad layouts, final app icons
(the current ones are placeholders). The barcode camera has only run its no-camera fallback, because
the simulator has no camera.

Screenshots from an iPhone 16 simulator are in `screenshots/`.
