# iPhone apps for ziondata.link

Native SwiftUI apps (iOS 17+, MapKit, Swift Charts, no third-party packages). English and Hebrew,
right-to-left included. Build only: nothing here is signed, installed on a phone or sent to Apple.

| App | Bundle id | Reads |
|---|---|---|
| Sky over Israel | `link.ziondata.skyisrael` | planes.ziondata.link |
| Bus2 | `link.ziondata.bus2` | bus2.ziondata.link |
| Basket Map | `link.ziondata.basketmap` | supermarket2.ziondata.link |
| Sky Radar | `link.ziondata.skyradar` | `apps/flight_radar/api.py` (not published yet) |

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

The website is Streamlit and has no JSON API, so there is a small read-only one beside it.

```bash
cd apps/flight_radar
python3 api.py --port 8765
```

It listens on 127.0.0.1 only. For the simulator, add `-api http://127.0.0.1:8765` to the SkyRadar
scheme's launch arguments (debug builds only). On a phone the app needs the API published at
`https://flights.ziondata.link/api/`; until then it says so on every screen.

## What the live servers do not give today (23 Dec 2026)

- planes: `/api/fleets` is empty (register not loaded on the server).
- Basket Map: `/api/search` only answers words already searched on the website, `/api/deals` is
  empty and `/api/season` is still building (so no fruit and vegetables in the basket).
- Bus2: the position feed reports itself behind; the apps say so. `/api/area` can take over 10 s.

## Not built yet

Trip planner (Bus2), produce in the basket, widgets, notifications, iPad layouts, final app icons
(the current ones are placeholders). The barcode camera has only run its no-camera fallback, because
the simulator has no camera.

Screenshots from an iPhone 16 simulator are in `screenshots/`.
