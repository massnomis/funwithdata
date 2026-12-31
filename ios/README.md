# iPhone apps for ziondata.link

Native SwiftUI apps (iOS 17+, MapKit, Swift Charts, no third-party packages). English and Hebrew,
right-to-left included. The code here does not sign, install on a phone or send anything to Apple.
Which builds are on the phone is recorded only in [`INSTALLS.md`](INSTALLS.md).

| App | Bundle id | Reads |
|---|---|---|
| Bus2 | `link.ziondata.bus2` | bus2.ziondata.link |
| Basket Map | `link.ziondata.basketmap` | supermarket2.ziondata.link |
| Sky Radar | `link.ziondata.skyradar` | planes.ziondata.link + flights.ziondata.link/api/ |
| Nadlan | `link.ziondata.nadlan` | bundled snapshot of `apps/nadlan2/data/*.json`; Hot tab fetches `nadlan2.ziondata.link/data/streets/<code>.json` lazily, disk-cached |

Four apps; a free personal team installs three at once. Which three go on the phone is
**pending Samuel** (held decision, see below). Bus2, Basket Map and Nadlan first with Sky
Radar rotating in is a proposal only, not a decision.

## Menus (one family pattern)

Tabs are each app's main jobs in plain words, and the last tab is
always **More** (עוד): Bus2 Live map / Plan trip / Stops / Lines /
More, Basket Map Home / Basket / Search / Deals / More, Nadlan Price
map / Rankings / Estimate / Hot streets / More, Sky Radar Live map / Ben Gurion /
Airlines / More. More is a list of named categories ("Food prices",
"Saved", "Data & method", …); every row carries a one-line plain
explanation, so nobody taps a row to learn what it does. Delays
(Bus2), Numbers (Sky Radar) and About the data (Nadlan) moved into
More as named rows; the old `-tab alerts|numbers|about` launch names
still open them. The shared pieces are `MenuCategory` / `MenuItem` /
`MenuSection` / `MenuRow` in ZiondataKit; each app declares its menu
as data (`Sources/Menu.swift`) and a `MenuTests` case pins the full
destination list, so a reshuffle cannot silently drop a screen.

## Templates (decision, 26 Dec 2026)

The secondary websites are the templates for the iPhone apps: **bus2** for
Bus2, **supermarket2** for Basket Map, and **nadlan2** for the Nadlan app
(built Dec 2026 as a first version with map, rankings, town detail and
estimate over a bundled snapshot of its static `data/*.json`, so it needs
no new backend and fetches nothing).
Feature, design and data parity is judged against those sites, not the
Streamlit primaries. Sky has no secondary site and needs none. The two sky apps merged into
one **Sky Radar** on 26 Dec 2026 (Samuel: the planes one was meh):
Sky tab (live map, Israeli-only and World toggles), Ben Gurion tab
(inbound now + on-time board), Airlines tab (Israeli airline flights
with route progress, Israeli aircraft, fleets) and Numbers tab
(landings, altitude, operators). It reads both thin JSON APIs —
planes.ziondata.link for the live picture and flights.ziondata.link
for airline progress and the richer board — and each tab still works
if one service is down. The retired Sky over Israel app and its
bundle id `link.ziondata.skyisrael` are gone; both websites stay.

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
ZiondataKit and on the Bus2 live map, Basket Map stores map and the Sky Radar
main map; MapKit cannot
reproduce the websites' custom dark basemap exactly.

`ZiondataKit/` is the shared package: API client that keeps the last good answer on disk and shows
"as of" its time, the dark theme, Hebrew/English text, the map, and empty and error states.

## Phone installs, renewal and saved items

- **Deleting an app erases its saved items.** Saved stops and lines, recent stops and lines,
  the Basket Map basket, the Nadlan watchlist and cached copies are kept on the phone and go
  with the app. Do not delete an app to renew or update it.
- **Renewal is install-over-top.** Install the new build from Xcode onto the phone with the
  same bundle id and the same signing team; the app is replaced and its saved items stay.
  A changed bundle id or team makes a different app, whose saved items start empty.
  Not yet checked on a phone (see `INSTALLS.md`).
- **There is no uninstall step** in this flow. Nothing here removes an app from the phone.
- Every install goes into [`INSTALLS.md`](INSTALLS.md): app, commit, version, date, expiry.

**Held for Samuel, pending (nothing chosen here):**

- Apple signing and the $99 programme fee.
- Which three apps go on the phone (the free personal team limit).
- Renewal reminder versus an unattended job.
- Release or Debug as the default build.
- Scope of "every button" (the UI audit).

## Run in Xcode

1. Open `ios/Ziondata.xcodeproj`.
2. Pick a scheme (`Bus2`, `BasketMap`, `SkyRadar`, `Nadlan`) and an iPhone simulator.
3. Run (⌘R). Test with ⌘U.

The shared schemes pass `-CFNetworkHTTP3Override 0`: on the iOS 18.4 simulator HTTP/3 requests to
these hosts hang. It applies only to runs from Xcode.

From a shell, if Xcode is not the selected developer directory:

```bash
cd ios
DEVELOPER_DIR=/Applications/Xcode.app/Contents/Developer xcodebuild -project Ziondata.xcodeproj -scheme Bus2 -destination 'platform=iOS Simulator,name=iPhone 16' test
```

The package has its own tests: run the same command in `ios/ZiondataKit` with `-scheme ZiondataKit`.

## Nadlan

The app bundles `meta.json`, `towns.json`, `series.json`, `national.json`,
`town_shapes.geojson` and `hoods.geojson`
from `apps/nadlan2/data/` in `Nadlan/Data/` and shows the snapshot's
`deals_through` date on every screen, labelled as a bundled snapshot, not
live data. Refresh it after rebuilding the site data:

```bash
sh ios/Nadlan/tools/copy-data.sh
```

Shading in every app is the canonical solid green→red ramp
(`HeatRamp` in ZiondataKit, fill alpha 1, no half-shading): cheaper /
falling / high-yield / more-stores / faster is green, dearer / rising /
low-yield / fewer-stores / slower is red, and solid grey `#8a8a8a`
means no data, said in words in every legend. Sky Radar has no
choropleth and is unchanged. The Nadlan map shades town outlines by
median ₪/m² (917 of 982 towns have an outline in the bundled join;
towns with no gate-passing figure are solid grey, and gate-passing
towns without an outline stay dots). Selecting a town at city zoom
shades its neighbourhoods by last-12-months median ₪/m²; a
neighbourhood under 5 sales is grey with no figure. The **Hot
streets** tab (flame, before More; `-tab hot`) ranks a town's dearest
streets — fetched lazily per town from
`nadlan2.ziondata.link/data/streets/<code>.json` via the kit
`APIClient` with its disk-cache fallback, honest empty state when the
file is not published yet — and its Sexy Neighbourhoods from the
bundled hoods (≥5 sales, dearest first), both zoomable heat maps with
the figure and sales count beside every colour. Street lines are the
file's fitted segments (through sale-parcel centres, not a surveyed
centreline), tappable via the kit's line hit test.
Only towns with at least 5 clean sales in the latest full year are ranked
or estimated from their own median. A change percentage is shown
only when both years behind it are reliable (five-year changes also need
the site's comparable flag: 20+ sales in both years, similar typical home
size); otherwise the town screen says why it is hidden. Under More → Analyse / Compare / Watch: a deal calculator (cap rate,
cashflow, cash-on-cash, IRR, break-evens, rent × rate sensitivity,
buy vs rent), aggregate comparables (town/room-size/neighbourhood
medians with n, user-set adjustments — no street-level sales are
bundled, so none are shown), yield (solid green high → red low,
ranked only through the 30-sale gate; neighbourhood yield states its
assumed flat size), momentum (1/3/5-year price and volume change,
gated, no forecast), a risk card (unknowns stay unknown: building
age/flood/arnona/CBS cluster/supply are absent-with-reason until a
lawful layer is bundled), scenario compare for 2–4 towns, and a
local-only watchlist. Calculator/comps/watchlist export CSV with
source, period and n columns. Not built yet: parcel lookup, a live
data refresh, and a final app icon.

## Sky Radar data

The merged app reads `https://planes.ziondata.link/api/` (live, fleets,
world) and `https://flights.ziondata.link/api/` (airline flights, board).
The flights website is Streamlit, so there is a small read-only API beside
it (`apps/flight_radar/api.py`). To run that one yourself:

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

Arabic (Bus2), Nadlan parcel lookup (see above), produce in the basket, widgets, notifications, iPad layouts, final app icons
(the current ones are placeholders). The barcode camera has only run its no-camera fallback, because
the simulator has no camera.

Screenshots from an iPhone 16 simulator are in `screenshots/`.

## Release gate (simulator first, phone last)

Before any install over the top on a phone (see "Phone installs, renewal and saved items"),
on the Mac simulator only:

1. Build and test all four schemes (`Bus2`, `BasketMap`, `Nadlan`,
   `SkyRadar`) plus the `ZiondataKit` package tests; record the exact
   pass counts, not just "green".
2. Tap through each app's tabs once (Maestro or by hand) at normal
   text size and once at the largest accessibility size; freshness /
   "as of" pills must wrap, never truncate.
3. Nadlan only: if `apps/nadlan2/data/` changed, run
   `sh ios/Nadlan/tools/copy-data.sh` and check the snapshot date the
   app shows matches `deals_through` in the bundled `meta.json`.
4. A free personal team installs three apps at once. Which three is
   pending Samuel (held decision above). When it is decided, say which
   three in `INSTALLS.md`, so a missing app is a choice, not a surprise.
5. Simulator green is not phone-verified. Say so until the apps have
   actually run on the phone; never report a release as done on
   simulator evidence alone.
