# Sky over Israel

Live aircraft over Israel: the Israeli fleet, who owns and operates it, and what's
inbound to Ben Gurion. Served at **https://planes.ziondata.link** on port 8750.

## What's on the page

- **Worldwide layer**: every aircraft the OpenSky Network sees (about 11,000), as dots,
  with Israeli carriers in gold; a snapshot at most every 15 minutes, OpenSky's free
  limit. `world_feed.py` (a copy of `flight_radar/world_feed.py`) fetches it on demand,
  shared with the flights app through `~/funwithdata-data/world_aircraft.json`.
  Served at `/api/world`; toggle it on the map.
- **Airspace map**: every aircraft in a 250 nm radius, with Israeli planes in white,
  El Al in blue, foreign carriers in grey, and emergency squawks pulsing red. The dashed
  ring is the feed's edge.
- **Our fleet overhead**: Israeli aircraft (4X- tail, Israeli ICAO block 738000-73FFFF, or an Israeli airline callsign: ELY, AIZ, ISR, ERO, HFA; not SDR, which is City Airline of Sweden), with type, owner
  where the registry has one, altitude, speed and phase.
- **Ownership**: El Al, other Israeli, and foreign, plus operators by callsign.
- **Altitude** bands and **inbound to Ben Gurion** with ETAs.
- **Watch**: Israeli aircraft entering and leaving the area, and emergency squawks.
- **Low descents at TLV**: approximate, see below.
- **On time**: scheduled and expected times for Israeli flights in the air, from the Israel Airports Authority table (`timetable.py`).

## How it works

- `feeds.py`: fetches positions from the community ADS-B feed (adsb.lol), normalises them
  and derives operator, phase, distance and ETA.
- `server.py`: stdlib-only HTTP server. Polls the upstream at most every 8 s no matter how
  many browsers are open. If the upstream fails, the last good snapshot is served and marked
  stale.
- `server.py --port N` (or `PLANES_PORT`) picks another port, default 8750. `PLANES_HOST` sets the address it binds (default 127.0.0.1; the Dockerfile uses 0.0.0.0). Routes for hover text come from adsbdb, looked up in the background and cached.
- `store.py`: SQLite log of low descents near Ben Gurion, kept per Israel day.
- `timetable.py`: the Airports Authority flight table (data.gov.il), matching and board. Refreshed every 5 minutes.
- `web/index.html`: the dashboard (Leaflet, Chart.js). Polls `/api/live` every 10 s.
- `tools/fetch_aircraft_db.py`: builds `data/israeli_registry.json` from the public ADS-B
  Exchange aircraft database (503 Israeli registrations, with owner where listed).

## Honest limits

- **On-time status** comes from the Airports Authority flight table on data.gov.il. It is matched by airline and
  flight number to the scheduled leg nearest now, within 12 hours. A reused flight number can match the wrong leg.
  Callsigns with no known airline code are not matched.
- **Ownership**: El Al, other Israeli, and foreign, plus operators by callsign.
- **Altitude** bands and **inbound to Ben Gurion** with ETAs.
- **Watch**: Israeli aircraft entering and leaving the area, and emergency squawks.
- **Low descents at TLV**: approximate, see below.
- **On time**: scheduled and expected times for Israeli flights in the air, from the Israel Airports Authority table (`timetable.py`).

## How it works

- `feeds.py`: fetches positions from the community ADS-B feed (adsb.lol), normalises them
  and derives operator, phase, distance and ETA.
- `server.py`: stdlib-only HTTP server. Polls the upstream at most every 8 s no matter how
  many browsers are open. If the upstream fails, the last good snapshot is served and marked
  stale.
- `store.py`: SQLite log of low descents near Ben Gurion, kept per Israel day.
- `timetable.py`: the Airports Authority flight table (data.gov.il), matching and board. Refreshed every 5 minutes.
- `web/index.html`: the dashboard (Leaflet, Chart.js). Polls `/api/live` every 10 s.
- `tools/fetch_aircraft_db.py`: builds `data/israeli_registry.json` from the public ADS-B
  Exchange aircraft database (503 Israeli registrations, with owner where listed).

## Honest limits

- **On-time status** needs scheduled and estimated times. ADS-B only knows where planes are,
  and the Israel Airports Authority board is loaded by a script behind reCAPTCHA, so it isn't
  scraped. To turn this on, add a flight-schedule API key (AeroDataBox or AviationStack, for
  example) and the provider adapter in `feeds.schedule_status()` needs to be written. Until
  then the page says "Not connected".
- **Ownership** is thin in public data: only about 1 of 503 Israeli registrations lists an
  owner. Operators are mostly inferred from callsigns: `ELY` El Al, `HFA` Air Haifa,
  `AIZ` Arkia. Other callsigns are shown raw, not guessed.
- **Low descents at TLV** are positions below 1,500 ft within 6 nm of the airport, not
  official landings.
- Military flights are not filtered out.

## Run

```bash
python3.11 tools/fetch_aircraft_db.py   # once, and now and then (about 15 MB)
python3.11 server.py                    # then open http://127.0.0.1:8750
```

Service: LaunchAgent `com.funwithdata.planes`. Restart with
`launchctl kickstart -k gui/$(id -u)/com.funwithdata.planes`. Log:
`~/Library/Logs/funwithdata-planes.log`. Its tunnel route is in
`~/.cloudflared-funwithdata/config.yml` (backup `config.yml.bak-20261207-planes`).

Data files live in `data/` and are not committed.
