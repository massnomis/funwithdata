# Live aircraft radar

> **Status: canonical** — Sky Radar, flights.ziondata.link (separate project from Sky over Israel). See `REGISTRY.md`.

A map of the aircraft flying near a point you choose, updated as often as the
feed's quota allows, with a short trail behind each one, the origin and destination
where the feed knows them, and a second map of military aircraft worldwide.

Data: the [adsb.lol](https://adsb.lol) feed (ADS-B positions, plus route lookups).
Positions are as fresh as the feed; expect a few seconds of delay.

## Run it

```bash
pip install -r requirements.txt
streamlit run app.py
```

Tests (parsing and caching, no network):

```bash
pip install -r requirements-dev.txt
python -m pytest
```

## JSON API for the iPhone app

`api.py` is a small read-only JSON API beside the Streamlit page. It uses the same
feed, route cache, world snapshot and airport board as the page (nothing extra is
written), and serves only these fixed, bounded routes:

| Route | What it returns |
|---|---|
| `/api/live` | aircraft around Israel (fixed centre and 250 NM radius) plus Israeli airlines anywhere |
| `/api/world` | the shared OpenSky snapshot, refreshed at most every 15 minutes |
| `/api/board` | Ben Gurion arrivals and departures, cached for 5 minutes |
| `/api/health` | `{"ok": true}` |

```bash
python api.py --host 127.0.0.1 --port 8765
```

GET and HEAD only; other methods are rejected, and errors return a generic JSON
message without exception details. On the PC it runs as the
`ziondata-flights-api` service on port 8765, with `flights.ziondata.link/api/` routed
to it through the tunnel; see `ops/README.md` and `ops/cloudflared/README.md`.

## Layout

```
adsb.py          the adsb.lol client, table tidying, and the shared route cache
api.py           the read-only JSON API for the iPhone app
app.py           the Streamlit page: sidebar, maps, tables, auto-refresh
tests/           checks on the parsing and the cache
```

## Notes

* The page refreshes only its own section (`st.fragment(run_every=...)`). The
  earlier version ran an endless loop inside the page script.
* adsb.lol meters its calls: 500 a day per IP without a key, and the answer's
  `x-ratelimit-*` headers say how much is left. `adsb.py` paces calls so the budget
  stretches to the next reset, and serves the last reading in between. The pacing
  state lives in `~/funwithdata-data/adsb_quota.json` (`ADSB_QUOTA_FILE` to move it)
  so every app on the machine can share one budget. Set `ADSB_API_KEY` for more:
  1,000 a day on the free adhoc key, 7,200 a day if you feed the network. With a
  feeder key live data refreshes about every 12 seconds; without one it is a couple
  of minutes.
* One point query answers at most 250 NM, so a wider radius is covered by a lattice
  of 250 NM cells (`adsb.cover_cells`), refreshed one cell at a time, nearest first.
  Anything not live yet, and the rest of the world, comes from the shared OpenSky
  snapshot (every 15 minutes).
* Route lookups are cached for an hour per callsign, and a flight without a known
  route is not asked for again.
* Aircraft on the ground are drawn at altitude 0 and flagged `on_ground`.

## Ben Gurion schedule

`schedule.py` reads the Israel Airports Authority flight table on data.gov.il (resource
`e83f763b-b7d7-479e-b172-ae981ddc6de5`, licence "Other (Open)"). The Israeli flights tab shows the scheduled
and expected time of each matched flight, and the "Ben Gurion" tab lists arrivals and departures
around now. A flight is matched by airline and flight number, to the scheduled leg nearest now within 12 hours.

## Attribution and terms

Live positions are shown with credit to [adsb.lol](https://adsb.lol) and its volunteer
receivers; the worldwide snapshot with credit to the OpenSky Network; routes with credit
to adsbdb. The Israel Airports Authority table is published on data.gov.il under licence
"Other (Open)" (above). No licence is claimed here for the other feeds: reusing their
data is under each source's own terms, so check with the source before reusing it.
