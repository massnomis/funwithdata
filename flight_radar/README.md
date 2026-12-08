# Live aircraft radar

A map of the aircraft flying near a point you choose, updated every few seconds,
with a short trail behind each one, the origin and destination where the feed
knows them, and a second map of military aircraft worldwide.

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

## Layout

```
adsb.py          the adsb.lol client, table tidying, and the shared route cache
app.py           the Streamlit page: sidebar, maps, tables, auto-refresh
tests/           checks on the parsing and the cache
```

## Notes

* The page refreshes only its own section (`st.fragment(run_every=...)`). The
  earlier version ran an endless loop inside the page script.
* Many visitors share one cached feed: nearby aircraft are fetched at most once
  every 10 seconds for each location, and military aircraft every 30 seconds. This
  keeps the app within adsb.lol's rate limits.
* Route lookups are cached for an hour per callsign, and a flight without a known
  route is not asked for again.
* Aircraft on the ground are drawn at altitude 0 and flagged `on_ground`.

## Ben Gurion schedule

`schedule.py` reads the Israel Airports Authority flight table on data.gov.il (resource
`e83f763b-b7d7-479e-b172-ae981ddc6de5`, licence "Other (Open)"). The Israeli flights tab shows the scheduled
and expected time of each matched flight, and the "Ben Gurion board" tab lists arrivals and departures
around now. A flight is matched by airline and flight number, to the scheduled leg nearest now within 12 hours.
