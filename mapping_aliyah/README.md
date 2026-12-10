# Mapping Aliyah

A map of every town, kibbutz, moshav and village in Israel and the Palestinian territories,
coloured by **when it was founded**. Hover a place to see who founded it (its settlement
movement, and the founder where Wikidata has one), its population and its socioeconomic
cluster (CBS "wealth" ranking, 1 to 10). Filter by founding years, kind of place and area.

Live at **mappingaliya.ziondata.link** (port 8740 on the Mac; see `HANDOFF.md`).

This is not the aircraft radar: that is `flight_radar/`, a separate project.

## Founding eras

| Era | Years |
|---|---|
| Old Yishuv | before 1882 |
| First Aliyah | 1882–1903 |
| Second Aliyah and WWI | 1904–1918 |
| Third Aliyah | 1919–1923 |
| Fourth Aliyah | 1924–1928 |
| Fifth Aliyah | 1929–1939 |
| WWII and Aliyah Bet | 1940–1947 |
| Statehood and mass immigration | 1948–1951 |
| | 1952–1966 |
| | 1967 onward |

One blue ramp, darkest for the oldest; grey means no year is recorded.

## Where the data comes from

| Field | Source |
|---|---|
| Founding year, kind of place, settlement movement, religion, population | CBS localities file 2023, via the data.gov.il datastore (`d47a54ff-…`) |
| Code labels (kind, movement, religion) | CBS dictionary API, `api.cbs.gov.il/Dictionary/geo/…` |
| Socioeconomic cluster, places in regional councils | CBS 2019 clusters by locality, data.gov.il (`7c860e04-…`) |
| Socioeconomic cluster, towns and cities | CBS clusters by local authority, as published by the welfare ministry on data.gov.il (`b6dcbb4c-…`), latest year (2019) |
| Outlines | OpenStreetMap: place areas, municipal boundaries, residential areas (© OpenStreetMap contributors, ODbL) |
| Palestinian towns, villages and refugee camps | OpenStreetMap place nodes inside the West Bank and Gaza Strip boundaries |
| Founding year where CBS has none, "founded by" | Wikidata `inception` (P571) and `founded by` (P112) |

Coverage in the current build: 1,708 places; 1,149 with a founding year (1,088 from CBS, 61 from
Wikidata). 1,454 have a real OSM outline; 254 are circles sized by population.

**Limits, stated in the app too:**

- CBS gives a founding year, not a date, and only for Jewish localities and some others. Most
  Arab, Druze and Palestinian towns have no year: many are centuries old. Wikidata fills a few,
  sometimes with ancient dates (Jerusalem: 4000 BCE).
- The settlement movement is the one CBS lists the place under today; usually, not always,
  the founding one.
- There is no open per-locality dataset for **main industry**, so the map does not show it.
- The socioeconomic cluster exists only for Israeli localities.

## Run it

```bash
pip install -r requirements.txt
streamlit run app.py
```

The app reads `data/localities.geojson.gz`, which is committed. It needs only Streamlit,
pandas, pydeck and Altair.

## Rebuild the data

```bash
pip install -r requirements-build.txt
python tools/build_data.py            # downloads what is missing into .cache/, then builds
python tools/build_data.py --offline  # rebuilds from .cache/ only
```

Then, to refresh populations to CBS 2024 and add each place's local authority (city, local council or
regional council) from over.org.il's open settlements list:

```bash
python tools/over_settlements.py
```

Public Overpass (OpenStreetMap) mirrors are often busy; the script retries across three of them.
Wikidata is asked politely and backs off when it says so. Delete a file in `.cache/` to fetch it
again.

## Tests

```bash
pip install -r requirements-dev.txt
pytest
```

## Files

```
app.py               Streamlit page: filters, map, foundings-per-year chart, table
mapdata.py           loads the GeoJSON, filters it, builds hover cards
build.py             turns the downloads into localities with outlines (pure functions)
eras.py              founding eras and their colours
codes.py             CBS code labels
tools/build_data.py  downloads the sources and writes data/localities.geojson.gz
```
