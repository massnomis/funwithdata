# Mapping Aliyah

A map of every town, kibbutz, moshav and village in Israel and the Palestinian territories,
coloured by **when it was founded** — or by who lives there now. Measure groups cover
people (CBS Census 2022 depth, population growth 2017–2023), aliyah & origin, voting
(Knesset results by locality 2013–2022), money & work (wages, arnona, municipal budgets),
housing, transport (rail/bus distances and counts) and environment. Hover a place to see
who founded it, its population, socioeconomic cluster, district and elevation. Pick a
place for its grouped card beside Israel as a whole, compare up to four places, see
rankings for the current measure, and toggle point layers (rail stations, airports,
ports, parks, named military areas). A data catalogue lists every dataset considered —
live, catalogue-only, or blocked, and why. Filter by founding years, kind of place and area.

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
| Who lives here: age, households, children, education, work, wages, tenure, cars, change since 2008 | CBS Population and Housing Census 2022, selected data by locality, via data.gov.il (`9a9e085f-…`); estimates for 2 April 2022, locality totals only |
| District, subdistrict, average elevation | Same CBS localities file as above, fetched as one bulk CSV from over.org.il's mirror of the data.gov.il dataset (elevation updated 2025) |
| Demographics depth, aliyah/origin, population 2017–2023 | CBS Census 2022 selected data + households resources and localities files 2017–2023, via data.gov.il (`data/extra/demographics.json`). Religion/religiosity/origin are official aggregates, town-card/compare only; the map is never coloured or ranked by group |
| Voting | Central Elections Committee final Knesset results by locality 2013–2022, via data.gov.il (`data/extra/voting.json`). Local polling stations only; double-envelope votes cannot be assigned to towns |
| Arnona + municipal money | Audited local-authority reports 2025 (Ministry of Interior via data.gov.il, CC BY) and Arnona Israel tariffs (CC BY 4.0) (`data/extra/economy.json`). Regional-council towns show council figures, labelled |
| Transport, environment, safety, named military areas | MOT GTFS bus counts, OpenStreetMap point layers (ODbL), MOT/CBS road accidents and Police investigation-file aggregates via data.gov.il (`data/extra/infra_env.json`). Distances are straight lines. Military layer is coarse named camps/bases only, heavily filtered, off by default |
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

The app reads `data/localities.geojson.gz`, `data/cbs_town_info.json`, the theme files in
`data/extra/` (demographics, voting, economy, infra_env, place_services — keyed by CBS locality code,
joined at load) and `data/catalogue.json`, all committed. It needs only Streamlit,
pandas, pydeck and Altair. No visitor page load calls an outside API.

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

To refresh just the rich CBS town facts (census + localities-file extras):

```bash
python tools/build_town_info.py            # downloads into .cache/, then builds
python tools/build_town_info.py --offline  # rebuilds from .cache/ only
```

It refuses to write if a source collapses (shape guard), so a broken download
never replaces good data with blanks.

The theme files rebuild the same way, each with its own shape guards:

```bash
python tools/build_demographics.py   # CBS census depth + population series
python tools/build_voting.py         # CEC Knesset results by locality
python tools/build_economy.py        # arnona, municipal finances, national context
python tools/fetch_infra_sources.py  # cache OSM/GTFS/accidents/crime pulls
python tools/build_infra_env.py      # transport/environment/safety/military layers
python tools/build_place_services.py # public housing, mapped health/universities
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
