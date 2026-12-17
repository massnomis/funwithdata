# Mapping Aliyah

A map of every town, kibbutz, moshav and village in Israel and the Palestinian territories,
coloured by **when it was founded**, or by community or Arab share. Hover a place to see who founded it (its settlement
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
| Arab / Jewish-and-other / foreign residents, Arab share | CBS localities file 2023 (provisional counts), data.gov.il (`d47a54ff-…`, columns `ערבים`, `יהודים ואחרים`, `זרים`). Israeli open data licence |
| Community (Muslim Arab, Christian Arab, Druze, Jewish), median age, age bands, academic degree, worked last year, household size | CBS Census 2022 "selected data by locality", data.gov.il (`9a9e085f-…`). Locality rows only; `religion` is the locality's majority religion group. Israeli open data licence |
| Community: Bedouin | CBS religion code "Bedouin tribe" (28 places), plus Wikipedia's category *Bedouin localities in Israel* matched by Wikidata item (CC BY-SA 4.0) |
| Community: Circassian | Wikipedia, Kfar Kama and Rehaniya ("the only two Circassian towns in Israel"), CC BY-SA 4.0 |

Coverage in the current build: 1,708 places; 1,149 with a founding year (1,088 from CBS, 61 from
Wikidata). 1,454 have a real OSM outline; 254 are circles sized by population.

**Community and demographic fields** (added by `tools/add_demographics.py`). Each place with a
community also carries `community_basis` (why) and `community_url` (the source page), and the
file's top-level `"sources"` lists every source with its licence. Coverage in the current file:

| Field | Places |
|---|---|
| `community` | 1,248 of 1,708 (Jewish 1,087, Muslim Arab 89, Bedouin 43, Druze 16, Christian Arab 6, other or mixed 5, Circassian 2) |
| `arab_pop`, `jewish_other_pop`, `foreign_pop`, `arab_share` | 1,221 |
| Census 2022 age, education, work (`median_age`, `age_under_20_pct`, `age_65_plus_pct`, `academic_degree_pct`, `worked_last_year_pct`, `household_size`) | about 1,180 |

**What open data does not hold, so the map does not show it:**

- **Hamulas (Arab families and clans).** No open per-locality dataset exists. Wikidata has no
  hamula claims on localities, and its ethnic group property (P172) is set on only 3 of the
  1,532 places that have a Wikidata item, all Jewish cities. Wikipedia mentions clans in prose
  only, with no structured, citable list. Nothing was invented; a hamula field needs a
  researcher-supplied, cited dataset.
- **Ethnic shares inside a town.** CBS publishes Arab versus Jewish-and-other counts per
  locality, not Muslim, Christian and Druze shares. The census religion group is the locality's
  *majority*, so Nazareth is "Muslim Arab" although about a third of residents are Christian,
  and a mixed city such as Haifa is "Jewish" with an Arab share of 14%.
- **Fellahin, urban Arab and similar labels** have no open per-locality source.
- **Palestinian towns** (the 444 OpenStreetMap places) have no community, share or age figures:
  CBS covers Israeli localities only, and the Palestinian Central Bureau of Statistics does not
  publish a machine-readable per-locality file with these fields.
- The Arab counts are CBS's 2023 *provisional* figures; the Census 2022 figures are rounded.
- Wikipedia's Bedouin category is editor-maintained and adds 15 places beyond CBS's Bedouin tribes.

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

Then add the community and demographic fields (CBS localities, Census 2022, Wikipedia; needs only
`requests`; caches in `.cache/`; safe to run again):

```bash
python tools/add_demographics.py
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
demographics.py      community labels, Arab shares and census figures (pure functions)
tools/build_data.py  downloads the sources and writes data/localities.geojson.gz
tools/add_demographics.py  adds the community and demographic fields to that file
```
