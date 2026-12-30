# Mapping Aliyah

> **Status: canonical** — mappingaliya.ziondata.link. See `REGISTRY.md`.

A map of every town, kibbutz, moshav and village in Israel and the Palestinian territories,
coloured by **when it was founded** — or by who lives there now. Measure groups cover
people (CBS Census 2022 depth, population to end-2025), aliyah & origin, voting
(Knesset results by locality 2003, 2009, 2013–2022), money & work (socioeconomic
cluster 2023, wages, arnona, municipal budgets), housing (Dira BeHanacha history,
XPLAN planning applications), education institutions, transport (rail/light-rail/bus
distances and counts), peripherality and environment (air-quality station list). Hover a place to see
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
| Founding year, kind of place, settlement movement, religion | CBS localities file 2023, via the data.gov.il datastore (`d47a54ff-…`) |
| Code labels (kind, movement, religion) | CBS dictionary API, `api.cbs.gov.il/Dictionary/geo/…` |
| Socioeconomic cluster, places in regional councils | CBS 2019 clusters by locality, data.gov.il (`7c860e04-…`) |
| Socioeconomic cluster, towns and cities | CBS clusters by local authority, as published by the welfare ministry on data.gov.il (`b6dcbb4c-…`), latest year (2019) |
| Who lives here: age, households, children, education, work, wages, tenure, cars, change since 2008 | CBS Population and Housing Census 2022, selected data by locality, via data.gov.il (`9a9e085f-…`); estimates for 2 April 2022, locality totals only |
| District, subdistrict, average elevation | Same CBS localities file as above, fetched as one bulk CSV from over.org.il's mirror of the data.gov.il dataset (elevation updated 2025) |
| Demographics depth, aliyah/origin, population 2017–2023 | CBS Census 2022 selected data + households resources and localities files 2017–2023, via data.gov.il (`data/extra/demographics.json`). Religion/religiosity/origin are official aggregates, town-card/compare only; the map is never coloured or ranked by group |
| Voting | Central Elections Committee final Knesset results by locality 2013–2022 (`data/extra/voting.json`) plus 2003/2009 aggregated from polling-station files by locality code (`data/extra/voting_early.json`), via data.gov.il. Local polling stations only; double-envelope votes cannot be assigned to towns. 2006 has no locality code in the official file and is not shown |
| Local elections 2024 cycle | Reshumot (*Yalkut ha-Pirsumim*) statutory final-result notices, extracted per authority (`data/extra/municipal.json`, `tools/build_municipal.py`; needs `pdftotext`). 219 authorities / 1,074 towns, authority-wide on town cards; no eligible voters in the gazette so no turnout; regional heads name-only; 38 authorities missing, blank is not zero. Card/compare only |
| New olim arrivals 2015–2025 | Ministry of Aliyah & Integration via data.gov.il (`data/extra/olim.json` + shipped match table `data/extra/olim_match_table.json`, `tools/build_olim.py`). Flow by absorption locality on arrival, aggregated at build, cells <5 suppressed, absence is not zero. Card/compare only; never coloured/ranked |
| Socioeconomic 2023, peripherality 2020, population 2023 final–2025 | CBS website tables (media release 418/2026, publication 1917, localities files) under the CBS Open Licence v2.1 (`data/extra/cbs_indices.json`). 2023 formula changed vs 2019 |
| Light-rail stations | Ministry of Transport `lrt_stat` via data.gov.il, CC BY (`data/extra/lightrail.json`). Existing + planned together; MOT status labels lag openings |
| Education institutions, Dira BeHanacha history, air-quality stations | Education / Housing / Environmental Protection ministries via data.gov.il default terms with attribution (`data/extra/education_dira_air.json`). Institutions include kindergartens/daycare; lotteries are historical (none open in file); air stations are a list only, no readings |
| Planning applications | Planning Administration XPLAN ArcGIS REST, CC BY (`data/extra/planning.json`; refresh must run from an Israeli IP). Plans filed online 2011+; a plan is not a building approval |
| Arnona + municipal money | Audited local-authority reports 2025 (Ministry of Interior via data.gov.il, CC BY) and Arnona Israel tariffs (CC BY 4.0) (`data/extra/economy.json`). Regional-council towns show council figures, labelled |
| Transport, environment, safety, named military areas | MOT GTFS bus counts, OpenStreetMap point layers (ODbL), MOT/CBS road accidents and Police investigation-file aggregates via data.gov.il (`data/extra/infra_env.json`). Distances are straight lines. Military layer is coarse named camps/bases only, heavily filtered, off by default |
| Outlines | OpenStreetMap: place areas, municipal boundaries, residential areas (© OpenStreetMap contributors, ODbL) |
| Palestinian towns, villages and refugee camps | OpenStreetMap place nodes inside the West Bank and Gaza Strip boundaries |
| Founding year where CBS has none, "founded by" | Wikidata `inception` (P571) and `founded by` (P112) |

Coverage in the current build: 1,708 places; 1,149 with a founding year (1,088 from CBS, 61 from
Wikidata). 1,455 have a real OSM outline; 253 are circles sized by population.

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
`data/extra/` (demographics, voting, voting_early, economy, infra_env, place_services,
cbs_indices, lightrail, education_dira_air, planning, municipal, olim — keyed by CBS
locality code, municipal by authority expanded via town_codes, joined at load) and
`data/catalogue.json`, all committed. Weekly-refreshed planning/education files may
be served from a runtime overlay at `~/run-data/mapping-aliyah/extra/` (env
`MAPPING_ALIYAH_RUNTIME_EXTRA_DIR`) when present, shape-valid and not older than
the shipped file; the shipped file is the fallback, and catalogue vintage/overdue
flags render from the loaded meta plus the refresh status file (an unchanged
week publishes nothing but still counts as a successful check). It needs only Streamlit,
pandas, pydeck and Altair. No visitor page load calls an outside API.

## Rebuild the data

```bash
pip install -r requirements-build.txt
python tools/build_data.py            # downloads what is missing into .cache/, then builds
python tools/build_data.py --offline  # rebuilds from .cache/ only
```

Then, to refresh populations to CBS 2024 and add each place's local authority (city, local council or
regional council) from over.org.il's open settlements list. The shipped headline population is already
CBS 2024; end-2025 is on the town card and as a colour measure, not the headline:

```bash
python tools/over_settlements.py
```

Theme files in `data/extra/` rebuild with their own builders (each caches downloads
in `tools/.cache/`, refuses collapsed output, and stamps source/licence/vintage into
the JSON meta): `build_demographics.py`, `build_voting.py`, `build_voting_early.py`,
`build_economy.py`, `build_infra_env.py`, `build_place_services.py`,
`build_cbs_indices.py`, `build_lightrail.py`, `build_education_dira_air.py`,
`build_planning.py` (XPLAN refresh must run from an Israeli IP — the service refuses
cloud IPs — so run it on the PC), `build_municipal.py` (Reshumot PDFs, `pdftotext`)
and `build_olim.py` (annual, after the new year resource lands).

Weekly refresh of planning + education/Dira/air runs on the PC via
`ops/refresh_mapping.sh` under `ops/systemd/ziondata-mapping-refresh.{service,timer}`
(Mon 05:47 Asia/Jerusalem): staging builds with fresh caches, delta/licence guards,
atomic publish to the runtime overlay, restart only if changed, health-gated
rollback, FAILED marker + `alerts.log` on failure. Install: copy the two unit
files to `~/.config/systemd/user/`, `systemctl --user daemon-reload`,
`systemctl --user enable --now ziondata-mapping-refresh.timer`.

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
