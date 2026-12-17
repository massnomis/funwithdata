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
| Main and second industry section (2008 census; letter plus CBS Hebrew name) | CBS "localities layer 2008, employment branches" (`Setl2008_Industries.zip`), via over.org.il table `append_cbs_pub_file_61a694e3_ecc7e542`, dataset `ecc7e542-eb7f-408d-a590-0aa3fb5442d2`. over.org.il shows no licence of its own; it is a CBS publication. **Legend:** `Setl2008_Industries_attribute_table.xls` (sheet `Industries_Layer`), the attribute table inside CBS's original `Setl2008_Industries.zip` (https://www.cbs.gov.il/he/publications/DocLib/2022/קטלוג/1. יישובים וחלוקות גאוגרפיות/Setl2008_Industries.zip), which the over.org.il copy lacked; also listed in the GeoJSON `sources` as `cbs_industry_legend_2008` |
| Jewish origin, born abroad and aliya period (2008 census; **Jews only**) | CBS "localities layer 2008, origin" (`Setl2008_Origin.zip`), via over.org.il table `append_cbs_pub_file_09224da6_b27e9501`, dataset `b27e9501-c6e1-4372-a2da-31e9fac4b041` (1,196 rows, fetched from `/api/append/{dataset_id}/rows`). No licence shown by over.org.il; a CBS publication. **Legend:** attribute table, sheet `Origin_Layer`, inside CBS's original zip (https://www.cbs.gov.il/he/publications/DocLib/2022/קטלוג/1. יישובים וחלוקות גאוגרפיות/Setl2008_Origin.zip); GeoJSON `sources` keys `over_origin_2008` and `cbs_origin_legend_2008` |
| Founding period | Atlas of Israel layer 238012 "development of localities" (atlas.gov.il), via over.org.il table `idx.govmap_238012_d1f5203b_2277cdde`. No licence shown by over.org.il |
| Mosques per place | Ministry of Interior "list of mosques" (data.gov.il, `interior_affairs/misgadim`), via over.org.il table `append_misgadim_1bc603ff`, dataset `1bc603ff-…`. No licence shown by over.org.il |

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

**over.org.il fields** (added by `tools/add_over_data.py`; each has its own `*_source` field, and the
three sources are listed with URL, publisher and licence note in the file's top-level `"sources"`):

| Field | Meaning | Places |
|---|---|---|
| `industry_main_code`, `industry_main_pct`, `industry_second_code`, `industry_second_pct`, `industry_main`, `industry_main_en`, `industry_second`, `industry_source` | The CBS 2008 section letter (A to O) employing the largest, and the second largest, share of employed persons in the **2008 census**, with CBS's official Hebrew description (and a concise English one for the main section). X (unknown) and blanks are ignored; a tie goes to the earlier letter. The legend is CBS's own 2008 grouping (not ISIC rev.4), taken from the attribute table in `Setl2008_Industries.zip`; for example Umm al-Fahm D (construction, 32%), Eilat F (accommodation and food, 26%), Bnei Brak K (education, 35%), Tel Aviv-Yafo I (real estate and business services, 23%) | 984 |
| `founding_period`, `founding_period_source` | The Atlas's period band for the place: `עד 1919`, `1920 - 1947`, `1948 - 1967`, `1968 - 1989`, `1990 - 2005`, `2006 - 2022`. Matched on the CBS locality code (`value3`). `founded` and `founded_text` are never changed. `אין מידע` ("no information") is left blank | 1,218 |
| `jew_origin_israel_pct`, `jew_origin_asia_pct`, `jew_origin_africa_pct`, `jew_origin_europe_pct`, `jew_origin_america_pct`, `jewish_origin_main`, `jewish_origin_main_pct`, `jew_born_israel_pct`, `jew_born_abroad_pct`, `jew_aliya_to1960_pct`, `jew_aliya_1961_1989_pct`, `jew_aliya_1990_2001_pct`, `jew_aliya_2002plus_pct`, `origin_source` | CBS **2008 census, per cent of the place's Jews only**. Origin = continent of origin (CBS `israel_pcnt`, `asia_pcnt`, `africa_pcnt`, `europe_pcnt`, `america_pcnt` = Israel, Asia, Africa, Europe, America and Oceania), **not birthplace**: "Israel" means origin Israel. `jew_born_israel_pct`/`jew_born_abroad_pct` are Jews born in Israel / abroad. The four `jew_aliya_*` fields are the arrival period of those born abroad (they sum to about 100 within a place, not to the born-abroad share). `jewish_origin_main` is the largest of the five origin shares (ties to the earlier of Israel, Asia, Africa, Europe, America & Oceania). Blank source cells stay absent. Asia and Africa against Europe and America is only a rough Mizrahi/Ashkenazi proxy; the census asked no ethnicity question. Arab towns mostly have none | 1,050 |
| `mosques`, `mosques_source` | Number of distinct mosques listed for the place; only set when above 0 | 79 |

The Atlas table carries two copies of the band: `estab_fixed` ("1948 - 1967", reading order) and
`estab_period` ("1967 - 1948", the same range with the years swapped, a right-to-left display artefact). Only
`estab_fixed` is used. Industry rows are 1,196 in over.org.il but 96 are exact duplicates; 1,100 codes remain.
Mosques are matched on the exact Hebrew name, plus 32 hand-checked spelling aliases (`MOSQUE_ALIASES` in
`overdata.py`); names two places share (Taibe, Arabe) and names that match no Israeli locality are skipped,
and the run prints those names. over.org.il's SQL endpoints need a login, so the public GET table endpoints
are used and cached in `.cache/` (limits are 30 to 120 requests a minute per IP).

**What open data does not hold, so the map does not show it:**

- **Hamulas (Arab families and clans).** No open per-locality dataset exists. Wikidata has no
  hamula claims on localities, and its ethnic group property (P172) is set on only 3 of the
  1,532 places that have a Wikidata item, all Jewish cities. Wikipedia mentions clans in prose
  only, with no structured, citable list. Nothing was invented; a hamula field needs a
  researcher-supplied, cited dataset.
- **over.org.il has no hamula data either.** All 3,655 of its tables were checked: none has a
  hamula, clan, tribe or sub-tribe (חמולה, שבט) in its title or columns.
- **Surnames and hamulas, per locality.** No open per-locality surname or hamula dataset exists
  anywhere we searched (data.gov.il, over.org.il, CBS, Wikidata). The closest open proxy is the
  CBS 2008 Jewish origin layer above: **Jews only** and **2008**, with continent-of-origin groups,
  not ethnicity. Most Arab towns have no figure, and nothing is shown for their families.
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
- **Main industry is 2008 census data**, not current, and only for the localities CBS covered then;
  the hover card and table label it as such. Colour mode "Main industry (2008)" gives each of the 15 sections a fixed colour.
- **Founding period is a band**, not a year, and is the Atlas's classification. **Mosque counts**
  come from an incomplete ministry list and are unset (not zero) when a place is not listed or its
  name could not be matched.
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

Then add main industry and Jewish origin (2008 census), founding period and mosque counts from four public over.org.il
tables (needs only `requests`; caches in `.cache/`; run it after `add_demographics.py`):

```bash
python tools/add_over_data.py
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
overdata.py          industry, Jewish origin, founding period and mosque fields from over.org.il (pure functions)
tools/add_over_data.py  fetches those tables and adds the fields to that file
```
