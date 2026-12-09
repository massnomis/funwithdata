# Tel Aviv–Yafo real-estate deals

A heatmap and table of the sales recorded in Tel Aviv–Yafo, from the Israel Tax Authority's
open data. Filter by sale year, kind of property (homes only by default) and price.

## Where the data comes from

* **Deals:** the *nadlan* dataset on [odata.org.il](https://www.odata.org.il/dataset/nadlan),
  published by the Israel Tax Authority under Creative Commons Attribution. The app reads it
  through the portal's CKAN datastore API, filtered to `city_name` = `תל אביב -יפו`
  (the spelling the dataset uses). About 34,200 Tel Aviv records, sales from 1998 to
  September 2024.
* **Locations:** records name a street but no house number. Each of the 537 streets is placed
  at its centre once, using OpenStreetMap's Nominatim geocoder, and the results are committed
  to `data/street_coordinates.csv`. The app never geocodes; it reads that file. **486 streets
  are placed.** The other 51 are not found under their name or the spellings the script tries,
  and they hold about 8% of deals. Those deals are counted and listed as off the map.

The app does not use nadlan.gov.il's live deal feed. That feed needs a signed token and a
reCAPTCHA check on each request, so the old endpoint this project used no longer returns data.

## Run it

```bash
pip install -r requirements.txt
streamlit run app.py
```

The deals are fetched on first load and cached for a day.

## Rebuild the street table

Needed only when the dataset changes and new streets appear:

```bash
pip install -r requirements.txt
python scripts/geocode_streets.py
```

It looks up only the streets missing from the file, one per second, as Nominatim's usage policy
asks, and saves as it goes, so a stopped run resumes. Streets it cannot place stay in the file
with empty coordinates. A second pass tries other spellings of those (honorifics removed, and
"family given" order). If Nominatim keeps refusing, the run stops without marking streets as not
found.

## Tests

No network is needed; the datastore and the geocoder are faked.

```bash
pip install -r requirements-dev.txt
python -m pytest
```

## Known limits

* **The dataset ends in September 2024** in the copy the portal serves. The page says so.
* **Streets, not addresses.** Every deal sits at its street's centre, so a long street spreads
  its deals along its length.
* **Area and building year** are as recorded; some are missing or implausible in the source.
  `dealnature` is the field the dataset uses for area in m². The rooms field is empty in this
  dataset, so the app does not show rooms.
* The dataset holds a floor as a Hebrew word (for example *חמישית*, fifth); the app shows it as
  recorded.

## Layout

```
app.py                       the Streamlit page: filters, map, table, notes
deals.py                     the odata.org.il client (paging, errors) and deal cleaning
geo.py                       rate-limited Nominatim client and joining coordinates to deals
scripts/geocode_streets.py   one-time street placement into data/street_coordinates.csv
data/street_coordinates.csv  committed street coordinates
tests/                       checks on the client, the cleaning, the geocoding and the page
```
