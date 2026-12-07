# Tel Aviv real-estate heatmap

Shows the real-estate deals recorded for one Tel Aviv neighbourhood on a
heatmap, with a table of the deals and their prices.

* **Deals** come from the deal records behind nadlan.gov.il, the Israel Tax Authority's
  real-estate site.
* **Streets are placed on the map** with OpenStreetMap's Nominatim geocoder, one
  request per second as its usage policy asks. Each distinct street is looked up
  once and the result is cached for a day. Deals on streets that cannot be found
  are left off the map and counted in a note under the table.

## Neighbourhood ID

Type the neighbourhood ID in the sidebar (the default is an example ID from the
original script). Press **Fetch and map**. Results stay on screen while you move
the map, and the deals are cached for six hours.

## Known limits

* **The live endpoint was not verified.** While this was written, requests from the
  development sandbox to `www.nadlan.gov.il/Nadlan.REST/Main/GetAssestAndDeals`
  were redirected to a static page instead of returning data. The code is tested
  against fake responses only. Check the page with a real ID before relying on it.
* A redirect or other non-200 answer is reported as an error and is not retried.
  Server errors (HTTP 5xx) and network errors are retried up to three times.
* The geocoder is given `"<street>, Tel Aviv, Israel"`. This is right for a
  Tel Aviv neighbourhood only. Other cities need the `CITY` value in `app.py` changed.
* Heatmap weights are the deal price in millions of shekels.

## Run it

```bash
pip install -r requirements.txt
streamlit run app.py
```

Tests (no network; the API and the geocoder are faked):

```bash
pip install -r requirements-dev.txt
python -m pytest
```

## Layout

```
app.py            the Streamlit page: source, map, table
nadlan.py         the nadlan.gov.il client (retries, errors) and deal cleaning
geo.py            street geocoding (rate-limited) and joining coordinates to deals
tests/            checks on the client, the cleaning and the geocoding
```
