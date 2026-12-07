# Real-estate deals in Katzrin (open data)

Reads the real-estate transaction records for Katzrin from the
[data.gov.il](https://data.gov.il) open-data store, shows them as a table, and
offers the result as a CSV download (UTF-8 with a byte-order mark, so Hebrew opens
correctly in Excel).

## Before it works: the dataset ID

The page and the script both need the **resource ID** of the dataset on data.gov.il.
The ID in the first version of this script (`74498305-…`) is an example, and
data.gov.il answers it with HTTP 404 today. To find the right one:

1. Open the dataset on data.gov.il and pick the resource (the data file).
2. On the resource page, copy its resource ID from the API section.
3. Enter it in the sidebar, or set `DATA_GOV_RESOURCE_ID`.

## Run it

```bash
pip install -r requirements.txt
export DATA_GOV_RESOURCE_ID=<the resource id>   # optional, or type it in the sidebar
streamlit run app.py
```

From the command line, without the page:

```bash
python datagov.py --resource-id <the resource id> --query קצרין --out katzrin.csv
```

Tests (no network, the API is faked):

```bash
pip install -r requirements-dev.txt
python -m pytest
```

## Layout

```
datagov.py       the data.gov.il client (paging, errors) and the command-line tool
app.py           the Streamlit page: source, search, table, CSV download
tests/           checks on paging, limits and error reporting
```
