# Israel real estate: deals by place and year

Every registered sale in the Tax Authority's deal records, grouped by CBS locality, district
and year. The app shows median prices per m² and per sale, trends, a searchable table, and the
full audit of the source.

Sources and checks are in the app's **Audit** and **About** tabs. The same report is in
`data/audit.md`.

## Source

- **Deal archive**: the over.org.il archive of the gov.il deal search (Tax Authority).
  Endpoint: `https://www.over.org.il/api/append/fd06f5ae-8a4f-4120-b275-8a514ad23499/download.csv`.
  This is a third-party copy of a public gov.il page. The source states no licence; check reuse
  before any public release.
- **Localities**: CBS localities table (data.gov.il, resource `d47a54ff-87f0-44b3-b33a-f284c0c38e5a`).
  Used for names, district, sub-district and map points (ITM converted to WGS84).

Each download is recorded with its byte size, SHA-256 and time in `.cache/manifest.json`, and
the build writes the input checksums to `data/build_manifest.json`.

## Run it

```bash
pip install -r requirements-build.txt
python -m pipeline.fetch            # download the archive and CBS file (about 10 min)
python -m pipeline.build            # rebuild data/ and the audit
python -m pytest -q
streamlit run app.py
```

`python -m pipeline.build` uses the cached files. Add `--fetch` to download them again.
The raw archive lives in `.cache/` and is never committed.

## What the price figures use

Each home sale is either **clean** or excluded by the first rule it fails. The rules run in
this order, so the counts add up to the home total:

| Rule | Why |
|---|---|
| Not a home | Only these deal types count as homes: apartments (`דירה בבית קומות`, `דירת גן`, `דירת גג`), residential (`ד. מגורים`, `מגורים`), houses (`בית בודד`, `קוטג'` in all three forms). Land, offices, shops, mixed use, whole buildings (`בניין`), holiday flats and others are counted in volume but not priced. |
| Partial share | Only `portion` = 1 (full ownership). A share of a unit is not a price per unit. |
| Deal date invalid | The sale cannot be placed in a year. |
| No settlement code | Blank codes (צהל) cannot be placed in a locality. |
| Area missing or implausible | `asset_area` must be 10–1,000 m². Zero, blank, `1` and similar placeholders are removed. |
| Amount implausible | Below ₪10,000 or missing. These are nominal transfers. |
| Price per m² implausible | Outside ₪1,000–200,000 per m². |

The limits are judgement calls. Changing them in `pipeline/clean.py` changes the counts, and the
audit reports them.

Price uses `deal_amount`. `declared_amount` differs in a minority of rows; it is reported, not used.

Prices are **nominal ₪** at the time of each deal. No inflation adjustment is applied.

## Locality figures

- A median is shown as reliable with at least 5 clean sales in the period.
- The map uses the latest full year (2025 at this build). The archive reaches into 2026, which
  is partial and is not used for medians.
- Settlement codes are joined to CBS by code, not name. The archive spells some names differently
  from CBS (61 codes). The app shows the CBS spelling.
- Code 3400 (חברון, Hebron) is in the archive but not in CBS, so it has no district or map point.

## What the audit found (this build)

- 3,217,592 rows read; the source's own count matches.
- 0 exact duplicate rows; 0 duplicate deals with a different scrape time.
- 0 unparseable dates or amounts.
- 1,117 settlement codes with deals (1,116 match CBS). 47,732 rows have a blank code.
- Of 2,776,084 home sales, 1,779,912 are clean. The largest exclusions are partial shares
  (717,275) and missing area (231,035).
- 368 of 1,484 CBS localities have no deal in the archive; 165 have no map point.
- `first_seen` begins on 2026-09-18 and is later than `scraped_at` for every row. The two
  timestamps do not describe the same event, so neither is used, and **no registration lag is
  reported**.
- 72 scrape days, from 2026-07-04 to 2026-09-19.

## Limits

- The archive is a third-party copy. It is only as complete as the gov.il search it mirrors.
- Land, commercial and mixed-use deals are not priced here.
- Price per m² relies on `asset_area`, which is zero or blank for 587,217 rows.
- Nominal prices across 28 years are not comparable without an index.
- This is an analysis of registered sale prices. It is not a valuation.

## Files

| Path | What |
|---|---|
| `pipeline/fetch.py` | Download the archive and CBS file; write checksums to the manifest |
| `pipeline/clean.py` | Parse, deduplicate, and apply the price rules row by row |
| `pipeline/localities.py` | CBS reference table and ITM → WGS84 |
| `pipeline/aggregate.py` | Medians, counts and reliability by locality, year, district and nation |
| `pipeline/audit.py` | Every integrity and coverage figure, as JSON and Markdown |
| `pipeline/build.py` | Runs the whole build and writes `data/` |
| `data/` | Committed outputs: `localities.csv`, `locality_year.csv`, `district_year.csv`, `national_year.csv`, `reasons.csv`, `audit.json`, `audit.md`, `build_manifest.json` |
| `app.py` | Streamlit app: Map, Trends, Localities, Audit, About |
| `tests/` | Parser, rule, aggregation and app tests |
