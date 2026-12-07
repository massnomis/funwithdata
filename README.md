# funwithdata

Small data projects, one folder each, all served from **ziondata.link**. Each
project is a self-contained Streamlit app with its own requirements, tests and
Dockerfile. They share only the lint settings in `ruff.toml`.

| Project | Folder | What it does | Live at | Data source |
|---|---|---|---|---|
| Stride Explorer | [`buses/`](buses/README.md) | Where Israel's buses are right now, every line's route and stops, and the busiest corridors | buses.ziondata.link | Open Bus Stride API (Hasadna), Ministry of Transport GTFS |
| Supermarket Explorer | [`supermarkets/`](supermarkets/README.md) | Grocery prices, stores and promotions from every Israeli chain | supermarkets.ziondata.link | Open Israeli Supermarkets API |
| Live aircraft radar | [`flight_radar/`](flight_radar/README.md) | Aircraft near any point, with trails, routes, and military aircraft worldwide | flights.ziondata.link | adsb.lol |
| Car TCO | [`car_tco/`](car_tco/README.md) | Five-year cost of a petrol car against an electric one (Hebrew UI) | cars.ziondata.link | Assumptions entered by the user, petrol price history |
| Katzrin real estate | [`katzrin_real_estate/`](katzrin_real_estate/README.md) | Real-estate transactions for Katzrin, as a table and CSV | katzrin.ziondata.link | data.gov.il open data (needs a dataset ID) |

The front page at **ziondata.link** lives in [`hub/`](hub/index.html).

## Repository layout

```
buses/                  Stride Explorer (Streamlit app)
supermarkets/           Supermarket Explorer (Streamlit app)
flight_radar/           live aircraft radar (Streamlit app)
car_tco/                petrol vs electric TCO (Streamlit app)
katzrin_real_estate/    data.gov.il deals for Katzrin (Streamlit app + CLI)
hub/                    static front page for ziondata.link
deploy/Caddyfile        routes each subdomain to its app, with HTTPS
docker-compose.yml      runs all of the above on one server
ruff.toml               shared lint and format settings
```

## Run one project locally

Each project runs from its own folder:

```bash
cd car_tco                  # or buses, supermarkets, flight_radar, katzrin_real_estate
pip install -r requirements.txt
streamlit run app.py
```

Tests (where a project has them):

```bash
cd car_tco
pip install -r requirements-dev.txt
python -m pytest
```

Supermarket Explorer needs an API token: set `OSM_API_TOKEN` or add it to
`supermarkets/.streamlit/secrets.toml` (not committed).

## Deploy to ziondata.link

One Linux server with Docker is enough for all five apps. Caddy in front gets
HTTPS certificates automatically.

1. **DNS.** At the domain's registrar, add an `A` record for each name below
   pointing at the server's public IP address:

   | Name | Points to |
   |---|---|
   | `ziondata.link` | server IP |
   | `www` | server IP (redirects to the apex) |
   | `buses` | server IP |
   | `supermarkets` | server IP |
   | `flights` | server IP |
   | `cars` | server IP |
   | `katzrin` | server IP |

   Ports 80 and 443 must be open on the server.

2. **Secrets.** On the server, in the repository folder:

   ```bash
   cp .env.example .env
   # fill in OSM_API_TOKEN (and DATA_GOV_RESOURCE_ID once known)
   ```

3. **Start.**

   ```bash
   docker compose up -d --build
   docker compose ps
   docker compose logs -f caddy
   ```

4. **Update.** After pulling new commits on `main`:

   ```bash
   git pull
   docker compose up -d --build
   ```

Caddy only issues certificates for names whose DNS already points at the server,
so give the DNS records a few minutes before the first start.

## Conventions

* One folder per project. Nothing in a project imports from another project.
* Each project pins its runtime needs in its own `requirements.txt`, and keeps
  tests in `tests/`.
* Format and lint with `ruff` from the repository root:

  ```bash
  pip install ruff
  ruff format . && ruff check .
  ```

* Changes go to `main`.

## History

This repository started as Stride Explorer alone. Its earlier stand-alone
experiments (`buspp.py`, `main_.py`, `supermarket.py`, `live.html`) were removed
in the restructure. They remain in git history, at commit `60ff885`.
