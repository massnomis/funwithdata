# funwithdata

Small data projects, one folder each, all served from **ziondata.link**. Each
project is a self-contained Streamlit app with its own requirements, tests and
Dockerfile. They share only the lint settings in `ruff.toml`.

| Project | Folder | What it does | Live at | Data source |
|---|---|---|---|---|
| Stride Explorer | [`buses/`](buses/README.md) | Where Israel's buses are right now, every line's route and stops, and the busiest corridors | bus.ziondata.link | Open Bus Stride API (Hasadna), Ministry of Transport GTFS |
| Supermarket Explorer | [`supermarkets/`](supermarkets/README.md) | Grocery prices, stores and promotions from every Israeli chain | supermarkets.ziondata.link | Open Israeli Supermarkets API |
| Israel property prices | [`nadlan_prices/`](nadlan_prices/README.md) | Average sale price and rent by rooms for every town and neighbourhood, map and rankings (no per-m² data: not public) | nadlan.ziondata.link | nadlan.gov.il public pages, CBS |
| Live aircraft radar | [`flight_radar/`](flight_radar/README.md) | Aircraft near any point, with trails, routes, and military aircraft worldwide | flights.ziondata.link | adsb.lol, OpenSky |
| Sky over Israel | [`planes/`](planes/README.md) | The Israeli fleet overhead, who operates it, and what's inbound to Ben Gurion | planes.ziondata.link | adsb.lol, OpenSky |
| Mapping Aliyah | [`mapping_aliyah/`](mapping_aliyah/README.md) | When each town, kibbutz, moshav and village in Israel and the Palestinian territories was founded, with founding movement and socioeconomic cluster | mappingaliya.ziondata.link | CBS localities and socioeconomic clusters (data.gov.il), OpenStreetMap, Wikidata |
| Katzrin real estate | [`katzrin_real_estate/`](katzrin_real_estate/README.md) | Real-estate transactions for Katzrin, as a table and CSV | not deployed | data.gov.il open data (needs a dataset ID) |
| Tel Aviv real-estate heatmap | [`tel_aviv_real_estate/`](tel_aviv_real_estate/README.md) | Recorded deals in one Tel Aviv neighbourhood, as a heatmap and table | not deployed | nadlan.gov.il deal records (Tax Authority), OpenStreetMap geocoding |

The front page in [`hub/`](hub/index.html) is not served yet: **ziondata.link** redirects to the bus site.

**How the live site actually runs** (launchd agents on a Mac behind a Cloudflare tunnel), what is
blocked, and what to do next: see [`HANDOFF.md`](HANDOFF.md). The Docker/Caddy deployment below
is an unused alternative.

**Separate projects, not one app:**

* **Live aircraft radar** (`flight_radar/`) is the flight-tracking app above. It is its own project.
* **Mapping Aliyah** (`mapping_aliyah/`) is a different project from the aircraft radar: a map of
  when each place was founded.

## Repository layout

```
buses/                  Stride Explorer (Streamlit app)
supermarkets/           Supermarket Explorer (Streamlit app)
nadlan_prices/          property prices by town and neighbourhood (Streamlit app + crawler)
flight_radar/           live aircraft radar (Streamlit app)
katzrin_real_estate/    data.gov.il deals for Katzrin (Streamlit app + CLI)
tel_aviv_real_estate/   nadlan.gov.il deals on a Tel Aviv heatmap (Streamlit app)
mapping_aliyah/         founding years of every locality, on a map (Streamlit app)
hub/                    static front page for ziondata.link
deploy/Caddyfile        routes each subdomain to its app, with HTTPS
docker-compose.yml      runs all of the above on one server
ruff.toml               shared lint and format settings
```

## Run one project locally

Each project runs from its own folder:

```bash
cd buses                    # or supermarkets, flight_radar, katzrin_real_estate, tel_aviv_real_estate
pip install -r requirements.txt
streamlit run app.py
```

Tests (where a project has them):

```bash
cd buses
pip install -r requirements-dev.txt
python -m pytest
```

Supermarket Explorer needs an API token: set `OSM_API_TOKEN` or add it to
`supermarkets/.streamlit/secrets.toml` (not committed).

## Deploy to ziondata.link

One Linux server with Docker is enough for all the apps. Caddy in front gets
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
   | `nadlan` | server IP |
   | `katzrin` | server IP |
   | `telaviv` | server IP |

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
