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
| Israel real estate (deals archive) | [`israel_real_estate/`](israel_real_estate/README.md) | Every registered sale grouped by locality and year, with the source audit | not deployed | over.org.il archive of the gov.il deal search, CBS localities |

The front page in [`hub/`](hub/index.html) is what **https://ziondata.link** serves. `www.ziondata.link` redirects to the apex. [`hub/serve.py`](hub/serve.py) also checks each live app and reports it on the page (`/api/status`).

**How the live site actually runs** (launchd agents on a Mac behind a Cloudflare tunnel), what is
blocked, and what to do next: see [`HANDOFF.md`](HANDOFF.md). The Docker/Caddy deployment below
is an unused alternative.

**Separate projects, not one app:**

* **Live aircraft radar** (`flight_radar/`) is the flight-tracking app above. It is its own project.
* **Mapping Aliyah** (`mapping_aliyah/`) is a different project from the aircraft radar: a map of
  when each place was founded.

## Repository layout

```
buses/                  Stride Explorer (Streamlit app)          live at bus.ziondata.link
supermarkets/           Supermarket Explorer (Streamlit app)     live at supermarkets.ziondata.link
nadlan_prices/          property prices by town (Streamlit)      live at nadlan.ziondata.link
flight_radar/           Sky Radar (Streamlit app)                live at flights.ziondata.link
planes/                 Sky over Israel (static page + server)   live at planes.ziondata.link
mapping_aliyah/         founding years of every locality         live at mappingaliya.ziondata.link
hub/                    front page and live status               live at ziondata.link
israel_real_estate/     deals archive by place and year          not deployed
katzrin_real_estate/    data.gov.il deals for Katzrin            not deployed
tel_aviv_real_estate/   nadlan.gov.il deals on a Tel Aviv map    not deployed
deploy/Caddyfile        unused alternative: hostnames match the live ones
docker-compose.yml      unused alternative to the Mac tunnel
ruff.toml               shared lint and format settings
```

## Run one project locally

Each project runs from its own folder:

```bash
cd buses                    # or supermarkets, flight_radar, katzrin_real_estate, tel_aviv_real_estate
pip install -r requirements.txt
streamlit run app.py
```

Tests run on your machine. This repository has no GitHub Actions.

```bash
pip install pytest pandas numpy
python -m pytest hub/tests planes/tests -q
cd buses && python -m pytest -q
```

Other projects that have a `tests/` folder: `cd` into that folder and run `python -m pytest`.

Supermarket Explorer needs an API token: set `OSM_API_TOKEN` or add it to
`supermarkets/.streamlit/secrets.toml` (not committed).

## Deploy to ziondata.link

The live sites run on a Mac behind a Cloudflare tunnel. Ports, launchd labels and
the three checkouts are in [`HANDOFF.md`](HANDOFF.md). DNS is proxied by Cloudflare.
These names answer today:

| Name | What it serves |
|---|---|
| `ziondata.link`, `www` | [`hub/`](hub/index.html) (`www` redirects to the apex) |
| `bus` | Stride Explorer |
| `supermarkets` | Supermarket Explorer |
| `flights` | Sky Radar |
| `planes` | Sky over Israel |
| `mappingaliya` | Mapping Aliyah |
| `nadlan` | Israel property prices |

`katzrin` and `telaviv` are not in DNS. `buses` (plural) is not a name that exists.

Docker with Caddy is an alternative that has not been the live setup. Hostnames in
[`deploy/Caddyfile`](deploy/Caddyfile) match the table above. One Linux server is enough.

1. **DNS.** At the domain's registrar, add an `A` record for each live name
   pointing at the server's public IP address: the apex, `www`, `bus`,
   `supermarkets`, `flights`, `planes`, `mappingaliya` and `nadlan`.

   Ports 80 and 443 must be open on the server.

2. **Secrets.** On the server, in the repository folder:

   ```bash
   cp .env.example .env
   # fill in OSM_API_TOKEN (and DATA_GOV_RESOURCE_ID once known)
   # HUB_OWNER_TOKEN is optional; see HANDOFF.md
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
