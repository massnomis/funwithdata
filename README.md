# funwithdata

Small data projects, one folder each, all served from **ziondata.link**. Each
project is a self-contained Streamlit app with its own requirements, tests and
Dockerfile. They share only the lint settings in `ruff.toml`.

| Project | Folder | What it does | Live at | Data source |
|---|---|---|---|---|
| Zion Transport | [`apps/buses/`](apps/buses/README.md) | Where Israel's buses are right now, every line's route and stops, and the busiest corridors | bus.ziondata.link | Open Bus Stride API (Hasadna), Ministry of Transport GTFS |
| Supermarket Explorer | [`apps/supermarkets/`](apps/supermarkets/README.md) | Grocery prices, stores and promotions from every Israeli chain | supermarkets.ziondata.link | Open Israeli Supermarkets API |
| Israel property prices | [`apps/nadlan_prices/`](apps/nadlan_prices/README.md) | The one real-estate app: average sale price and rent by rooms for every town and neighbourhood, individual resale deals with CSV download, and medians by place and year since 1998 | nadlan.ziondata.link | nadlan.gov.il public pages, Tax Authority deal records via over.org.il, CBS |
| Live aircraft radar | [`apps/flight_radar/`](apps/flight_radar/README.md) | Aircraft near any point, with trails, routes, and military aircraft worldwide | flights.ziondata.link | adsb.lol, OpenSky |
| Sky over Israel | [`apps/planes/`](apps/planes/README.md) | The Israeli fleet overhead, who operates it, and what's inbound to Ben Gurion | planes.ziondata.link | adsb.lol, OpenSky |
| Mapping Aliyah | [`apps/mapping_aliyah/`](apps/mapping_aliyah/README.md) | When each town, kibbutz, moshav and village in Israel and the Palestinian territories was founded, with founding movement and socioeconomic cluster | mappingaliya.ziondata.link | CBS localities and socioeconomic clusters (data.gov.il), OpenStreetMap, Wikidata |
| Nadlan 2 | [`apps/nadlan2/`](apps/nadlan2/README.md) | Median sale prices per square metre for towns and neighbourhoods across Israel | nadlan2.ziondata.link | Tax Authority deal records |
| Basket Map | [`apps/supermarket2/`](apps/supermarket2/README.md) | Price a shopping basket across Israeli chains, by town and neighbourhood | supermarket2.ziondata.link | Open Israeli Supermarkets API |
| Bus Map | [`apps/bus_map_prototype/`](apps/bus_map_prototype/README.md) | A live map of Israel's buses, on a small API with a MapLibre front end | bus2.ziondata.link | Open Bus Stride API (Hasadna) |

The front page in [`apps/hub/`](apps/hub/index.html) is what **https://ziondata.link** serves. `www.ziondata.link` redirects to the apex. [`apps/hub/serve.py`](apps/hub/serve.py) also checks each live app and reports it on the page (`/api/status`).
A site with a `data_url` in [`apps/hub/sites.json`](apps/hub/sites.json) also shows its data age or feed health:
**Data old** past the app's age limit, **Degraded** when the app reports a fault (or, with
`health_required`, its health check does not answer). `planned` is only for sites that are not deployed.

**How the live site actually runs** (launchd agents on a Mac behind a Cloudflare tunnel), what is
blocked, and what to do next: see [`HANDOFF.md`](HANDOFF.md). The Docker/Caddy deployment below
is an unused alternative.

**Separate projects, not one app:**

* **Live aircraft radar** (`apps/flight_radar/`) is the flight-tracking app above. It is its own project.
* **Mapping Aliyah** (`apps/mapping_aliyah/`) is a different project from the aircraft radar: a map of
  when each place was founded.

## Repository layout

```
apps/
  hub/                  front page and live status               live at ziondata.link
  buses/                Zion Transport (Streamlit app)          live at bus.ziondata.link
  supermarkets/         Supermarket Explorer (Streamlit app)     live at supermarkets.ziondata.link
  nadlan_prices/        prices, deals and history since 1998     live at nadlan.ziondata.link
  nadlan2/              static town and neighbourhood price map  live at nadlan2.ziondata.link
  flight_radar/         Sky Radar (Streamlit app)                live at flights.ziondata.link
  planes/               Sky over Israel (static page + server)   live at planes.ziondata.link
  mapping_aliyah/       founding years of every locality         live at mappingaliya.ziondata.link
  bus_map_prototype/    live bus map API + MapLibre front end     live at bus2.ziondata.link
  supermarket2/         Basket Map API + React front end         live at supermarket2.ziondata.link
shared/                 place names, map shapes and cache used by the sites
server/                 one internal server for the shared map shapes (not running yet, see HANDOFF.md)
deploy/Caddyfile        unused alternative: hostnames match the live ones
docker-compose.yml      unused alternative to the Mac tunnel
ruff.toml               shared lint and format settings
```

Every application lives under `apps/` and keeps its own dependencies and tests. The hub reads
`apps/hub/sites.json`. See [`apps/README.md`](apps/README.md) for per-app build commands.

## Run one project locally

Each project runs from its own folder:

```bash
cd apps/buses               # or apps/supermarkets, apps/flight_radar, apps/nadlan_prices, apps/mapping_aliyah
pip install -r requirements.txt
streamlit run app.py
```

Tests run on your machine. This repository has no GitHub Actions.

```bash
pip install pytest pandas numpy
python -m pytest apps/hub/tests apps/planes/tests -q
cd apps/buses && python -m pytest -q
```

Other apps with a `tests/` folder: `cd` into that app and run `python -m pytest`.

Supermarket Explorer needs an API token: set `OSM_API_TOKEN` or add it to
`apps/supermarkets/.streamlit/secrets.toml` (not committed).

## Deploy to ziondata.link

The live sites run on a Mac behind a Cloudflare tunnel. Ports, launchd labels and
the three checkouts are in [`HANDOFF.md`](HANDOFF.md). DNS is proxied by Cloudflare.
These names answer today:

| Name | What it serves |
|---|---|
| `ziondata.link`, `www` | [`apps/hub/`](apps/hub/index.html) (`www` redirects to the apex) |
| `bus` | Zion Transport |
| `supermarkets` | Supermarket Explorer |
| `flights` | Sky Radar |
| `planes` | Sky over Israel |
| `mappingaliya` | Mapping Aliyah |
| `nadlan` | Israel property prices |

`katzrin` and `telaviv` are not in DNS. Those apps were folded into nadlan. `buses` (plural) is not a name that exists.

Docker with Caddy is an alternative that has not been the live setup. Hostnames in
[`deploy/Caddyfile`](deploy/Caddyfile) match the table above. One Linux server is enough.

1. **DNS.** At the domain's registrar, add an `A` record for each live name
   pointing at the server's public IP address: the apex, `www`, `bus`,
   `supermarkets`, `flights`, `planes`, `mappingaliya` and `nadlan`.

   Ports 80 and 443 must be open on the server.

2. **Secrets.** On the server, in the repository folder:

   ```bash
   cp .env.example .env
   # fill in OSM_API_TOKEN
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

This repository started as this app alone (then called Stride Explorer). Its earlier stand-alone
experiments (`buspp.py`, `main_.py`, `supermarket.py`, `live.html`) were removed
in the restructure. They remain in git history, at commit `60ff885`.
