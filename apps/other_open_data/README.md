# other.ziondata.link — Israel open-data playground

> **Status: canonical** — other.ziondata.link. See `REGISTRY.md`.

Streamlit showroom running the live resources from
[Israel-Open-Data-Resources](https://github.com/danielrosehill/Israel-Open-Data-Resources)
side by side, one tab per resource, so winners can be ported into the main
ziondata sites. Commissioned 2026-12-28.

- Live tabs: data.gov.il CKAN, Airport Authority flydata, Arnona rates,
  CBS price indices + series catalogue, Bank of Israel FX/SDMX, IMS weather,
  Knesset OData, Open Budget SQL, Open Bus Stride + GTFS listing,
  Pikud HaOref alerts (safety-framed), Tel Aviv GIS layers,
  Jerusalem/odata CKANs, iplan probe.
- Catalogue tab: all ~144 indexed projects with honest status; gated/dead/
  licence-unclear entries are link-outs, never faked data.
- Every tab: source + licence + fetched-at, CSV download, and a
  Love it / Maybe / Skip verdict. Verdicts tab exports JSON/CSV (session only).
- No scraping of terms-prohibiting sites, no personal data, no secrets.
- Runs on the PC (WSL) as `ziondata-other.service`, loopback port 8810,
  shared funwithdata venv, behind the ziondata Cloudflare tunnel.
