# Aircraft data sources — licence fragment

Accessed 2026-12-29. Primary official sources only. No contact, signup, spending, GitHub writes, or live changes made.
Context assessed: ziondata core redistributes live aircraft positions via API + flight pages, non-commercial.

## 1. adsb.lol API

**Verdict: verified — usable with ODbL conditions (attribution/notice + share-alike for a publicly used derivative database).**

### Evidence (official)

- API docs page (published 2026-10-18, updated 2026-12-04): "the API is available to everyone." and "license: ODbL 1.0".
  https://www.adsb.lol/docs/open-data/api — accessed 2026-12-29
- OpenAPI spec: "The license for the API as well as all data adsb.lol makes public is ODbL"; licence name "Open Data Commons Open Database License (ODbL) v1.0", licence URL https://opendatacommons.org/licenses/odbl/1-0/ ; `termsOfService` points to https://www.adsb.lol/docs/privacy-license
  https://api.adsb.lol/api/openapi.json — accessed 2026-12-29
- Privacy/data-licence page: the only licence grant in its body is feeder-side — by sending data to `feed.adsb.lol`/`in.adsb.lol` you waive rights under CC0. It does not state a separate consumer/commercial restriction; consumer terms are the ODbL stated in the API docs/OpenAPI above. Do not confuse feeder CC0 with the consumer ODbL.
  https://www.adsb.lol/docs/privacy-license — accessed 2026-12-29
- ODbL 1.0 legal text (the licence adsb.lol links to):
  https://opendatacommons.org/licenses/odbl/1.0/ — accessed 2026-12-29

### Terms

- **Licence name:** Open Data Commons Open Database License (ODbL) v1.0.
- **Commercial use:** Allowed. ODbL §3.1: rights "explicitly include commercial use, and do not exclude any field of endeavour", worldwide, royalty-free, non-exclusive. Ziondata's non-commercial use is therefore inside the grant; no separate adsb.lol commercial term was found on the pages above.
- **Derivatives / redistribution:** Allowed under conditions. ODbL §3.1 covers extraction/re-utilisation of the whole or a substantial part, creation of derivative/collective databases, reproduction, and distribution/making available to the public.
  - §4.4 share-alike: any Derivative Database publicly used must be only under ODbL, a later similar version, or a compatible licence. Extracting/re-utilising the whole or a substantial part into a new database is a Derivative Database (§4.4b). A derivative is publicly used if a Produced Work from it is publicly used (§4.4c) — relevant if flight pages are produced from a stored/transformed core database.
  - §4.6 access: if you publicly use a Derivative Database or a Produced Work from one, you must offer recipients a machine-readable copy of the entire derivative database, or a file of alterations/method including additional contents; free of charge if distributed over the internet.
  - §4.7: no added terms/technological measures restricting ODbL rights, except parallel distribution with an equally accessible unrestricted copy without additional fee.
  - §4.2 notices when publicly conveying the database/derivative/collective: convey only under ODbL (or permitted licence), include a copy of the licence or its URI in the database and relevant documentation, keep copyright/database-right/licence notices intact.
  - §4.5 limits: a Collective Database need not itself be ODbL (the adsb.lol part remains ODbL); creating a Produced Work does not itself create a Derivative Database; internal-only derivative use is outside §4.4.
  - Practical reading for ziondata: serving live positions through its own API is redistribution/making available. If that API serves a substantial, transformed/stored extract (a derivative database), it must be offered under ODbL with licence URI + notices and the §4.6 machine-readable offer, with no extra restrictions on that data. Flight pages as Produced Works need the §4.3 notice (below) and, if produced from a derivative database, trigger §4.4/§4.6 for that derivative.
- **Attribution — exact wording:** adsb.lol's own pages above prescribe no bespoke attribution string; they name/link ODbL 1.0. ODbL §4.3 requires a notice reasonably calculated to make users aware content was obtained from the database and is available under ODbL, and gives this satisfying example (DATABASE NAME replaced, with hyperlinks to the database and licence URI; plain URIs if hyperlinks impossible):
  > Contains information from adsb.lol, which is made available here under the Open Database License (ODbL).
  Use that wording (adsb.lol linked, "Open Database License (ODbL)" linked to https://opendatacommons.org/licenses/odbl/1-0/) on flight pages and in API documentation/responses' licence metadata. For conveyed database/derivative, also include the licence copy/URI per §4.2.
- **Rate limits / API access (official docs + OpenAPI, accessed 2026-12-29):**
  - No key: **500 requests/day per IP** (matches the evidenced unkeyed pacing). Key sent as `x-api-key: <key>`, optional for keyless tier.
  - Free keys: anonymous (30 days, no account) 500/day; adhoc (free, request form) 1,000/day; feeder (free, by feeding) 7,200/day + 2 GB/day + raw re-api; sponsor plans up to 360,000/day.
  - Over quota: `429` with `Retry-After`; no weekly/monthly quota; daily window is a fixed 24-hour bucket aligned to the Unix epoch (OpenAPI: "not midnight UTC"), not a midnight reset; sub-day windows allow bursts above the daily rate. Unkeyed limited per IP; keyed per key on tier windows.
  - Metered vs free paths (OpenAPI): metered `/v2/`, `/1/trace/`, `/1/aircraft-data-links`, `/api/0/airport/{icao}`; free `/0/` namespace and `/api/0/{my,routeset}`; each operation carries `x-quota`. Do not assume a path is unmetered from its prefix.
  - No signup/key was obtained for this check.

## 2. adsbdb (api.adsbdb.com)

**Verdict: restricted / unverified — blocked for redistributing flight-route data without explicit permission; no general data licence, commercial grant, attribution wording, caching or redistribution terms found in official sources checked. Do not treat the repository MIT licence as a data licence.**

### Evidence (official)

- API root: only "Public api for aircraft, airlines, & flightroutes." (creator/publisher/distribution metadata). No terms, licence, attribution, rate-limit, caching or redistribution text.
  https://api.adsbdb.com/ — accessed 2026-12-29
- Website root and sitemap: same one-line description only; no terms/licence text in the fetched official pages.
  https://www.adsbdb.com/ — accessed 2026-12-29
  https://www.adsbdb.com/sitemap.txt — accessed 2026-12-29
- Official backend repository README (full README read): "public aircraft, airline, and flightroute api"; GET routes for aircraft/callsign/airline/stats/mode-s/n-number, PATCH routes requiring authorisation header, download/run/build. Credits, verbatim in substance:
  - "PlaneBase for the aircraft data."
  - "The flight route data is the work of David Taylor, Edinburgh and Jim Mason, Glasgow, and may not be copied, published, or incorporated into other databases without the explicit permission of David J Taylor, Edinburgh."
  - "Guillaume Michel, for the icao to n-number conversion"
  - "airport-data for aircraft photographs"
  Repository licence shown as MIT License (MIT); root files include `LICENSE`. The README does not state that MIT, or any other licence, covers the API data, and gives no commercial-use, attribution-wording, caching, rate-limit or redistribution grant for the data.
  https://github.com/mrjackwills/adsbdb — accessed 2026-12-29
- Official frontend repository README: describes the website/frontend only; repository licence shown as MIT. No data terms.
  https://www.github.com/mrjackwills/adsbdb_site/ — accessed 2026-12-29

### Terms

- **Licence name:** None published for the API data in sources checked. MIT is the repository (code) licence shown on GitHub; asserting it covers aircraft/route/photo data would be unseen-terms inference — not done here.
- **Commercial use:** Unverified — no grant or prohibition for data found in official sources checked. (Ziondata is non-commercial, but that does not cure the route-data restriction below, which is not limited to commercial use.)
- **Derivatives / caching / redistribution:**
  - Flight-route data: explicitly restricted — "may not be copied, published, or incorporated into other databases without the explicit permission of David J Taylor, Edinburgh." On its face this blocks copying/publishing route data (e.g. origin/destination/airline by callsign) into ziondata core, its API, or flight pages, and incorporating it into another database, absent that explicit permission. No permission was sought (no-contact instruction).
  - Aircraft data (PlaneBase), ICAO↔N-number conversion (Guillaume Michel), aircraft photographs (airport-data): credited to third parties with no licence terms reproduced in the README. Redistribution/caching rights unverified.
  - Caching: no caching permission, TTL, or prohibition stated in official sources checked. A cache that copies route data into ziondata's database would still face the route restriction above; transient display vs incorporation is not distinguished in the official text found, so no safe-harbour is asserted.
- **Attribution — exact wording:** None prescribed in official sources checked. The README credits above are the only official credit text; reproducing them is not stated to be sufficient attribution or a substitute for permission. If used at all pending permission/clarification, carry those credits verbatim, but do not present that as compliance.
- **Rate limits:** None published in the current official README, API root, website root/sitemap, or frontend README checked (accessed 2026-12-29). No numeric limit is asserted here; secondary-source figures were not used (primary-only instruction). Operationally, pace conservatively and handle `429` generically until an official limit is published/confirmed.
- **What was checked (unverified basis):** api.adsbdb.com root, www.adsbdb.com root + sitemap.txt, full README of github.com/mrjackwills/adsbdb, README of the official frontend repo mrjackwills/adsbdb_site, and web searches for adsbdb terms/licence/rate-limit/cache (search used only to locate official pages; no secondary claim relied on). No terms/privacy/licence page was found via those official entry points.

## Bottom line for ziondata core

- **adsb.lol: verified.** Redistribute live positions via API + flight pages under ODbL 1.0: §4.3 notice on pages, licence URI/notices with any conveyed derivative database, share-alike + §4.6 machine-readable offer if a substantial derivative database is publicly used, no extra restrictions on that data, stay within 500/day/IP unkeyed on metered paths (429 + Retry-After over quota).
- **adsbdb: restricted/unverified.** Do not redistribute/cache-into-core flight-route data without explicit permission of David J Taylor, Edinburgh (per official README); other adsbdb data has no published licence/commercial/caching/redistribution/attribution/rate-limit terms in official sources checked, so treat as unverified, not free.
