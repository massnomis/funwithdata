# Bus data licences — Hasadna SIRI raw, Stride, MOT GTFS

Accessed 2026-12-29. Primary official sources only (publisher / project
repositories and gov.il documents). No contacting, signups, or spending.
Context assumed: ziondata shared server redistributes via core API + bus
sites, non-commercial open-data sites, attribution in `meta.source`.
Short quotes only; everything else summarised. Where no term was found in
the checked official sources, this says so — it does not assert the term
does not exist elsewhere.

## Verdicts

| # | Source | Licence found (data) | Commercial | Derivatives | Attribution (exact wording) | Redistribution / API / rate limits | Verdict |
|---|---|---|---|---|---|---|---|
| 1 | Hasadna SIRI raw requester (Open Bus SIRI snapshots) | None found for the snapshot data. Code: MIT. Upstream MOT SIRI: registration form + liability terms, no named licence | Not granted in checked sources | Not granted in checked sources | None prescribed in checked sources | Snapshots are publicly served by Hasadna, but no downstream redistribution grant found; no rate limit stated in checked sources | **Unverified** (data); code MIT verified |
| 2 | Stride (Open Bus Stride API / Databus) | CC BY-SA 4.0 stated for information displayed on Databus website; no API-specific terms found. API code: MIT | Yes, under CC BY-SA 4.0 (for material within that statement's scope) | Yes, ShareAlike: adaptations under same licence | No exact wording prescribed; CC BY-SA requires appropriate credit, licence link, indicate changes | Redistribution permitted under CC BY-SA 4.0 within scope; API usage guide states no auth/rate limit (absence ≠ unlimited) | **Restricted** — verified CC BY-SA 4.0 for Databus-displayed information, ShareAlike applies; API-response scope unverified |
| 3 | Israel MOT GTFS feed | No named licence found in checked official docs. General gov.il terms reserve copyright to the State | Not granted in checked sources | Not granted in checked sources; general gov.il terms bar derivative works without prior written consent | No GTFS-specific wording found; general gov.il fair-use quotation must cite source | Feed files published nightly at a public URL; no registration or rate limit stated in checked developer doc; redistribution grant not found | **Unverified / restricted by default** — do not treat as open-licensed on this evidence |

## 1. Hasadna SIRI raw requester

What it is, officially: the repository describes itself as "Request and
store SIRI real-time snapshots" and lists License: MIT License (MIT),
with a `LICENSE` file in the root. That MIT licence is the repository /
code licence; the README states no licence for the snapshot data itself.
It also shows the requester needs an MOT key (`OPEN_BUS_MOT_KEY`) and an
SSH tunnel key to fetch from MOT.
Source: https://github.com/hasadna/open-bus-siri-requester (accessed 2026-12-29)

The Open Bus pipelines README (official Hasadna project repo) describes
siri-requester as "A daemon which continuously downloads SIRI snapshot
data from the MOT servers" and tells developers to choose a snapshot to
download from the public requester host, i.e. Hasadna does publicly serve
the raw snapshots. It states no data licence, attribution wording, or
rate limit for downstream users.
Source: https://raw.githubusercontent.com/hasadna/open-bus-pipelines/main/README.md (accessed 2026-12-29)

Upstream MOT terms (the data's origin): direct SIRI-SM access is by
registration — a form asking for applicant/corporation details, a static
IP, and the purpose of use, to be sent to MOT support; its terms section
is a liability disclaimer (MOT not liable for damage/loss from use, not
responsible for errors or stale data), with a signature line. No named
licence, commercial-use grant, derivative grant, redistribution grant, or
attribution wording appears in that form.
Source: https://www.gov.il/BlobFolder/generalpage/real_time_information_siri/he/real_time_information_receipt_form.pdf (accessed 2026-12-29)

The MOT SIRI-SM ICD (v2.8) says the data "can be used by application
developers" for purposes including showing expected arrivals, tracing
vehicle location, and "Use the data for research, or any other use", and
that the request address is given to the developer by email with their
RequestorRef, with an access key received from MOT in the request URL.
That is a broad use statement for registered developers, but it is not a
named licence and does not mention redistribution, commercial use, or
attribution.
Source: https://www.gov.il/BlobFolder/generalpage/real_time_information_siri/he/ICD_SM_28_32.pdf (accessed 2026-12-29)

Checked and not found: a data licence, attribution wording, commercial /
derivative / redistribution grant, or rate limit for the Hasadna raw
snapshots in the requester repo README, the pipelines README, the MOT
registration form, or the MOT ICD. The Databus CC BY-SA 4.0 statement
(see §2) is worded for information displayed on that website; this
research did not find it stated to cover the raw snapshot archive, so it
is not asserted here.

Verdict: **unverified** for ziondata redistribution of raw SIRI via core
API. Public availability plus MIT code plus the ICD's "any other use"
for registered developers is suggestive, not a verified downstream
licence. Safest posture until clarified: keep `meta.source` naming both
Hasadna/Open Bus and MOT (recommendation, not prescribed wording), and
treat written clarification from Hasadna/MOT as the closing step — not
done here (no contacting).

## 2. Stride (Open Bus Stride API)

Code vs data: the stride-api repository lists License: MIT License
(MIT) with a root `LICENSE` file; README describes it as an API for the
Open Bus Stride Project and links the live API docs. No data licence or
API terms are stated in the README.
Source: https://github.com/hasadna/open-bus-stride-api (accessed 2026-12-29)

The official usage guide explains REST/JSON use and example requests
against the public API host, with no authentication, terms, attribution,
or rate-limit statement.
Source: https://github.com/hasadna/open-bus-stride-api/blob/main/USAGE_GUIDE.md (accessed 2026-12-29)
The live API docs page itself returned no extractable text when fetched
2026-12-29, so any terms shown only there are unverified here.

Data licence statement found: Databus (the Hasadna Open Bus map-search
site, which presents GTFS planning + SIRI performance data) has a "User
license" section stating, in summary, that all information displayed on
the website is based on data published by government sources and usage
of the information is subject to the CC BY-SA 4.0 licence. No exact
attribution wording is prescribed there.
Source: https://open-bus-map-search.hasadna.org.il/about (accessed 2026-12-29; page text retrieved via search index of that official page, direct fetch extracted only the title)

Effect of CC BY-SA 4.0 (licence meaning, not a quote from Hasadna):
commercial use and derivatives/redistribution are permitted with
appropriate credit, a link to the licence, indication of changes, and
ShareAlike — adaptations must be distributed under the same licence.
For ziondata that means: attribution in `meta.source` should credit
Hasadna/Open Bus (and MOT as origin), link CC BY-SA 4.0, note
transformation, and any adapted dataset redistributed via core API
should be offered under CC BY-SA 4.0. That ShareAlike obligation is the
restriction; it can conflict with mixing Stride-derived data into a
differently-licensed combined dataset.

Scope caveat: the CC BY-SA statement is verified for information
displayed on Databus. Whether Hasadna intends it to cover every Stride
API response was not stated in the checked README/usage guide, so that
extension is unverified, though it is the only official data-licence
statement found for this project family.

Verdict: **restricted** (CC BY-SA 4.0, ShareAlike) with the API-scope
caveat above. No rate limit verified — do not assert unlimited use;
paginate (`limit`/`offset`) and cache as the API design expects.

## 3. Israel Ministry of Transport GTFS

Feed and developer doc: MOT's GTFS Developer Information V4 (update date
09/09/2026 in the document) says the static files describe all planned
trips and "are transferred every night" to https://gtfs.mot.gov.il/gtfsfiles/
(main file `israel-public-transportation.zip`, plus RouteNetworksByDate,
tariff, zones, ChargingRavKav packages). Searching the document for
licence terms found only references to the MOT "licensing system"
(route licensing), i.e. no data licence, no registration requirement,
no attribution wording, no commercial/derivative/redistribution grant,
and no rate limit stated in that document.
Source: https://www.gov.il/BlobFolder/generalpage/gtfs_general_transit_feed_specifications/he/Gtfs_Documentation_v4.pdf (accessed 2026-12-29)

The gov.il GTFS page itself was fetched 2026-12-29 but extracted no
readable terms text, so any terms of use shown only on that page are
unverified here and are not quoted from third parties.
Source: https://www.gov.il/he/pages/gtfs_general_transit_feed_specifications (accessed 2026-12-29)

General gov.il terms (default position if no feed-specific licence
applies): copyright in government publications belongs to the State of
Israel; fair-use quotation must cite the source; and, subject to
copyright law, copying, publishing, making available to the public, or
making a derivative work of protected material requires prior written
consent. Summarised from the Hebrew terms.
Source: https://www.gov.il/he/pages/gov_terms_of_use (accessed 2026-12-29)

Registration contrast: unlike SIRI-SM (§1, registration form, static IP,
access key), no developer registration for GTFS was found in the checked
official developer document — the feed is published at a public nightly
URL. That is an access fact, not a licence grant.

Verdict: **unverified / restricted by default**. On checked official
evidence there is no named open licence for the GTFS feed, so commercial
use, derivatives, and redistribution via core API are not verified as
permitted, and the general gov.il terms would restrict them without
consent. Non-commercial use with clear MOT attribution in `meta.source`
is the current posture described in the brief; closing this needs the
actual GTFS page terms read in full (live browser) or written MOT
clarification — neither done here.

## What was checked

- Hasadna: open-bus-siri-requester repo, open-bus-pipelines README,
  open-bus-stride-api repo + USAGE_GUIDE, Databus about page (search-index
  text of the official page; direct fetch extracted title only), live
  Stride API docs (no extractable text).
- MOT/gov.il: SIRI-SM registration form PDF, SIRI-SM ICD v2.8 PDF, GTFS
  Developer Information V4 PDF (full-text licence search), gov.il GTFS
  page (fetched, no readable terms extracted), general gov.il terms page.
- Not checked / not done: contacting Hasadna or MOT, signups, live
  browser reading of the gov.il GTFS page, any non-official summaries
  (used only to locate official sources, never as licence evidence).
