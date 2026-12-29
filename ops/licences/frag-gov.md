# Licence terms — Israeli government / property sources (frag-gov)

Accessed 2026-12-29. Primary official sources only (over.org.il's own pages for
source 3). Hebrew pages summarised in English; exact attribution wording quoted.
Context assumed: ziondata non-commercial open-data sites + core API redistribution
of aggregates; raw deals not in core. This is a terms summary, not legal advice.
Nothing was contacted, signed up for, or paid.

## Verdict summary

| # | Source | Verdict | Aggregate redistribution via core API |
|---|--------|---------|----------------------------------------|
| 1 | CBS via data.gov.il | **verified** (CBS open licence); portal terms page itself **unverified** (404) | Permitted under CBS licence, with attribution rule below |
| 2 | nadlan.gov.il / Tax Authority deals | **unverified** — no reuse licence found; restrictive gov.il general terms are the only terms located | **Not established as permitted. Flag: do not assert permission.** |
| 3 | over.org.il | **verified** — explicitly no terms, any purpose incl. commercial | Permitted by over.org.il itself (but it cannot license the underlying government data — see caveat) |
| 4 | Israel Mapping Center (מפ"י / mapi.gov.il) | **restricted** — permission/royalty model, no open licence seen | **Prohibited under the terms seen** without prior written permission / commercial agreement |

---

## 1. CBS via data.gov.il

### CBS open licence (verified)

- Licence name: "Open License for information on the website of the Israel
  Central Bureau of Statistics", version 2.1 (English), 3 Jan 2016.
  Source: https://www.cbs.gov.il/en/Pages/Enduser-license.aspx (accessed 2026-12-29).
  Hebrew equivalent: https://www.cbs.gov.il/he/Pages/%D7%A8%D7%99%D7%A9%D7%99%D7%95%D7%9F-%D7%A9%D7%99%D7%9E%D7%95%D7%A9.aspx
- Grant: worldwide, royalty-free, perpetual, non-exclusive.
- Commercial use: **yes** — "You may make commercial and non-commercial use of
  the Information."
- Derivatives: **yes** — copy, distribute, make available to the public,
  broadcast, create derivative works and adaptations, any medium/format;
  copyright in your value-added product is yours (underlying CBS information
  remains State of Israel copyright under the licence).
- Redistribution / API: **yes**, distribution and making available to the public
  are expressly permitted; no rate/API limits stated in the licence.
- Attribution (exact): when using the Information, specify source as:
  > "The Central Bureau of Statistics (CBS), [file name / product], [(date of
  > access)], available online: [link to the Information] copied and distributed
  > as is - as is - according to the CBS license at the website [link to the
  > terms of use]."
  Exception (exact): "When using data extracted from the Information in a manner
  that does not preserve the originality on the selection or arrangement of the
  data in its source, you shall not acknowledge the source." — i.e. aggregates
  that don't preserve CBS selection/arrangement must **not** carry the CBS
  acknowledgement. (Practical reading for core aggregates: credit the dataset in
  provenance metadata, but the licence's acknowledgement formula is for
  as-is redistribution.)
- Prohibited: knowingly altering/distorting data to mislead; implying CBS/State
  endorsement; unlawful use; privacy-infringing use (incl. merging to identify a
  person/business/organisation); implying access to identified CBS microdata.
- Scope exclusions: personal data; illegally accessed information; logos;
  third-party rights; some working papers/photos; non-copyright rights; site code.
- Terms in force at date/time of access govern; CBS may change terms at any time.

### data.gov.il portal terms (unverified as a page; per-dataset licences seen)

- The legacy terms URL cited inside a CBS dataset description,
  https://data.gov.il/terms , returned **404** on 2026-12-29. No current portal
  terms page was located via search. Do not assert portal-level terms.
- What was verified on official pages:
  - Licences are **per dataset**: dataset pages show e.g. "רשיונות: Other (Open)",
    "אחר (פתוח)", "Creative Commons Attribution", or "לא צויין" (not stated).
    Example: https://data.gov.il/he/datasets/lamas/statistical-area-2008
    (licence "not stated"; description subjects use to the data.gov.il licence at
    the now-404 /terms URL, use at user's sole responsibility, statistical
    publication only, not an authority for reconstructing locality boundaries).
  - Government ICT Authority directive 7.1.03 (effective 1 Feb 2018) defines
    "open use licence" for data.gov.il publication as free use incl. copying,
    distribution, making available to the public worldwide, royalty-free, with
    derivative works, and requires datasets be published under such a licence:
    https://www.gov.il/BlobFolder/policy/data_publication_standards_and_guidelines/he/Data%20publication%20%E2%80%93%20standards%20and%20guidlines.pdf
    (accessed 2026-12-29). This is a publication standard for ministries, not a
    substitute for the licence on a specific dataset.
- Verdict: **verified** for CBS-website information under the CBS open licence
  (commercial, derivatives, redistribution all permitted). For any specific
  data.gov.il dataset, the dataset's own licence field governs — check it per
  dataset; "not stated" datasets are **unverified**, not open by default.

## 2. nadlan.gov.il (Tax Authority real-estate deals)

- Operator: the government real-estate site was built at the Israel Mapping
  Center (מפ"י); its About page describes cleaned/standardised property and deal
  data from government ministries, and refers readers to a "terms of use"
  chapter on the site for contradictions:
  https://dev.nadlan.gov.il/?view=about (accessed 2026-12-29).
- What was checked: site search for nadlan.gov.il terms; the indexed
  `?view=termofuse` URL (https://dev.nadlan.gov.il/?view=termofuse) served only
  a **privacy policy**, no reuse/copyright terms; the Tax Authority service page
  https://www.gov.il/he/service/real_estate_information says only that the
  real-estate information database is open to the general public and free of
  charge, searched by place or block/parcel and property type — **no licence,
  no reuse terms** (accessed 2026-12-29).
- The only applicable-looking official terms located are the general gov.il
  terms of the National Digital Agency:
  https://www.gov.il/he/pages/gov_terms_of_use (accessed 2026-12-29). They state
  copyright in government publications (incl. maps) belongs to the State of
  Israel; fair use incl. reasonable quotation with source attribution is
  allowed; and, subject to copyright law, it is **prohibited to copy, publish,
  broadcast, make available to the public, make a derivative work, or rent
  protected material without prior written consent**. Whether these general
  terms govern nadlan.gov.il deal data specifically was **not established** —
  the site is MAPI-operated, not a gov.il page.
- Licence name: none found. Commercial: not addressed. Derivatives: not
  addressed by any nadlan-specific term found. Attribution: none specified
  (gov.il fair-use quotation requires naming the source). Redistribution/API
  limits: none published found.
- Verdict: **unverified**. ⚠️ **Plain flag: no term found permits redistribution
  of deal-derived aggregates through the core API, and the only general terms
  located would prohibit derivative publication without prior written consent
  if they apply.** Current aggregate redistribution therefore rests on no
  verified permission from this source; it needs written clarification/consent
  from the Tax Authority / MAPI, or a documented legal basis outside these terms
  (not assessed here). Raw deals staying out of core does not cure this — the
  gap is about derivatives/aggregates too.

## 3. over.org.il (גרסאות לעם — version archive of government datasets)

Note: over.org.il is not the "Open Real Estate" site of older descriptions; as
accessed it is "גרסאות לעם", an archive tracking changes in Israeli government
datasets (incl. data.gov.il, CBS, GovMap layers, and a real-estate deals
register), led by Adv. Guy Zomer. Sources are its own pages (accessed 2026-12-29):

- https://www.over.org.il/about — section "למה אין באתר תנאי שימוש" ("Why this
  site has no terms of use"): "באתר הזה אין תנאי שימוש, ואין בו מגבלה על מה
  שמותר לעשות במידע" — there are no terms of use and no restriction on what may
  be done with the information; the only limits are technical API load limits.
  Its stated rationale: public information belongs to the public; an authority
  (and a fortiori a site copying it) has no power to restrict use, incl. by a
  "non-commercial" note; commercial use is expressly contemplated.
- https://www.over.org.il/api — "השימוש פתוח לכולם ולכל מטרה, גם מסחרית, ואין
  תנאי שימוש" — use is open to everyone and for every purpose, including
  commercial, and there are no terms of use. Asks wide integrations to avoid
  millions of parallel calls and keep a local cache.
- Licence name: none (deliberately). Commercial: **yes, expressly**.
  Derivatives/redistribution: unrestricted by over.org.il. Attribution:
  https://www.over.org.il/llms.txt says "Public, no key, no terms beyond citing
  the source" and to give the dataset page as source — cite the source; no exact
  wording prescribed.
- Rate limits (technical, from /api and /llms.txt, accessed 2026-12-29):
  - No sign-in/key: 20 calls/min, 150/hour, 400/day per IP across all `/api`
    endpoints together (site pages and map tiles counted separately; a separate
    larger tile/price-map ceiling of 600/min, 10,000/hour, 50,000/day per IP is
    also stated). Per-endpoint per-minute limits also apply. Over limit: HTTP
    429 with `Retry-After`.
  - Signed-in account (Bearer): 1,200/min, 6,000/hour, 30,000/day general ceiling.
  - MCP servers require sign-in: 120 messages/min per user.
  - Daily data quota 2 GB per IP. Personal API keys (issued by site admins on
    request — not requested here) raise limits ×10/×20/×50 by tier and are scoped
    to API families incl. real-estate deals; a key only raises limits on what is
    already public.
  - Bulk guidance: download whole tables as one file (CSV/Parquet) instead of
    paging the row API.
- Verdict: **verified** as to over.org.il's own terms (none; any purpose incl.
  commercial; cite source; respect rate limits). ⚠️ Caveat: over.org.il cannot
  grant rights in the underlying government data — its no-terms stance is its
  legal position, not a licence from the Tax Authority/MAPI/CBS. Aggregates
  sourced via over.org.il still inherit the source verdicts above (CBS fine;
  Tax Authority deals unverified; MAPI polygons restricted).

## 4. Israel Mapping Center (המרכז למיפוי ישראל, מפ"י, mapi.gov.il)

Licensing model: **permission-based, product-by-product; no open licence seen.**

- Institutional licence (the licence PDF linked from MAPI's publish-permission
  service): "רישיון ארגוני ותנאי השימוש במוצרי המרכז למיפוי ישראל ללקוח מוסדי"
  https://www.gov.il/BlobFolder/generalpage/license-use/he/Termsofuse.pdf
  (accessed 2026-12-29). Scope is institutional clients (government,
  municipalities, infrastructure companies etc.), so it does not directly
  license a private/non-commercial site — but it is the current published model
  and shows the default posture:
  - Copyright in the product or any part (incl. geographic files, maps, tables)
    belongs exclusively to MAPI; the client acquires no rights in the data.
  - Organisational use: **non-commercial, internal purposes only**.
  - Data may be used internally and/or displayed on the client's GIS sites for
    **viewing only**, unless the signed agreement says otherwise; if internet
    publication is approved: view-only, **no public download**, credit to MAPI,
    "לא לשימוש מסחרי" (not for commercial use) watermark, prominent notice that
    products were provided courtesy of MAPI, no printing beyond screenshot,
    hosting only in Israel (Nimbus AWS/GCP or own premises) unless approved.
  - No transfer of rights or of the product to any other body without third-party
    licence approval; third parties wanting to work on MAPI products must buy
    the data directly from MAPI. No taking the product outside Israel without
    prior written approval. Changes to the product only under a commercial
    agreement, approved in advance in writing specifying the permitted change.
  - Attribution (exact, on any publication of the product or a product derived
    from it, together with the MAPI logo):
    > "© 2026 כל הזכויות שמורות למרכז למיפוי ישראל הודפס/פורסם בהיתר המרכז
    > למיפוי ישראל"
    ("© 2026 All rights reserved to the Israel Mapping Center; printed/published
    with the permission of the Israel Mapping Center" — year as printed in the
    document.)
  - Products carry embedded watermarks / dummy data for copyright protection.
- Publish permission service: anyone wanting to publish a MAPI product or part
  of it (literature/research, print, internet, other media) must apply; display
  is allowed **only after approval**, with MAPI copyright notice; some products
  require **royalties**, amount set in the approval/price quote:
  https://www.gov.il/he/service/license-for-advertising-product-survey-of-israel
  (accessed 2026-12-29). (Not applied for — out of scope.)
- Research/student route is also permission-based (discounted purchase, use only
  for the requested research/course, no unauthorised distribution, credit
  required): https://www.gov.il/BlobFolder/service/request-data-or-services/he/studentreq-new.pdf
  (accessed 2026-12-29). That form also notes cadastral (block/parcel) data can
  be downloaded free from Topocad.gov.il / Data.gov.il — i.e. the free route is
  via data.gov.il, where the **dataset's own licence** then governs (see §1);
  free download is not itself an open licence.
- A private-client licence PDF URL cited in that form
  (…/licenseuse/he/LicenseToUse_Termsofuse_prv.pdf) returned **404** on
  2026-12-29, so private/non-institutional terms are **unverified** beyond the
  publish-permission service above.
- Commercial: only via commercial agreement / royalties. Derivatives: only as
  approved in advance in writing. Redistribution/API: **not permitted** under
  the terms seen (view-only display, no public download, no transfer) — a core
  API serving MAPI polygons/aggregates derived from MAPI products is
  redistribution, not view-only display.
- Verdict: **restricted**. ⚠️ **Plain flag: the terms seen prohibit current
  aggregate/polygon redistribution through the core API without prior written
  MAPI permission (publish licence and/or commercial agreement, possibly with
  royalties).** Exception path: polygons obtained as a specific data.gov.il
  dataset under an open per-dataset licence (e.g. Other (Open)/CC BY) would be
  governed by that licence instead — that must be verified dataset by dataset,
  with provenance recorded; it cannot be assumed for MAPI/GovMap-sourced layers.

---

## Bottom line for core API aggregate redistribution

- CBS-sourced aggregates: permitted (commercial too), mind the attribution
  formula and its no-acknowledgement exception for extracted/aggregated data.
- over.org.il as a conduit: no terms, cite source, respect rate limits — but it
  does not clear the underlying rights.
- Tax Authority / nadlan.gov.il deal aggregates: **no verified permission**;
  only general gov.il terms located would require prior written consent for
  derivative publication. Needs written clarification before asserting legality.
- MAPI polygons/geodata: **restricted**; redistribution prohibited under terms
  seen without prior written permission/royalties, unless the specific layer
  came from a data.gov.il dataset whose own open licence is verified.
