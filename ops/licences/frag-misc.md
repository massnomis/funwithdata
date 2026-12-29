# Licence fragment — supermarket price feeds + Wikidata (accessed 2026-12-29)

Context assumed: ziondata non-commercial; supermarket prices redistributed via core API (latest prices); mapping locality outlines/names/attributes on public pages. Primary official sources only. No contacting, signups, spending, or live changes were done. This is research, not legal advice. Terms not seen are marked unverified, not asserted.

## Summary verdicts

| Source | Verdict |
|---|---|
| 1a. Chain price files published under חוק קידום התחרות בענפי המזון והפארם (price-transparency, §30) | **verified** — statutory free use, private or commercial, no attribution condition stated in the checked text |
| 1b. Open Israeli Supermarkets aggregator (website / `data.openisraelisupermarkets.co.il` API / Kaggle dataset / cleaned-linked data) | **unverified** — no API/data terms found on the pages checked (see below); do not rely on the aggregator layer as licensed until terms are seen. The underlying chain files remain covered by 1a if obtained directly from chains |
| 2a. Wikidata structured data (names/attributes, main/Property/Lexeme/EntitySchema namespaces) | **verified** — CC0 1.0, commercial + derivatives + redistribution allowed, no attribution required |
| 2b. OSM-derived locality outlines mixed into the same pages/API | **restricted** — ODbL: attribution + share-alike for derivative databases; this does **not** come from Wikidata's CC0 and must be kept legally distinct |
| 2c. Wikidata text outside structured-data namespaces | **restricted** — CC BY-SA 4.0 (not CC0) |

---

## 1. Israeli supermarket price-transparency feeds

### Legal basis (statutory, not a licence deed)

- Law: חוק קידום התחרות בענפי המזון והפארם, התשע"ד–2014 (Promotion of Competition in the Food and Pharma Sectors Law), Chapter ג' שקיפות מחירים, §30. Full updated text hosted on gov.il (Consumer Protection / food-sector law folder), accessed 2026-12-29:
  https://www.gov.il/BlobFolder/legalinfo/foodsectorlaw/he/foodlaw_%D7%97%D7%95%D7%A7%20%D7%A7%D7%99%D7%93%D7%95%D7%9D%20%D7%94%D7%AA%D7%97%D7%A8%D7%95%D7%AA%20%D7%91%D7%A2%D7%A0%D7%A3%20%D7%94%D7%9E%D7%96%D7%95%D7%9F%20%D7%95%D7%94%D7%A4%D7%90%D7%A8%D7%9D%20%D7%94%D7%AA%D7%A9%D7%A2%D7%93-2014%20%D7%9E%D7%A2%D7%95%D7%93%D7%9B%D7%9F%200725.pdf
  - §30(א): a large retailer (קמעונאי גדול) must publish to the public on the internet, separately for each store, the current total price of every product it sells, updated no later than one hour after the till update.
  - §30(ב): publication in a machine-readable file, in a way that allows, among other things, ongoing up-to-date comparison of product and basket prices in its stores and other large retailers' stores; the retailer gives the regulator the URL and the regulator publishes links to all such sites.
  - §30(ד): publication includes (1) list of products usually/seasonally sold and in stock near publication time, (2) product prices including prices for different consumer types, (3) special sales/promotions/discounts with conditions and expiry.
  - **§30(ה) — the reuse grant, verbatim:** "כל אדם רשאי לגשת לפרסום, למידע ולנתונים הכלולים בו לפי סעיפים קטנים (א) ו-(ד), ולהשתמש בהם, באופן חופשי ובלא תמורה, לצרכים פרטיים או מסחריים" — any person may access the publication, the information and the data in it under §30(א)/(ד), and use them freely and without payment, for private or commercial purposes. The minister, with the finance minister's approval, may make provisions to ensure this subsection is carried out.
  - §30(ו): minister sets rules on manner of publication, data published, update frequency, and access.
- Regulations: תקנות קידום התחרות בענף המזון (שקיפות מחירים), התשע"ה–2014, made under §30(ד),(ה),(ו) and §52. Text checked via Nevo's reproduction (updated to 27-08-2025; Nevo is not the official host — flagged as such), accessed 2026-12-29: https://www.nevo.co.il/law_html/law01/501_131.htm
  - Reg 2: publish store file + per-store products/prices file + promotions file, uniform structure, XML.
  - Reg 3: full files daily before opening; updates within an hour of till changes.
  - Reg 4 (access): files downloadable in XML, Excel, Gzip and Deflate and printable; "כל גולש יוכל לשלוף כל קובץ באופן שוטף" (any surfer may routinely retrieve any file), with sufficient computer capacity; site availability at least 99.5%.
  - Reg 5: retailer keeps files 3 months.
- The gov.il price-transparency index page itself (https://www.gov.il/he/departments/legalInfo/cpfta_prices_regulations , URL as cited by the aggregator repo and §30(ב) mechanism) returned no extractable text via browser.open on 2026-12-29, so its current contents were **not** verified here; the statute PDF on gov.il was read directly.

### Terms applied to ziondata's use

- **Licence name:** none — statutory permission (§30(ה)), not CC/ODbL-style licence. No deed, no version.
- **Commercial use:** expressly allowed ("לצרכים פרטיים או מסחריים"), so non-commercial ziondata use is inside the grant a fortiori.
- **Derivatives:** comparison of product/basket prices across stores/chains is the stated purpose of the machine-readable publication (§30(ב)); basket totals/comparisons derived from the files are "use" of the data under §30(ה). No share-alike condition stated.
- **Attribution exact:** no attribution wording or condition is stated in §30(ה) or in the regulations checked. Crediting chain + file date on pages/API is good practice for trust/freshness, but on the checked text it is not a legal condition. (Per-chain website terms, if any, were not checked and are not asserted; they would need separate checking if relied on, and their interaction with §30(ה) is a legal question not answered here.)
- **Redistribution / API limits:** §30(ה) grants access + free use without payment; it does not use the words "redistribute" or "sublicense", and no API rate limit, volume cap, or no-redistribution clause appears in the statute/regulations checked. Serving latest prices via ziondata's own core API is a use of the data for price comparison, squarely within the §30(ב) purpose. Caveats that remain on the face of the text: (i) the grant covers only the §30(א)/(ד) publication data of large retailers — not other chain website content (images, marketing copy, non-mandated fields); (ii) the minister may make provisions under §30(ה)/(ו), so the position should be re-checked if regulations change; (iii) accuracy/freshness presentation is ziondata's responsibility — the law penalises the retailer for misleading publication (§31/§33), it does not warrant the data to reusers.
- **Verdict 1a: verified** for direct chain files → core API latest prices (non-commercial or commercial), evidence §30(א),(ב),(ד),(ה) above.

### Aggregator layer — Open Israeli Supermarkets

Checked 2026-12-29:
- GitHub organisation page https://github.com/OpenIsraeliSupermarkets — describes scraping every chain, parsing, daily Kaggle dataset, and a live public API at data.openisraelisupermarkets.co.il / website openisraelisupermarkets.co.il; **no licence or API terms stated on that page**.
- Scraper repo https://github.com/OpenIsraeliSupermarkets/israeli-supermarket-scarpers — GitHub reports Licence: "Other (NOASSERTION)"; a `LICENSE.txt` file exists in the root listing but its contents were not read in this pass, so the code licence is **not asserted** here. Code licence ≠ data/API terms in any case.
- API root https://data.openisraelisupermarkets.co.il/ — returned only `{"message":"Data Playground API","status":"healthy","version":"1.0.0"}`; no terms.
- Website https://www.openisraelisupermarkets.co.il/ — no extractable text via browser.open; terms, if any, not seen.
- Kaggle dataset terms: not checked (would need the dataset page; no signup was done).

- **Verdict 1b: unverified.** What was checked is listed above; no aggregator API/data licence, attribution rule, rate limit, or redistribution term was found on those pages. Safe posture: treat the aggregator as a convenience mirror only — the verified right is §30(ה) over the chains' own files; cleaned/linked/enriched aggregator output (schema linking, address resolution, product matching per the org page) may carry the aggregator's own rights, which are unseen. Do not present aggregator terms as known.

---

## 2. Wikidata (+ OSM outline distinction)

### Licence

- Wikidata:Licensing, accessed 2026-12-29: https://www.wikidata.org/wiki/Wikidata:Licensing
  - "All structured data (i.e. the main, Property, Lexeme, and EntitySchema namespaces) is released into the public domain under Creative Commons Zero. Text in other namespaces is copyrighted and available under the Creative Commons Attribution-ShareAlike 4.0 License."
  - "All data in Wikidata has a CC0 license… When any Wikidata user makes a contribution to Wikidata, that user applies a CC0 license to their contribution as a term of use of the Wikidata website."
- Wikidata:Copyright, accessed 2026-12-29: https://www.wikidata.org/wiki/Wikidata:Copyright — same split (structured data CC0; other-namespace text CC BY-SA; site Terms of Use/Privacy Policy also apply to site use).
- Wikidata:Data access, accessed 2026-12-29: https://www.wikidata.org/wiki/Wikidata:Data_access — "All that data is licensed CC0, 'No rights reserved', for the public domain."
- CC0 1.0 deed (Creative Commons), accessed 2026-12-29: https://creativecommons.org/publicdomain/zero/1.0/
  - "You can copy, modify, distribute and perform the work, even for commercial purposes, all without asking permission."
  - Other information: patent/trademark rights and others' rights (e.g. publicity/privacy) are not affected by CC0; no warranties; do not imply endorsement by the author/affirmer. The deed itself is not the legal instrument (legal code controls).

### Terms applied to ziondata's use

- **Licence name:** Creative Commons Zero (CC0 1.0 Universal), public-domain dedication, for structured data only.
- **Commercial use:** allowed (deed, above) — non-commercial use clearly inside.
- **Derivatives / redistribution:** copy, modify, distribute allowed without permission; no share-alike, no copyleft on ziondata's own collection. Locality names/attributes taken as structured statements/labels are CC0; do not extend CC0 to linked media or to Wikipedia/other-namespace text, which is CC BY-SA 4.0.
- **Attribution exact:** none required. Wikidata:For developers/Best practices, accessed 2026-12-29: https://www.wikidata.org/wiki/Wikidata:For_developers/Best_practices — "Wikidata is provided free of charge and with no attribution required under CC-0. While not required, crediting Wikidata as your data source is greatly appreciated." Suggested exact phrases include "Data from Wikidata", "Source: Wikidata", "Powered by Wikidata". Logo use must not imply endorsement by Wikidata/Wikimedia Foundation.
- **Redistribution / API limits (access, not licence):** best-practices page asks for a clear honest User-Agent, `Accept-Encoding: gzip`, not too many requests at once, stop for a while on HTTP 429 (see Retry-After), global Wikimedia API rate limits, lowest sensible timeout on the Query Service, and `maxlag` on the MediaWiki Action API. No numeric rate cap was stated on the pages checked, so none is asserted.
- **Verdict 2a: verified** for structured locality names/attributes on public pages and via API.

### OSM-derived outlines — separate, restricted

Wikidata's CC0 does **not** cover geometry that actually comes from OpenStreetMap. If locality outlines/polygons are OSM-derived (directly, or via a Wikidata-linked OSM relation), the OSM terms govern that part:

- OpenStreetMap Copyright and License, accessed 2026-12-29: https://www.openstreetmap.org/copyright/en
  - OSM data is licensed under the Open Data Commons Open Database License (ODbL) by the OpenStreetMap Foundation: "You are free to copy, distribute, transmit and adapt our data, as long as you credit OpenStreetMap and its contributors. If you alter or build upon our data, you may distribute the result only under the same license."
  - Required: display the attribution notice **and** make clear the data is available under the ODbL; if distributing OSM in data form, name and link directly to the licence.
- OSMF Attribution Guidelines, accessed 2026-12-29: https://osmfoundation.org/wiki/Licence/Attribution_Guidelines
  - Attribution must be to "OpenStreetMap" and make clear the data is under the ODbL (e.g. linking "OpenStreetMap" to openstreetmap.org/copyright); "© OpenStreetMap contributors" / "© OpenStreetMap" are acceptable historical forms; qualified credit such as "Map data from OpenStreetMap" is allowed.
  - Databases: include attribution + ODbL text or link in the database/derivative/collective database, where users would look (readme, data, or metadata). Interactive maps: credit typically in a corner of the map, visible without interaction (limited fade/collapse safe harbours).
  - Guidelines are a safe harbour, not a substitute for the ODbL legal text.
- **Commercial use:** ODbL as summarised by OSMF does not bar commercial use; the conditions are attribution + share-alike on distribution of altered/built-upon data (derivative databases only under ODbL). That share-alike is the restriction to design around: keep OSM outlines in a clearly attributed, ODbL-licensed layer, and do not claim the combined locality dataset is CC0. CC0 Wikidata attributes joined onto OSM geometry do not relicense the geometry, and ODbL geometry does not encumber the CC0 attributes as such — but a publicly distributed combined database containing the OSM-derived outlines must satisfy ODbL for that database.
- **Verdict 2b: restricted** (usable on public pages/API with attribution + ODbL share-alike for the outline/derivative-database part). Provenance per outline (Wikidata-only vs OSM-derived) was not audited here and must be known per record before labelling any outline CC0.

## Open items / not checked

- Aggregator (Open Israeli Supermarkets) API/website/Kaggle terms and scraper `LICENSE.txt` contents: unverified (pages checked listed in 1b).
- Per-chain website terms and any ministerial provisions under §30(ה)/(ו) beyond the 2014 regulations checked: not checked.
- gov.il price-transparency index page contents: fetch returned no extractable text on 2026-12-29.
- Whether any specific ziondata locality outline is OSM-derived vs Wikidata-only: provenance audit still needed.
- Wikimedia site Terms of Use (referenced by Wikidata:Copyright): not read in this pass; data licence above is unaffected on the pages checked.
