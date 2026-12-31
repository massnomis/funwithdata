/* Nadlan: static site. Data comes from ../data/*.json, built by tools/build_data.py.
   No server, no tracking, no map tiles from a third party (maps draw on a plain background). */
(() => {
  "use strict";

  // Canonical green -> red shading, solid fills (opacity 1, no half-shading).
  // Cheaper / falling / below-national is green; dearer / rising / above is red.
  const RAMP = ["#0f7a45", "#8cc63f", "#f2c14e", "#ef8a4c", "#d63b3b"];
  const SOLID_OPACITY = 1;
  const SERIES_COLORS = ["#5fb3ad", "#e8895c", "#a98ae0", "#d4bd4a"];
  const BLANK_STYLE = {
    version: 8,
    sources: {},
    layers: [{ id: "bg", type: "background", paint: { "background-color": "#1b1d1a" } }],
  };
  const ISRAEL_BOUNDS = [[34.2, 29.45], [35.95, 33.35]];

  const S = { meta: null, towns: [], byCode: new Map(), series: {}, idx: {}, national: [], nationalByYear: new Map(), hoods: null, shapes: null, shapesUnavailable: false, amenities: null, hoodExtra: null, maps: [], scale: null };

  /* ---------- helpers ---------- */
  const $ = (sel, root = document) => root.querySelector(sel);
  const esc = (s) => String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
  const ils = (n) => (n == null ? "—" : (isHe() ? "\u2066" + Math.round(n).toLocaleString("en-US") + " ₪\u2069" : "₪" + Math.round(n).toLocaleString("en-US")));
  const ppmFmt = (n) => (n == null ? "—" : ils(n) + (isHe() ? " למ\"ר" : "/m²"));
  const num = (n) => (n == null ? "—" : Math.round(n).toLocaleString("en-US"));
  const pct = (p) => (p == null ? "—" : `${p > 0 ? "+" : ""}${p.toLocaleString("en-US", { maximumFractionDigits: 1 })}%`);
  const pctClass = (p) => (p == null ? "" : p > 0 ? "up" : p < 0 ? "down" : "");
  /* ---------- i18n (Phases 1-3: all visitor surfaces) ----------
     Dictionary keyed by surface; en/he key sets must match exactly
     (pinned by tests/test_i18n.py). Phase 2 added estimate, parcel
     and a Hebrew About summary (full About stays English, labelled);
     Phase 3 adds analyst, watchlist and saved searches. English
     analyst values keep their Hebrew glosses verbatim, so the
     English UI is unchanged; Hebrew values are the full text.
     Language: ?lang=he (shareable) wins, then localStorage, else
     English. A Hebrew browser gets a dismissible suggestion banner,
     never an auto-switch. */
  const STR = {
    en: {
      "brand.sub": "Israel sale prices", "nav.skip": "Skip to content", "nav.menu": "Menu",
      "nav.main": "Main", "nav.explore": "Explore", "nav.tools": "Tools", "nav.aboutData": "About & data",
      "nav.streets": "Hot streets", "nav.home": "Map & towns", "nav.rankings": "Town rankings",
      "nav.compare": "Compare towns", "nav.estimate": "Estimate a home price",
      "nav.analyst": "Investment analysis", "nav.parcel": "Sales on one plot", "nav.about": "About the data",
      "nav.findTown": "Find a town", "nav.langToggle": "עברית", "nav.langToggleLabel": "Switch to Hebrew",
      "banner.text": "This site is also available in Hebrew.", "banner.switch": "עברית", "banner.dismiss": "Dismiss",
      "title.default": "Nadlan · What homes in Israel sold for",
      "trust.label": "Data trust summary",
      "trust.sourceLabel": "Source:", "trust.source": "Israel Tax Authority deal records (gov.il), via over.org.il",
      "trust.asOf": "Data as of:", "trust.latestFullYear": "latest full year {year}",
      "trust.coverageLabel": "Coverage:",
      "trust.coverage": "{rel} of {tot} towns have a figure (5+ sales; under 10 flagged, not ranked; reliable at {min}+); neighbourhoods at {hoodMin}+ sales",
      "thin.badge": "few sales", "thin.sub": "{sales} · median {median}",
      "exp.thinLegend": "Muted + dashed outline = under 10 sales, not ranked.",
      "exp.thinNote": "Not ranked: {towns} under 10 sales.",
      "rank.thinCount": "{ranked} ranked · {thin} few-sales below",
      "rank.thinH": "Few sales, not ranked",
      "rank.thinNote": "Under 10 clean sales in {year}, records to {date}. Middle half shown, name order — no price order implied.",
      "rank.noneRanked": "No town here has 10+ sales.",
      "cmp.window": "{year} figures unless shown otherwise. Records to {date}.",
      "town.answerThin": "{name}: middle half of {year} sales: {range}/m²",
      "town.answerThinOne": "{name}: {year} sales: {range}/m²",
      "town.answerThinSub": " · {sales} · median {median}",
      "town.statRange": "Middle half ₪/m², {year}",
      "est.thinTown": "Only {sales} in {year} — weak median base.",
      "trust.caveatLabel": "Caveat:",
      "trust.caveat": "declared closed sale prices, not asking prices; a median is not an appraisal",
      "trust.official": "Official source: nadlan.gov.il",
      "trust.closedOnly": "Closed deals only — asking prices are not closing prices",
      "trust.shapesUnavailable": "Town and neighbourhood outlines are unavailable right now, so maps show no shaded areas. The figures below are unaffected.",
      "common.tryAgain": "Try again", "common.method": "Method", "common.unknown": "unknown",
      "fresh.dealsThrough": "Deals recorded through {date}",
      "fresh.rebuilt": "site rebuilt {date} ({days} ago)",
      "sample.reliable": "reliable figure ({n} clean sales)",
      "sample.care": "based on only {n} sales — treat with care, a few unusual sales can move this median a lot",
      "hood.last12": "last 12 months", "hood.recordsTo": "records to {date}",
      "hood.tooFew": "Too few sales ({n}) for a figure — at least {min} are needed, so none is shown.",
      "hood.medianLine": "Median {ppm} · {n} sales · last 12 months",
      "bench.benchmark": "Benchmark", "bench.medianPpm": "Median ₪/m²", "bench.change1y": "1-year change",
      "bench.vsIt": "This place vs it", "bench.notShownFew": "not shown: too few sales",
      "bench.thisPlace12": "This place (last 12 months) · {n} sales",
      "bench.city": "City · {name} (whole town, {year})", "bench.israel": "Israel (latest full year {year})",
      "map.couldNotStart": "The map could not start on this device, so no shaded areas are drawn. The figures and lists on this page still work.",
      "metric.ppm": "Median price per m²", "metric.ppmDir": "Green = cheaper ₪/m² · Red = dearer ₪/m²",
      "metric.chg1": "Change, one year", "metric.chg5": "Change, five years",
      "metric.fallingRising": "Green = falling prices · Red = rising prices",
      "metric.vsnat": "Against the national median",
      "metric.vsnatDir": "Green = below the national median · Red = above it",
      "metric.sales": "How many sales",
      "metric.salesDir": "Red = fewer sales · Green = more sales (more sales = greener, more reliable)",
      "exp.mapLabel": "Interactive map of towns", "exp.options": "Map options", "exp.layers": "Map layers",
      "exp.filters": "Filters", "exp.year": "Year", "exp.minSales": "Minimum sales",
      "exp.figureOnly": "Towns with a figure only (5+ sales)", "exp.districts": "Districts", "exp.regions": "Regions", "exp.subdistricts": "Subdistricts",
      "region.north": "North (incl. Haifa)", "region.centre": "Centre (incl. Tel Aviv)", "region.jerusalem": "Jerusalem", "region.south": "South", "region.js": "Judea and Samaria",
      "exp.findTools": "Find & tools", "exp.findTown": "Find a town", "exp.typeName": "Type a name",
      "exp.reset": "Reset", "exp.csv": "Export CSV", "exp.full": "Full screen",
      "exp.loadingFigures": "Loading map figures…",
      "exp.loadingPanel": "Loading map figures… The national answer above is ready; town shading follows.",
      "exp.noFigure": "no figure", "exp.salesFew": "{n} sales · few sales", "exp.townsCount": "{n} towns",
      "exp.backTo": "← Back to {name}",
      "exp.greyLegend": "Grey = no figure / too few sales to rank. Values are in the panel and list, not colour alone.",
      "exp.compare": "Compare", "exp.pickFour": "pick up to four towns", "exp.compareN": "Compare {n} →",
      "exp.topInView": "Top in this view",
      "exp.topHint": "{label}, {year}, records to {date}. Click a town on the map for its figures.",
      "exp.noMatch": "No towns match these filters.", "exp.closeTown": "Close town",
      "exp.fewNotRanked": " · few sales, not ranked", "exp.townPage": "Town page →",
      "exp.removeCompare": "Remove from compare", "exp.addCompare": "Add to compare",
      "exp.kvMedianPpm": "Median ₪/m²", "exp.kvMedianPrice": "Median price", "exp.kvCleanSales": "Clean sales",
      "exp.kvChg1": "Change, 1 year", "exp.kvChg5": "Change, 5 years", "exp.kvVsIsrael": "Against Israel",
      "exp.hoodsLoading": "Neighbourhood shading is loading…",
      "exp.hoodsShaded": "{n} neighbourhoods shaded on the map. Click one to see it.",
      "chart.empty": "Not enough sales to draw this line.",
      "chart.aria": "Line chart of price per square metre over time",
      "common.scrollableTable": "Scrollable table", "common.median": "Median", "common.israel": "Israel",
      "home.h1": "What homes in Israel sold for",
      "home.lede": "Median price per square metre for every town and neighbourhood with enough sales, built from the Tax Authority's public deal records. Pick a layer, a year and filters, then click any town.",
      "home.heroAnswer": "{ppm} national median, {year} · {n} towns with a figure (5+ sales, reliable at {min}+; under 10 not ranked) · records to {date}",
      "home.closedOnly": "Closed deals only: asking prices are not closing prices.",
      "home.searchTown": "Search a town", "home.searchPlaceholder": "Search a town, e.g. Haifa or חיפה",
      "home.go": "Go", "home.hotTitle": "Hot streets & Sexy Neighbourhoods",
      "home.hotText": "The dearest streets in Tel Aviv — or the top 50 nationwide — drawn on the map, green for cheaper, red for dearer, with the sales behind each figure.",
      "home.seeStreets": "See top streets →", "home.mapH": "Town and neighbourhood map",
      "home.mapCredit": "Map: OpenFreeMap, © OpenMapTiles, © OpenStreetMap contributors. Town outlines: Central Bureau of Statistics municipalities.",
      "home.statMedianPpm": "Median price per m², {year}",
      "home.statOnYear": "{pct} on {year} · all of Israel",
      "home.statMedianPrice": "Median sale price, {year}",
      "home.statTypicalSize": "median typical size {n} m²",
      "home.statCleanSales": "Clean sales, {year}",
      "home.statCleanSub": "after removing partial shares and non-homes",
      "home.statTowns": "Towns with a figure",
      "home.statTownsSub": "5+ sales in {year}; {n} reliable ({min}+), {thin} few-sales (under 10)",
      "home.nationalH": "National price per m²",
      "home.nationalSub": "Median with the middle half of sales shaded, {from} to {to}.",
      "home.highestH": "Highest price per m²",
      "home.highestSub": "Towns with 10+ clean sales in {year}, records to {date}, typical homes (median up to 250 m²). Large/plot-like-home towns are labelled in rankings, not ranked here.",
      "home.allRankings": "All town rankings →",
      "home.risesH": "Biggest rises over five years",
      "home.risesSub": "Median ₪/m² {year} vs {base}. Only towns with 20+ sales both years and similar home size are ranked. Records to {date}.",
      "home.riseDetail": "{n1} sales at {a1} m² → {n2} at {a2} m²",
      "home.mapFailed": "Map figures did not load. The national answer above still stands.",
      "town.quartersH": "Last {n} quarters",
      "town.quartersSub": "Median ₪/m² per quarter, whole-unit sales. Quarters with fewer than {min} sales are left out, so the line joins what remains.",
      "town.quarterByQuarter": "Quarter by quarter", "town.quarter": "Quarter", "town.sales": "Sales",
      "town.toDate": "(to {date})",
      "town.quartersNote": "The newest quarter is partial. Plain medians, not adjusted for size, age or location.",
      "town.rentH": "Rent and yield",
      "town.rentSub": "Last 12 months, from the Tax Authority figures. Averages of rented homes.",
      "town.rentMonth": "Average rent a month", "town.rentAllSizes": "all apartment sizes",
      "town.rentChange": "Rent, change on the year before", "town.rentChangeSub": "average monthly rent",
      "town.grossYield": "Gross rental yield",
      "town.grossYieldSub": "rent {rent}/mo × 12 ÷ median price {price}{extra}, before costs",
      "town.pipelineYield": "Pipeline yield index",
      "town.pipelineYieldSub": "published by the data pipeline on a different basis — it does not reconcile with rent × 12 ÷ median above, so the two are shown separately and only the gross yield is ranked",
      "town.apartment": "Apartment", "town.roomsN": "{n} rooms",
      "town.rentNote": "Not adjusted for size, age or location; rented homes are not the same homes that sold, and the rent sample size is not published in the bundled file.",
      "town.floorH": "By floor",
      "town.floorSub": "Apartments with one recorded floor, GovMap deal records ({n} used). Medians cover {years}.",
      "town.floorRecords": "the records", "town.floorCol": "Floor",
      "town.withinBuilding": "Within the same building", "town.buildings": "Buildings",
      "town.floorNote": "\"Within the same building\" compares each sale with the other sales in its building in the same year, so what the building shares is set aside. Blank where there are too few sales. Associations, not causes.",
      "town.clusterH": "Socio-economic cluster",
      "town.clusterSub": "CBS, {year} list. 1 is the lowest, 10 the highest.",
      "town.clusterMissing": "Not in the CBS {year} list. That list covers localities and local councils, not cities.",
      "town.of10": "of 10", "town.clusterNote": "A cluster describes the place, not the homes in it.",
      "town.roomsH": "By number of rooms",
      "town.roomsSub": "{year}, whole-unit sales. Bands with fewer than {min} sales are left out.",
      "town.roomsCol": "Rooms", "town.medianPrice": "Median price", "town.medianSize": "Median size",
      "town.roomsNote": "Plain medians, not adjusted for size, age or location. For an adjusted figure, use the",
      "town.estimateLink": "estimate",
      "town.nearbyH": "Nearby",
      "town.nearbySub": "Mapped points counted from OpenStreetMap, straight-line from the town centre.",
      "town.what": "What", "town.within1": "Within 1 km", "town.within3": "Within 3 km",
      "town.nearbyNote": "Counts of mapped points, not of quality. Coverage differs between towns, so compare with care.",
      "town.noMedian": "{name}: no median price is published for {year}. Fewer than 5 clean sales, so nothing is shown.",
      "town.noMedianTrust": "Period: {year} · {n} clean sales · records to {date} · reliability: no figure — fewer than 5 clean sales. Source: {source}.",
      "town.relCurrent": "{sample} in {year}, the latest full year",
      "town.relReference": "reference only — {sample} in {year}, but not the latest full year, so this town is not ranked on it",
      "town.relTooFew": "reference only — too few sales in {year} to rank this town",
      "town.spread": " The middle half of sales fell between {lo} and {hi} per m².",
      "town.answer": "{name}: homes sold for a median of {ppm} in {year}",
      "town.answerChg": " — {pct} on {year}", "town.answerVs": ", {pct} vs the Israel median",
      "town.answerSales": " · {n} clean sales",
      "town.answerFew": " · too few sales to rank, shown for reference only",
      "town.trustLine": "Based on {n} clean sales in {year} · records to {date} · reliability: {rel}.{spread} Source: {source}; closed deals only, not asking prices.",
      "bench.h": "Benchmarks",
      "bench.sub": "This place against its district and the country. This place and Israel: {year}; district towns: each at its latest full year.",
      "bench.where": "Where",
      "bench.notShownBoth": "not shown: needs 5+ clean sales in both years",
      "bench.thisPlace": "This place · {name}",
      "bench.thisPlaceSales": " ({n} clean sales{care})",
      "bench.onlyFewCare": " — only a few, treat with care",
      "bench.tooFewRank": " (too few sales to rank)",
      "bench.districtRow": "District · {name} (median of {n} towns with a figure (5+ sales each))",
      "bench.district": "District",
      "bench.districtMissing": "Not shown: fewer than 5 towns in this district have a figure.",
      "bench.israelSales": "Israel ({n} clean sales)",
      "bench.note": "The district row is the middle of town medians in that district (each town at its latest full year), not a district-wide deal median. Each town counts once, including small-sample towns (5-29 sales), so treat the district row with the same care; towns with fewer than 5 clean sales are left out.",
      "town.sizeH": "By home size",
      "town.sizeSub": "{year}, whole-unit sales by floor area. Bands with fewer than {min} sales in this town are left out.",
      "town.sizeBand": "Size band",
      "town.sizeNone": "No size band here has {min} or more sales in {year}, so none is shown.",
      "town.sizeNote": "Plain medians, not adjusted for size, age or location.",
      "town.mapCrumb": "Map", "town.compareOther": "Compare with another town", "town.print": "Print report",
      "town.flagNoMedian": "No median price is published for this town.",
      "town.flagFew": "Too few sales in {year} to rank this town (fewer than 5 clean sales). The figure below is shown for reference only.",
      "town.statPpm": "Median price per m², {year}", "town.middleHalf": "middle half {lo} to {hi}",
      "town.statPrice": "Median sale price, {year}",
      "town.typicalSize": "typical size {n} m²",
      "town.largeHomes": " — large or plot-like homes, so ₪/m² is not comparable with apartment towns",
      "town.statChg": "Change, {from} to {to}",
      "town.chgNotShown": "not shown: both years need at least 5 clean sales",
      "town.chgYoy": "median ₪/m², year on year", "town.statChg5": "Change over five years",
      "town.chg5Sub": "{from} to {to}, median ₪/m²",
      "town.chg5NotRanked": " — not ranked: {n1} sales at {a1} m² then, {n2} at {a2} m² now, so the mix changed too much to read as a price change",
      "town.statVsNat": "Against the national median",
      "town.vsNatSub": "{year} · all of Israel {ppm}",
      "town.statSales": "Clean sales, {year}",
      "town.ytdSoFar": "{year} so far: {ppm}", "town.homesOnly": "homes only, full sales",
      "town.chartH": "Price per m² over time",
      "town.chartPartial": "The last point, {year}, is a partial year (records to {date}) and can move as more deals are recorded; earlier points are full years.",
      "town.chartFewYears": "Few years have enough sales here to draw a long line.",
      "town.hoodsH": "Neighbourhoods",
      "town.hoodsSub": "Shaded solid green to red by median ₪/m², last 12 months: green = cheaper, red = dearer. Grey = fewer than {min} sales, no figure. Coverage: {rel} of {all} neighbourhoods here have a figure; the rest are shown without one, never guessed. Click one to see it.",
      "town.hoodMapLabel": "Map of neighbourhoods in {name}",
      "town.hoodLegend": "· green = cheaper, red = dearer, within {name}, neighbourhoods with a figure only ·",
      "town.hoodLegendGrey": "grey = too few sales, no figure",
      "town.hoodNoneColoured": "No neighbourhood here has {min}+ sales, so none is coloured.",
      "town.hoodSelect": "Select a neighbourhood on the map, or pick one below.",
      "town.tooFewSales": "too few sales",
      "town.noHoodMap": "No neighbourhood map is published for this town.",
      "town.townFigureAbove": "Its town-wide figure is shown above.",
      "town.allYears": "All years for {name}", "town.year": "Year", "town.sample": "Sample",
      "town.partial": "(partial)", "town.partialYear": "partial year", "town.reliable": "reliable",
      "town.fewCare": "few — care", "town.tooFew": "too few", "town.noYears": "No published years.",
      "town.basedNote": "Based on declared sale prices for homes. Closed deals only — asking prices are not closing prices. Partial shares, parking, storage and business premises are left out.",
      "town.methodLimits": "Method & limitations",
      "town.printLine": "{name}. Median declared sale prices from the Israel Tax Authority's public deal records, processed by this site. Records to {date}. Not an appraisal.",
      "town.nearbyPoints": "Nearby, mapped points", "town.km1": "1 km", "town.km3": "3 km",
      "streets.title": "Hot streets", "streets.h1": "Hot streets",
      "streets.lede": "The dearest streets by median ₪/m², drawn on the map. <strong>Green = cheaper, red = dearer</strong>, within the streets shown — and every figure is in the list and panel, not colour alone.",
      "streets.town": "Town", "streets.which": "Which streets",
      "streets.inTown": "Streets in {name}", "streets.top50": "Top 50 nationwide",
      "streets.heat": "Sexy Neighbourhoods heat underlay", "streets.heatTownView": " (town view)",
      "streets.mapLabel": "Map of ranked streets",
      "streets.loadingFigures": "Loading street figures…",
      "streets.tapHint": "Tap a street line, a dot, a rank badge or a row below for its figures and recent sales.",
      "streets.top50H": "Top 50 streets nationwide", "streets.rankedIn": "Ranked streets in {name}",
      "streets.dearestFirst": "Dearest first. Tap a row to zoom to that street.",
      "common.loading": "Loading…",
      "streets.sexyH": "Sexy Neighbourhoods · {name}",
      "streets.sexySub": "Median ₪/m², last 12 months, dearest first. Green = cheaper, red = dearer on the heat underlay.",
      "streets.sexyNone": "No neighbourhood in {name} has {min}+ sales in the last 12 months, so none gets a figure.",
      "streets.greyBelow": "Grey = too few sales, no figure: {n} neighbourhood{s} under {min} sales {isAre} shaded grey on the underlay and left out of this ranking.",
      "streets.recentH": "Recent sales on this street", "streets.date": "Date", "streets.address": "Address",
      "streets.rooms": "Rooms", "streets.price": "Price",
      "streets.rankNation": "#{rank} nationwide", "streets.rankIn": "#{rank} in {name}",
      "streets.salesWindow": "Sales in window", "streets.middleHalf": "Middle half ₪/m²",
      "streets.vsTown": "vs town median", "streets.vsHood": "vs neighbourhood",
      "streets.notPlaced": "This street's sale parcels have no outline on file, so it is ranked in the list but not drawn on the map.",
      "streets.heatNote": "Sexy Neighbourhoods heat: green = cheaper, red = dearer within {name}; grey = fewer than {min} sales, no figure.",
      "streets.legendDir": "Green = cheaper ₪/m² · Red = dearer ₪/m², within the streets shown. Scale runs from the 5th to the 95th percentile of the streets shown; streets beyond either end clamp to the end colour. Numbers mark the top 10.",
      "streets.legendGrey": "Grey neighbourhoods = too few sales, no figure.",
      "streets.legendNone": "No ranked streets to colour.",
      "streets.notOnMap": " · not on map", "streets.salesSuffix": "· {n} sales",
      "streets.caption": "Last {months} months of sales to {date} · only streets with at least {min} sales are ranked · each line is fitted through the centres of the sale parcels (the dots), not a surveyed street centreline, and breaks across long gaps with no sales · {placed} of {total} ranked streets are placed on the map.",
      "streets.buildingCaption": "Street figures are being built from the deal records and are not published yet. Sexy Neighbourhoods below already works: median ₪/m², last 12 months, at least {min} sales, records to {date}.",
      "streets.buildingEmpty": "Hot streets data is being built — no street ranking is published yet, so none is shown. The Sexy Neighbourhoods ranking below is live.",
      "streets.buildingH": "Being built",
      "streets.buildingPanel": "The street ranking is being built from the Tax Authority deal records. Until it is published, this page shows the Sexy Neighbourhoods heat for {name} — turn the underlay on above, or tap a neighbourhood below.",
      "streets.noneNation": "No street nationwide meets the minimum yet.",
      "streets.noneTown": "No street in {name} has at least {min} sales with an address in the last {months} months, so no street is ranked here. Sexy Neighbourhoods below still applies.",
      "streets.noneWindow": "No ranked streets in {name} in this window.",
      "streets.loadFailCaption": "Street figures for this town could not be loaded. Sexy Neighbourhoods below still works.",
      "streets.loadFailEmpty": "This town's street file did not load, so no ranking is shown rather than a guessed one.",
      "rank.title": "Town rankings", "rank.h1": "Town rankings",
      "rank.lede": "Towns with 10+ clean sales in {year} are ranked, records to {date}; 5–9 are listed below, not ranked. Five-year moves rank only comparable towns (20+ sales both years, similar home size); others sit below, greyed. “Large homes” towns (typical sale over 250 m²) are not comparable with apartment towns.",
      "rank.sortBy": "Sort by", "rank.district": "District", "rank.allDistricts": "All districts", "rank.region": "Region", "rank.allRegions": "All regions", "rank.subdistrict": "Subdistrict", "rank.allSubdistricts": "All subdistricts",
      "rank.townsCount": "{n} towns", "rank.caption": "Towns, ranked by price", "rank.town": "Town",
      "rank.typicalSize": "Typical size", "rank.y1": "1 year", "rank.y5": "5 years",
      "rank.sortPpmDesc": "Highest ₪/m²", "rank.sortPpmAsc": "Lowest ₪/m²",
      "rank.sortRise": "Biggest five-year rise (comparable towns)",
      "rank.sortFall": "Biggest five-year fall (comparable towns)", "rank.sortSales": "Most sales",
      "rank.largeHomes": "(large homes)",
      "rank.largeHomesTitle": "Typical sale over 250 m²: ₪/m² not comparable with apartment towns",
      "rank.fewTitle": "Fewer than 20 sales: changes can swing a lot",
      "rank.notComparable": "Not comparable: too few sales in one year, or typical home size changed too much",
      "rank.salesInYears": "{n1} sales in {y1}, {n2} in {y2}",
      "cmp.title": "Compare towns", "cmp.h1": "Compare towns",
      "cmp.lede": "Up to four towns on one chart, median price per m², from 2000.",
      "cmp.townN": "Town {n}", "cmp.none": "— none —", "cmp.pickOne": "Pick at least one town.",
      "cmp.caption": "Towns compared", "cmp.size": "Size", "cmp.sample": "Sample",
      "cmp.reliable": "reliable", "cmp.onlyCare": "only {n} sales — care", "cmp.fewSales": "few sales",
      "notFound.title": "Not found", "notFound.h1": "We could not find that place",
      "notFound.body": "Try the search box at the top, or <a href=\"#/\">go to the map</a>.",
      "search.searchingHoods": "Searching neighbourhoods…",
      "search.hoodFail": "Neighbourhood search did not load. Try a town name, or search again.",
      "search.noMatch": "No town or neighbourhood matches that name. Pick one from the list.",
      "gate.loading": "Loading figures…",
      "gate.failed": "These figures did not load. Check your connection, then try again.",
      "gate.town": "Town",
      "init.failedH": "Sale prices did not load",
      "init.failedBody": "Check your connection, then try again. The summary below is the last published figure. The figures come from Israel Tax Authority deal records; the official source is <a href=\"https://www.nadlan.gov.il/\" target=\"_blank\" rel=\"noopener noreferrer\">nadlan.gov.il</a>.",
      "footer.figures": "Figures are medians of declared sale prices from the Israel Tax Authority's public deal records (gov.il), processed by this site. Closed deals only — asking prices are not closing prices. Not an appraisal and not advice.",
      "footer.about": "About the data", "footer.method": "Method & limitations",
      "footer.official": "Official source: nadlan.gov.il",
      "val.h": "Statistical estimate from recorded deals", "val.label": "A statistical estimate from recorded deals, not an appraisal. It does not know the street, floor or condition.",
      "val.rooms": "Rooms", "val.built": "Year built", "val.range": "Range: {lo} to {hi}",
      "val.invalid": "Enter a size of 20 to 400 m², 1 to 10 rooms and a build year from 1900 to 2030.",
      "val.basisDistrict": "District-level estimate: this smaller town has no town effect of its own, so its district average is used.",
      "val.fit": "Fitted on {n} deals ({towns} towns with their own effect, district fallback for smaller towns), {from} to {to}. R² {r2}; on held-out sales the typical (median) miss was {err}%. Source: Tax Authority via nadlan.gov.il.",
      "val.otherH": "Another view: town median and comparable sales",
      "est.title": "Estimate a home price", "est.lede": "A rough figure from the town's median price per m² for {year}, scaled for size, age and new builds using the coefficients from our price model. It does not know the street, floor, condition, parking or balcony, so treat it as a starting point, not a valuation.",
      "est.town": "Town", "est.fewSales": " (few sales)",
      "est.size": "Size, m²", "est.yearBuilt": "Year built (optional)",
      "est.roomsOpt": "Rooms (optional)", "est.egYear": "e.g. 1995",
      "est.egRooms": "e.g. 3.5", "est.newBuild": "New or still under construction",
      "est.button": "Estimate", "pay.title": "Monthly payment",
      "pay.lede": "Uses the estimate above. Rate, down payment and term are your assumptions: set them to your bank's offer.", "pay.down": "Down payment, %",
      "pay.rate": "Interest rate, % a year", "pay.term": "Term, years",
      "est.resultFor": "Estimated sale price for {area} m² in {town}", "est.middleHalf": "Middle half of sales for this town: {lo} to {hi}",
      "est.tooFewTown": "This town has too few sales in {year} to give its own price, so the national median is used instead. Treat this as very rough.", "est.howH": "How the figure is made",
      "est.stepBase": "Start from the town median of {base} per m² ({year}), at a typical size of {size} m².", "est.stepSize": "Size: price rises with area, roughly with elasticity {el}. {area} m² vs {size} m² gives ×{factor}.",
      "est.stepAge": "Age: {detail}.", "est.stepAgeDetail": "{years} years old, {pct}% per decade gives ×{factor}",
      "est.stepAgeNone": "no build year given, so no age adjustment", "est.stepNew": "New or under construction: {detail}.",
      "est.stepNewDetail": "{pct}% gives ×{factor}", "est.stepNewNone": "not applied",
      "est.stepRange": "Range: the town's 25th to 75th percentile of ₪/m² for {year}.", "est.modelNote": "Price model R² {r2} on {n} sales (R² {r2b} using 2022 on). Associations from declared prices, not causes.",
      "pay.onLoan": "Monthly payment on a loan of {loan}", "pay.downLabel": "Down payment:",
      "pay.total": "Total repaid over {years}:", "pay.interest": "Of which interest:",
      "pay.excludes": "Excludes purchase tax, fees, insurance and lender limits on loan size and income. The rate is not a quote.", "est.conf": "Confidence: <strong>{level}</strong>, {note} in the last {w} months.",
      "est.confHigh": "High", "est.confMed": "Medium",
      "est.confLow": "Low", "est.confHighNote": "10 or more comparable sales",
      "est.confMedNote": "5 to 9 comparable sales", "est.confLowNote": "fewer than 5 comparable sales",
      "est.filterArea": "{lo} to {hi} m²", "est.filterRooms": "about {rm} rooms (±0.5)",
      "est.filterBuilt": "built {by} ±10 years", "est.compsH": "Comparable sales",
      "est.salesFrom": "Sales from the last", "est.monthsOption": "{m} months",
      "est.noComps": "No recorded sale in {town} matches {filter}, in the last {w} months.", "est.saveSearch": "Save this search",
      "est.compsSummary": "{sales} in {town} in the last {w} months, {filter}. Median price {med}, median ₪/m² {medPpm}.", "est.medTimes": "Median ₪/m² × {area} m²:",
      "est.weakGuide": "Fewer than five comparable sales, so the figures above are a weak guide. Try a longer window.", "est.compsFoot": "Newest {shown} of {total} shown. Records run to {date}. Medians are not adjusted for floor, condition or street.",
      "est.compsUnavailable": "Comparable sales are not available right now.", "est.parcelAria": "Parcel {id}: block {g}, parcel {h}",
      "save.saving": "Saving…", "save.saved": "Saved for {days}. <a href=\"#/saved?k={token}\">Open the saved search</a>. Anyone with that link can see it.",
      "save.failed": "Could not save: {err}", "sale.colDate": "Date",
      "sale.colPrice": "Price", "sale.colArea": "Area",
      "sale.colRooms": "Rooms", "sale.colBuilt": "Built",
      "sale.colPpm": "₪/m²", "sale.colParcel": "Parcel",
      "pcl.title": "Sales on one plot", "pcl.loading": "Loading the parcel index…",
      "pcl.loadFailH": "Parcel data did not load", "pcl.lede": "See the homes sold on one parcel. A parcel is named by its block (gush) and parcel number (helka), which appear on the land registry extract and on purchase contracts. Only whole-unit sales of residential property are listed.",
      "pcl.block": "Block (gush)", "pcl.parcel": "Parcel (helka)",
      "pcl.blockPh": "block number", "pcl.parcelPh": "parcel number",
      "pcl.lookup": "Look up", "pcl.addrSearch": "Search by address",
      "pcl.addrPh": "street, or street and number, in the town chosen above", "pcl.suggLabel": "Street suggestions",
      "pcl.enterBoth": "Enter both the block and the parcel number.", "pcl.lookingUp": "Looking up {town}…",
      "pcl.loadFailTown": "Could not load the parcel data for this town. {err}", "pcl.none": "No residential sale is recorded for block {g}, parcel {h} in {town}. Check the numbers on your land registry extract. A parcel with only commercial sales, or only part-share sales, shows as empty here.",
      "pcl.head": "Block {g}, parcel {h} · {town}", "pcl.medianPpm": "Median price per m²: {ppm}",
      "pcl.buildingsShare": "{buildings} share this block and parcel:", "pcl.buildingsNote": "The register lists addresses for the whole parcel, not for each sale, so a sale below cannot be tied to one of these buildings.",
      "pcl.addrInRegister": "Address in the register:", "pcl.noAddr": "The register gives no street address for this parcel.",
      "pcl.recentH": "Most recent sales", "pcl.unitCol": "Unit (sub-parcel)",
      "pcl.unitTitle": "Sub-parcel: the unit's number in the land registry", "pcl.foot": "The deal records give each sale's unit by its sub-parcel number, not an apartment number, and do not give the floor. The count covers every sale on this parcel. The table shows the {recent} most recent. Records run to {date}, from the Tax Authority's public deal records.",
      "pcl.addrHint": "Type part of an address or street to list the parcels that match.", "pcl.addrLoadFail": "Address data did not load. {err}",
      "pcl.noAddrMatch": "No parcel in this town has a register address containing “{q}”. {hint}", "pcl.hintLatin": "Street names in the register are in Hebrew — type the street in Hebrew, or the town name in English to list its streets.",
      "pcl.hintOnly": "Only parcels whose register entry has an address can be found this way.", "pcl.matchSummary": "{parcels} match{more}. Choose one to see its sales.",
      "pcl.matchMore": ", the 25 with most sales shown", "pcl.colAddr": "Address in the register",
      "pcl.colBlockParcel": "Block-parcel", "pcl.colSales": "Sales",
      "pcl.colMedianPpm": "Median ₪/m²", "pcl.liveChecking": "Checking the live service for every sale on this parcel…",
      "pcl.liveH": "Every sale on this parcel", "pcl.liveSummary": "{sales}{more}. Records to {date}. From the live service.",
      "pcl.liveMore": ", the newest {shown} shown", "pcl.liveFail": "The live service did not answer, so only the figures above are shown.",
      "about.h1": "About the data", "aboutSum.h": "Summary",
      "aboutSum.what": "This site shows median sale prices per m² for towns and neighbourhoods across Israel, Hot Streets and Sexy Neighbourhoods rankings, a rough home-price estimate, and the sales recorded on one parcel (block and parcel).", "aboutSum.source": "Every sale is a deal record published by the Israel Tax Authority (gov.il), copied for public use by over.org.il. Deals run from 1998 to {date}.",
      "aboutSum.closed": "Closed deals only: declared sale prices, not asking prices. A median is not an appraisal, a valuation or advice, and a declared price may not match the final price paid.", "aboutSum.counted": "Homes only (apartments, cottages and houses), whole properties only, and prices or sizes that are clearly wrong are removed — the clean sales behind each figure.",
      "aboutSum.reliable": "A town figure is published from 5 clean sales, called reliable only at {min}+. Below that it stays visible with a caution; under 5 is reference only. Under 10: marked few sales, shown as the middle half, not ranked.", "aboutSum.englishH": "The full explanation, in English",
      "aboutSum.englishNote": "The full method, limits, licence and attribution below are in English.",
      "sv.title": "Saved search",
      "sv.titlePlural": "Saved searches",
      "sv.noService": "Saved searches need the nadlan2 service, which is not set up for this site.",
      "sv.openFail": "This saved search could not be opened. It may have expired, or the service did not answer.",
      "sv.townFallback": "town {code}",
      "sv.condArea": "{area} m² ±15%",
      "sv.condWindow": "last {w} months",
      "sv.condRooms": "about {rooms} rooms",
      "sv.condBuilt": "built {y} ±10 years",
      "sv.h1": "Saved search: {who}",
      "sv.medianPpm": "Median ₪/m²:",
      "sv.checkBtn": "Check for new sales",
      "sv.checkNote": "Checking for new sales moves the check date forward, so the next check starts from today's records. Anyone with this link can see the search.",
      "sv.checking": "Checking…",
      "sv.newSince": "<strong>{sales}</strong> since {date}{more}.",
      "sv.newMore": ", the newest {n} shown",
      "sv.noNew": "No new sales since {date}.",
      "sv.checkFail": "The check did not complete. {err}",
      "an.lede": "Deal maths, comparable closed sales, yield, momentum and honest unknowns — from Tax Authority closed deals and CBS figures only. Every number carries its source, period and sample; where we do not know, it says unknown. Not an appraisal and not investment advice.",
      "an.sections": "Analyst sections",
      "an.tabAnalyse": "Analyse · <bdi lang=\"he\" dir=\"rtl\">ניתוח</bdi>",
      "an.tabCompare": "Compare · <bdi lang=\"he\" dir=\"rtl\">השוואה</bdi>",
      "an.tabWatch": "Watchlist · <bdi lang=\"he\" dir=\"rtl\">מעקב</bdi>",
      "an.townLabel": "Town (prefill + town sections)",
      "an.prefill": "Prefilled from {town}: median sale price {price} ({year}, {n} clean sales, Tax Authority closed deals){rent}. Edit anything; the outputs follow your numbers.",
      "an.prefillRent": " and average rent {rent}/month (last 12 months, reported contracts, sample size not published in the bundled file)",
      "an.prefillNoRent": " — no bundled rent figure for this town, so the rent box is a round placeholder",
      "an.glossarySummary": "Key terms and caveats · <span lang=\"he\" dir=\"rtl\">מונחים מרכזיים והסתייגויות</span>",
      "an.glossaryBody": "<div lang=\"he\" dir=\"rtl\">\n          <p><strong>תשואה ברוטו</strong> — שכר דירה שנתי חלקי המחיר, לפני כל הוצאה. <strong>תשואה נטו (Cap rate)</strong> — ההכנסה התפעולית נטו אחרי תקופות ללא שוכר, ניהול ותחזוקה, חלקי המחיר, לפני המשכנתה. <strong>תשואה על ההון</strong> — התזרים בשנה הראשונה חלקי המזומן שהשקעתם. <strong>שיעור תשואה פנימי (IRR)</strong> — התשואה השנתית המשתמעת מהתזרימים ומהמכירה בהנחות שלכם; היא טובה רק כמו ההנחות. <strong>נקודת איזון</strong> — שכר הדירה או המחיר שבו התזרים בשנה הראשונה הוא בדיוק אפס.</p>\n          <p>כל ברירות המחדל הן דוגמאות להמחשה, לא ייעוץ השקעות, לא שמאות ולא תחזית. מספרים מהעירייה/רשות המסים מוצגים עם מקור, תקופה וגודל מדגם; מה שלא ידוע מסומן כלא ידוע. תשואת העיר מחושבת כשכר דירה ממוצע כפול 12 חלקי המחיר החציוני; מדד התשואה של צינור הנתונים מבוסס אחרת ומוצג בנפרד.</p>\n        </div>\n        <p class=\"muted\">Cap rate is net operating income ÷ price (before the mortgage); gross yield is rent × 12 ÷ price before costs; cash-on-cash is year-1 cash flow ÷ cash in; IRR is only as good as your exit assumptions; break-even is where year-1 cash flow is zero. Defaults are illustrative, not advice, an appraisal or a forecast.</p>",
      "an.calcH": "Deal calculator · <span lang=\"he\" dir=\"rtl\">מחשבון עסקה</span>",
      "an.compsH": "Comparable closed sales · <span lang=\"he\" dir=\"rtl\">עסקאות סגורות דומות</span>",
      "an.yieldH": "Yield view · <span lang=\"he\" dir=\"rtl\">תשואה לפי עיר</span>",
      "an.momentumH": "Momentum · <span lang=\"he\" dir=\"rtl\">מומנטום</span>",
      "an.riskH": "Risk card · <span lang=\"he\" dir=\"rtl\">כרטיס סיכון</span>",
      "an.loadingComps": "Loading closed deals…",
      "an.csvCalc": "Download calculator CSV",
      "an.copyLink": "Copy shareable link",
      "an.copied": "Link copied — it carries these inputs.",
      "an.copyManual": "Copy the address bar link — it carries these inputs.",
      "an.defaultsNote": "Defaults are illustrative examples (Dec 2026), not advice and not current tax or mortgage terms — edit every box to your own figures. <span lang=\"he\" dir=\"rtl\">ברירות המחדל הן דוגמאות להמחשה בלבד (דצמבר 2026), לא ייעוץ ולא תנאי מס או משכנתה עדכניים — ערכו כל שדה לנתונים שלכם.</span>",
      "an.f.price": "Price, ₪ <span class=\"an-he\" lang=\"he\" dir=\"rtl\">מחיר</span>",
      "an.f.equity": "Equity (down payment), % <span class=\"an-he\" lang=\"he\" dir=\"rtl\">הון עצמי</span>",
      "an.f.rate": "Mortgage rate, % a year <span class=\"an-he\" lang=\"he\" dir=\"rtl\">ריבית משכנתה</span>",
      "an.f.term": "Mortgage term, years <span class=\"an-he\" lang=\"he\" dir=\"rtl\">תקופת משכנתה</span>",
      "an.f.tax": "Purchase tax + fees, % of price (your assumption) <span class=\"an-he\" lang=\"he\" dir=\"rtl\">מס רכישה והוצאות</span>",
      "an.f.rent": "Rent, ₪ a month <span class=\"an-he\" lang=\"he\" dir=\"rtl\">שכר דירה חודשי</span>",
      "an.f.vacancy": "Vacancy, % of rent <span class=\"an-he\" lang=\"he\" dir=\"rtl\">תקופות ללא שוכר</span>",
      "an.f.maint": "Maintenance, ₪ a month <span class=\"an-he\" lang=\"he\" dir=\"rtl\">תחזוקה</span>",
      "an.f.insurance": "Insurance, ₪ a month <span class=\"an-he\" lang=\"he\" dir=\"rtl\">ביטוח</span>",
      "an.f.mgmt": "Management, % of collected rent <span class=\"an-he\" lang=\"he\" dir=\"rtl\">דמי ניהול</span>",
      "an.f.rentGrowth": "Rent growth, % a year (your assumption) <span class=\"an-he\" lang=\"he\" dir=\"rtl\">עליית שכר דירה</span>",
      "an.f.exit": "Exit after, years <span class=\"an-he\" lang=\"he\" dir=\"rtl\">מכירה בעוד</span>",
      "an.f.appreciation": "Price appreciation, % a year (your assumption) <span class=\"an-he\" lang=\"he\" dir=\"rtl\">עליית מחיר</span>",
      "an.f.selling": "Selling costs, % of sale price <span class=\"an-he\" lang=\"he\" dir=\"rtl\">הוצאות מכירה</span>",
      "an.verdictPos": "Verdict on your inputs: cash-flow positive by {amt} in year 1, cap rate {cap}.",
      "an.verdictNeg": "Verdict on your inputs: you top up {amt} in year 1; break-even rent is {rent}.",
      "an.verdictNote": " <span lang=\"he\" dir=\"rtl\">המסקנה לפי הנתונים שהזנתם בלבד.</span>",
      "an.perMonth": "{amt}/mo",
      "an.capRate": "Cap rate (net yield) <span class=\"an-he\" lang=\"he\" dir=\"rtl\">תשואה נטו</span>",
      "an.capRateSub": "NOI {noi} a year ÷ price — net operating income after vacancy, management and fixed costs, before the mortgage",
      "an.grossYield": "Gross yield <span class=\"an-he\" lang=\"he\" dir=\"rtl\">תשואה ברוטו</span>",
      "an.grossYieldSub": "rent × 12 ÷ price, before any costs",
      "an.cashOnCash": "Cash-on-cash, year 1 <span class=\"an-he\" lang=\"he\" dir=\"rtl\">תשואה על ההון</span>",
      "an.cashOnCashSub": "year-1 cash flow ÷ {cash} cash in (equity + tax/fees)",
      "an.monthlyCF": "Monthly cash flow, year 1 <span class=\"an-he\" lang=\"he\" dir=\"rtl\">תזרים חודשי</span>",
      "an.monthlyCFSub": "after {pay} mortgage payment",
      "an.irr": "IRR to exit <span class=\"an-he\" lang=\"he\" dir=\"rtl\">שיעור תשואה פנימי</span>",
      "an.noIrr": "no IRR",
      "an.irrSub": "{years}, sale {price} assumed — only as good as that assumption",
      "an.breakEvenRent": "Break-even rent <span class=\"an-he\" lang=\"he\" dir=\"rtl\">שכר דירה לאיזון</span>",
      "an.breakEvenRentSub": "rent where year-1 cash flow is exactly zero",
      "an.breakEvenPrice": "Break-even price <span class=\"an-he\" lang=\"he\" dir=\"rtl\">מחיר לאיזון</span>",
      "an.breakEvenPriceSub": "price where year-1 cash flow is zero, same equity %",
      "an.loan": "Loan <span class=\"an-he\" lang=\"he\" dir=\"rtl\">משכנתה</span>",
      "an.loanSub": "balance at exit {bal}",
      "an.dealNote": "Your assumptions, not a forecast and not advice. Purchase tax + fees default (5%) is an illustrative placeholder dated Dec 2026 — check the current brackets and your own status before relying on it. Maintenance and insurance are held flat; management is charged on collected rent. <span lang=\"he\" dir=\"rtl\">אלה ההנחות שלכם, לא תחזית ולא ייעוץ. בדקו את מדרגות מס הרכישה העדכניות ואת המעמד שלכם לפני שמסתמכים על המספרים.</span>",
      "an.sensH": "Sensitivity: cash-on-cash, year 1 <span class=\"an-he\" lang=\"he\" dir=\"rtl\">רגישות: שכר דירה מול ריבית</span>",
      "an.sensCaption": "Cash-on-cash by rent and mortgage rate",
      "an.sensRent": "Rent",
      "an.sensNote": "Same deal, only rent (rows) and mortgage rate (columns) moved. Everything else stays at your inputs above.",
      "an.yieldNoData": "Rent and yield data are not available on this deployment, so no yield view is shown rather than an invented one.",
      "an.yieldNoneGate": "No town passes the reliability gate (current year, at least 30 sales) with both a rent and a median price.",
      "an.yieldNote": "Gross rental yield by town <span class=\"an-he\" lang=\"he\" dir=\"rtl\">תשואת שכירות ברוטו</span>, highest first, computed here as <strong>average rent × 12 ÷ median sale price</strong> so you can check every row from the figures in it. Source: Tax Authority figures as processed by this site · rent: last 12 months (average of rented homes, sample size not published in the bundled file; not adjusted for size, age or location, and rented homes are not the same homes that sold) · median price: {year} · n shown is clean sales that year. Ranked only where n ≥ 30 and the figure is current; {below} below that gate are not ranked. The pipeline's own yield index uses a different basis and often disagrees with rent × 12 ÷ median, so it is shown separately in each row and never ranked. Asking rents are never used here — these are reported contracts. <span lang=\"he\" dir=\"rtl\">התשואה מחושבת כאן משכר הדירה הממוצע כפול 12 חלקי המחיר החציוני, כדי שתוכלו לבדוק כל שורה. מדד התשואה של צינור הנתונים מבוסס אחרת, מוצג בנפרד ואינו מדורג.</span>",
      "an.yieldRow": "{y} = rent {rent}/mo × 12 ÷ median {price} ({year}, n={n} sales)",
      "an.yieldPipeline": "pipeline yield index {y} (different basis, not ranked)",
      "an.yieldLow": "low yield {y}",
      "an.yieldHigh": "high yield {y}",
      "an.yieldShowAll": "Show all {n} ranked towns (top 10 above)",
      "an.momNote": "Median ₪/m² change for {town} to {year}. Source: Tax Authority closed deals · plain medians, not adjusted for size, age or mix · a change is labelled, not ranked, when either period has fewer than 30 sales. Past movement is not a forecast. <span lang=\"he\" dir=\"rtl\">מומנטום: שינוי במחיר החציוני למ״ר בעבר — לא תחזית. מדגם קטן מ־30 עסקאות מסומן ואינו מדורג.</span>",
      "an.momChange": "Change",
      "an.momSalesThenNow": "Sales, then → now",
      "an.momReliability": "Reliability",
      "an.momNoFigure": "no figure for one period",
      "an.momBelowGate": "below gate (n &lt; 30) — treat with care",
      "an.momGateOk": "n ≥ 30 both periods",
      "an.momQuartersSummary": "Quarter by quarter (median ₪/m² and deal volume)",
      "an.momPartial": "(partial, to {date})",
      "an.momQuarterNote": "Quarters with fewer than {min} sales are left out of the bundled file. The newest quarter is partial.",
      "an.momNoQuarters": "No quarterly series is bundled for this town.",
      "an.riskSample": "Sales sample",
      "an.riskSampleVal": "{n} clean sales, {year}{extra}",
      "an.riskNotLatest": " (not the latest full year — few sales)",
      "an.riskSampleNote": "Tax Authority closed deals. Rankings on this site need n ≥ 30; below that, figures are labelled, not ranked.",
      "an.riskCluster": "Socio-economic cluster",
      "an.riskClusterVal": "{n} of 10",
      "an.riskClusterUnknown": "unknown — not in the CBS list",
      "an.riskClusterNote": "CBS {year} list (1 lowest, 10 highest). {note}",
      "an.riskClusterDataNote": "A cluster describes the place, not the homes in it. Cities are not in this list.",
      "an.riskClusterNoFile": "CBS file not available on this deployment.",
      "an.riskAge": "Building age",
      "an.unknownNotShown": "unknown — not shown yet",
      "an.riskAgeNote": "Parcel and building-age layers wait on a GovMap token and its terms. Until then we show nothing rather than guess an age.",
      "an.riskArnona": "Arnona (municipal tax)",
      "an.riskArnonaNote": "Not in the bundled lawful data for this town. Check the municipality's current arnona order for the exact property.",
      "an.riskFlood": "Flood risk",
      "an.notShownYet": "not shown yet",
      "an.riskFloodNote": "No lawful flood layer is bundled yet, so no flood claim is made either way.",
      "an.riskSupply": "Supply pipeline (permits / Tama / metro)",
      "an.riskSupplyNote": "Only lawful open sources already in the catalogue may be layered here, each dated and sourced. None is bundled for this town yet, so the layer is absent with this reason instead of filled with guesses.",
      "an.riskAsking": "Asking prices / days on market",
      "an.notShown": "not shown",
      "an.riskAskingNote": "Listing sites need written permission before any collection. No invented listings, asking rents or days-on-market appear here; closed deals only.",
      "an.riskNote": "<span lang=\"he\" dir=\"rtl\">כרטיס סיכון: מה שלא ידוע מסומן כלא ידוע — גיל בניין, ארנונה, סיכון הצפה והיצע עתידי אינם מוצגים עד שיהיה מקור חוקי ומתוארך. לא מנחשים.</span>",
      "an.compsNoData": "Comparable closed deals are not available on this deployment (that file is built from the deal database and is not in git), so no comps are shown rather than invented ones. The <a href=\"#/estimate?t={code}\">estimate page</a> uses the same source when it is present.",
      "an.compsNone": "No recorded closed sale in {town} matches in the last {months} months.",
      "an.compsSummary": "{sales} · Tax Authority records to {date} · last {months} months{rooms}. {gate}Floor is not in the deal records, so every adjustment below is your own explicit percentage, applied the same way to each comp. There is no hidden model.",
      "an.compsRooms": " · about {rooms} rooms (±0.5)",
      "an.compsBelowGate": "Below the n ≥ 30 ranking gate — labelled, not ranked. ",
      "an.compsAdjMedian": "Adjusted median ₪/m²",
      "an.compsIqr": "IQR {q1}–{q3} · n={n}",
      "an.compsAdjTotal": "your adjustments total {total}",
      "an.compsAdjCol": "Adjusted ₪/m²",
      "an.compsShown": "Newest {shown} of {total} shown.",
      "an.compsCsv": "Download comps CSV",
      "an.compsFrom": "Closed sales from the last",
      "an.compsRoomsLabel": "Rooms (optional, ±0.5)",
      "an.compsAny": "any",
      "an.adj.floor": "Floor adjustment, % <span class=\"an-he\" lang=\"he\" dir=\"rtl\">קומה</span>",
      "an.adj.age": "Age / condition adjustment, % <span class=\"an-he\" lang=\"he\" dir=\"rtl\">גיל ומצב</span>",
      "an.adj.reno": "Renovation adjustment, % <span class=\"an-he\" lang=\"he\" dir=\"rtl\">שיפוץ</span>",
      "an.adj.parking": "Parking adjustment, % <span class=\"an-he\" lang=\"he\" dir=\"rtl\">חניה</span>",
      "an.adj.mamad": "Mamad (safe room) adjustment, % <span class=\"an-he\" lang=\"he\" dir=\"rtl\">ממ״ד</span>",
      "an.bvrH": "Buy vs rent + invest · <span lang=\"he\" dir=\"rtl\">לקנות מול לשכור ולהשקיע</span>",
      "an.bvrFraming": "<strong>Framing:</strong> you live in this same home either way, at this same rent. Buying: your initial cash is spent on the home, each year you pay the mortgage and running costs instead of rent (if you let it instead, the tenant's rent comes in and your own rent for an equivalent home goes out — vacancy and management only apply in that reading, so set them to zero if you would live in it), and at exit you hold the net sale proceeds. Renting: the initial cash stays invested at your alternative return and you pay the rent each year. The rent is counted exactly once on each side — never added to buying and also subtracted from renting. Both sides' yearly flows are compounded at your alternative return to the exit year. Ignores tax on investment gains and on rent. <span lang=\"he\" dir=\"rtl\">המסגרת: גרים באותו בית ובאותו שכר דירה בשני המקרים. שכר הדירה נספר פעם אחת בלבד בכל צד. אם תגורו בבית בעצמכם, אפסו תקופות ללא שוכר ודמי ניהול.</span>",
      "an.altLabel": "Alternative investment return, % a year (your assumption) <span class=\"an-he\" lang=\"he\" dir=\"rtl\">תשואה חלופית</span>",
      "an.propsH": "Compare 2–4 properties · <span lang=\"he\" dir=\"rtl\">השוואת נכסים</span>",
      "an.propsNote": "Your figures only — nothing here is a listing. The second row starts as a clearly labelled <strong>example</strong> (illustrative figures, not a real property); edit it or clear its price to drop it. Shared assumptions from the form above (vacancy, costs, growth, exit) apply to each row; price, rent, equity and rate are per property. The link carries the rows. <span lang=\"he\" dir=\"rtl\">השורה השנייה היא דוגמה להמחשה בלבד, לא נכס אמיתי — ערכו או מחקו אותה.</span>",
      "an.propsFillTwo": "Fill in at least two properties (price above zero) to compare them side by side.",
      "an.propCol": "Property",
      "an.capRateCol": "Cap rate",
      "an.grossYieldCol": "Gross yield",
      "an.cashOnCashCol": "Cash-on-cash yr 1",
      "an.monthlyCFCol": "Monthly cash flow",
      "an.irrCol": "IRR to exit",
      "an.cashInCol": "Cash in",
      "an.bvrVerdictBuy": "Verdict on your inputs: buying ends ahead by {amt} over {years}.",
      "an.bvrVerdictRent": "Verdict on your inputs: renting + investing ends ahead by {amt} over {years}.",
      "an.bvrBuyLabel": "Buy: net position at exit <span class=\"an-he\" lang=\"he\" dir=\"rtl\">קנייה</span>",
      "an.bvrBuySub": "net sale plus yearly flows after mortgage, costs and the rent you no longer pay, compounded at {alt}",
      "an.bvrRentLabel": "Rent + invest: net position at exit <span class=\"an-he\" lang=\"he\" dir=\"rtl\">שכירות והשקעה</span>",
      "an.bvrRentSub": "initial cash {cash} invested at {alt}, less the rent paid each year",
      "an.bvrDiffLabel": "Buy minus rent <span class=\"an-he\" lang=\"he\" dir=\"rtl\">ההפרש</span>",
      "an.bvrDiffSub": "over {years}, on your assumptions — rent counted once on each side",
      "an.propName": "Name <span class=\"an-he\" lang=\"he\" dir=\"rtl\">שם</span>",
      "an.propPlaceholder": "Property {n}",
      "an.propPricePh": "e.g. 1,500,000",
      "an.propRent": "Rent, ₪/month <span class=\"an-he\" lang=\"he\" dir=\"rtl\">שכר דירה</span>",
      "an.propRentPh": "e.g. 5,000",
      "an.propEquity": "Equity, % <span class=\"an-he\" lang=\"he\" dir=\"rtl\">הון עצמי</span>",
      "an.propRate": "Rate, % <span class=\"an-he\" lang=\"he\" dir=\"rtl\">ריבית</span>",
      "an.exampleProp": "Example property B (illustrative — edit or clear)",
      "an.propMedianName": "{town} median",
      "an.watchH": "Watchlist (this device only) · <span lang=\"he\" dir=\"rtl\">רשימת מעקב</span>",
      "an.watchNote": "Saved in this browser's local storage. No account, nothing sent anywhere, no alerts — the list is checked against the bundled figures each time you open this page. <span lang=\"he\" dir=\"rtl\">נשמר במכשיר הזה בלבד, בלי חשבון ובלי התראות.</span>",
      "an.watchAdd": "Add {town}",
      "an.watchCsv": "Download watchlist CSV",
      "an.watchEmpty": "Nothing saved yet. Add the town above, or pick another town and add it.",
      "an.watchYieldCol": "Gross yield (rent×12÷median)",
      "an.watchSinceCol": "Since saved",
      "an.watchSavedCol": "Saved",
      "an.watchRemove": "Remove",
      "an.watchRowSub": "{year} · n={n} sales",
      "an.watchPipeline": "pipeline index {y}",
      "an.watchFoot": "Median ₪/m² and 1-year change: Tax Authority closed deals, {year}. Gross yield: average rent (last 12 months, reported contracts, sample size not published in the bundled file) × 12 ÷ median price — the same definition as the yield view; the pipeline yield index under it is a different basis and is not ranked. \"Since saved\" compares today's bundled median with the median stored when you saved it — checked only when you open this page. There are no alerts and no account; push alerts wait on accounts being approved.",
      "shell.h1": "What homes in Israel sold for",
    },
    he: {
      "brand.sub": "מחירי מכירה בישראל", "nav.skip": "דילוג לתוכן", "nav.menu": "תפריט",
      "nav.main": "ניווט ראשי", "nav.explore": "עיון", "nav.tools": "כלים", "nav.aboutData": "על הנתונים",
      "nav.streets": "רחובות חמים", "nav.home": "מפה ויישובים", "nav.rankings": "דירוג יישובים",
      "nav.compare": "השוואת יישובים", "nav.estimate": "הערכת מחיר דירה",
      "nav.analyst": "ניתוח השקעות", "nav.parcel": "מכירות בחלקה אחת", "nav.about": "על הנתונים (באנגלית)",
      "nav.findTown": "חיפוש יישוב", "nav.langToggle": "English", "nav.langToggleLabel": "Switch to English",
      "banner.text": "האתר זמין גם בעברית.", "banner.switch": "עברית", "banner.dismiss": "סגירה",
      "title.default": "נדל״ן · בכמה נמכרו דירות בישראל",
      "trust.label": "תקציר אמינות הנתונים",
      "trust.sourceLabel": "מקור:", "trust.source": "רשומות עסקאות של רשות המסים (gov.il), דרך over.org.il",
      "trust.asOf": "נתונים עד:", "trust.latestFullYear": "השנה המלאה האחרונה {year}",
      "trust.coverageLabel": "כיסוי:",
      "trust.coverage": "ל־{rel} מתוך {tot} יישובים יש נתון (5+ עסקאות; מתחת ל־10 מסומן ולא מדורג; אמין מ־{min}+); שכונות מ־{hoodMin}+ עסקאות",
      "thin.badge": "מעט עסקאות", "thin.sub": "{sales} · חציון {median}",
      "exp.thinLegend": "עמום + מקווקו = מתחת ל־10 עסקאות, לא מדורג.",
      "exp.thinNote": "לא מדורגים: {towns} מתחת ל־10 עסקאות.",
      "rank.thinCount": "{ranked} מדורגים · {thin} מעט־עסקאות למטה",
      "rank.thinH": "מעט עסקאות, לא מדורגים",
      "rank.thinNote": "פחות מ־10 עסקאות תקינות ב־{year}, רשומות עד {date}. מוצגת המחצית האמצעית, בסדר שמות — בלי דירוג מחיר.",
      "rank.noneRanked": "אין כאן יישוב עם 10+ עסקאות.",
      "cmp.window": "נתוני {year} אלא אם צוין אחרת. רשומות עד {date}.",
      "town.answerThin": "{name}: המחצית האמצעית ב־{year}: {range} למ״ר",
      "town.answerThinOne": "{name}: מכירות {year}: {range} למ״ר",
      "town.answerThinSub": " · {sales} · חציון {median}",
      "town.statRange": "המחצית האמצעית, מחיר למ״ר, {year}",
      "est.thinTown": "רק {sales} ב־{year} — בסיס חציון חלש.",
      "trust.caveatLabel": "שימו לב:",
      "trust.caveat": "מחירי מכירה מוצהרים של עסקאות שנסגרו, לא מחירי ביקוש; חציון אינו הערכת שווי",
      "trust.official": "מקור רשמי: nadlan.gov.il",
      "trust.closedOnly": "עסקאות שנסגרו בלבד — מחירי ביקוש אינם מחירי סגירה",
      "trust.shapesUnavailable": "קווי המתאר של היישובים והשכונות אינם זמינים כרגע, ולכן המפות אינן מציגות אזורים צבועים. הנתונים שלמטה אינם מושפעים.",
      "common.tryAgain": "נסו שוב", "common.method": "שיטה", "common.unknown": "לא ידוע",
      "fresh.dealsThrough": "עסקאות שנרשמו עד {date}",
      "fresh.rebuilt": "האתר נבנה מחדש ב־{date} (לפני {days})",
      "sample.reliable": "נתון אמין ({n} עסקאות תקינות)",
      "sample.care": "מבוסס על {n} עסקאות בלבד — להתייחס בזהירות, כמה עסקאות חריגות יכולות להזיז את החציון הרבה",
      "hood.last12": "12 החודשים האחרונים", "hood.recordsTo": "רשומות עד {date}",
      "hood.tooFew": "מעט מדי עסקאות ({n}) לנתון — צריך לפחות {min}, ולכן לא מוצג נתון.",
      "hood.medianLine": "חציון {ppm} · {n} עסקאות · 12 החודשים האחרונים",
      "bench.benchmark": "מדד להשוואה", "bench.medianPpm": "חציון ₪ למ״ר", "bench.change1y": "שינוי בשנה",
      "bench.vsIt": "המקום הזה מולו", "bench.notShownFew": "לא מוצג: מעט מדי עסקאות",
      "bench.thisPlace12": "המקום הזה (12 החודשים האחרונים) · {n} עסקאות",
      "bench.city": "עיר · {name} (כל היישוב, {year})", "bench.israel": "ישראל (השנה המלאה האחרונה {year})",
      "map.couldNotStart": "המפה לא הצליחה להיטען במכשיר הזה, ולכן לא מצוירים אזורים צבועים. הנתונים והרשימות בעמוד עדיין עובדים.",
      "metric.ppm": "חציון מחיר למ״ר", "metric.ppmDir": "ירוק = ₪ למ״ר זול יותר · אדום = ₪ למ״ר יקר יותר",
      "metric.chg1": "שינוי בשנה", "metric.chg5": "שינוי בחמש שנים",
      "metric.fallingRising": "ירוק = מחירים יורדים · אדום = מחירים עולים",
      "metric.vsnat": "מול החציון הארצי",
      "metric.vsnatDir": "ירוק = מתחת לחציון הארצי · אדום = מעליו",
      "metric.sales": "כמה עסקאות",
      "metric.salesDir": "אדום = פחות עסקאות · ירוק = יותר עסקאות (יותר עסקאות = ירוק יותר, אמין יותר)",
      "exp.mapLabel": "מפה אינטראקטיבית של יישובים", "exp.options": "אפשרויות מפה", "exp.layers": "שכבות מפה",
      "exp.filters": "מסננים", "exp.year": "שנה", "exp.minSales": "מינימום עסקאות",
      "exp.figureOnly": "רק יישובים עם נתון (5+ עסקאות)", "exp.districts": "מחוזות", "exp.regions": "אזורים", "exp.subdistricts": "נפות",
      "region.north": "צפון (כולל חיפה)", "region.centre": "מרכז (כולל תל אביב)", "region.jerusalem": "ירושלים", "region.south": "דרום", "region.js": "יהודה ושומרון",
      "exp.findTools": "חיפוש וכלים", "exp.findTown": "חיפוש יישוב", "exp.typeName": "הקלידו שם",
      "exp.reset": "איפוס", "exp.csv": "ייצוא CSV", "exp.full": "מסך מלא",
      "exp.loadingFigures": "טוען נתוני מפה…",
      "exp.loadingPanel": "טוען נתוני מפה… התשובה הארצית למעלה מוכנה; צביעת היישובים בהמשך.",
      "exp.noFigure": "אין נתון", "exp.salesFew": "{n} עסקאות · מעט עסקאות", "exp.townsCount": "{n} יישובים",
      "exp.backTo": "חזרה ל{name} ←",
      "exp.greyLegend": "אפור = אין נתון / מעט מדי עסקאות לדירוג. הערכים נמצאים בחלונית וברשימה, לא רק בצבע.",
      "exp.compare": "השוואה", "exp.pickFour": "בחרו עד ארבעה יישובים", "exp.compareN": "השוואת {n} ←",
      "exp.topInView": "המובילים בתצוגה הזו",
      "exp.topHint": "{label}, {year}, רשומות עד {date}. לחצו על יישוב במפה כדי לראות את הנתונים שלו.",
      "exp.noMatch": "אין יישובים שמתאימים למסננים האלה.", "exp.closeTown": "סגירת יישוב",
      "exp.fewNotRanked": " · מעט עסקאות, לא מדורג", "exp.townPage": "עמוד היישוב ←",
      "exp.removeCompare": "הסרה מההשוואה", "exp.addCompare": "הוספה להשוואה",
      "exp.kvMedianPpm": "חציון ₪ למ״ר", "exp.kvMedianPrice": "חציון מחיר", "exp.kvCleanSales": "עסקאות תקינות",
      "exp.kvChg1": "שינוי בשנה", "exp.kvChg5": "שינוי בחמש שנים", "exp.kvVsIsrael": "מול ישראל",
      "exp.hoodsLoading": "צביעת השכונות נטענת…",
      "exp.hoodsShaded": "{n} שכונות צבועות במפה. לחצו על אחת כדי לראות אותה.",
      "chart.empty": "אין מספיק עסקאות כדי לצייר את הקו הזה.",
      "chart.aria": "גרף קו של מחיר למ״ר לאורך זמן",
      "common.scrollableTable": "טבלה נגללת", "common.median": "חציון", "common.israel": "ישראל",
      "home.h1": "בכמה נמכרו דירות בישראל",
      "home.lede": "חציון מחיר למ״ר לכל יישוב ושכונה עם מספיק עסקאות, על בסיס רשומות העסקאות הציבוריות של רשות המסים. בחרו שכבה, שנה ומסננים, ולחצו על יישוב.",
      "home.heroAnswer": "{ppm} חציון ארצי, {year} · {n} יישובים (5+ עסקאות, אמין {min}+; מתחת ל־10 לא מדורג) · רשומות עד {date}",
      "home.closedOnly": "עסקאות שנסגרו בלבד: מחירי ביקוש אינם מחירי סגירה.",
      "home.searchTown": "חיפוש יישוב", "home.searchPlaceholder": "חיפוש יישוב, למשל חיפה או Haifa",
      "home.go": "חיפוש", "home.hotTitle": "רחובות חמים ושכונות מבוקשות",
      "home.hotText": "הרחובות היקרים ביותר בתל אביב — או 50 המובילים בארץ — מצוירים במפה, ירוק לזול יותר ואדום ליקר יותר, עם העסקאות שמאחורי כל נתון.",
      "home.seeStreets": "לרחובות המובילים ←", "home.mapH": "מפת יישובים ושכונות",
      "home.mapCredit": "מפה: OpenFreeMap, © OpenMapTiles, © OpenStreetMap contributors. קווי מתאר של יישובים: רשויות מקומיות של הלשכה המרכזית לסטטיסטיקה.",
      "home.statMedianPpm": "חציון מחיר למ״ר, {year}",
      "home.statOnYear": "{pct} לעומת {year} · כל ישראל",
      "home.statMedianPrice": "חציון מחיר מכירה, {year}",
      "home.statTypicalSize": "גודל טיפוסי חציוני {n} מ״ר",
      "home.statCleanSales": "עסקאות תקינות, {year}",
      "home.statCleanSub": "לאחר הסרת חלקי בעלות ונכסים שאינם דירות",
      "home.statTowns": "יישובים עם נתון",
      "home.statTownsSub": "5+ עסקאות ב־{year}; {n} אמינים ({min}+), {thin} מעט־עסקאות (מתחת ל־10)",
      "home.nationalH": "מחיר למ״ר בארץ",
      "home.nationalSub": "חציון עם המחצית האמצעית של העסקאות מוצללת, {from} עד {to}.",
      "home.highestH": "המחיר הגבוה ביותר למ״ר",
      "home.highestSub": "יישובים עם 10+ עסקאות תקינות ב־{year}, רשומות עד {date}, דירות טיפוסיות (חציון עד 250 מ״ר). יישובי בתים גדולים מסומנים בדירוג, לא מדורגים כאן.",
      "home.allRankings": "כל דירוג היישובים ←",
      "home.risesH": "העליות הגדולות בחמש שנים",
      "home.risesSub": "חציון ₪ למ״ר {year} לעומת {base}. מדורגים רק יישובים עם 20+ עסקאות בשתי השנים וגודל דירה דומה. רשומות עד {date}.",
      "home.riseDetail": "{n1} עסקאות ב־{a1} מ״ר ← {n2} ב־{a2} מ״ר",
      "home.mapFailed": "נתוני המפה לא נטענו. התשובה הארצית למעלה עדיין תקפה.",
      "town.quartersH": "{n} הרבעונים האחרונים",
      "town.quartersSub": "חציון ₪ למ״ר לרבעון, עסקאות של יחידה שלמה. רבעונים עם פחות מ־{min} עסקאות מושמטים, ולכן הקו מחבר את מה שנשאר.",
      "town.quarterByQuarter": "רבעון אחר רבעון", "town.quarter": "רבעון", "town.sales": "עסקאות",
      "town.toDate": "(עד {date})",
      "town.quartersNote": "הרבעון החדש חלקי. חציונים פשוטים, ללא התאמה לגודל, גיל או מיקום.",
      "town.rentH": "שכירות ותשואה",
      "town.rentSub": "12 החודשים האחרונים, מנתוני רשות המסים. ממוצעים של דירות מושכרות.",
      "town.rentMonth": "שכירות ממוצעת לחודש", "town.rentAllSizes": "כל גדלי הדירות",
      "town.rentChange": "שכירות, שינוי לעומת השנה הקודמת", "town.rentChangeSub": "שכירות חודשית ממוצעת",
      "town.grossYield": "תשואת שכירות גולמית",
      "town.grossYieldSub": "שכירות {rent} לחודש × 12 ÷ חציון מחיר {price}{extra}, לפני עלויות",
      "town.pipelineYield": "מדד תשואה של צינור הנתונים",
      "town.pipelineYieldSub": "מפורסם על ידי צינור הנתונים על בסיס אחר — הוא אינו מתיישב עם שכירות × 12 ÷ חציון למעלה, ולכן השניים מוצגים בנפרד ורק התשואה הגולמית מדורגת",
      "town.apartment": "דירה", "town.roomsN": "{n} חדרים",
      "town.rentNote": "ללא התאמה לגודל, גיל או מיקום; הדירות המושכרות אינן אותן דירות שנמכרו, וגודל מדגם השכירות אינו מפורסם בקובץ המצורף.",
      "town.floorH": "לפי קומה",
      "town.floorSub": "דירות עם קומה אחת רשומה, רשומות עסקאות GovMap ({n} בשימוש). החציונים מכסים את {years}.",
      "town.floorRecords": "הרשומות", "town.floorCol": "קומה",
      "town.withinBuilding": "בתוך אותו בניין", "town.buildings": "בניינים",
      "town.floorNote": "״בתוך אותו בניין״ משווה כל מכירה למכירות האחרות בבניין שלה באותה שנה, וכך מניח בצד את מה שהבניין חולק. ריק כשיש מעט מדי עסקאות. קשרים, לא סיבות.",
      "town.clusterH": "אשכול חברתי־כלכלי",
      "town.clusterSub": "הלשכה המרכזית לסטטיסטיקה, רשימת {year}. 1 הנמוך ביותר, 10 הגבוה ביותר.",
      "town.clusterMissing": "לא ברשימת הלשכה המרכזית לסטטיסטיקה ל־{year}. הרשימה מכסה יישובים ומועצות מקומיות, לא ערים.",
      "town.of10": "מתוך 10", "town.clusterNote": "האשכול מתאר את המקום, לא את הדירות שבו.",
      "town.roomsH": "לפי מספר חדרים",
      "town.roomsSub": "{year}, עסקאות של יחידה שלמה. קבוצות עם פחות מ־{min} עסקאות מושמטות.",
      "town.roomsCol": "חדרים", "town.medianPrice": "חציון מחיר", "town.medianSize": "גודל חציוני",
      "town.roomsNote": "חציונים פשוטים, ללא התאמה לגודל, גיל או מיקום. לנתון מותאם, השתמשו ב",
      "town.estimateLink": "הערכה",
      "town.nearbyH": "בסביבה",
      "town.nearbySub": "נקודות ממופות שנספרו מ־OpenStreetMap, בקו ישר ממרכז היישוב.",
      "town.what": "מה", "town.within1": "בתוך 1 ק״מ", "town.within3": "בתוך 3 ק״מ",
      "town.nearbyNote": "ספירות של נקודות ממופות, לא של איכות. הכיסוי שונה בין יישובים, ולכן השוו בזהירות.",
      "town.noMedian": "{name}: לא מפורסם חציון מחיר ל־{year}. פחות מ־5 עסקאות תקינות, ולכן לא מוצג דבר.",
      "town.noMedianTrust": "תקופה: {year} · {n} עסקאות תקינות · רשומות עד {date} · אמינות: אין נתון — פחות מ־5 עסקאות תקינות. מקור: {source}.",
      "town.relCurrent": "{sample} ב־{year}, השנה המלאה האחרונה",
      "town.relReference": "לעיון בלבד — {sample} ב־{year}, אבל לא השנה המלאה האחרונה, ולכן היישוב אינו מדורג על פיו",
      "town.relTooFew": "לעיון בלבד — מעט מדי עסקאות ב־{year} כדי לדרג את היישוב",
      "town.spread": " המחצית האמצעית של העסקאות הייתה בין {lo} ל־{hi} למ״ר.",
      "town.answer": "{name}: דירות נמכרו בחציון של {ppm} ב־{year}",
      "town.answerChg": " — {pct} לעומת {year}", "town.answerVs": ", {pct} מול החציון בישראל",
      "town.answerSales": " · {n} עסקאות תקינות",
      "town.answerFew": " · מעט מדי עסקאות לדירוג, מוצג לעיון בלבד",
      "town.trustLine": "מבוסס על {n} עסקאות תקינות ב־{year} · רשומות עד {date} · אמינות: {rel}.{spread} מקור: {source}; עסקאות שנסגרו בלבד, לא מחירי ביקוש.",
      "bench.h": "מדדים להשוואה",
      "bench.sub": "המקום הזה מול המחוז והארץ. המקום הזה וישראל: {year}; יישובי המחוז: כל אחד בשנה המלאה האחרונה שלו.",
      "bench.where": "איפה",
      "bench.notShownBoth": "לא מוצג: צריך 5+ עסקאות תקינות בשתי השנים",
      "bench.thisPlace": "המקום הזה · {name}",
      "bench.thisPlaceSales": " ({n} עסקאות תקינות{care})",
      "bench.onlyFewCare": " — רק מעט, להתייחס בזהירות",
      "bench.tooFewRank": " (מעט מדי עסקאות לדירוג)",
      "bench.districtRow": "מחוז · {name} (חציון של {n} יישובים עם נתון (5+ עסקאות כל אחד))",
      "bench.district": "מחוז",
      "bench.districtMissing": "לא מוצג: לפחות מ־5 יישובים במחוז הזה יש נתון.",
      "bench.israelSales": "ישראל ({n} עסקאות תקינות)",
      "bench.note": "שורת המחוז היא האמצע של חציוני היישובים במחוז (כל יישוב בשנה המלאה האחרונה שלו), לא חציון עסקאות של כל המחוז. כל יישוב נספר פעם אחת, כולל יישובי מדגם קטן (5–29 עסקאות), ולכן התייחסו לשורת המחוז באותה זהירות; יישובים עם פחות מ־5 עסקאות תקינות מושמטים.",
      "town.sizeH": "לפי גודל דירה",
      "town.sizeSub": "{year}, עסקאות של יחידה שלמה לפי שטח רצפה. קבוצות עם פחות מ־{min} עסקאות ביישוב הזה מושמטות.",
      "town.sizeBand": "קבוצת גודל",
      "town.sizeNone": "לאף קבוצת גודל כאן אין {min} עסקאות או יותר ב־{year}, ולכן לא מוצגת אף אחת.",
      "town.sizeNote": "חציונים פשוטים, ללא התאמה לגודל, גיל או מיקום.",
      "town.mapCrumb": "מפה", "town.compareOther": "השוואה עם יישוב אחר", "town.print": "הדפסת דוח",
      "town.flagNoMedian": "לא מפורסם חציון מחיר ליישוב הזה.",
      "town.flagFew": "מעט מדי עסקאות ב־{year} כדי לדרג את היישוב (פחות מ־5 עסקאות תקינות). הנתון שלמטה מוצג לעיון בלבד.",
      "town.statPpm": "חציון מחיר למ״ר, {year}", "town.middleHalf": "מחצית אמצעית {lo} עד {hi}",
      "town.statPrice": "חציון מחיר מכירה, {year}",
      "town.typicalSize": "גודל טיפוסי {n} מ״ר",
      "town.largeHomes": " — בתים גדולים או דמויי מגרש, ולכן ₪ למ״ר אינו בר־השוואה ליישובי דירות",
      "town.statChg": "שינוי, {from} עד {to}",
      "town.chgNotShown": "לא מוצג: שתי השנים צריכות לפחות 5 עסקאות תקינות",
      "town.chgYoy": "חציון ₪ למ״ר, משנה לשנה", "town.statChg5": "שינוי בחמש שנים",
      "town.chg5Sub": "{from} עד {to}, חציון ₪ למ״ר",
      "town.chg5NotRanked": " — לא מדורג: {n1} עסקאות ב־{a1} מ״ר אז, {n2} ב־{a2} מ״ר עכשיו, ולכן התמהיל השתנה יותר מדי מכדי לקרוא זאת כשינוי מחיר",
      "town.statVsNat": "מול החציון הארצי",
      "town.vsNatSub": "{year} · כל ישראל {ppm}",
      "town.statSales": "עסקאות תקינות, {year}",
      "town.ytdSoFar": "{year} עד כה: {ppm}", "town.homesOnly": "דירות בלבד, מכירות מלאות",
      "town.chartH": "מחיר למ״ר לאורך זמן",
      "town.chartPartial": "הנקודה האחרונה, {year}, היא שנה חלקית (רשומות עד {date}) ויכולה להשתנות כשיירשמו עוד עסקאות; הנקודות הקודמות הן שנים מלאות.",
      "town.chartFewYears": "מעט שנים כאן עם מספיק עסקאות כדי לצייר קו ארוך.",
      "town.hoodsH": "שכונות",
      "town.hoodsSub": "צבוע בצבע מלא מירוק לאדום לפי חציון ₪ למ״ר, 12 החודשים האחרונים: ירוק = זול יותר, אדום = יקר יותר. אפור = פחות מ־{min} עסקאות, אין נתון. כיסוי: ל־{rel} מתוך {all} שכונות כאן יש נתון; השאר מוצגות בלי נתון, אף פעם לא בניחוש. לחצו על אחת כדי לראות אותה.",
      "town.hoodMapLabel": "מפת שכונות ב{name}",
      "town.hoodLegend": "· ירוק = זול יותר, אדום = יקר יותר, בתוך {name}, רק שכונות עם נתון ·",
      "town.hoodLegendGrey": "אפור = מעט מדי עסקאות, אין נתון",
      "town.hoodNoneColoured": "לאף שכונה כאן אין {min}+ עסקאות, ולכן אף אחת לא צבועה.",
      "town.hoodSelect": "בחרו שכונה במפה, או בחרו אחת למטה.",
      "town.tooFewSales": "מעט מדי עסקאות",
      "town.noHoodMap": "לא מפורסמת מפת שכונות ליישוב הזה.",
      "town.townFigureAbove": "הנתון של כל היישוב מוצג למעלה.",
      "town.allYears": "כל השנים עבור {name}", "town.year": "שנה", "town.sample": "מדגם",
      "town.partial": "(חלקי)", "town.partialYear": "שנה חלקית", "town.reliable": "אמין",
      "town.fewCare": "מעט — זהירות", "town.tooFew": "מעט מדי", "town.noYears": "אין שנים מפורסמות.",
      "town.basedNote": "מבוסס על מחירי מכירה מוצהרים של דירות. עסקאות שנסגרו בלבד — מחירי ביקוש אינם מחירי סגירה. חלקי בעלות, חניה, מחסן ובתי עסק מושמטים.",
      "town.methodLimits": "שיטה ומגבלות",
      "town.printLine": "{name}. חציוני מחירי מכירה מוצהרים מרשומות העסקאות הציבוריות של רשות המסים, בעיבוד האתר הזה. רשומות עד {date}. לא הערכת שווי.",
      "town.nearbyPoints": "בסביבה, נקודות ממופות", "town.km1": "1 ק״מ", "town.km3": "3 ק״מ",
      "streets.title": "רחובות חמים", "streets.h1": "רחובות חמים",
      "streets.lede": "הרחובות היקרים ביותר לפי חציון ₪ למ״ר, מצוירים במפה. <strong>ירוק = זול יותר, אדום = יקר יותר</strong>, בתוך הרחובות המוצגים — וכל נתון נמצא ברשימה ובחלונית, לא רק בצבע.",
      "streets.town": "יישוב", "streets.which": "אילו רחובות",
      "streets.inTown": "רחובות ב{name}", "streets.top50": "50 המובילים בארץ",
      "streets.heat": "שכבת חום של שכונות מבוקשות", "streets.heatTownView": " (תצוגת יישוב)",
      "streets.mapLabel": "מפת רחובות מדורגים",
      "streets.loadingFigures": "טוען נתוני רחובות…",
      "streets.tapHint": "הקישו על קו רחוב, נקודה, תג דירוג או שורה למטה כדי לראות נתונים ומכירות אחרונות.",
      "streets.top50H": "50 הרחובות המובילים בארץ", "streets.rankedIn": "רחובות מדורגים ב{name}",
      "streets.dearestFirst": "היקר ביותר ראשון. הקישו על שורה כדי להתמקד ברחוב.",
      "common.loading": "טוען…",
      "streets.sexyH": "שכונות מבוקשות · {name}",
      "streets.sexySub": "חציון ₪ למ״ר, 12 החודשים האחרונים, היקר ביותר ראשון. ירוק = זול יותר, אדום = יקר יותר בשכבת החום.",
      "streets.sexyNone": "לאף שכונה ב{name} אין {min}+ עסקאות ב־12 החודשים האחרונים, ולכן אף אחת לא מקבלת נתון.",
      "streets.greyBelow": "אפור = מעט מדי עסקאות, אין נתון: {n} שכונות מתחת ל־{min} עסקאות צבועות באפור בשכבה ומושמטות מהדירוג הזה.",
      "streets.recentH": "מכירות אחרונות ברחוב הזה", "streets.date": "תאריך", "streets.address": "כתובת",
      "streets.rooms": "חדרים", "streets.price": "מחיר",
      "streets.rankNation": "מקום {rank} בארץ", "streets.rankIn": "מקום {rank} ב{name}",
      "streets.salesWindow": "עסקאות בחלון", "streets.middleHalf": "מחצית אמצעית ₪ למ״ר",
      "streets.vsTown": "מול חציון היישוב", "streets.vsHood": "מול השכונה",
      "streets.notPlaced": "לחלקות המכירה של הרחוב הזה אין קו מתאר בתיק, ולכן הוא מדורג ברשימה אבל לא מצויר במפה.",
      "streets.heatNote": "חום שכונות מבוקשות: ירוק = זול יותר, אדום = יקר יותר בתוך {name}; אפור = פחות מ־{min} עסקאות, אין נתון.",
      "streets.legendDir": "ירוק = ₪ למ״ר זול יותר · אדום = ₪ למ״ר יקר יותר, בתוך הרחובות המוצגים. הסולם רץ מהאחוזון ה־5 עד ה־95 של הרחובות המוצגים; רחובות מעבר לקצוות נחתכים לצבע הקצה. המספרים מסמנים את 10 המובילים.",
      "streets.legendGrey": "שכונות אפורות = מעט מדי עסקאות, אין נתון.",
      "streets.legendNone": "אין רחובות מדורגים לצביעה.",
      "streets.notOnMap": " · לא במפה", "streets.salesSuffix": "· {n} עסקאות",
      "streets.caption": "{months} החודשים האחרונים של מכירות עד {date} · רק רחובות עם לפחות {min} עסקאות מדורגים · כל קו מותאם דרך מרכזי חלקות המכירה (הנקודות), לא קו מרכז רחוב מדוד, והוא נשבר מעבר לפערים ארוכים בלי מכירות · {placed} מתוך {total} רחובות מדורגים ממוקמים במפה.",
      "streets.buildingCaption": "נתוני הרחובות נבנים מרשומות העסקאות ועדיין לא פורסמו. שכונות מבוקשות למטה כבר עובד: חציון ₪ למ״ר, 12 החודשים האחרונים, לפחות {min} עסקאות, רשומות עד {date}.",
      "streets.buildingEmpty": "נתוני הרחובות החמים נבנים — עדיין לא פורסם דירוג רחובות, ולכן לא מוצג דירוג. דירוג השכונות המבוקשות למטה חי.",
      "streets.buildingH": "בבנייה",
      "streets.buildingPanel": "דירוג הרחובות נבנה מרשומות העסקאות של רשות המסים. עד שיפורסם, העמוד הזה מציג את חום השכונות המבוקשות עבור {name} — הפעילו את השכבה למעלה, או הקישו על שכונה למטה.",
      "streets.noneNation": "עדיין שום רחוב בארץ לא מגיע למינימום.",
      "streets.noneTown": "לאף רחוב ב{name} אין לפחות {min} עסקאות עם כתובת ב־{months} החודשים האחרונים, ולכן שום רחוב לא מדורג כאן. שכונות מבוקשות למטה עדיין חל.",
      "streets.noneWindow": "אין רחובות מדורגים ב{name} בחלון הזה.",
      "streets.loadFailCaption": "נתוני הרחובות ליישוב הזה לא נטענו. שכונות מבוקשות למטה עדיין עובד.",
      "streets.loadFailEmpty": "קובץ הרחובות של היישוב הזה לא נטען, ולכן לא מוצג דירוג במקום דירוג מנוחש.",
      "rank.title": "דירוג יישובים", "rank.h1": "דירוג יישובים",
      "rank.lede": "מדורגים יישובים עם 10+ עסקאות תקינות ב־{year}, רשומות עד {date}; 5–9 מופיעים למטה, לא מדורגים. שינויי חמש שנים מדרגים רק בני־השוואה (20+ עסקאות בשתי השנים, גודל דירה דומה); אחרים מתחתם באפור. ״בתים גדולים״ (מכירה טיפוסית מעל 250 מ״ר) אינם בני־השוואה ליישובי דירות.",
      "rank.sortBy": "מיון לפי", "rank.district": "מחוז", "rank.allDistricts": "כל המחוזות", "rank.region": "אזור", "rank.allRegions": "כל האזורים", "rank.subdistrict": "נפה", "rank.allSubdistricts": "כל הנפות",
      "rank.townsCount": "{n} יישובים", "rank.caption": "יישובים, מדורגים לפי מחיר", "rank.town": "יישוב",
      "rank.typicalSize": "גודל טיפוסי", "rank.y1": "שנה", "rank.y5": "5 שנים",
      "rank.sortPpmDesc": "ה־₪ למ״ר הגבוה ביותר", "rank.sortPpmAsc": "ה־₪ למ״ר הנמוך ביותר",
      "rank.sortRise": "העלייה הגדולה בחמש שנים (יישובים בני־השוואה)",
      "rank.sortFall": "הירידה הגדולה בחמש שנים (יישובים בני־השוואה)", "rank.sortSales": "הכי הרבה עסקאות",
      "rank.largeHomes": "(בתים גדולים)",
      "rank.largeHomesTitle": "מכירה טיפוסית מעל 250 מ״ר: ₪ למ״ר אינו בר־השוואה ליישובי דירות",
      "rank.fewTitle": "פחות מ־20 עסקאות: שינויים יכולים להתנדנד הרבה",
      "rank.notComparable": "לא בר־השוואה: מעט מדי עסקאות בשנה אחת, או שגודל הדירה הטיפוסי השתנה יותר מדי",
      "rank.salesInYears": "{n1} עסקאות ב־{y1}, {n2} ב־{y2}",
      "cmp.title": "השוואת יישובים", "cmp.h1": "השוואת יישובים",
      "cmp.lede": "עד ארבעה יישובים בגרף אחד, חציון מחיר למ״ר, מ־2000.",
      "cmp.townN": "יישוב {n}", "cmp.none": "— ללא —", "cmp.pickOne": "בחרו לפחות יישוב אחד.",
      "cmp.caption": "יישובים בהשוואה", "cmp.size": "גודל", "cmp.sample": "מדגם",
      "cmp.reliable": "אמין", "cmp.onlyCare": "רק {n} עסקאות — זהירות", "cmp.fewSales": "מעט עסקאות",
      "notFound.title": "לא נמצא", "notFound.h1": "לא מצאנו את המקום הזה",
      "notFound.body": "נסו את תיבת החיפוש למעלה, או <a href=\"#/\">עברו למפה</a>.",
      "search.searchingHoods": "מחפש שכונות…",
      "search.hoodFail": "חיפוש השכונות לא נטען. נסו שם יישוב, או חפשו שוב.",
      "search.noMatch": "אין יישוב או שכונה שמתאימים לשם הזה. בחרו מהרשימה.",
      "gate.loading": "טוען נתונים…",
      "gate.failed": "הנתונים האלה לא נטענו. בדקו את החיבור ונסו שוב.",
      "gate.town": "יישוב",
      "init.failedH": "מחירי המכירה לא נטענו",
      "init.failedBody": "בדקו את החיבור ונסו שוב. הסיכום למטה הוא הנתון האחרון שפורסם. הנתונים מגיעים מרשומות העסקאות של רשות המסים; המקור הרשמי הוא <a href=\"https://www.nadlan.gov.il/\" target=\"_blank\" rel=\"noopener noreferrer\">nadlan.gov.il</a>.",
      "footer.figures": "הנתונים הם חציונים של מחירי מכירה מוצהרים מרשומות העסקאות הציבוריות של רשות המסים (gov.il), בעיבוד האתר הזה. עסקאות שנסגרו בלבד — מחירי ביקוש אינם מחירי סגירה. לא הערכת שווי ולא ייעוץ.",
      "footer.about": "על הנתונים", "footer.method": "שיטה ומגבלות",
      "footer.official": "מקור רשמי: nadlan.gov.il",
      "val.h": "אומדן סטטיסטי מעסקאות רשומות", "val.label": "אומדן סטטיסטי מעסקאות שנרשמו, לא שמאות. הוא לא יודע מה הרחוב, הקומה או מצב הדירה.",
      "val.rooms": "חדרים", "val.built": "שנת בנייה", "val.range": "טווח: {lo} עד {hi}",
      "val.invalid": "הזינו גודל בין 20 ל־400 מ״ר, בין 1 ל־10 חדרים ושנת בנייה בין 1900 ל־2030.",
      "val.basisDistrict": "אומדן ברמת מחוז: ליישוב הקטן הזה אין אפקט משלו, אז נעשה שימוש בממוצע המחוז.",
      "val.fit": "המודל נאמד על {n} עסקאות ({towns} יישובים עם אפקט משלהם, וליישובים קטנים יותר ממוצע המחוז), מ־{from} עד {to}. R² {r2}; במכירות שלא שימשו לאמידה הסטייה החציונית הייתה {err}%. מקור: רשות המסים, דרך nadlan.gov.il.",
      "val.otherH": "מבט נוסף: חציון היישוב ועסקאות דומות",
      "est.title": "הערכת מחיר דירה", "est.lede": "נתון גס מחציון המחיר למ״ר ביישוב לשנת {year}, מותאם לגודל, לגיל ולבנייה חדשה לפי המקדמים ממודל המחירים שלנו. הוא לא יודע מה הרחוב, הקומה, המצב, החניה או המרפסת, אז התייחסו אליו כנקודת פתיחה, לא כהערכת שווי.",
      "est.town": "יישוב", "est.fewSales": " (מעט עסקאות)",
      "est.size": "גודל, מ״ר", "est.yearBuilt": "שנת בנייה (לא חובה)",
      "est.roomsOpt": "חדרים (לא חובה)", "est.egYear": "למשל 1995",
      "est.egRooms": "למשל 3.5", "est.newBuild": "חדש או עדיין בבנייה",
      "est.button": "הערכת מחיר", "pay.title": "תשלום חודשי",
      "pay.lede": "מבוסס על ההערכה למעלה. הריבית, ההון העצמי והתקופה הם ההנחות שלכם: הגדירו אותם לפי הצעת הבנק שלכם.", "pay.down": "הון עצמי, %",
      "pay.rate": "ריבית, % לשנה", "pay.term": "תקופה, שנים",
      "est.resultFor": "מחיר מכירה משוער ל־{area} מ״ר ב{town}", "est.middleHalf": "החצי האמצעי של המכירות ביישוב הזה: {lo} עד {hi}",
      "est.tooFewTown": "ביישוב הזה יש מעט מדי עסקאות ב־{year} כדי לתת מחיר משלו, אז במקום זה משתמשים בחציון הארצי. התייחסו לזה כנתון גס מאוד.", "est.howH": "איך הנתון מחושב",
      "est.stepBase": "מתחילים מחציון היישוב, {base} למ״ר ({year}), בגודל אופייני של {size} מ״ר.", "est.stepSize": "גודל: המחיר עולה עם השטח, בערך בגמישות {el}. {area} מ״ר לעומת {size} מ״ר נותן ×{factor}.",
      "est.stepAge": "גיל: {detail}.", "est.stepAgeDetail": "{years} שנים, {pct}% לעשור, נותן ×{factor}",
      "est.stepAgeNone": "לא ניתנה שנת בנייה, אז אין התאמת גיל", "est.stepNew": "חדש או בבנייה: {detail}.",
      "est.stepNewDetail": "{pct}% נותן ×{factor}", "est.stepNewNone": "לא הוחל",
      "est.stepRange": "טווח: האחוזון ה־25 עד ה־75 של המחיר למ״ר ביישוב לשנת {year}.", "est.modelNote": "מודל המחירים: R² {r2} על {n} עסקאות (R² {r2b} מ־2022 ואילך). אלה קשרים ממחירים מוצהרים, לא סיבות.",
      "pay.onLoan": "תשלום חודשי על הלוואה של {loan}", "pay.downLabel": "הון עצמי:",
      "pay.total": "סך ההחזר במשך {years}:", "pay.interest": "מתוכו ריבית:",
      "pay.excludes": "לא כולל מס רכישה, עמלות, ביטוח ומגבלות המלווה על גודל ההלוואה וההכנסה. הריבית אינה הצעת מחיר.", "est.conf": "רמת ביטחון: <strong>{level}</strong> — {note} ב־{w} החודשים האחרונים.",
      "est.confHigh": "גבוהה", "est.confMed": "בינונית",
      "est.confLow": "נמוכה", "est.confHighNote": "10 עסקאות דומות ומעלה",
      "est.confMedNote": "5 עד 9 עסקאות דומות", "est.confLowNote": "פחות מ־5 עסקאות דומות",
      "est.filterArea": "{lo} עד {hi} מ״ר", "est.filterRooms": "כ־{rm} חדרים (\u2066±0.5\u2069)",
      "est.filterBuilt": "נבנה סביב {by} (\u2066±10\u2069 שנים)", "est.compsH": "עסקאות דומות",
      "est.salesFrom": "עסקאות מהחודשים האחרונים", "est.monthsOption": "{m} חודשים",
      "est.noComps": "אין עסקה רשומה ב{town} שמתאימה ל־{filter}, ב־{w} החודשים האחרונים.", "est.saveSearch": "שמירת החיפוש הזה",
      "est.compsSummary": "{sales} ב{town} ב־{w} החודשים האחרונים, {filter}. חציון מחיר {med}, חציון ₪ למ״ר {medPpm}.", "est.medTimes": "חציון ₪ למ״ר × {area} מ״ר:",
      "est.weakGuide": "פחות מחמש עסקאות דומות, אז הנתונים למעלה הם מדריך חלש. נסו תקופה ארוכה יותר.", "est.compsFoot": "החדשות ביותר מוצגות: {shown} מתוך {total}. הרשומות עד {date}. החציונים אינם מותאמים לקומה, למצב או לרחוב.",
      "est.compsUnavailable": "עסקאות דומות אינן זמינות כרגע.", "est.parcelAria": "חלקה {id}: גוש {g}, חלקה {h}",
      "save.saving": "שומר…", "save.saved": "נשמר ל־{days}. <a href=\"#/saved?k={token}\">פתיחת החיפוש השמור</a>. כל מי שיש לו את הקישור יכול לראות אותו.",
      "save.failed": "לא הצלחנו לשמור: {err}", "sale.colDate": "תאריך",
      "sale.colPrice": "מחיר", "sale.colArea": "שטח",
      "sale.colRooms": "חדרים", "sale.colBuilt": "שנת בנייה",
      "sale.colPpm": "₪ למ״ר", "sale.colParcel": "חלקה",
      "pcl.title": "מכירות בחלקה אחת", "pcl.loading": "טוען את מפתח החלקות…",
      "pcl.loadFailH": "נתוני החלקות לא נטענו", "pcl.lede": "ראו את הדירות שנמכרו בחלקה אחת. חלקה מזוהה לפי הגוש ומספר החלקה, שמופיעים בנסח הטאבו ובחוזי רכישה. מוצגות רק מכירות של יחידות שלמות של נכסי מגורים.",
      "pcl.block": "גוש", "pcl.parcel": "חלקה",
      "pcl.blockPh": "מספר גוש", "pcl.parcelPh": "מספר חלקה",
      "pcl.lookup": "חיפוש", "pcl.addrSearch": "חיפוש לפי כתובת",
      "pcl.addrPh": "רחוב, או רחוב ומספר, ביישוב שנבחר למעלה", "pcl.suggLabel": "הצעות רחובות",
      "pcl.enterBoth": "הזינו גם את הגוש וגם את מספר החלקה.", "pcl.lookingUp": "מחפש ב{town}…",
      "pcl.loadFailTown": "לא הצלחנו לטעון את נתוני החלקות ליישוב הזה. {err}", "pcl.none": "אין מכירת מגורים רשומה לגוש {g}, חלקה {h} ב{town}. בדקו את המספרים בנסח הטאבו. חלקה עם מכירות מסחריות בלבד, או מכירות של חלקים בלבד, תיראה כאן ריקה.",
      "pcl.head": "גוש {g}, חלקה {h} · {town}", "pcl.medianPpm": "חציון מחיר למ״ר: {ppm}",
      "pcl.buildingsShare": "{buildings} חולקים את הגוש והחלקה האלה:", "pcl.buildingsNote": "המרשם מציג כתובות לחלקה כולה, לא לכל מכירה, אז אי אפשר לקשור מכירה למטה לאחד המבנים האלה.",
      "pcl.addrInRegister": "כתובת במרשם:", "pcl.noAddr": "המרשם לא נותן כתובת רחוב לחלקה הזאת.",
      "pcl.recentH": "המכירות האחרונות", "pcl.unitCol": "יחידה (תת־חלקה)",
      "pcl.unitTitle": "תת־חלקה: מספר היחידה במרשם המקרקעין", "pcl.foot": "רשומות העסקאות מזהות את היחידה בכל מכירה לפי מספר תת־החלקה, לא לפי מספר דירה, ולא נותנות את הקומה. הספירה כוללת כל מכירה בחלקה הזאת. הטבלה מציגה את {recent} האחרונות. הרשומות עד {date}, מרשומות העסקאות הציבוריות של רשות המסים.",
      "pcl.addrHint": "הקלידו חלק מכתובת או מרחוב כדי לראות את החלקות שמתאימות.", "pcl.addrLoadFail": "נתוני הכתובות לא נטענו. {err}",
      "pcl.noAddrMatch": "אין חלקה ביישוב הזה עם כתובת במרשם שמכילה ״{q}״. {hint}", "pcl.hintLatin": "שמות הרחובות במרשם בעברית — הקלידו את הרחוב בעברית, או את שם היישוב באנגלית כדי לראות את רחובותיו.",
      "pcl.hintOnly": "רק חלקות שיש להן כתובת במרשם אפשר למצוא ככה.", "pcl.matchSummary": "נמצאו {parcels}{more}. בחרו חלקה כדי לראות את המכירות בה.",
      "pcl.matchMore": " — מוצגות 25 החלקות עם הכי הרבה מכירות", "pcl.colAddr": "כתובת במרשם",
      "pcl.colBlockParcel": "גוש־חלקה", "pcl.colSales": "מכירות",
      "pcl.colMedianPpm": "חציון ₪ למ״ר", "pcl.liveChecking": "בודק בשירות החי את כל המכירות בחלקה הזאת…",
      "pcl.liveH": "כל המכירות בחלקה הזאת", "pcl.liveSummary": "{sales}{more}. רשומות עד {date}. מהשירות החי.",
      "pcl.liveMore": " — החדשות ביותר מוצגות ({shown})", "pcl.liveFail": "השירות החי לא ענה, אז מוצגים רק הנתונים למעלה.",
      "about.h1": "על הנתונים", "aboutSum.h": "תקציר בעברית",
      "aboutSum.what": "האתר מציג חציון מחיר למ״ר ליישובים ולשכונות בישראל, דירוגי רחובות חמים ושכונות מבוקשות, הערכה גסה של מחיר דירה, ואת המכירות הרשומות בחלקה אחת (גוש וחלקה).", "aboutSum.source": "כל מכירה היא רשומת עסקה שפרסמה רשות המסים (gov.il), והועתקה לשימוש ציבורי על ידי over.org.il. העסקאות מ־1998 עד {date}.",
      "aboutSum.closed": "עסקאות שנסגרו בלבד: מחירי מכירה מוצהרים, לא מחירי ביקוש. חציון אינו הערכת שווי, שומה או ייעוץ, ומחיר מוצהר לא בהכרח זהה למחיר הסופי ששולם.", "aboutSum.counted": "דירות ובתים בלבד, נכסים שלמים בלבד, ומחירים או גדלים שברור שהם שגויים מוסרים — אלה העסקאות התקינות שמאחורי כל נתון.",
      "aboutSum.reliable": "נתון ליישוב מתפרסם מ־5 עסקאות תקינות, ונקרא אמין רק מ־{min}+. מתחת לזה הוא גלוי עם אזהרה; פחות מ־5 לעיון בלבד. פחות מ־10: מסומן ״מעט עסקאות״, מוצג כמחצית האמצעית, לא מדורג.", "aboutSum.englishH": "ההסבר המלא, באנגלית",
      "aboutSum.englishNote": "השיטה המלאה, המגבלות, הרישיון והייחוס למטה מופיעים באנגלית.",
      "sv.title": "חיפוש שמור",
      "sv.titlePlural": "חיפושים שמורים",
      "sv.noService": "חיפושים שמורים צריכים את שירות nadlan2, שלא הוגדר לאתר הזה.",
      "sv.openFail": "לא הצלחנו לפתוח את החיפוש השמור הזה. אולי הוא פג, או שהשירות לא ענה.",
      "sv.townFallback": "יישוב {code}",
      "sv.condArea": "{area} מ״ר (\u2066±15%\u2069)",
      "sv.condWindow": "ב־{w} החודשים האחרונים",
      "sv.condRooms": "כ־{rooms} חדרים",
      "sv.condBuilt": "נבנה סביב {y} (\u2066±10\u2069 שנים)",
      "sv.h1": "חיפוש שמור: {who}",
      "sv.medianPpm": "חציון ₪ למ״ר:",
      "sv.checkBtn": "בדקו עסקאות חדשות",
      "sv.checkNote": "בדיקת עסקאות חדשות מקדמת את תאריך הבדיקה, אז הבדיקה הבאה מתחילה מהרשומות של היום. כל מי שיש לו את הקישור יכול לראות את החיפוש.",
      "sv.checking": "בודק…",
      "sv.newSince": "<strong>{sales}</strong> מאז {date}{more}.",
      "sv.newMore": " — החדשות ביותר מוצגות ({n})",
      "sv.noNew": "אין עסקאות חדשות מאז {date}.",
      "sv.checkFail": "הבדיקה לא הושלמה. {err}",
      "an.lede": "חישובי עסקה, עסקאות סגורות דומות, תשואה, מומנטום ומה שלא ידוע — מעסקאות שנסגרו של רשות המסים ומנתוני הלמ״ס בלבד. לכל מספר יש מקור, תקופה וגודל מדגם; כשלא יודעים, כתוב לא ידוע. לא הערכת שווי ולא ייעוץ השקעות.",
      "an.sections": "חלקי ניתוח ההשקעות",
      "an.tabAnalyse": "ניתוח",
      "an.tabCompare": "השוואה",
      "an.tabWatch": "רשימת מעקב",
      "an.townLabel": "יישוב (למילוי מראש ולחלקי היישוב)",
      "an.prefill": "מולא מראש מ{town}: מחיר מכירה חציוני {price} ({year}, {n} עסקאות תקינות, עסקאות שנסגרו של רשות המסים){rent}. אפשר לערוך הכול; התוצאות עוקבות אחרי המספרים שלכם.",
      "an.prefillRent": " ושכר דירה ממוצע {rent} לחודש (12 החודשים האחרונים, חוזים מדווחים, גודל המדגם אינו מפורסם בקובץ המצורף)",
      "an.prefillNoRent": " — אין נתון שכר דירה מצורף ליישוב הזה, אז תיבת שכר הדירה היא מספר עגול לדוגמה",
      "an.glossarySummary": "מונחים מרכזיים והסתייגויות",
      "an.glossaryBody": "<p><strong>תשואה ברוטו</strong> — שכר דירה שנתי חלקי המחיר, לפני כל הוצאה. <strong>תשואה נטו (Cap rate)</strong> — ההכנסה התפעולית נטו אחרי תקופות ללא שוכר, ניהול ותחזוקה, חלקי המחיר, לפני המשכנתה. <strong>תשואה על ההון</strong> — התזרים בשנה הראשונה חלקי המזומן שהשקעתם. <strong>שיעור תשואה פנימי (IRR)</strong> — התשואה השנתית המשתמעת מהתזרימים ומהמכירה בהנחות שלכם; היא טובה רק כמו ההנחות. <strong>נקודת איזון</strong> — שכר הדירה או המחיר שבו התזרים בשנה הראשונה הוא בדיוק אפס.</p>\n          <p>כל ברירות המחדל הן דוגמאות להמחשה, לא ייעוץ השקעות, לא שמאות ולא תחזית. מספרים מהעירייה/רשות המסים מוצגים עם מקור, תקופה וגודל מדגם; מה שלא ידוע מסומן כלא ידוע. תשואת היישוב מחושבת כשכר דירה ממוצע כפול 12 חלקי המחיר החציוני; מדד התשואה של צינור הנתונים מבוסס אחרת ומוצג בנפרד.</p>",
      "an.calcH": "מחשבון עסקה",
      "an.compsH": "עסקאות סגורות דומות",
      "an.yieldH": "תשואה לפי יישוב",
      "an.momentumH": "מומנטום",
      "an.riskH": "כרטיס סיכון",
      "an.loadingComps": "טוען עסקאות שנסגרו…",
      "an.csvCalc": "הורדת CSV של המחשבון",
      "an.copyLink": "העתקת קישור לשיתוף",
      "an.copied": "הקישור הועתק — הוא כולל את הנתונים שהזנתם.",
      "an.copyManual": "העתיקו את הקישור משורת הכתובת — הוא כולל את הנתונים שהזנתם.",
      "an.defaultsNote": "ברירות המחדל הן דוגמאות להמחשה בלבד (דצמבר 2026), לא ייעוץ ולא תנאי מס או משכנתה עדכניים — ערכו כל שדה לנתונים שלכם.",
      "an.f.price": "מחיר, ₪",
      "an.f.equity": "הון עצמי, %",
      "an.f.rate": "ריבית משכנתה, % לשנה",
      "an.f.term": "תקופת משכנתה, שנים",
      "an.f.tax": "מס רכישה והוצאות, % מהמחיר (ההנחה שלכם)",
      "an.f.rent": "שכר דירה, ₪ לחודש",
      "an.f.vacancy": "תקופות ללא שוכר, % משכר הדירה",
      "an.f.maint": "תחזוקה, ₪ לחודש",
      "an.f.insurance": "ביטוח, ₪ לחודש",
      "an.f.mgmt": "דמי ניהול, % משכר הדירה שנגבה",
      "an.f.rentGrowth": "עליית שכר דירה, % לשנה (ההנחה שלכם)",
      "an.f.exit": "מכירה בעוד, שנים",
      "an.f.appreciation": "עליית מחיר, % לשנה (ההנחה שלכם)",
      "an.f.selling": "הוצאות מכירה, % ממחיר המכירה",
      "an.verdictPos": "המסקנה לפי הנתונים שהזנתם: תזרים חיובי של {amt} בשנה הראשונה, תשואה נטו {cap}.",
      "an.verdictNeg": "המסקנה לפי הנתונים שהזנתם: אתם מוסיפים {amt} בשנה הראשונה; שכר הדירה לאיזון הוא {rent}.",
      "an.verdictNote": "",
      "an.perMonth": "{amt} לחודש",
      "an.capRate": "תשואה נטו (Cap rate)",
      "an.capRateSub": "הכנסה תפעולית נטו {noi} בשנה חלקי המחיר — אחרי תקופות ללא שוכר, ניהול ועלויות קבועות, לפני המשכנתה",
      "an.grossYield": "תשואה ברוטו",
      "an.grossYieldSub": "שכר דירה כפול 12 חלקי המחיר, לפני כל הוצאה",
      "an.cashOnCash": "תשואה על ההון, שנה ראשונה",
      "an.cashOnCashSub": "התזרים בשנה הראשונה חלקי {cash} מזומן שהושקע (הון עצמי + מס והוצאות)",
      "an.monthlyCF": "תזרים חודשי, שנה ראשונה",
      "an.monthlyCFSub": "אחרי החזר משכנתה חודשי של {pay}",
      "an.irr": "שיעור תשואה פנימי עד המכירה",
      "an.noIrr": "אין שיעור תשואה פנימי",
      "an.irrSub": "{years}, בהנחת מכירה ב־{price} — טוב רק כמו ההנחה הזאת",
      "an.breakEvenRent": "שכר דירה לאיזון",
      "an.breakEvenRentSub": "שכר הדירה שבו התזרים בשנה הראשונה הוא בדיוק אפס",
      "an.breakEvenPrice": "מחיר לאיזון",
      "an.breakEvenPriceSub": "המחיר שבו התזרים בשנה הראשונה הוא אפס, באותו אחוז הון עצמי",
      "an.loan": "משכנתה",
      "an.loanSub": "יתרה בעת המכירה {bal}",
      "an.dealNote": "אלה ההנחות שלכם, לא תחזית ולא ייעוץ. ברירת המחדל למס רכישה והוצאות (5%) היא מספר להמחשה מדצמבר 2026 — בדקו את המדרגות העדכניות ואת המעמד שלכם לפני שמסתמכים עליה. התחזוקה והביטוח נשארים קבועים; דמי הניהול נגבים משכר הדירה שנגבה בפועל.",
      "an.sensH": "רגישות: תשואה על ההון, שנה ראשונה",
      "an.sensCaption": "תשואה על ההון לפי שכר דירה וריבית משכנתה",
      "an.sensRent": "שכר דירה",
      "an.sensNote": "אותה עסקה, רק שכר הדירה (שורות) וריבית המשכנתה (עמודות) זזים, בנקודות אחוז (pp). כל השאר נשאר לפי הנתונים שהזנתם למעלה.",
      "an.yieldNoData": "נתוני שכר דירה ותשואה אינם זמינים בפריסה הזאת, אז לא מוצגת תצוגת תשואה במקום להמציא אחת.",
      "an.yieldNoneGate": "אף יישוב לא עובר את סף האמינות (שנה עדכנית, לפחות 30 עסקאות) עם שכר דירה ומחיר חציוני גם יחד.",
      "an.yieldNote": "תשואת שכירות ברוטו לפי יישוב, מהגבוהה לנמוכה, מחושבת כאן כ<strong>שכר דירה ממוצע כפול 12 חלקי מחיר מכירה חציוני</strong> כדי שתוכלו לבדוק כל שורה מהנתונים שבה. מקור: נתוני רשות המסים בעיבוד האתר הזה · שכר דירה: 12 החודשים האחרונים (ממוצע של דירות מושכרות, גודל המדגם אינו מפורסם בקובץ המצורף; לא מותאם לגודל, לגיל או למיקום, והדירות המושכרות אינן אותן דירות שנמכרו) · מחיר חציוני: {year} · המספר שמוצג הוא עסקאות תקינות באותה שנה. מדורג רק כשיש 30 עסקאות ומעלה והנתון עדכני; {below} מתחת לסף הזה אינם מדורגים. מדד התשואה של צינור הנתונים מבוסס אחרת ולעתים אינו תואם את שכר הדירה כפול 12 חלקי החציון, אז הוא מוצג בנפרד בכל שורה ולעולם אינו מדורג. שכר דירה מבוקש אינו בשימוש כאן — אלה חוזים מדווחים.",
      "an.yieldRow": "{y} = שכר דירה {rent} לחודש כפול 12 חלקי חציון {price} ({year}, {n} עסקאות)",
      "an.yieldPipeline": "מדד התשואה של צינור הנתונים {y} (בסיס אחר, לא מדורג)",
      "an.yieldLow": "תשואה נמוכה {y}",
      "an.yieldHigh": "תשואה גבוהה {y}",
      "an.yieldShowAll": "הצגת כל {n} היישובים המדורגים (10 הראשונים למעלה)",
      "an.momNote": "שינוי בחציון ₪ למ״ר ב{town} עד {year}. מקור: עסקאות שנסגרו של רשות המסים · חציונים פשוטים, לא מותאמים לגודל, לגיל או לתמהיל · שינוי מסומן, לא מדורג, כשלאחת התקופות יש פחות מ־30 עסקאות. תנועה בעבר אינה תחזית.",
      "an.momChange": "שינוי",
      "an.momSalesThenNow": "עסקאות, אז ← עכשיו",
      "an.momReliability": "אמינות",
      "an.momNoFigure": "אין נתון לאחת התקופות",
      "an.momBelowGate": "מתחת לסף (\u2066n < 30\u2069) — להתייחס בזהירות",
      "an.momGateOk": "\u2066n ≥ 30\u2069 בשתי התקופות",
      "an.momQuartersSummary": "רבעון אחר רבעון (חציון ₪ למ״ר וכמות עסקאות)",
      "an.momPartial": "(חלקי, עד {date})",
      "an.momQuarterNote": "רבעונים עם פחות מ־{min} עסקאות אינם בקובץ המצורף. הרבעון החדש ביותר חלקי.",
      "an.momNoQuarters": "אין סדרה רבעונית מצורפת ליישוב הזה.",
      "an.riskSample": "מדגם עסקאות",
      "an.riskSampleVal": "{n} עסקאות תקינות, {year}{extra}",
      "an.riskNotLatest": " (לא השנה המלאה האחרונה — מעט עסקאות)",
      "an.riskSampleNote": "עסקאות שנסגרו של רשות המסים. דירוגים באתר הזה צריכים 30 עסקאות ומעלה; מתחת לזה הנתונים מסומנים, לא מדורגים.",
      "an.riskCluster": "אשכול חברתי־כלכלי",
      "an.riskClusterVal": "{n} מתוך 10",
      "an.riskClusterUnknown": "לא ידוע — לא ברשימת הלמ״ס",
      "an.riskClusterNote": "רשימת הלמ״ס לשנת {year} (1 הנמוך ביותר, 10 הגבוה ביותר). {note}",
      "an.riskClusterDataNote": "האשכול מתאר את המקום, לא את הדירות שבו. ערים אינן ברשימה הזאת.",
      "an.riskClusterNoFile": "קובץ הלמ״ס אינו זמין בפריסה הזאת.",
      "an.riskAge": "גיל בניין",
      "an.unknownNotShown": "לא ידוע — עדיין לא מוצג",
      "an.riskAgeNote": "שכבות החלקות וגיל הבניינים מחכות לאסימון GovMap ולתנאיו. עד אז לא מציגים כלום במקום לנחש גיל.",
      "an.riskArnona": "ארנונה (מס עירוני)",
      "an.riskArnonaNote": "לא נמצא בנתונים החוקיים המצורפים ליישוב הזה. בדקו את צו הארנונה העדכני של העירייה לנכס המדויק.",
      "an.riskFlood": "סיכון הצפה",
      "an.notShownYet": "עדיין לא מוצג",
      "an.riskFloodNote": "עדיין אין שכבת הצפה חוקית מצורפת, אז לא נטען דבר לכאן או לכאן.",
      "an.riskSupply": "היצע עתידי (היתרים / תמ״א / מטרו)",
      "an.riskSupplyNote": "רק מקורות פתוחים חוקיים שכבר בקטלוג יכולים להופיע כאן, כל אחד מתוארך ועם מקור. אף אחד עדיין לא מצורף ליישוב הזה, אז השכבה חסרה עם ההסבר הזה במקום להתמלא בניחושים.",
      "an.riskAsking": "מחירי ביקוש / ימים בשוק",
      "an.notShown": "לא מוצג",
      "an.riskAskingNote": "אתרי מודעות צריכים אישור בכתב לפני כל איסוף. לא מופיעים כאן מודעות, שכר דירה מבוקש או ימים בשוק מומצאים; עסקאות שנסגרו בלבד.",
      "an.riskNote": "כרטיס סיכון: מה שלא ידוע מסומן כלא ידוע — גיל בניין, ארנונה, סיכון הצפה והיצע עתידי אינם מוצגים עד שיהיה מקור חוקי ומתוארך. לא מנחשים.",
      "an.compsNoData": "עסקאות סגורות דומות אינן זמינות בפריסה הזאת (הקובץ הזה נבנה ממאגר העסקאות ואינו ב־git), אז לא מוצגות עסקאות דומות במקום להמציא אותן. <a href=\"#/estimate?t={code}\">עמוד ההערכה</a> משתמש באותו מקור כשהוא קיים.",
      "an.compsNone": "אין עסקה סגורה רשומה ב{town} שמתאימה ב־{months} החודשים האחרונים.",
      "an.compsSummary": "{sales} · רשומות רשות המסים עד {date} · {months} החודשים האחרונים{rooms}. {gate}הקומה אינה ברשומות העסקאות, אז כל התאמה למטה היא אחוז מפורש שלכם, שמוחל באותה דרך על כל עסקה דומה. אין מודל נסתר.",
      "an.compsRooms": " · כ־{rooms} חדרים (\u2066±0.5\u2069)",
      "an.compsBelowGate": "מתחת לסף הדירוג (\u2066n ≥ 30\u2069) — מסומן, לא מדורג. ",
      "an.compsAdjMedian": "חציון מותאם ₪ למ״ר",
      "an.compsIqr": "טווח בין־רבעוני {q1}–{q3} · {n} עסקאות",
      "an.compsAdjTotal": "סך ההתאמות שלכם {total}",
      "an.compsAdjCol": "₪ למ״ר מותאם",
      "an.compsShown": "החדשות ביותר מוצגות: {shown} מתוך {total}.",
      "an.compsCsv": "הורדת CSV של העסקאות הדומות",
      "an.compsFrom": "עסקאות שנסגרו מהחודשים האחרונים",
      "an.compsRoomsLabel": "חדרים (לא חובה, \u2066±0.5\u2069)",
      "an.compsAny": "הכול",
      "an.adj.floor": "התאמת קומה, %",
      "an.adj.age": "התאמת גיל ומצב, %",
      "an.adj.reno": "התאמת שיפוץ, %",
      "an.adj.parking": "התאמת חניה, %",
      "an.adj.mamad": "התאמת ממ״ד, %",
      "an.bvrH": "לקנות מול לשכור ולהשקיע",
      "an.bvrFraming": "<strong>המסגרת:</strong> גרים באותו בית בשני המקרים, באותו שכר דירה. קנייה: המזומן ההתחלתי מושקע בבית, בכל שנה משלמים משכנתה ועלויות שוטפות במקום שכר דירה (אם משכירים אותו במקום זה, שכר הדירה של השוכר נכנס ושכר הדירה שלכם לבית מקביל יוצא — תקופות ללא שוכר ודמי ניהול חלים רק בקריאה הזאת, אז אפסו אותם אם תגורו בו), ובעת המכירה נשארים עם תמורת המכירה נטו. שכירות: המזומן ההתחלתי נשאר מושקע בתשואה החלופית שלכם ומשלמים שכר דירה בכל שנה. שכר הדירה נספר בדיוק פעם אחת בכל צד — לעולם לא נוסף לקנייה וגם מופחת מהשכירות. התזרימים השנתיים של שני הצדדים מצטברים בתשואה החלופית שלכם עד שנת המכירה. מתעלם ממס על רווחי השקעה ועל שכר דירה.",
      "an.altLabel": "תשואה חלופית מהשקעה, % לשנה (ההנחה שלכם)",
      "an.propsH": "השוואת 2–4 נכסים",
      "an.propsNote": "הנתונים שלכם בלבד — שום דבר כאן אינו מודעה. השורה השנייה מתחילה כ<strong>דוגמה</strong> מסומנת בבירור (נתונים להמחשה, לא נכס אמיתי); ערכו אותה או מחקו את המחיר שלה כדי להסיר אותה. ההנחות המשותפות מהטופס למעלה (תקופות ללא שוכר, עלויות, צמיחה, מכירה) חלות על כל שורה; מחיר, שכר דירה, הון עצמי וריבית הם לכל נכס. הקישור כולל את השורות.",
      "an.propsFillTwo": "מלאו לפחות שני נכסים (מחיר מעל אפס) כדי להשוות ביניהם זה לצד זה.",
      "an.propCol": "נכס",
      "an.capRateCol": "תשואה נטו",
      "an.grossYieldCol": "תשואה ברוטו",
      "an.cashOnCashCol": "תשואה על ההון, שנה 1",
      "an.monthlyCFCol": "תזרים חודשי",
      "an.irrCol": "שיעור תשואה פנימי עד המכירה",
      "an.cashInCol": "מזומן שהושקע",
      "an.bvrVerdictBuy": "המסקנה לפי הנתונים שהזנתם: הקנייה מסיימת ביתרון של {amt} במשך {years}.",
      "an.bvrVerdictRent": "המסקנה לפי הנתונים שהזנתם: שכירות והשקעה מסיימות ביתרון של {amt} במשך {years}.",
      "an.bvrBuyLabel": "קנייה: מצב נטו בעת המכירה",
      "an.bvrBuySub": "מכירה נטו ועוד תזרימים שנתיים אחרי משכנתה, עלויות ושכר הדירה שכבר לא משלמים, בהצטברות של {alt}",
      "an.bvrRentLabel": "שכירות והשקעה: מצב נטו בעת המכירה",
      "an.bvrRentSub": "מזומן התחלתי {cash} מושקע ב־{alt}, פחות שכר הדירה ששולם בכל שנה",
      "an.bvrDiffLabel": "קנייה פחות שכירות",
      "an.bvrDiffSub": "במשך {years}, לפי ההנחות שלכם — שכר הדירה נספר פעם אחת בכל צד",
      "an.propName": "שם",
      "an.propPlaceholder": "נכס {n}",
      "an.propPricePh": "למשל 1,500,000",
      "an.propRent": "שכר דירה, ₪ לחודש",
      "an.propRentPh": "למשל 5,000",
      "an.propEquity": "הון עצמי, %",
      "an.propRate": "ריבית, %",
      "an.exampleProp": "נכס לדוגמה B (להמחשה — ערכו או מחקו)",
      "an.propMedianName": "חציון {town}",
      "an.watchH": "רשימת מעקב (במכשיר הזה בלבד)",
      "an.watchNote": "נשמר באחסון המקומי של הדפדפן הזה. בלי חשבון, שום דבר לא נשלח לשום מקום, בלי התראות — הרשימה נבדקת מול הנתונים המצורפים בכל פעם שפותחים את העמוד הזה.",
      "an.watchAdd": "הוספת {town}",
      "an.watchCsv": "הורדת CSV של רשימת המעקב",
      "an.watchEmpty": "עדיין לא נשמר כלום. הוסיפו את היישוב למעלה, או בחרו יישוב אחר והוסיפו אותו.",
      "an.watchYieldCol": "תשואה ברוטו (שכר דירה כפול 12 חלקי חציון)",
      "an.watchSinceCol": "מאז השמירה",
      "an.watchSavedCol": "נשמר",
      "an.watchRemove": "הסרה",
      "an.watchRowSub": "{year} · {n} עסקאות",
      "an.watchPipeline": "מדד צינור הנתונים {y}",
      "an.watchFoot": "חציון ₪ למ״ר ושינוי בשנה: עסקאות שנסגרו של רשות המסים, {year}. תשואה ברוטו: שכר דירה ממוצע (12 החודשים האחרונים, חוזים מדווחים, גודל המדגם אינו מפורסם בקובץ המצורף) כפול 12 חלקי מחיר חציוני — אותה הגדרה כמו בתצוגת התשואה; מדד התשואה של צינור הנתונים מתחתיו מבוסס אחרת ואינו מדורג. ״מאז השמירה״ משווה את החציון המצורף של היום לחציון שנשמר כששמרתם — נבדק רק כשפותחים את העמוד הזה. אין התראות ואין חשבון; התראות דחיפה מחכות לאישור חשבונות.",
      "shell.h1": "בכמה נמכרו דירות בישראל",
    },
  };
  let LANG = "en";
  const isHe = () => LANG === "he";
  function t(key, vars) {
    let s = (STR[LANG] && STR[LANG][key]) || STR.en[key] || key;
    if (vars) for (const [k, v] of Object.entries(vars)) s = s.split("{" + k + "}").join(String(v));
    return s;
  }
  const tr = t; // alias for scopes where a town parameter shadows t
  // Plural-aware counts. Hebrew: 1 עסקה אחת / 2 שתי עסקאות / n עסקאות.
  const salesWord = (n) => {
    if (!isHe()) return `${num(n)} sale${n === 1 ? "" : "s"}`;
    if (n === 1) return "עסקה אחת";
    if (n === 2) return "שתי עסקאות";
    return `${num(n)} עסקאות`;
  };
  const daysWord = (n) => {
    if (!isHe()) return `${n} day${n === 1 ? "" : "s"}`;
    if (n === 0) return "היום";
    if (n === 1) return "יום אחד";
    if (n === 2) return "יומיים";
    return `${num(n)} ימים`;
  };
  const yearsWord = (n) => {
    if (!isHe()) return `${n} year${n === 1 ? "" : "s"}`;
    if (n === 1) return "שנה אחת";
    if (n === 2) return "שנתיים";
    return `${num(n)} שנים`;
  };
  const parcelsWord = (n) => {
    if (!isHe()) return `${num(n)} parcel${n === 1 ? "" : "s"}`;
    if (n === 1) return "חלקה אחת";
    if (n === 2) return "שתי חלקות";
    return `${num(n)} חלקות`;
  };
  const buildingsPhrase = (n) => {
    if (!isHe()) return `${num(n)} buildings`;
    if (n === 2) return "שני מבנים";
    return `${num(n)} מבנים`;
  };
  const compsWord = (n) => {
    if (!isHe()) return `${num(n)} comparable sale${n === 1 ? "" : "s"}`;
    if (n === 1) return "עסקה דומה אחת";
    if (n === 2) return "שתי עסקאות דומות";
    return `${num(n)} עסקאות דומות`;
  };
  const closedWord = (n) => {
    if (!isHe()) return `${num(n)} closed sale${n === 1 ? "" : "s"}`;
    if (n === 1) return "עסקה סגורה אחת";
    if (n === 2) return "שתי עסקאות סגורות";
    return `${num(n)} עסקאות סגורות`;
  };
  const newSalesWord = (n) => {
    if (!isHe()) return `${num(n)} new sale${n === 1 ? "" : "s"}`;
    if (n === 1) return "עסקה חדשה אחת";
    if (n === 2) return "שתי עסקאות חדשות";
    return `${num(n)} עסקאות חדשות`;
  };
  const townsWord = (n) => {
    if (!isHe()) return `${num(n)} town${n === 1 ? "" : "s"}`;
    if (n === 1) return "יישוב אחד";
    if (n === 2) return "שני יישובים";
    return `${num(n)} יישובים`;
  };
  // Bidi-isolate a bare number/factor in Hebrew text; English unchanged.
  const isoNum = (v) => (isHe() ? `\u2066${v}\u2069` : String(v));
  const sqm = (n) => (isHe() ? `${num(n)} מ״ר` : `${num(n)} m²`);
  const pctIso = (v) => isoNum(pct(v));
  // Data-file band/category labels are English; map the known set.
  const BAND_HE = {
    "Up to 2.5 rooms": "עד 2.5 חדרים", "3 to 3.5 rooms": "3 עד 3.5 חדרים",
    "4 to 4.5 rooms": "4 עד 4.5 חדרים", "5 or more rooms": "5 חדרים ומעלה",
    "Up to 60 m²": "עד 60 מ\"ר", "Over 60 to 80 m²": "מעל 60 עד 80 מ\"ר",
    "Over 80 to 100 m²": "מעל 80 עד 100 מ\"ר", "Over 100 to 130 m²": "מעל 100 עד 130 מ\"ר",
    "Over 130 m²": "מעל 130 מ\"ר",
    "Ground floor": "קומת קרקע", "1st and 2nd": "קומות 1–2", "3rd and 4th": "קומות 3–4",
    "5th and 6th": "קומות 5–6", "7th and above": "קומה 7 ומעלה",
    "Parks": "פארקים", "Schools": "בתי ספר", "Kindergartens": "גני ילדים", "Viewpoints": "נקודות תצפית",
  };
  const bandLabel = (v) => (isHe() && BAND_HE[v] ? BAND_HE[v] : v);
  // Region presets group CBS districts, so e.g. "North" covers the North
  // and Haifa districts together (incl. northern regional-council towns).
  const REGIONS = {
    north: ["הצפון", "חיפה"], centre: ["המרכז", "תל אביב"],
    jerusalem: ["ירושלים"], south: ["הדרום"], js: ["אזור יהודה ושומרון"],
  };
  // Geography hierarchy: region preset > CBS district (מחוז) > subdistrict
  // (נפה) > town. Town data carries district + subdistrict; each
  // subdistrict sits in exactly one district. English subdistrict names
  // live here because the data file only has the Hebrew ones.
  const SUBDISTRICT_EN = {
    "אשקלון": "Ashkelon", "באר שבע": "Beersheba", "בית לחם": "Bethlehem",
    "ג'נין": "Jenin", "גולן": "Golan", "השרון": "Sharon", "חברון": "Hebron",
    "חדרה": "Hadera", "חיפה": "Haifa", "טול כרם": "Tulkarm",
    "יזרעאל": "Jezreel", "ירדן-יריחו": "Jordan-Jericho", "ירושלים": "Jerusalem",
    "כנרת": "Kinneret", "עכו": "Acre", "פתח תקווה": "Petah Tikva",
    "צפת": "Safed", "ראמאללה": "Ramallah", "רחובות": "Rehovot",
    "רמלה": "Ramla", "שכם": "Nablus", "תל אביב": "Tel Aviv",
  };
  const subdistrictName = (sd) => (isHe() ? sd : (SUBDISTRICT_EN[sd] || sd));
  // subdistrict (Hebrew) -> its district (Hebrew), derived from the data.
  const subdistrictDistrict = () => Object.fromEntries(
    S.towns.filter((t) => t.subdistrict && t.district).map((t) => [t.subdistrict, t.district]));
  const districtName = (town) => (isHe() ? (town.district || town.district_en || "") : (town.district_en || town.district || ""));
  const isCurrent = (t) => t.reliable && t.ppm_year === S.meta.latest_full_year;
  // "Reliable" is a sample-size claim, not just "a figure exists": a
  // median from 5-29 sales can be moved a lot by a few unusual sales,
  // so those figures stay visible but are worded with care. 30+ is the
  // same gate the analyst views already use.
  const RELIABLE_MIN_SALES = 30;
  const sampleWording = (n) => (n >= RELIABLE_MIN_SALES
    ? tr("sample.reliable", { n: num(n) })
    : tr("sample.care", { n: num(n) }));

  const THIN_BELOW_SALES = 10;
  const isThinCount = (n) => (n || 0) < THIN_BELOW_SALES;
  const isThin = (t) => t.ppm != null && isThinCount(t.clean_sales);
  const thinBadge = () => `<span class="thin-badge">${tr("thin.badge")}</span>`;
  const rangeText = (t) => (t.p25_ppm == null || t.p75_ppm == null ? null : t.p25_ppm === t.p75_ppm ? ils(t.p25_ppm) : `${ils(t.p25_ppm)}–${ils(t.p75_ppm)}`);
  const townFigureHTML = (t) => {
    if (!isThin(t)) return ils(t.ppm);
    const r = rangeText(t);
    return `<span class="thin-fig">${r || ils(t.ppm)} ${thinBadge()}<span class="thin-sub">${r ? tr("thin.sub", { sales: salesWord(t.clean_sales), median: ils(t.ppm) }) : salesWord(t.clean_sales)}</span></span>`;
  };

  // Shared trust language: Source / Data as of / Coverage / Caveat. Plain text, never colour alone.
  const trustSource = () => tr("trust.source");
  function freshnessText() {
    const m = S.meta || {};
    const built = m.built_at ? new Date(m.built_at) : null;
    const valid = built && Number.isFinite(built.getTime());
    const days = valid ? Math.max(0, Math.floor((Date.now() - built.getTime()) / 86400000)) : null;
    const parts = [tr("fresh.dealsThrough", { date: m.deals_through || tr("common.unknown") })];
    if (valid) parts.push(tr("fresh.rebuilt", { date: m.built_at.slice(0, 10), days: daysWord(days) }));
    return parts.join(" · ");
  }
  function trustStripHTML() {
    const m = S.meta || {};
    const rel = num(m.towns_reliable_full_year), tot = num(m.towns_with_prices);
    return `<p class="trust-line"><strong>${tr("trust.sourceLabel")}</strong> ${trustSource()} <span aria-hidden="true">·</span> <strong>${tr("trust.asOf")}</strong> ${esc(m.deals_through)} (${tr("trust.latestFullYear", { year: esc(String(m.latest_full_year)) })}) <span aria-hidden="true">·</span> <strong>${tr("trust.coverageLabel")}</strong> ${tr("trust.coverage", { rel, tot, min: RELIABLE_MIN_SALES, hoodMin: HOOD_MIN_SALES })} <span aria-hidden="true">·</span> <strong>${tr("trust.caveatLabel")}</strong> ${tr("trust.caveat")}. <a href="https://www.nadlan.gov.il/" target="_blank" rel="noopener noreferrer">${tr("trust.official")}</a></p>
      <p class="fresh-chip"><span class="chip-dot" aria-hidden="true"></span>${esc(freshnessText())} <span class="honesty-badge">${tr("trust.closedOnly")}</span></p>
      ${isHe() ? "" : `<p class="he-under" lang="he" dir="rtl" style="margin:0">מקור: רשות המסים — עסקאות שנסגרו · מחירים מוצהרים, לא מחירי ביקוש · לא הערכת שווי</p>`}
      ${S.shapesUnavailable ? `<p class="muted" role="status">${tr("trust.shapesUnavailable")} <button type="button" id="shapes-retry">${tr("common.tryAgain")}</button></p>` : ""}`;
  }
  const nameEn = (t) => (isHe()
    ? `<bdi lang="he" dir="rtl">${esc(t.he)}</bdi>`
    : (t.en ? esc(t.en) : `<bdi lang="he" dir="rtl">${esc(t.he)}</bdi>`));
  const nameBoth = (t) => {
    if (isHe()) return t.en ? `<bdi lang="he" dir="rtl">${esc(t.he)}</bdi> <span class="muted" lang="en" dir="ltr">${esc(t.en)}</span>` : `<bdi lang="he" dir="rtl">${esc(t.he)}</bdi>`;
    return t.en ? `${esc(t.en)} <span class="muted"><bdi lang="he" dir="rtl">${esc(t.he)}</bdi></span>` : `<bdi lang="he" dir="rtl">${esc(t.he)}</bdi>`;
  };
  const plainName = (t) => t.en || t.he;
  // 34 towns have no English name, so plainName falls back to Hebrew.
  // HTML contexts must use nameEn() above (wraps that fallback in
  // <bdi lang="he" dir="rtl">); never invent an English name for them.
  // Text-only contexts (document.title, aria-label, <option> text,
  // SVG <title>, plain-text messages) cannot carry lang/dir, so
  // plainNameIso() wraps the Hebrew fallback in Unicode bidi isolates
  // (RLI..PDI) to keep surrounding numbers/punctuation in place.
  // Deliberately NOT isolated: datalist option values (goToTown matches
  // them exactly), CSV/download rows and user-editable scenario names
  // (isolates would pollute the data), and sort/search keys.
  const plainNameIso = (t) => (isHe() ? `\u2067${t.he}\u2069` : (t.en || `\u2067${t.he}\u2069`));

  /* ---------- held search index (HE + EN), built once ---------- */
  // Folds Hebrew final letters and drops niqqud/geresh quotes so «תל־אביב» matches «תל אביב».
  const normSearch = (v) => String(v ?? "").normalize("NFKD")
    .replace(/[\u05BE\-]/g, " ")
    .replace(/[\u0591-\u05C7]/g, "")
    .replace(/["'`\u05F3\u05F4]/g, "")
    .replace(/ך/g, "כ").replace(/ם/g, "מ").replace(/ן/g, "נ").replace(/ף/g, "פ").replace(/ץ/g, "צ")
    .replace(/[\s\u00a0]+/g, " ").trim().toLowerCase();
  let placeIdx = null;
  const placeIndex = () => {
    if (!placeIdx) {
      const towns = S.towns.map((t) => ({
        kind: "town", code: t.code, he: t.he, en: t.en || "",
        label: t.en ? `${t.en} · ${t.he}` : t.he,
        keys: [normSearch(t.he), normSearch(t.en)],
      }));
      const hoods = ((S.hoods && S.hoods.features) || []).map((f) => {
        const p = f.properties || {};
        const t = S.byCode.get(Number(p.code));
        return { kind: "hood", code: Number(p.code), he: p.hood, en: "", label: `${p.hood} · ${t ? plainName(t) : (p.town_en || "")}`, keys: [normSearch(p.hood)] };
      });
      placeIdx = [...towns, ...hoods].filter((e) => e.he && e.keys.some(Boolean));
    }
    return placeIdx;
  };
  /* Gross yield definition used everywhere on this site: average rent
     x 12 / median sale price. The pipeline's own yield index is a
     different basis; it is labelled separately and never ranked. */
  const grossYieldPct = (rentMonthly, medianPrice) =>
    (window.NadlanAnalyst ? window.NadlanAnalyst.townGrossYield(rentMonthly, medianPrice) : null);

  function clamp(x, a, b) { return Math.min(b, Math.max(a, x)); }
  function rampColor(v, scale = S.scale) {
    const { lo, hi } = scale;
    const t = clamp((Math.log(v) - Math.log(lo)) / (Math.log(hi) - Math.log(lo)), 0, 1) * (RAMP.length - 1);
    const i = Math.min(RAMP.length - 2, Math.floor(t));
    const f = t - i;
    const a = RAMP[i].match(/\w\w/g).map((h) => parseInt(h, 16));
    const b = RAMP[i + 1].match(/\w\w/g).map((h) => parseInt(h, 16));
    return "#" + a.map((x, k) => Math.round(x + (b[k] - x) * f).toString(16).padStart(2, "0")).join("");
  }
  const NO_DATA = "#8a8a8a"; // solid grey: no figure / too few sales
  // A neighbourhood needs the same 5 sales as a town before any figure
  // is shown: the raw median exists for a single sale (the wildest
  // bundled hood is ₪258,844/m² on 1 sale) and must never headline,
  // colour a polygon, or stretch a colour scale.
  const HOOD_MIN_SALES = 5;
  const hoodReliable = (p) => p && p.deals >= HOOD_MIN_SALES && p.ppm != null;
  const hoodFigure = (p) => (hoodReliable(p) ? p.ppm : null);
  function hoodPanelHTML(p, t, extra = "") {
    const head = `<h3><bdi lang="he" dir="rtl">${esc(p.hood)}</bdi></h3>
        <p class="muted">${nameEn(t)} · ${tr("hood.last12")} · ${tr("hood.recordsTo", { date: esc(S.meta.deals_through) })}</p>`;
    if (!hoodReliable(p)) {
      return `${head}
        <p class="note">${tr("hood.tooFew", { n: num(p.deals), min: HOOD_MIN_SALES })}</p>${extra}`;
    }
    const yrH = S.meta.latest_full_year;
    const vs = t.ppm && isCurrent(t) && !t.large_homes ? (p.ppm / t.ppm - 1) * 100 : null;
    const natH = natRow(yrH), prevNatH = natRow(yrH - 1);
    const vsNat = natH && natH.median_ppm ? (p.ppm / natH.median_ppm - 1) * 100 : null;
    const townChg = isCurrent(t) && t.chg_1y != null ? t.chg_1y : null;
    const isrChg = natH && prevNatH && natH.reliable && prevNatH.reliable && prevNatH.median_ppm ? (natH.median_ppm / prevNatH.median_ppm - 1) * 100 : null;
    const chgCell = (v) => (v == null ? `<span class="muted">${tr("bench.notShownFew")}</span>` : `<span class="${pctClass(v)}">${pct(v)}</span>`);
    return `${head}
        <p class="place-answer"><strong>${tr("hood.medianLine", { ppm: ppmFmt(p.ppm), n: num(p.deals) })}</strong></p>
        ${isHe() ? "" : `<p class="he-under" lang="he" dir="rtl">חציון מחיר למ״ר בשכונה · 12 החודשים האחרונים</p>`}
        <div class="table-wrap"><table><thead><tr><th scope="col">${tr("bench.benchmark")}</th><th scope="col" class="num">${tr("bench.medianPpm")}</th><th scope="col" class="num">${tr("bench.change1y")}</th><th scope="col" class="num">${tr("bench.vsIt")}</th></tr></thead><tbody>
          <tr><td>${tr("bench.thisPlace12", { n: num(p.deals) })}</td><td class="num">${ils(p.ppm)}</td><td class="num">${chgCell(p.chg)}</td><td class="num">—</td></tr>
          <tr><td>${tr("bench.city", { name: nameEn(t), year: esc(String(t.ppm_year)) })}</td><td class="num">${townFigureHTML(t)}</td><td class="num">${chgCell(townChg)}</td><td class="num ${pctClass(vs)}">${pct(vs)}</td></tr>
          <tr><td>${tr("bench.israel", { year: yrH })}</td><td class="num">${ils(natH ? natH.median_ppm : null)}</td><td class="num">${chgCell(isrChg)}</td><td class="num ${pctClass(vsNat)}">${pct(vsNat)}</td></tr>
        </tbody></table></div>${extra}`;
  }

  function setTitle(text) { document.title = text ? `${text} · ${isHe() ? "נדל״ן" : "Nadlan"}` : tr("title.default"); }

  /* ---------- data ---------- */
  // A slow or dropped request should not blank the page: retry a few times with a short wait.
  async function getJSON(path, tries = 3) {
    for (let i = 1; ; i++) {
      try {
        const abort = new AbortController();
        const deadline = setTimeout(() => abort.abort(), 15000);
        let r;
        try { r = await fetch(path, { signal: abort.signal }); } finally { clearTimeout(deadline); }
        if (!r.ok) throw new Error(path + " " + r.status);
        return await r.json();
      } catch (err) {
        if (i >= tries) throw err;
        await new Promise((res) => setTimeout(res, 600 * i));
      }
    }
  }
  // Newer extras are optional: a missing file leaves its block out rather than failing the site.
  const optionalJSON = (path) => getJSON(path, 2).catch(() => null);

  /* Heavy files the home first screen does not need. They load on the
     first route (or control) that needs them, never in the initial
     Promise.all, so the hero answer and town outlines paint first.
     series: explorer year/layer figures, town history, compare, analyst.
     hoods: neighbourhood polygons (town, Hot streets, explorer select).
     amenities / hood_extra: town Nearby blocks only.
     valuation: estimate page model coefficients (all towns). */
  const LAZY_FILES = {
    series: { path: "data/series.json", apply: (series) => {
      S.series = series;
      S.idx = {};
      Object.entries(series).forEach(([code, rows]) => {
        S.idx[code] = {};
        rows.forEach((r) => { S.idx[code][r[0]] = r; });
      });
    } },
    hoods: { path: "data/hoods.geojson", optional: true, apply: (hoods) => {
      if (!hoods) { S.shapesUnavailable = true; return; }
      S.hoods = hoods;
      placeIdx = null; // search index gains neighbourhoods
      addHoodOptions();
    } },
    amenities: { path: "data/amenities.json", apply: (v) => { S.amenities = v; } },
    hoodExtra: { path: "data/hood_extra.json", optional: true, apply: (v) => { S.hoodExtra = v; } },
    valuation: { path: "data/valuation.json", optional: true, apply: (v) => { S.valuation = v; } },
  };
  const lazyPromises = new Map();
  const lazyReady = (name) => lazyPromises.has(name) && LAZY_FILES[name].done === true;
  function ensureLazy(names) {
    return Promise.all(names.map((name) => {
      if (!lazyPromises.has(name)) {
        const spec = LAZY_FILES[name];
        const promise = (spec.optional ? optionalJSON(spec.path) : getJSON(spec.path))
          .then((v) => { spec.apply(v); spec.done = true; return v; });
        lazyPromises.set(name, promise);
        // A failed load is evicted, never cached forever: the next
        // attempt (retry button, re-select, revisit) refetches.
        promise.catch(() => { if (lazyPromises.get(name) === promise) lazyPromises.delete(name); });
      }
      return lazyPromises.get(name);
    }));
  }

  async function load() {
    const [meta, towns, national, shapes, rooms, quarters, rent, socio, floors] = await Promise.all([
      getJSON("data/meta.json"), getJSON("data/towns.json"), getJSON("data/national.json"), optionalJSON("data/town_shapes.geojson"), getJSON("data/rooms.json"), getJSON("data/quarters.json"),
      optionalJSON("data/rent.json"), optionalJSON("data/socioeconomic.json"), optionalJSON("data/floors.json"),
    ]);
    S.rooms = rooms;
    S.quarters = quarters;
    S.rent = rent;
    S.socio = socio;
    S.floors = floors;
    S.meta = meta;
    S.towns = towns;
    towns.forEach((t) => S.byCode.set(String(t.code), t));
    S.national = national.series;
    national.series.forEach((r) => S.nationalByYear.set(r.year, r));
    const emptyShapes = { type: "FeatureCollection", features: [] };
    S.shapes = shapes || emptyShapes;
    if (!shapes) S.shapesUnavailable = true;
    const vals = towns.filter(isCurrent).map((t) => t.ppm).sort((a, b) => a - b);
    const q = (p) => vals[Math.floor(p * (vals.length - 1))];
    S.scale = { lo: q(0.03), hi: q(0.97) };
  }

  const natRow = (y) => S.nationalByYear.get(y);
  const latestNat = () => natRow(S.meta.latest_full_year);

  /* ---------- maps ---------- */
  const REDUCED_MOTION = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
  const MOTION_MS = REDUCED_MOTION ? 0 : null; // null keeps each call site's own duration
  function newMap(el, opts) {
    // A map that cannot start (no WebGL, library blocked) must not take
    // the page's figures down with it: note it in the map box, return
    // null, and let every caller degrade to its list/tables.
    let map;
    try {
      map = new maplibregl.Map({
      container: el, style: BLANK_STYLE, attributionControl: false, dragRotate: false, pitchWithRotate: false,
      // On touch screens one finger scrolls the page past the map; two fingers move it.
      cooperativeGestures: window.matchMedia("(pointer: coarse)").matches,
        ...opts,
      });
      map.addControl(new maplibregl.NavigationControl({ showCompass: false }), opts.navPos || "top-right");
    } catch (_) {
      if (el) el.innerHTML = `<p class="note" role="status" style="margin:12px">${tr("map.couldNotStart")}</p>`;
      return null;
    }
    S.maps.push(map);
    return map;
  }

  /* ---------- map explorer (home page) ---------- */
  const BASEMAP = "https://tiles.openfreemap.org/styles/dark";
  // Change / vs-national maps: falling or below-national is green, rising or
  // above-national is red, through the canonical yellow midpoint.
  const DIV_NEG = [15, 122, 69], DIV_MID = [242, 193, 78], DIV_POS = [214, 59, 59];
  const METRICS = {
    ppm: { labelKey: "metric.ppm", fmt: ils, seq: true, dirKey: "metric.ppmDir" },
    chg1: { labelKey: "metric.chg1", fmt: pct, lim: 20, dirKey: "metric.fallingRising" },
    chg5: { labelKey: "metric.chg5", fmt: pct, lim: 100, dirKey: "metric.fallingRising" },
    vsnat: { labelKey: "metric.vsnat", fmt: pct, lim: 60, dirKey: "metric.vsnatDir" },
    // Sales run the other way: few sales red, many sales green (more sales = greener).
    sales: { labelKey: "metric.sales", fmt: num, seq: true, log: true, invert: true, dirKey: "metric.salesDir" },
  };
  const MIN_CHOICES = [5, 10, 25, 50, 100];

  function hexToRgb(h) { return h.match(/\w\w/g).map((x) => parseInt(x, 16)); }
  function mix(a, b, t) { return "#" + a.map((x, i) => Math.round(x + (b[i] - x) * t).toString(16).padStart(2, "0")).join(""); }
  function stopsColor(stops, t) {
    const n = stops.length - 1;
    const k = clamp(t, 0, 1) * n;
    const i = Math.min(n - 1, Math.floor(k));
    return mix(stops[i], stops[i + 1], k - i);
  }
  const SEQ_STOPS = RAMP.map(hexToRgb);

  // Value of one town for one metric in one year (null when missing).
  function valueOf(code, year, layer) {
    const r = S.idx[code] && S.idx[code][year];
    if (!r || r[1] == null) return null;
    if (layer === "ppm") return r[1];
    if (layer === "sales") return r[3];
    if (layer === "chg1" || layer === "chg5") {
      const p = S.idx[code][year - (layer === "chg1" ? 1 : 5)];
      if (!p || !p[1] || !p[4]) return null; // base year must be reliable too
      if (r[5] && p[5] && (r[5] / p[5] < 0.5 || r[5] / p[5] > 2)) return null; // size mix swung: not a price change
      return (r[1] / p[1] - 1) * 100;
    }
    if (layer === "vsnat") { const n = natRow(year); return n ? (r[1] / n.median_ppm - 1) * 100 : null; }
    return null;
  }

  const scaleCache = {};
  function scaleFor(layer, year) {
    const key = layer + "|" + year;
    if (scaleCache[key]) return scaleCache[key];
    const m = METRICS[layer];
    let sc;
    if (m.lim) sc = { kind: "div", lim: m.lim };
    else {
      const vals = S.towns.map((t) => S.idx[t.code] && S.idx[t.code][year]).filter((r) => r && r[4] && r[1] != null)
        .map((r) => (layer === "sales" ? r[3] : r[1])).filter((v) => v > 0).sort((a, b) => a - b);
      const q = (p) => vals[Math.floor(p * (vals.length - 1))] || 1;
      sc = { kind: "seq", lo: layer === "sales" ? Math.max(1, q(0.02)) : q(0.03), hi: q(0.97), log: !!m.log, invert: !!m.invert };
    }
    return (scaleCache[key] = sc);
  }
  function colourOf(v, sc) {
    if (sc.kind === "div") {
      const t = clamp(v / sc.lim, -1, 1);
      return t < 0 ? mix(DIV_MID, DIV_NEG, -t) : mix(DIV_MID, DIV_POS, t);
    }
    const f = sc.log ? (Math.log(v) - Math.log(sc.lo)) / (Math.log(sc.hi) - Math.log(sc.lo)) : (v - sc.lo) / (sc.hi - sc.lo);
    return stopsColor(SEQ_STOPS, sc.invert ? 1 - f : f);
  }

  function explorerHTML(pending = false) {
    const dis = pending ? " disabled" : "";
    const districts = [...new Set(S.towns.filter((t) => t.district).map((t) => [t.district, t.district_en || t.district]))];
    const uniq = [...new Map(districts.map((d) => [d[0], d])).values()].sort((a, b) => a[1].localeCompare(b[1]));
    const sdDistrict = subdistrictDistrict();
    const subdistricts = Object.keys(sdDistrict).sort((a, b) =>
      (uniq.findIndex(([d]) => d === sdDistrict[a]) - uniq.findIndex(([d]) => d === sdDistrict[b]))
      || subdistrictName(a).localeCompare(subdistrictName(b)));
    return `
      <div class="exp" id="exp">
        <div class="exp-map" id="country-map" role="region" aria-label="${tr("exp.mapLabel")}"></div>
        <aside class="exp-card exp-controls" aria-label="${tr("exp.options")}">
          <div class="exp-row"><strong>${tr("exp.options")}</strong><span class="muted" id="exp-count"></span></div>
          <p class="exp-head2" id="exp-layers-h">${tr("exp.layers")}</p>
          <div class="exp-chips" role="group" aria-labelledby="exp-layers-h">
            ${Object.entries(METRICS).map(([k, m]) => `<button class="chip" type="button" aria-pressed="false" data-layer="${k}"${dis}>${esc(tr(m.labelKey))}</button>`).join("")}
          </div>
          <p class="exp-head2">${tr("exp.filters")}</p>
          <label class="exp-label">${tr("exp.year")} <span id="exp-year-label"></span>
            <input type="range" id="exp-year"${dis} min="2000" max="${S.meta.latest_full_year}" step="1">
          </label>
          <div class="exp-grid2">
            <label class="exp-label">${tr("exp.minSales")}
              <select id="exp-min"${dis}>${MIN_CHOICES.map((n) => `<option value="${n}">${n}+</option>`).join("")}</select>
            </label>
            <label class="exp-check"><input type="checkbox" id="exp-rel"${dis}> ${tr("exp.figureOnly")}</label>
          </div>
          <p class="exp-head2" id="exp-regions-h">${tr("exp.regions")}</p>
          <div class="exp-chips" role="group" aria-labelledby="exp-regions-h">
            ${Object.keys(REGIONS).map((k) => `<button class="chip" type="button" aria-pressed="false" data-region="${k}"${dis}>${esc(tr("region." + k))}</button>`).join("")}
          </div>
          <details class="exp-districts"><summary>${tr("exp.districts")}</summary>
            <div class="exp-chips" id="exp-districts">
              ${uniq.map(([d, en]) => `<button class="chip" type="button" aria-pressed="false" data-d="${esc(d)}"${dis}>${esc(isHe() ? d : en)}</button>`).join("")}
            </div>
          </details>
          <details class="exp-districts"><summary>${tr("exp.subdistricts")}</summary>
            <div class="exp-chips" id="exp-subdistricts">
              ${subdistricts.map((sd) => `<button class="chip" type="button" aria-pressed="false" data-sub="${esc(sd)}" data-sub-district="${esc(sdDistrict[sd])}"${dis}>${esc(subdistrictName(sd))}</button>`).join("")}
            </div>
          </details>
          <p class="exp-head2">${tr("exp.findTools")}</p>
          <label class="exp-label">${tr("exp.findTown")}
            <input id="exp-search"${dis} list="town-list" dir="auto" placeholder="${tr("exp.typeName")}" autocomplete="off">
          </label>
          <div class="exp-row exp-tools">
            <button class="btn ghost" id="exp-reset" type="button"${dis}>${tr("exp.reset")}</button>
            <button class="btn ghost" id="exp-csv" type="button"${dis}>${tr("exp.csv")}</button>
            <button class="btn ghost" id="exp-full" type="button"${dis}>${tr("exp.full")}</button>
          </div>
        </aside>
        <div class="exp-card exp-legend-card"><div id="exp-legend">${pending ? `<p class="muted" role="status">${tr("exp.loadingFigures")}</p>` : ""}</div></div>
        <aside class="exp-card exp-panel" id="exp-panel" aria-live="polite">${pending ? `<p class="muted" role="status">${tr("exp.loadingPanel")}</p>` : ""}</aside>
      </div>`;
  }

  function explorer(root) {
    root.querySelectorAll("[disabled]").forEach((el) => { el.disabled = false; });
    const ex = S.ex;
    const $m = (s) => root.querySelector(s);
    const shapesByCode = new Map(S.shapes.features.map((f) => [f.properties.code, f]));
    const pts = S.towns.filter((t) => t.lat != null && t.lon != null);
    const wide = window.innerWidth > 880;
    const map = newMap($m("#country-map"), { style: BASEMAP, center: [35.0, 31.75], zoom: wide ? 7.7 : 6.9, attributionControl: { compact: true }, navPos: "bottom-right" });
    if (!map) return;
    const pop = new maplibregl.Popup({ closeButton: false, closeOnClick: false, offset: 12, maxWidth: "260px" });
    let fellBack = false;

    const rowsNow = () => {
      const year = ex.year;
      return S.towns.map((t) => {
        const r = S.idx[t.code] && S.idx[t.code][year];
        const v = valueOf(t.code, year, ex.layer);
        const pass = r && r[1] != null && r[3] >= ex.minSales && (!ex.reliableOnly || r[4]) && (!ex.districts.size || ex.districts.has(t.district)) && (!ex.subdistricts.size || ex.subdistricts.has(t.subdistrict))
          && v != null;
        const thin = !!(r && r[1] != null && isThinCount(r[3]));
        let c = v == null ? NO_DATA : (r[4] ? colourOf(v, scaleFor(ex.layer, year)) : NO_DATA);
        if (thin && c !== NO_DATA) c = mix(hexToRgb(c), hexToRgb(NO_DATA), 0.6);
        return { t, v, show: !!pass, c, thin };
      });
    };

    const featureData = () => {
      const rows = rowsNow();
      const byCode = new Map(rows.map((x) => [x.t.code, x]));
      const polys = { type: "FeatureCollection", features: [] };
      const dots = { type: "FeatureCollection", features: [] };
      const labels = { type: "FeatureCollection", features: [] };
      rows.forEach((x) => {
        const common = { code: String(x.t.code), show: x.show, c: x.c, thin: x.thin, en: x.t.en || "", he: x.t.he };
        if (x.t.lat != null) labels.features.push({ type: "Feature", properties: common, geometry: { type: "Point", coordinates: [x.t.lon, x.t.lat] } });
        const sh = shapesByCode.get(x.t.code);
        if (sh) polys.features.push({ type: "Feature", properties: common, geometry: sh.geometry });
        else if (x.t.lat != null) dots.features.push({ type: "Feature", properties: common, geometry: { type: "Point", coordinates: [x.t.lon, x.t.lat] } });
      });
      return { polys, dots, labels, byCode, shown: rows.filter((x) => x.show).length };
    };

    const ensure = () => {
      if (map.getSource("towns")) return;
      map.addSource("towns", { type: "geojson", data: { type: "FeatureCollection", features: [] } });
      map.addSource("towns-pt", { type: "geojson", data: { type: "FeatureCollection", features: [] } });
      map.addSource("labels", { type: "geojson", data: { type: "FeatureCollection", features: [] } });
      map.addSource("hoods", { type: "geojson", data: { type: "FeatureCollection", features: [] } });
      map.addSource("sel", { type: "geojson", data: { type: "FeatureCollection", features: [] } });
      map.addLayer({ id: "town-fill", type: "fill", source: "towns", paint: { "fill-color": ["get", "c"], "fill-opacity": ["case", ["get", "show"], SOLID_OPACITY, 0] } });
      map.addLayer({ id: "town-line", type: "line", source: "towns", paint: { "line-color": "#1b1d1a", "line-width": 0.6, "line-opacity": ["case", ["get", "show"], 0.9, 0] } });
      map.addLayer({ id: "town-pt", type: "circle", source: "towns-pt", paint: { "circle-radius": ["interpolate", ["linear"], ["zoom"], 6, 3, 9, 6], "circle-color": ["get", "c"], "circle-stroke-width": ["case", ["get", "thin"], 1.6, 0.8], "circle-stroke-color": ["case", ["get", "thin"], "#ece8df", "#1b1d1a"], "circle-opacity": ["case", ["get", "show"], SOLID_OPACITY, 0], "circle-stroke-opacity": ["case", ["get", "show"], 1, 0] } });
      map.addLayer({ id: "town-thin", type: "line", source: "towns", filter: ["all", ["==", ["get", "show"], true], ["==", ["get", "thin"], true]], paint: { "line-color": "#ece8df", "line-width": 1.2, "line-dasharray": [2, 2] } });
      map.addLayer({ id: "hood-fill", type: "fill", source: "hoods", paint: { "fill-color": ["get", "c"], "fill-opacity": SOLID_OPACITY } });
      map.addLayer({ id: "hood-line", type: "line", source: "hoods", paint: { "line-color": "#1b1d1a", "line-width": 0.6 } });
      map.addLayer({ id: "sel-line", type: "line", source: "sel", paint: { "line-color": "#ece8df", "line-width": 2.8 } });
      map.addLayer({ id: "town-label", type: "symbol", source: "labels", minzoom: 8.5,
        layout: { "text-field": isHe() ? ["get", "he"] : ["case", ["==", ["get", "en"], ""], ["get", "he"], ["get", "en"]], "text-size": 12, "text-font": ["Noto Sans Regular"], "text-allow-overlap": false },
        paint: { "text-color": "#ece8df", "text-halo-color": "#1b1d1a", "text-halo-width": 1.4, "text-opacity": ["case", ["get", "show"], 1, 0.25] } });
      // hover and click
      ["town-fill", "town-pt"].forEach((layer) => {
        map.on("mouseenter", layer, () => { map.getCanvas().style.cursor = "pointer"; });
        map.on("mouseleave", layer, () => { map.getCanvas().style.cursor = ""; pop.remove(); });
        map.on("mousemove", layer, (e) => {
          const p = e.features[0].properties;
          const t = S.byCode.get(String(p.code));
          const v = valueOf(t.code, ex.year, ex.layer);
          const r = S.idx[t.code] && S.idx[t.code][ex.year];
          const thin = !!(r && r[1] != null && isThinCount(r[3]));
          const val = v == null ? tr("exp.noFigure") : thin && ex.layer === "ppm"
            ? ((ex.year === t.ppm_year && rangeText(t)) || salesWord(r[3]))
            : METRICS[ex.layer].fmt(v);
          pop.setLngLat(e.lngLat).setHTML(`<strong>${nameEn(t)}</strong> ${thin ? thinBadge() : ""}<br><span class="he" lang="he" dir="rtl">${esc(t.he)}</span><br>${esc(tr(METRICS[ex.layer].labelKey))}, ${ex.year}: ${esc(val)}<br><span class="muted">${r && r[4] ? salesWord(r[3]) : tr("exp.salesFew", { n: num(r ? r[3] : 0) })}<br>${tr("hood.recordsTo", { date: esc(S.meta.deals_through) })}</span>`).addTo(map);
        });
        map.on("click", layer, (e) => select(Number(e.features[0].properties.code)));
      });
      map.on("mouseenter", "hood-fill", () => { map.getCanvas().style.cursor = "pointer"; });
      map.on("mouseleave", "hood-fill", () => { map.getCanvas().style.cursor = ""; });
      map.on("click", "hood-fill", (e) => showHood(e.features[0].properties));
    };

    const refresh = () => {
      if (!map.getSource("towns")) return;
      const d = featureData();
      map.getSource("towns").setData(d.polys);
      map.getSource("towns-pt").setData(d.dots);
      map.getSource("labels").setData(d.labels);
      $m("#exp-count").textContent = tr("exp.townsCount", { n: num(d.shown) });
      renderLegend();
      renderPanel();
      writeUrl();
    };

    const selectedFeature = () => shapesByCode.get(ex.sel);
    const select = (code) => {
      ex.sel = code || null;
      const sf = ex.sel && selectedFeature();
      map.getSource("sel").setData(sf ? { type: "FeatureCollection", features: [sf] } : { type: "FeatureCollection", features: [] });
      if (ex.sel && !S.hoods) {
        ensureLazy(["hoods"]).then(() => { if (ex.sel === code && map.getSource("hoods")) select(code); }).catch(() => renderPanel());
      }
      const hf = ex.sel && S.hoods ? S.hoods.features.filter((f) => f.properties.code === ex.sel) : [];
      const vals = hf.filter((f) => hoodReliable(f.properties)).map((f) => f.properties.ppm).sort((a, b) => a - b);
      const lo = vals[Math.floor(0.05 * (vals.length - 1))] || 1, hi = vals[Math.ceil(0.95 * (vals.length - 1))] || 2;
      const sc = { lo, hi: hi > lo ? hi : lo * 1.5 };
      map.getSource("hoods").setData({ type: "FeatureCollection", features: hf.map((f) => ({ ...f, properties: { ...f.properties, c: hoodReliable(f.properties) ? colourOf(f.properties.ppm, { kind: "seq", lo: sc.lo, hi: sc.hi }) : NO_DATA } })) });
      refresh();
    };

    const showHood = (p) => {
      const panel = $m("#exp-panel");
      const t = S.byCode.get(String(p.code));
      panel.innerHTML = hoodPanelHTML(p, t,
        `<p style="margin-top:12px"><button class="btn ghost" id="exp-back" type="button">${tr("exp.backTo", { name: nameEn(t) })}</button></p>`);
      $m("#exp-back").addEventListener("click", renderPanel);
    };

    const renderLegend = () => {
      const m = METRICS[ex.layer];
      const sc = scaleFor(ex.layer, ex.year);
      const stops = sc.kind === "div" ? [DIV_NEG, DIV_MID, DIV_POS].map((c) => "#" + c.map((x) => x.toString(16).padStart(2, "0")).join("")) : (sc.invert ? [...RAMP].reverse() : RAMP);
      const edge = sc.kind === "div"
        ? [`−${sc.lim}%`, "0", `+${sc.lim}%`]
        : [m.fmt(sc.lo), m.fmt(sc.hi)];
      $m("#exp-legend").innerHTML = `<div class="exp-legend-title">${esc(tr(m.labelKey))}, ${ex.year}</div>
        <div class="exp-ramp" style="background:linear-gradient(90deg,${stops.join(",")})"></div>
        <div class="exp-ramp-labels"><span>${esc(edge[0])}</span><span>${esc(edge[edge.length - 1])}</span></div>
        <div style="font-size:.8rem">${esc(tr(m.dirKey))}</div>
        <div class="muted" style="font-size:.8rem"><span class="grey-swatch" aria-hidden="true"></span> ${tr("exp.greyLegend")}</div>
        <div class="muted" style="font-size:.8rem">${tr("exp.thinLegend")} ${tr("hood.recordsTo", { date: esc(S.meta.deals_through) })}</div>`;
    };

    const renderPanel = () => {
      const panel = $m("#exp-panel");
      const m = METRICS[ex.layer];
      const basket = ex.basket.map((c) => S.byCode.get(String(c))).filter(Boolean);
      const basketHTML = `<div class="exp-basket"><strong>${tr("exp.compare")}</strong> ${basket.length ? basket.map((t) => `<span class="exp-tag">${nameEn(t)}</span>`).join(" ") : `<span class="muted">${tr("exp.pickFour")}</span>`}
        ${basket.length >= 2 ? `<p style="margin:8px 0 0"><a class="btn" href="#/compare?c=${basket.map((t) => t.code).join(",")}">${tr("exp.compareN", { n: basket.length })}</a></p>` : ""}</div>`;
      if (!ex.sel) {
        const inView = rowsNow().filter((x) => x.show);
        const thinN = inView.filter((x) => x.thin).length;
        const list = inView.filter((x) => !x.thin).sort((a, b) => (m.lim ? Math.abs(b.v) - Math.abs(a.v) : b.v - a.v)).slice(0, 10);
        panel.innerHTML = `<h3>${tr("exp.topInView")}</h3><p class="muted">${tr("exp.topHint", { label: esc(tr(m.labelKey)), year: ex.year, date: esc(S.meta.deals_through) })}</p>
          <ol class="top-list">${list.map((x, i) => `<li><button class="exp-pick" type="button" data-code="${x.t.code}"><span class="rank">${i + 1}</span>${nameBoth(x.t)}</button><span class="num ${m.lim ? pctClass(x.v) : ""}">${esc(m.fmt(x.v))}</span></li>`).join("") || `<li><span class="muted">${tr("exp.noMatch")}</span></li>`}</ol>
          ${thinN ? `<p class="muted">${tr("exp.thinNote", { towns: townsWord(thinN) })} <a class="thin-link" href="#/rankings">${tr("rank.title")}</a></p>` : ""}
          ${basketHTML}`;
      } else {
        const t = S.byCode.get(String(ex.sel));
        const v = valueOf(t.code, ex.year, ex.layer);
        const r = S.idx[t.code] && S.idx[t.code][ex.year];
        const rows = (S.series[t.code] || []).filter((x) => x[1] != null && x[0] >= 2005).map((x) => [x[0], x[1]]);
        const inBasket = ex.basket.includes(t.code);
        const thin = !!(r && r[1] != null && isThinCount(r[3]));
        const big = v == null ? "—" : thin && ex.layer === "ppm"
          ? ((ex.year === t.ppm_year && rangeText(t)) || salesWord(r[3]))
          : m.fmt(v);
        panel.innerHTML = `<div class="exp-head"><div><h3>${nameBoth(t)}</h3>${thin ? thinBadge() : ""}<p class="muted">${esc(districtName(t))}</p></div>
            <button class="chip" id="exp-close" type="button" aria-label="${tr("exp.closeTown")}">×</button></div>
          <div class="exp-big num${thin ? " thin" : ""}">${esc(big)}</div>
          <div class="muted">${esc(tr(m.labelKey))}, ${ex.year} · ${tr("hood.recordsTo", { date: esc(S.meta.deals_through) })}${thin ? ` · ${salesWord(r[3])}` : ""}${(r && !r[4]) || thin ? tr("exp.fewNotRanked") : ""}</div>
          <div class="exp-actions">
            <a class="btn" href="#/town/${t.code}">${tr("exp.townPage")}</a>
            <button class="btn ghost" id="exp-basket" type="button">${inBasket ? tr("exp.removeCompare") : tr("exp.addCompare")}</button>
          </div>
          <dl class="kv"><dt>${tr("exp.kvMedianPpm")}</dt><dd class="num">${ils(r ? r[1] : null)}</dd><dt>${tr("exp.kvMedianPrice")}</dt><dd class="num">${ils(r ? r[2] : null)}</dd><dt>${tr("exp.kvCleanSales")}</dt><dd class="num">${num(r ? r[3] : null)}</dd><dt>${tr("exp.kvChg1")}</dt><dd class="num ${pctClass(valueOf(t.code, ex.year, "chg1"))}">${pct(valueOf(t.code, ex.year, "chg1"))}</dd><dt>${tr("exp.kvChg5")}</dt><dd class="num ${pctClass(valueOf(t.code, ex.year, "chg5"))}">${pct(valueOf(t.code, ex.year, "chg5"))}</dd><dt>${tr("exp.kvVsIsrael")}</dt><dd class="num ${pctClass(valueOf(t.code, ex.year, "vsnat"))}">${pct(valueOf(t.code, ex.year, "vsnat"))}</dd></dl>
          ${rows.length > 2 ? lineChart({ series: [{ name: plainNameIso(t), color: "#5fb3ad", pts: rows, dots: true }], x0: 2005, x1: S.meta.ytd_year, width: 340, height: 150 }) : ""}
          ${hoodsHint(t)}
          ${basketHTML}`;
        $m("#exp-close").addEventListener("click", () => select(null));
        $m("#exp-basket").addEventListener("click", () => {
          ex.basket = inBasket ? ex.basket.filter((c) => c !== t.code) : [...ex.basket, t.code].slice(-4);
          renderPanel();
        });
      }
      panel.querySelectorAll(".exp-pick").forEach((b) => b.addEventListener("click", () => {
        const code = Number(b.dataset.code);
        select(code);
        const t = S.byCode.get(String(code));
        const sf = shapesByCode.get(code);
        if (sf) {
          const bb = bounds(sf.geometry);
          map.fitBounds(bb, { padding: 60, maxZoom: 11, duration: MOTION_MS ?? 600 });
        } else if (t.lat != null) map.flyTo({ center: [t.lon, t.lat], zoom: 10, duration: MOTION_MS ?? 600 });
      }));
    };

    const hoodsHint = (t) => {
      if (!S.hoods) return `<p class="muted" style="margin:10px 0 0" role="status">${tr("exp.hoodsLoading")}</p>`;
      const n = S.hoods.features.filter((f) => f.properties.code === t.code).length;
      return n ? `<p class="muted" style="margin:10px 0 0">${tr("exp.hoodsShaded", { n: num(n) })}</p>` : "";
    };

    const bounds = (geom) => {
      let b = null;
      const walk = (c) => { if (typeof c[0] === "number") { const [x, y] = c; if (!b) b = [[x, y], [x, y]]; else { b[0][0] = Math.min(b[0][0], x); b[0][1] = Math.min(b[0][1], y); b[1][0] = Math.max(b[1][0], x); b[1][1] = Math.max(b[1][1], y); } } else c.forEach(walk); };
      walk(geom.coordinates);
      return b;
    };

    const writeUrl = () => {
      const q = new URLSearchParams({ layer: ex.layer, year: ex.year });
      if (ex.minSales !== 5) q.set("min", ex.minSales);
      if (!ex.reliableOnly) q.set("rel", "0");
      if (ex.districts.size) q.set("d", [...ex.districts].join(","));
      if (ex.subdistricts.size) q.set("sd", [...ex.subdistricts].join(","));
      if (ex.sel) q.set("sel", ex.sel);
      if (ex.basket.length) q.set("basket", ex.basket.join(","));
      history.replaceState(null, "", `#/?${q}`);
    };

    // controls
    const setLayer = (k) => {
      ex.layer = k;
      root.querySelectorAll("[data-layer]").forEach((b) => { b.setAttribute("aria-pressed", String(b.dataset.layer === k)); });
      refresh();
    };
    root.querySelectorAll("[data-layer]").forEach((b) => b.addEventListener("click", () => setLayer(b.dataset.layer)));
    setLayer(ex.layer);
    const yr = $m("#exp-year");
    yr.value = ex.year;
    const yrLabel = () => { $m("#exp-year-label").textContent = `${ex.year}${ex.year === S.meta.latest_full_year ? "" : ""}`; };
    yr.addEventListener("input", () => { ex.year = Number(yr.value); yrLabel(); refresh(); });
    yrLabel();
    $m("#exp-min").value = String(ex.minSales);
    $m("#exp-min").addEventListener("change", (e) => { ex.minSales = Number(e.target.value); refresh(); });
    $m("#exp-rel").checked = ex.reliableOnly;
    $m("#exp-rel").addEventListener("change", (e) => { ex.reliableOnly = e.target.checked; refresh(); });
    const sdDistrict = subdistrictDistrict();
    // Cascade: a chosen subdistrict must sit inside the chosen districts
    // (when any are chosen), so narrowing a level never empties the map
    // by contradiction; subdistrict chips outside the chosen districts hide.
    const pruneSubdistricts = () => {
      if (!ex.districts.size) return;
      [...ex.subdistricts].forEach((sd) => { if (!ex.districts.has(sdDistrict[sd])) ex.subdistricts.delete(sd); });
    };
    const syncDistrictChips = () => {
      root.querySelectorAll("[data-d]").forEach((b) => b.setAttribute("aria-pressed", String(ex.districts.has(b.dataset.d))));
      root.querySelectorAll("[data-region]").forEach((b) => b.setAttribute("aria-pressed",
        String(REGIONS[b.dataset.region].every((d) => ex.districts.has(d)))));
      root.querySelectorAll("[data-sub]").forEach((b) => {
        b.setAttribute("aria-pressed", String(ex.subdistricts.has(b.dataset.sub)));
        b.hidden = ex.districts.size > 0 && !ex.districts.has(b.dataset.subDistrict);
      });
    };
    root.querySelectorAll("[data-d]").forEach((b) => {
      b.addEventListener("click", () => {
        const d = b.dataset.d;
        ex.districts.has(d) ? ex.districts.delete(d) : ex.districts.add(d);
        pruneSubdistricts();
        syncDistrictChips();
        refresh();
      });
    });
    root.querySelectorAll("[data-region]").forEach((b) => {
      b.addEventListener("click", () => {
        const ds = REGIONS[b.dataset.region];
        if (ds.every((d) => ex.districts.has(d))) ds.forEach((d) => ex.districts.delete(d));
        else ds.forEach((d) => ex.districts.add(d));
        pruneSubdistricts();
        syncDistrictChips();
        refresh();
      });
    });
    root.querySelectorAll("[data-sub]").forEach((b) => {
      b.addEventListener("click", () => {
        const sd = b.dataset.sub;
        ex.subdistricts.has(sd) ? ex.subdistricts.delete(sd) : ex.subdistricts.add(sd);
        syncDistrictChips();
        refresh();
      });
    });
    syncDistrictChips();
    $m("#exp-search").addEventListener("change", (e) => {
      const v = e.target.value.trim().toLowerCase();
      const t = S.towns.find((x) => (x.en || "").toLowerCase() === v || x.he.trim().toLowerCase() === v);
      if (!t) return;
      select(t.code);
      const sf = shapesByCode.get(t.code);
      if (sf) map.fitBounds(bounds(sf.geometry), { padding: 60, maxZoom: 11, duration: MOTION_MS ?? 700 });
      else if (t.lat != null) map.flyTo({ center: [t.lon, t.lat], zoom: 10, duration: MOTION_MS ?? 700 });
      e.target.value = "";
    });
    $m("#exp-reset").addEventListener("click", () => {
      Object.assign(ex, { layer: "ppm", year: S.meta.latest_full_year, minSales: 5, reliableOnly: true, sel: null });
      ex.districts = new Set();
      ex.subdistricts = new Set();
      yr.value = ex.year; $m("#exp-min").value = "5"; $m("#exp-rel").checked = true;
      syncDistrictChips();
      map.flyTo({ center: [35.0, 31.75], zoom: window.innerWidth > 880 ? 7.7 : 6.9, duration: MOTION_MS ?? 600 });
      select(null);
      setLayer("ppm");
      yrLabel();
    });
    $m("#exp-csv").addEventListener("click", () => {
      const rows = rowsNow().filter((x) => x.show);
      const head = ["code", "english", "hebrew", "district", "subdistrict", "year", "median_ppm", "median_price", "clean_sales", "reliable", "change_1y_pct", "change_5y_pct", "vs_national_pct"];
      const body = rows.map((x) => {
        const r = S.idx[x.t.code][ex.year];
        return [x.t.code, x.t.en || "", x.t.he, x.t.district_en || x.t.district || "", x.t.subdistrict ? (SUBDISTRICT_EN[x.t.subdistrict] || x.t.subdistrict) : "", ex.year, r[1], r[2], r[3], r[4],
          valueOf(x.t.code, ex.year, "chg1") ?? "", valueOf(x.t.code, ex.year, "chg5") ?? "", valueOf(x.t.code, ex.year, "vsnat") ?? ""]
          .map((v) => `"${String(v).replace(/"/g, '""')}"`).join(",");
      });
      const blob = new Blob(["\ufeff" + [head.join(","), ...body].join("\n")], { type: "text/csv;charset=utf-8" });
      const a = document.createElement("a");
      a.href = URL.createObjectURL(blob);
      a.download = `nadlan-towns-${ex.year}-${ex.layer}.csv`;
      a.click();
      setTimeout(() => URL.revokeObjectURL(a.href), 1000);
    });
    const wrap = root.querySelector(".exp");
    $m("#exp-full").addEventListener("click", () => {
      if (document.fullscreenElement) document.exitFullscreen();
      else if (wrap.requestFullscreen) wrap.requestFullscreen();
    });
    document.addEventListener("fullscreenchange", () => setTimeout(() => map.resize(), 100));

    map.on("style.load", () => { ensure(); refresh(); if (ex.sel) select(ex.sel); });
    map.on("error", (e) => {
      if (!fellBack && e && e.error && /style|fetch|Failed|NetworkError/i.test(String(e.error.message))) {
        fellBack = true;
        map.setStyle(BLANK_STYLE);
      }
    });
    map.on("load", () => { ensure(); refresh(); if (ex.sel) select(ex.sel); });
    return map;
  }

  function hoodMap(el, t, onSelect) {
    const feats = S.hoods.features.filter((f) => f.properties.code === t.code);
    const vals = feats.filter((f) => hoodReliable(f.properties)).map((f) => f.properties.ppm).sort((a, b) => a - b);
    const local = { lo: vals[Math.floor(0.05 * (vals.length - 1))], hi: vals[Math.ceil(0.95 * (vals.length - 1))] };
    const fc = {
      type: "FeatureCollection",
      features: feats.map((f) => ({ ...f, properties: { ...f.properties, color: hoodReliable(f.properties) ? rampColor(f.properties.ppm, local.hi > local.lo ? local : S.scale) : NO_DATA } })),
    };
    let bounds = null;
    feats.forEach((f) => {
      const walk = (c) => { if (typeof c[0] === "number") { const [x, y] = c; if (!bounds) bounds = [[x, y], [x, y]]; else { bounds[0][0] = Math.min(bounds[0][0], x); bounds[0][1] = Math.min(bounds[0][1], y); bounds[1][0] = Math.max(bounds[1][0], x); bounds[1][1] = Math.max(bounds[1][1], y); } } else c.forEach(walk); };
      walk(f.geometry.coordinates);
    });
    const map = newMap(el, { bounds: bounds || undefined, fitBoundsOptions: { padding: 24, maxZoom: 15 } });
    if (!map) return null;
    map.on("load", () => {
      map.addSource("hoods", { type: "geojson", data: fc });
      map.addLayer({ id: "hoods-fill", type: "fill", source: "hoods", paint: { "fill-color": ["get", "color"], "fill-opacity": SOLID_OPACITY } });
      map.addLayer({ id: "hoods-line", type: "line", source: "hoods", paint: { "line-color": "#1b1d1a", "line-width": 0.8 } });
      map.addLayer({ id: "hoods-sel", type: "line", source: "hoods", filter: ["==", ["get", "id"], "__none__"], paint: { "line-color": "#ece8df", "line-width": 2.6 } });
      map.on("mouseenter", "hoods-fill", () => { map.getCanvas().style.cursor = "pointer"; });
      map.on("mouseleave", "hoods-fill", () => { map.getCanvas().style.cursor = ""; });
      map.on("click", "hoods-fill", (e) => {
        const p = e.features[0].properties;
        map.setFilter("hoods-sel", ["==", ["get", "id"], String(p.id)]);
        onSelect(p);
      });
    });
    return map;
  }

  /* ---------- charts ---------- */
  function niceTicks(lo, hi, n = 4) {
    const span = hi - lo;
    const raw = span / n;
    const mag = Math.pow(10, Math.floor(Math.log10(raw)));
    const step = [1, 2, 2.5, 5, 10].map((m) => m * mag).find((s) => s >= raw) || raw;
    const start = Math.ceil(lo / step) * step;
    const out = [];
    for (let v = start; v <= hi + 1e-9; v += step) out.push(v);
    return out;
  }
  function kfmt(v) { return v >= 1000 ? "₪" + Math.round(v / 1000) + "k" : "₪" + Math.round(v); }

  function lineChart({ series, band, x0, x1, width = 760, height = 300, yFmt = kfmt, xLabels = null }) {
    const W = width, H = height, l = 62, r = 14, tp = 12, b = 28;
    const all = series.flatMap((s) => s.pts.map((p) => p[1])).concat(band ? band.flatMap((p) => [p[1], p[2]]) : []).filter((v) => v != null);
    if (!all.length) return `<p class="muted">${tr("chart.empty")}</p>`;
    let lo = Math.min(...all), hi = Math.max(...all);
    const pad = (hi - lo) * 0.08 || hi * 0.1;
    lo = Math.max(0, lo - pad); hi = hi + pad;
    const ticks = niceTicks(lo, hi, 4);
    lo = Math.min(lo, ticks[0] ?? lo); hi = Math.max(hi, ticks[ticks.length - 1] ?? hi);
    const X = (x) => l + ((x - x0) / (x1 - x0)) * (W - l - r);
    const Y = (y) => tp + (1 - (y - lo) / (hi - lo)) * (H - tp - b);
    const parts = [];
    ticks.forEach((v) => parts.push(`<line class="grid" x1="${l}" x2="${W - r}" y1="${Y(v)}" y2="${Y(v)}"/><text x="${l - 8}" y="${Y(v) + 4}" text-anchor="end">${yFmt(v)}</text>`));
    if (xLabels) {
      xLabels.forEach((lab, i) => { if (i % 3 === 0) parts.push(`<text x="${X(i)}" y="${H - 6}" text-anchor="middle">${esc(lab)}</text>`); });
    } else {
      const yrStep = (x1 - x0) > 20 ? 5 : 2;
      for (let y = Math.ceil(x0 / yrStep) * yrStep; y <= x1; y += yrStep) {
        parts.push(`<text x="${X(y)}" y="${H - 6}" text-anchor="middle">${y}</text>`);
      }
    }
    if (band) {
      const top = band.filter((p) => p[2] != null).map((p) => `${X(p[0]).toFixed(1)},${Y(p[2]).toFixed(1)}`);
      const bot = band.filter((p) => p[1] != null).reverse().map((p) => `${X(p[0]).toFixed(1)},${Y(p[1]).toFixed(1)}`);
      if (top.length && bot.length) parts.push(`<path d="M${top.join("L")}L${bot.join("L")}Z" fill="#5fb3ad" fill-opacity=".09"/>`);
    }
    series.forEach((s) => {
      const pts = s.pts.filter((p) => p[1] != null);
      if (!pts.length) return;
      parts.push(`<path d="M${pts.map((p) => `${X(p[0]).toFixed(1)},${Y(p[1]).toFixed(1)}`).join("L")}" fill="none" stroke="${s.color}" stroke-width="${s.width || 2.4}" stroke-linejoin="round" stroke-linecap="round"/>`);
      pts.forEach((p) => parts.push(`<circle cx="${X(p[0]).toFixed(1)}" cy="${Y(p[1]).toFixed(1)}" r="${s.dots ? 3.2 : 4.5}" fill="transparent"><title>${esc(s.name)} ${p[0]}: ${ppmFmt(p[1])}</title></circle>`));
    });
    parts.push(`<line class="axis" x1="${l}" x2="${W - r}" y1="${H - b}" y2="${H - b}"/>`);
    return `<svg class="chart" viewBox="0 0 ${W} ${H}" role="img" aria-label="${tr("chart.aria")}">${parts.join("")}</svg>`;
  }

  /* ---------- pages ---------- */
  function setActive(name) {
    let label = "";
    document.querySelectorAll("nav a").forEach((a) => {
      if (a.dataset.nav === name) { a.setAttribute("aria-current", "page"); label = a.textContent.trim(); }
      else a.removeAttribute("aria-current");
    });
    const cur = document.getElementById("menu-current");
    if (cur) cur.textContent = label;
    closeMenu();
  }

  function closeMenu() {
    const nav = document.getElementById("main-nav"), btn = document.getElementById("menu-button");
    if (nav) nav.classList.remove("open");
    if (btn) btn.setAttribute("aria-expanded", "false");
  }

  // Phone menu button: toggles the category list; Escape closes and refocuses it.
  function wireMenu() {
    const nav = document.getElementById("main-nav"), btn = document.getElementById("menu-button");
    if (!nav || !btn) return;
    btn.addEventListener("click", () => {
      const open = nav.classList.toggle("open");
      btn.setAttribute("aria-expanded", String(open));
    });
    nav.addEventListener("click", (e) => { if (e.target.closest("a")) closeMenu(); });
    document.addEventListener("keydown", (e) => {
      if (e.key === "Escape" && nav.classList.contains("open")) { closeMenu(); btn.focus(); }
    });
  }

  // Wide tables scroll sideways inside .table-wrap; make that region
  // keyboard-focusable so the scroll is reachable without a pointer.
  function labelScrollableTables(root) {
    (root || document).querySelectorAll(".table-wrap:not([tabindex])").forEach((el) => {
      el.tabIndex = 0;
      if (!el.getAttribute("role")) el.setAttribute("role", "region");
      if (!el.getAttribute("aria-label")) el.setAttribute("aria-label", tr("common.scrollableTable"));
    });
  }

  function render(html) {
    S.maps.forEach((m) => { try { m.remove(); } catch (_) {} });
    S.maps = [];
    S.hoodMap = null;
    S.homeMap = null;
    const main = $("#main");
    main.innerHTML = html;
    labelScrollableTables(main);
    main.focus({ preventScroll: true });
    window.scrollTo(0, 0);
  }

  function parseExplorer(params) {
    const layer = METRICS[params.get("layer")] ? params.get("layer") : "ppm";
    const year = Math.min(S.meta.latest_full_year, Math.max(2000, Number(params.get("year")) || S.meta.latest_full_year));
    const min = MIN_CHOICES.includes(Number(params.get("min"))) ? Number(params.get("min")) : 5;
    const sel = S.byCode.has(params.get("sel")) ? Number(params.get("sel")) : null;
    const districts = new Set((params.get("d") || "").split(",").filter(Boolean));
    const subdistricts = new Set((params.get("sd") || "").split(",").filter(Boolean));
    return { layer, year, minSales: min, reliableOnly: params.get("rel") !== "0", districts, subdistricts, sel, basket: (params.get("basket") || "").split(",").map(Number).filter((c) => S.byCode.has(String(c))).slice(0, 4) };
  }

  function homePage(params = new URLSearchParams()) {
    setTitle("");
    setActive("home");
    S.ex = parseExplorer(params);
    const L = latestNat(), P = natRow(S.meta.latest_full_year - 1);
    const chg = L && P ? (L.median_ppm / P.median_ppm - 1) * 100 : null;
    const hist = S.national.filter((r) => r.median_ppm != null).map((r) => [r.year, r.median_ppm, r.p25_ppm, r.p75_ppm]);
    const cur = S.towns.filter(isCurrent);
    const thinN = cur.filter(isThin).length;
    const top = cur.filter((t) => !t.large_homes && !isThin(t)).sort((a, b) => b.ppm - a.ppm).slice(0, 8);
    const risers = cur.filter((t) => t.chg_5y != null && t.chg_5y_comparable).sort((a, b) => b.chg_5y - a.chg_5y).slice(0, 8);
    render(`
      <section class="wrap hero" aria-labelledby="h1">
        <h1 id="h1">${tr("home.h1")}</h1>
        ${isHe() ? "" : `<p class="he-under" lang="he" dir="rtl">מה נמכר בישראל — מחירי עסקאות סגורות</p>`}
        <p class="lede">${tr("home.lede")}</p>
        <p class="hero-answer"><strong>${tr("home.heroAnswer", { ppm: ppmFmt(L.median_ppm), year: S.meta.latest_full_year, n: num(S.meta.towns_reliable_full_year), min: RELIABLE_MIN_SALES, date: esc(S.meta.deals_through) })}</strong></p>
        <p class="honesty-badge">${tr("home.closedOnly")}</p>
        <form class="search-big" id="hero-form" role="search">
          <label class="sr" for="hero-input">${tr("home.searchTown")}</label>
          <input id="hero-input" type="search" enterkeyhint="search" list="town-list" dir="auto" placeholder="${tr("home.searchPlaceholder")}" autocomplete="off" aria-describedby="hero-status">
          <button class="btn" type="submit">${tr("home.go")}</button>
          <p class="muted" id="hero-status" role="status" style="flex-basis:100%;margin:0"></p>
        </form>
        <a class="hot-card" href="#/streets">
          <span class="hot-card-text"><strong>${tr("home.hotTitle")}</strong>
          <span>${tr("home.hotText")}</span></span>
          <span class="hot-card-ramp" aria-hidden="true"></span>
          <span class="btn">${tr("home.seeStreets")}</span>
        </a>
      </section>
      <section class="wrap block" style="max-width:1320px" aria-labelledby="map-h">
        <h2 id="map-h" class="sr">${tr("home.mapH")}</h2>
        ${explorerHTML(!lazyReady("series"))}
        <p class="muted" style="font-size:.85rem;margin:8px 0 0">${tr("home.mapCredit")}</p>
      </section>
      <section class="wrap">
        <div class="stats">
          <div class="stat"><div class="label">${tr("home.statMedianPpm", { year: S.meta.latest_full_year })}</div><div class="value num">${ils(L.median_ppm)}</div><div class="sub ${pctClass(chg)}">${tr("home.statOnYear", { pct: pct(chg), year: S.meta.latest_full_year - 1 })}</div></div>
          <div class="stat"><div class="label">${tr("home.statMedianPrice", { year: S.meta.latest_full_year })}</div><div class="value num">${ils(L.median_price)}</div><div class="sub">${tr("home.statTypicalSize", { n: num(L.median_area) })}</div></div>
          <div class="stat"><div class="label">${tr("home.statCleanSales", { year: S.meta.latest_full_year })}</div><div class="value num">${num(L.clean_sales)}</div><div class="sub">${tr("home.statCleanSub")}</div></div>
          <div class="stat"><div class="label">${tr("home.statTowns")}</div><div class="value num">${num(S.meta.towns_reliable_full_year)}</div><div class="sub">${tr("home.statTownsSub", { year: S.meta.latest_full_year, n: num(cur.filter((t) => t.clean_sales >= RELIABLE_MIN_SALES).length), min: RELIABLE_MIN_SALES, thin: num(thinN) })}</div></div>
        </div>
      </section>
      <section class="wrap block grid2">
        <div class="card">
          <h2>${tr("home.nationalH")}</h2>
          <p class="muted">${tr("home.nationalSub", { from: hist[0][0], to: S.meta.latest_full_year })}</p>
          ${lineChart({ series: [{ name: tr("common.median"), color: "#5fb3ad", pts: hist.map((h) => [h[0], h[1]]), dots: true }], band: hist.map((h) => [h[0], h[2], h[3]]), x0: hist[0][0], x1: S.meta.latest_full_year })}
        </div>
        <div class="card">
          <h2>${tr("home.highestH")}</h2>
          <p class="muted">${tr("home.highestSub", { year: S.meta.latest_full_year, date: esc(S.meta.deals_through) })}</p>
          ${thinN ? `<p class="muted">${tr("exp.thinNote", { towns: townsWord(thinN) })}</p>` : ""}
          <ol class="top-list">${top.map((t, i) => `<li><span><span class="rank">${i + 1}</span><a href="#/town/${t.code}">${nameBoth(t)}</a></span><span class="num">${ils(t.ppm)}</span></li>`).join("")}</ol>
          <p style="margin-top:14px"><a class="rankings-all" href="#/rankings?sort=ppm_desc">${tr("home.allRankings")}</a></p>
        </div>
      </section>
      <section class="wrap block card" style="margin-bottom:0">
        <h2>${tr("home.risesH")}</h2>
        <p class="muted">${tr("home.risesSub", { year: S.meta.latest_full_year, base: S.meta.latest_full_year - 5, date: esc(S.meta.deals_through) })}</p>
        <ol class="top-list" style="display:grid;grid-template-columns:repeat(auto-fit,minmax(260px,1fr));gap:0 28px">${risers.map((t, i) => `<li style="flex-wrap:wrap"><span><span class="rank">${i + 1}</span><a href="#/town/${t.code}">${nameBoth(t)}</a></span><span class="num up">${pct(t.chg_5y)}</span><span class="muted" style="font-size:.82rem">${tr("home.riseDetail", { n1: num(t.base_clean_sales), a1: num(t.base_area), n2: num(t.clean_sales), a2: num(t.area) })}</span></li>`).join("")}</ol>
      </section>
    `);
    $("#hero-form").addEventListener("submit", (e) => { e.preventDefault(); goToTown($("#hero-input").value, $("#hero-status")); });
    $("#hero-input").addEventListener("focus", () => { ensureLazy(["hoods"]).catch(() => {}); }, { once: true });
    if (lazyReady("series")) {
      S.homeMap = explorer($("#main"));
    } else {
      // Hero, stats and rankings above are real figures from the eager
      // files; only the explorer shading waits for series.json.
      ensureLazy(["series"]).then(() => {
        if ((location.hash === "" || location.hash.startsWith("#/?")) && $("#exp") && !S.homeMap) S.homeMap = explorer($("#main"));
      }).catch(() => {
        const panel = $("#exp-panel"), legend = $("#exp-legend");
        if (!panel || !(location.hash === "" || location.hash.startsWith("#/?"))) return;
        if (legend) legend.innerHTML = "";
        panel.innerHTML = `<p role="alert">${tr("home.mapFailed")}</p><p><button class="btn" type="button" id="exp-retry">${tr("common.tryAgain")}</button></p>`;
        $("#exp-retry").addEventListener("click", () => route());
      });
    }
  }

  function quartersBlock(code) {
    const q = S.quarters && S.quarters.towns[String(code)];
    if (!q || q.length < 3) return "";
    const labels = S.quarters.quarters;
    const chart = lineChart({
      series: [{ name: tr("common.median"), color: "#5fb3ad", pts: q.map(([i, , ppm]) => [i, ppm]), dots: true }],
      x0: 0, x1: labels.length - 1, xLabels: labels, width: 760, height: 260,
    });
    const rows = q.map(([i, n, ppm]) => `<tr><td>${esc(labels[i])}${i === labels.length - 1 ? ` <span class="muted">${tr("town.toDate", { date: esc(S.quarters.deals_through) })}</span>` : ""}</td><td class="num">${num(n)}</td><td class="num">${ils(ppm)}</td></tr>`).join("");
    return `<section class="wrap block">
        <div class="row-head"><h2>${tr("town.quartersH", { n: labels.length })}</h2><span class="muted">${tr("town.quartersSub", { min: S.quarters.min_sales })}</span></div>
        <div class="card">${chart}</div>
        <details style="margin-top:12px"><summary>${tr("town.quarterByQuarter")}</summary>
          <div class="table-wrap" style="margin-top:10px"><table><thead><tr><th scope="col">${tr("town.quarter")}</th><th scope="col" class="num">${tr("town.sales")}</th><th scope="col" class="num">${tr("bench.medianPpm")}</th></tr></thead><tbody>${rows}</tbody></table></div>
        </details>
        <p class="muted" style="margin-top:12px">${tr("town.quartersNote")} <a href="#/about">${tr("common.method")}</a></p>
      </section>`;
  }

  function rentBlock(code) {
    const r = S.rent && S.rent.towns[String(code)];
    if (!r) return "";
    const t = S.byCode.get(String(code));
    const sizes = ["3", "4", "5"].filter((k) => r.rooms && r.rooms[k] != null);
    const gy = grossYieldPct(r.rent, t && t.price);
    const yieldTxt = gy == null ? "—" : `${gy.toFixed(2)}%`;
    return `<section class="wrap block">
        <div class="row-head"><h2>${tr("town.rentH")}</h2><span class="muted">${tr("town.rentSub")}</span></div>
        <div class="stats">
          <div class="stat"><div class="label">${tr("town.rentMonth")}</div><div class="value num">${ils(r.rent)}</div><div class="sub">${tr("town.rentAllSizes")}</div></div>
          <div class="stat"><div class="label">${tr("town.rentChange")}</div><div class="value ${pctClass(r.rent_chg)}">${pct(r.rent_chg)}</div><div class="sub">${tr("town.rentChangeSub")}</div></div>
          <div class="stat"><div class="label">${tr("town.grossYield")}</div><div class="value num">${yieldTxt}</div><div class="sub">${tr("town.grossYieldSub", { rent: ils(r.rent), price: t ? ils(t.price) : "—", extra: t ? ` (${t.ppm_year}, n=${num(t.clean_sales)})` : "" })}</div></div>
          ${r.yield != null ? `<div class="stat"><div class="label">${tr("town.pipelineYield")}</div><div class="value num">${r.yield.toFixed(2)}%</div><div class="sub">${tr("town.pipelineYieldSub")}</div></div>` : ""}
        </div>
        ${sizes.length ? `<div class="table-wrap" style="margin-top:12px"><table><thead><tr><th scope="col">${tr("town.apartment")}</th><th scope="col" class="num">${tr("town.rentMonth")}</th></tr></thead><tbody>${sizes.map((k) => `<tr><td>${tr("town.roomsN", { n: k })}</td><td class="num">${ils(r.rooms[k])}</td></tr>`).join("")}</tbody></table></div>` : ""}
        <p class="muted" style="margin-top:12px">${tr("town.rentNote")} <a href="#/about">${tr("common.method")}</a></p>
      </section>`;
  }

  function floorBlock(code) {
    const f = S.floors && S.floors.towns[String(code)];
    if (!f) return "";
    const fmtPrem = (v) => (v == null ? "—" : `${v > 0 ? "+" : ""}${v.toLocaleString("en-US", { maximumFractionDigits: 1 })}%`);
    const rows = f.bands.map((b) => `<tr><td>${esc(bandLabel(b.band))}</td><td class="num">${b.n ? num(b.n) : "—"}</td><td class="num">${b.median_ppm == null ? "—" : ils(b.median_ppm)}</td><td class="num ${pctClass(b.premium_pct)}">${fmtPrem(b.premium_pct)}</td><td class="num">${b.buildings == null ? "—" : num(b.buildings)}</td></tr>`).join("");
    return `<section class="wrap block">
        <div class="row-head"><h2>${tr("town.floorH")}</h2><span class="muted">${tr("town.floorSub", { n: num(f.rows), years: f.raw_years ? f.raw_years[0] + "–" + f.raw_years[1] : tr("town.floorRecords") })}</span></div>
        <div class="table-wrap"><table><thead><tr><th scope="col">${tr("town.floorCol")}</th><th scope="col" class="num">${tr("town.sales")}</th><th scope="col" class="num">${tr("bench.medianPpm")}</th><th scope="col" class="num">${tr("town.withinBuilding")}</th><th scope="col" class="num">${tr("town.buildings")}</th></tr></thead><tbody>${rows}</tbody></table></div>
        <p class="muted" style="margin-top:12px">${tr("town.floorNote")} <a href="#/about">${tr("common.method")}</a></p>
      </section>`;
  }

  function clusterBlock(code) {
    if (!S.socio) return "";
    const c = S.socio.towns[String(code)];
    const cells = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10].map((i) => `<span style="display:inline-block;width:22px;height:10px;margin-inline-end:3px;background:${c != null && i <= c ? "#5fb3ad" : "#23423f"}"></span>`).join("");
    return `<section class="wrap block">
        <div class="row-head"><h2>${tr("town.clusterH")}</h2><span class="muted">${tr("town.clusterSub", { year: S.socio.year })}</span></div>
        <div class="card">
          ${c == null
            ? `<p style="margin:0">${tr("town.clusterMissing", { year: S.socio.year })}</p>`
            : `<p style="margin:0"><span class="result num">${c}</span> <span class="muted">${tr("town.of10")}</span></p>
               <div aria-hidden="true" style="margin-top:10px">${cells}</div>`}
          <p class="muted" style="margin:12px 0 0">${tr("town.clusterNote")} <a href="#/about">${tr("common.method")}</a></p>
        </div>
      </section>`;
  }

  function roomsBlock(code) {
    const r = S.rooms && S.rooms.towns[String(code)];
    if (!r || !r.length) return "";
    const bands = S.rooms.bands;
    return `<section class="wrap block">
        <div class="row-head"><h2>${tr("town.roomsH")}</h2><span class="muted">${tr("town.roomsSub", { year: S.rooms.year, min: S.rooms.min_sales })}</span></div>
        <div class="table-wrap"><table><thead><tr><th scope="col">${tr("town.roomsCol")}</th><th scope="col" class="num">${tr("town.sales")}</th><th scope="col" class="num">${tr("town.medianPrice")}</th><th scope="col" class="num">${tr("bench.medianPpm")}</th><th scope="col" class="num">${tr("town.medianSize")}</th></tr></thead><tbody>
          ${r.map(([b, n, price, ppm, area]) => `<tr><td>${esc(bandLabel(bands[b]))}</td><td class="num">${num(n)}</td><td class="num">${ils(price)}</td><td class="num">${ils(ppm)}</td><td class="num">${num(area)} m²</td></tr>`).join("")}
        </tbody></table></div>
        <p class="muted" style="margin-top:12px">${tr("town.roomsNote")} <a href="#/estimate">${tr("town.estimateLink")}</a>. <a href="#/about">${tr("common.method")}</a></p>
      </section>`;
  }

  function nearbyBlock(code) {
    const a = S.amenities && S.amenities.towns[String(code)];
    if (!a) return "";
    const cats = Object.keys(S.amenities.categories);
    return `<section class="wrap block">
        <div class="row-head"><h2>${tr("town.nearbyH")}</h2><span class="muted">${tr("town.nearbySub")}</span></div>
        <div class="table-wrap"><table><thead><tr><th scope="col">${tr("town.what")}</th><th scope="col" class="num">${tr("town.within1")}</th><th scope="col" class="num">${tr("town.within3")}</th></tr></thead><tbody>
          ${cats.map((c) => `<tr><td>${esc(bandLabel(S.amenities.categories[c]))}</td><td class="num">${num(a[c][0])}</td><td class="num">${num(a[c][1])}</td></tr>`).join("")}
        </tbody></table></div>
        <p class="muted" style="margin-top:12px">${tr("town.nearbyNote")} <a href="#/about">${tr("common.method")}</a></p>
      </section>`;
  }

  function answerHTML(t, yr, vsNat, chg1) {
    const name = nameEn(t);
    const cutoff = S.meta && S.meta.deals_through ? esc(S.meta.deals_through) : tr("common.unknown");
    if (t.ppm == null) {
      return `<p class="place-answer"><strong>${tr("town.noMedian", { name, year: yr })}</strong></p>
        <p class="muted town-trust">${tr("town.noMedianTrust", { year: yr, n: num(t.clean_sales), date: cutoff, source: trustSource() })}</p>`;
    }
    const reliability = isCurrent(t)
      ? tr("town.relCurrent", { sample: sampleWording(t.clean_sales), year: yr })
      : (t.reliable
        ? tr("town.relReference", { sample: sampleWording(t.clean_sales), year: yr })
        : tr("town.relTooFew", { year: yr }));
    const range = isThin(t) ? rangeText(t) : null;
    const spread = !range && t.p25_ppm != null && t.p75_ppm != null
      ? tr("town.spread", { lo: ils(t.p25_ppm), hi: ils(t.p75_ppm) })
      : "";
    const headline = range
      ? `<strong>${tr(t.p25_ppm === t.p75_ppm ? "town.answerThinOne" : "town.answerThin", { name, range, year: yr })}</strong> ${thinBadge()}${tr("town.answerThinSub", { sales: salesWord(t.clean_sales), median: ppmFmt(t.ppm) })}`
      : `<strong>${tr("town.answer", { name, ppm: ppmFmt(t.ppm), year: yr })}</strong>${chg1 == null ? "" : tr("town.answerChg", { pct: pct(chg1), year: yr - 1 })}${vsNat == null ? "" : tr("town.answerVs", { pct: pct(vsNat) })}${tr("town.answerSales", { n: num(t.clean_sales) })}`;
    return `<p class="place-answer">${headline}${!isCurrent(t) ? tr("town.answerFew") : ""}</p>
        <p class="muted town-trust">${tr("town.trustLine", { n: num(t.clean_sales), year: yr, date: cutoff, rel: reliability, spread, source: trustSource() })}</p>
        ${isHe() ? "" : `<p class="he-under" lang="he" dir="rtl">חציון מחיר למ״ר · ${esc(String(yr))}</p>`}`;
  }

  function districtBenchmark(t) {
    const d = districtName(t);
    if (!d) return null;
    const peers = S.towns.filter((x) => districtName(x) === d && isCurrent(x) && x.ppm != null && !x.large_homes);
    if (peers.length < 5) return null;
    const med = (arr) => {
      const a = arr.slice().sort((p, q) => p - q);
      const m = Math.floor(a.length / 2);
      return a.length % 2 ? a[m] : (a[m - 1] + a[m]) / 2;
    };
    const chgs = peers.map((x) => {
      const prev = (S.idx[String(x.code)] || {})[x.ppm_year - 1];
      return prev && prev[4] && x.chg_1y != null ? x.chg_1y : null;
    }).filter((v) => v != null);
    return { name: d, n: peers.length, ppm: med(peers.map((x) => x.ppm)), chg: chgs.length >= 5 ? med(chgs) : null };
  }

  function benchmarkSection(t, yr, chg1) {
    const nat = natRow(yr), prevNat = natRow(yr - 1);
    const isrChg = nat && prevNat && nat.reliable && prevNat.reliable && prevNat.median_ppm ? (nat.median_ppm / prevNat.median_ppm - 1) * 100 : null;
    const d = districtBenchmark(t);
    const place = isCurrent(t) ? t.ppm : null;
    const cell = (v) => (v == null ? `<span class="muted">${tr("bench.notShownBoth")}</span>` : `<span class="${pctClass(v)}">${pct(v)}</span>`);
    const vsCell = (b) => { const v = place != null && b ? (place / b - 1) * 100 : null; return `<td class="num ${pctClass(v)}">${pct(v)}</td>`; };
    return `<section class="wrap block">
        <div class="row-head"><h2>${tr("bench.h")}</h2><span class="muted">${tr("bench.sub", { year: yr })}</span></div>
        <div class="table-wrap"><table><thead><tr><th scope="col">${tr("bench.where")}</th><th scope="col" class="num">${tr("bench.medianPpm")}</th><th scope="col" class="num">${tr("bench.change1y")}</th><th scope="col" class="num">${tr("bench.vsIt")}</th></tr></thead><tbody>
          <tr><td>${tr("bench.thisPlace", { name: nameEn(t) })}${isCurrent(t) ? tr("bench.thisPlaceSales", { n: num(t.clean_sales), care: t.clean_sales < RELIABLE_MIN_SALES ? tr("bench.onlyFewCare") : "" }) : tr("bench.tooFewRank")}</td><td class="num">${townFigureHTML(t)}</td><td class="num">${cell(chg1)}</td><td class="num">—</td></tr>
          ${d ? `<tr><td>${tr("bench.districtRow", { name: esc(d.name), n: num(d.n) })}</td><td class="num">${ils(d.ppm)}</td><td class="num">${cell(d.chg)}</td>${vsCell(d.ppm)}</tr>` : `<tr><td>${tr("bench.district")}</td><td colspan="3" class="muted">${tr("bench.districtMissing")}</td></tr>`}
          <tr><td>${tr("bench.israelSales", { n: num(nat ? nat.clean_sales : null) })}</td><td class="num">${ils(nat ? nat.median_ppm : null)}</td><td class="num">${cell(isrChg)}</td>${vsCell(nat ? nat.median_ppm : null)}</tr>
        </tbody></table></div>
        <p class="muted" style="margin-top:12px">${tr("bench.note")} <a href="#/about">${tr("common.method")}</a></p>
      </section>`;
  }

  function sizeBandBlock(code) {
    const sb = S.rooms && S.rooms.size_bands;
    if (!sb) return "";
    const r = sb.towns[String(code)];
    return `<section class="wrap block">
        <div class="row-head"><h2>${tr("town.sizeH")}</h2><span class="muted">${tr("town.sizeSub", { year: S.rooms.year, min: sb.min_sales })}</span></div>
        ${r && r.length ? `<div class="table-wrap"><table><thead><tr><th scope="col">${tr("town.sizeBand")}</th><th scope="col" class="num">${tr("town.sales")}</th><th scope="col" class="num">${tr("town.medianPrice")}</th><th scope="col" class="num">${tr("bench.medianPpm")}</th><th scope="col" class="num">${tr("town.medianSize")}</th></tr></thead><tbody>
          ${r.map(([b, n, price, ppm, area]) => `<tr><td>${esc(bandLabel(sb.bands[b]))}</td><td class="num">${num(n)}</td><td class="num">${ils(price)}</td><td class="num">${ils(ppm)}</td><td class="num">${num(area)} m²</td></tr>`).join("")}
        </tbody></table></div>` : `<p class="muted">${tr("town.sizeNone", { min: sb.min_sales, year: S.rooms.year })}</p>`}
        <p class="muted" style="margin-top:12px">${tr("town.sizeNote")} <a href="#/about">${tr("common.method")}</a></p>
      </section>`;
  }

  function townPage(code) {
    const t = S.byCode.get(code);
    if (!t) return notFound();
    setActive("home");
    setTitle(plainNameIso(t));
    const yr = t.ppm_year;
    const nat = natRow(yr);
    const vsNat = t.ppm != null && nat ? (t.ppm / nat.median_ppm - 1) * 100 : null;
    const rows = S.series[code] || [];
    const tcs = rows.filter((r) => r[1] != null);
    const natPts = S.national.filter((r) => r.median_ppm != null && r.year >= 2000).map((r) => [r.year, r.median_ppm]);
    const hoods = S.hoods.features.filter((f) => f.properties.code === t.code)
      .sort((a, b) => (hoodFigure(b.properties) ?? -1) - (hoodFigure(a.properties) ?? -1));
    const reliableHoods = hoods.filter((f) => hoodReliable(f.properties));
    // Headline changes are gated like the iOS app: one year needs both
    // years reliable, five years needs the comparable flag. Anything
    // else shows a dash and the reason, never the raw percentage.
    const prevRow = (S.idx[code] || {})[yr - 1];
    const chg1 = isCurrent(t) && prevRow && prevRow[4] ? t.chg_1y : null;
    const chg5 = isCurrent(t) && t.chg_5y_comparable ? t.chg_5y : null;
    const flagged = !isCurrent(t);
    const range = isThin(t) ? rangeText(t) : null;
    render(`
      <section class="wrap">
        <p class="crumbs"><a href="#/">${tr("town.mapCrumb")}</a> / ${t.district ? `${esc(districtName(t))} / ` : ""}${nameEn(t)}</p>
        <div class="title">
          <div>
            <h1>${nameBoth(t)}</h1>
            ${isThin(t) ? thinBadge() : ""}
            ${isHe() ? "" : `<p class="he-under" lang="he" dir="rtl">מחירי עסקאות סגורות</p>`}
            <p class="sub">${t.district ? esc(districtName(t)) : ""}${t.subdistrict && t.subdistrict !== t.district ? ` · <bdi lang="he" dir="rtl">${esc(t.subdistrict)}</bdi>` : ""}</p>
          </div>
          <div class="no-print" style="display:flex;gap:8px;flex-wrap:wrap"><a class="btn ghost" href="#/compare?c=${t.code}">${tr("town.compareOther")}</a><button class="btn ghost" type="button" id="print-town">${tr("town.print")}</button></div>
        </div>
        ${answerHTML(t, yr, vsNat, chg1)}
        ${flagged ? `<p class="note" style="margin-top:14px">${t.ppm == null ? tr("town.flagNoMedian") : tr("town.flagFew", { year: yr })}</p>` : ""}
        <div class="stats${isThin(t) ? " thin" : ""}">
          ${range
            ? `<div class="stat"><div class="label">${tr("town.statRange", { year: yr })}</div><div class="value num">${range}</div><div class="sub">${tr("thin.sub", { sales: salesWord(t.clean_sales), median: ils(t.ppm) })}</div></div>`
            : `<div class="stat"><div class="label">${tr("town.statPpm", { year: yr })} ${isHe() ? "" : `<span class="he-inline" lang="he" dir="rtl">חציון מחיר למ״ר</span>`}</div><div class="value num">${ils(t.ppm)}</div><div class="sub">${tr("town.middleHalf", { lo: ils(t.p25_ppm), hi: ils(t.p75_ppm) })}</div></div>`}
          <div class="stat"><div class="label">${tr("town.statPrice", { year: yr })} ${isHe() ? "" : `<span class="he-inline" lang="he" dir="rtl">חציון מחיר</span>`}</div><div class="value num">${ils(t.price)}</div><div class="sub">${tr("town.typicalSize", { n: num(t.area) })}${t.large_homes ? tr("town.largeHomes") : ""}</div></div>
          <div class="stat"><div class="label">${tr("town.statChg", { from: yr - 1, to: yr })} ${isHe() ? "" : `<span class="he-inline" lang="he" dir="rtl">שינוי</span>`}</div><div class="value ${pctClass(chg1)}">${pct(chg1)}</div><div class="sub">${chg1 == null ? tr("town.chgNotShown") : tr("town.chgYoy")}</div></div>
          <div class="stat"><div class="label">${tr("town.statChg5")}</div><div class="value ${chg5 == null ? "muted" : pctClass(chg5)}">${pct(chg5)}</div><div class="sub">${tr("town.chg5Sub", { from: yr - 5, to: yr })}${t.chg_5y != null && !t.chg_5y_comparable ? tr("town.chg5NotRanked", { n1: num(t.base_clean_sales), a1: num(t.base_area), n2: num(t.clean_sales), a2: num(t.area) }) : ""}</div></div>
          <div class="stat"><div class="label">${tr("town.statVsNat")}</div><div class="value ${pctClass(vsNat)}">${pct(vsNat)}</div><div class="sub">${tr("town.vsNatSub", { year: yr, ppm: ppmFmt(nat ? nat.median_ppm : null) })}</div></div>
          <div class="stat"><div class="label">${tr("town.statSales", { year: yr })} ${isHe() ? "" : `<span class="he-inline" lang="he" dir="rtl">עסקאות</span>`}</div><div class="value num">${num(t.clean_sales)}</div><div class="sub">${t.ytd_ppm != null ? tr("town.ytdSoFar", { year: S.meta.ytd_year, ppm: ppmFmt(t.ytd_ppm) }) : tr("town.homesOnly")}</div></div>
        </div>
      </section>
      ${benchmarkSection(t, yr, chg1)}
      <section class="wrap block card">
        <div class="row-head"><h2>${tr("town.chartH")}</h2><div class="legend-line"><span style="--c:#5fb3ad">${nameEn(t)}</span><span style="--c:#e8895c">${tr("common.israel")}</span></div></div>
        ${lineChart({
          series: [
            { name: plainNameIso(t), color: "#5fb3ad", pts: tcs.map((r) => [r[0], r[1]]).filter((p) => p[0] >= 2000), dots: true },
            { name: tr("common.israel"), color: "#e8895c", width: 1.8, pts: natPts },
          ],
          x0: 2000, x1: S.meta.ytd_year,
        })}
        <p class="muted">${tr("town.chartPartial", { year: S.meta.ytd_year, date: esc(S.meta.deals_through) })}</p>${tcs.length < 4 ? `<p class="muted">${tr("town.chartFewYears")}</p>` : ""}
      </section>
      <section class="wrap block">
        <div class="row-head"><h2>${tr("town.hoodsH")}</h2><span class="muted">${tr("town.hoodsSub", { min: HOOD_MIN_SALES, rel: reliableHoods.length, all: hoods.length })}</span></div>
        ${hoods.length ? `
        <div class="grid2">
          <div><div class="map" id="hood-map" role="region" aria-label="${tr("town.hoodMapLabel", { name: esc(plainNameIso(t)) })}"></div>
            <div class="legend">${reliableHoods.length ? `<span>${ils(reliableHoods[reliableHoods.length - 1].properties.ppm)}</span><span class="ramp" aria-hidden="true"></span><span>${ils(reliableHoods[0].properties.ppm)}</span><span>${tr("town.hoodLegend", { name: nameEn(t) })} <span class="grey-swatch" aria-hidden="true"></span> ${tr("town.hoodLegendGrey")}</span>` : `<span>${tr("town.hoodNoneColoured", { min: HOOD_MIN_SALES })}</span>`}</div>
          </div>
          <div class="card hoodpanel" id="hood-panel" aria-live="polite">
            <p class="muted">${tr("town.hoodSelect")}</p>
            <ol class="top-list" style="margin-top:8px">${hoods.slice(0, 12).map((f) => `<li><button class="chip" type="button" data-hood="${esc(f.properties.id)}"><bdi lang="he" dir="rtl">${esc(f.properties.hood)}</bdi></button><span class="num">${hoodReliable(f.properties) ? ils(f.properties.ppm) : `<span class="muted">${tr("town.tooFewSales")}</span>`} <span class="muted">· ${salesWord(f.properties.deals)}</span></span></li>`).join("")}</ol>
          </div>
        </div>` : `<p class="muted">${tr("town.noHoodMap")} ${t.ppm != null ? tr("town.townFigureAbove") : ""}</p>`}
      </section>
      ${quartersBlock(code)}
      ${rentBlock(code)}
      ${clusterBlock(code)}
      ${floorBlock(code)}
      ${roomsBlock(code)}
      ${sizeBandBlock(code)}
      ${nearbyBlock(code)}
      <section class="wrap block">
        <details><summary>${tr("town.allYears", { name: nameEn(t) })}</summary>
          <div class="table-wrap"><table><thead><tr><th scope="col">${tr("town.year")}</th><th scope="col" class="num">${tr("bench.medianPpm")}</th><th scope="col" class="num">${tr("town.medianPrice")}</th><th scope="col" class="num">${tr("exp.kvCleanSales")}</th><th scope="col">${tr("town.sample")}</th></tr></thead><tbody>
            ${rows.slice().reverse().map((r) => `<tr><td>${r[0]}${r[0] === S.meta.ytd_year ? " " + tr("town.partial") : ""}</td><td class="num">${ils(r[1])}</td><td class="num">${ils(r[2])}</td><td class="num">${num(r[3])}</td><td>${r[0] === S.meta.ytd_year ? tr("town.partialYear") : r[3] >= RELIABLE_MIN_SALES ? tr("town.reliable") : r[4] ? (isThinCount(r[3]) ? thinBadge() : tr("town.fewCare")) : tr("town.tooFew")}</td></tr>`).join("") || `<tr><td colspan="5">${tr("town.noYears")}</td></tr>`}
          </tbody></table></div>
        </details>
        <p class="muted" style="margin-top:12px">${tr("town.basedNote")} <a href="#/about">${tr("town.methodLimits")}</a> · <a href="https://www.nadlan.gov.il/" target="_blank" rel="noopener noreferrer">${tr("trust.official")}</a></p>
        <p class="print-only">${tr("town.printLine", { name: nameEn(t), date: esc(S.meta.deals_through) })}</p>
      </section>`);
    $("#print-town")?.addEventListener("click", () => window.print());
    if (hoods.length) {
      const panel = $("#hood-panel");
      const show = (p) => {
        const f = hoods.find((h) => String(h.properties.id) === String(p.id));
        const pr = f ? f.properties : p;
        const x = S.hoodExtra && S.hoodExtra.hoods[String(pr.id)];
        const rentRow = x && x.rent != null ? `<dt>${tr("town.rentMonth")}</dt><dd class="num">${ils(x.rent)}</dd>` : "";
        const amen = x && x.amen ? `<h4 style="margin-top:14px">${tr("town.nearbyPoints")}</h4>
          <div class="table-wrap"><table><thead><tr><th scope="col">${tr("town.what")}</th><th scope="col" class="num">${tr("town.km1")}</th><th scope="col" class="num">${tr("town.km3")}</th></tr></thead><tbody>${Object.keys(S.hoodExtra.categories).map((c) => `<tr><td>${esc(bandLabel(S.hoodExtra.categories[c]))}</td><td class="num">${num(x.amen[c][0])}</td><td class="num">${num(x.amen[c][1])}</td></tr>`).join("")}</tbody></table></div>` : "";
        panel.innerHTML = hoodPanelHTML(pr, t,
          `${hoodReliable(pr) && rentRow ? `<dl class="kv">${rentRow}</dl>` : ""}${amen}`);
        document.querySelectorAll("[data-hood]").forEach((b) => b.setAttribute("aria-pressed", String(b.dataset.hood === String(pr.id))));
      };
      document.querySelectorAll("[data-hood]").forEach((b) => b.addEventListener("click", () => {
        const f = hoods.find((h) => String(h.properties.id) === b.dataset.hood);
        if (f) {
          show(f.properties);
          if (S.hoodMap && S.hoodMap.isStyleLoaded()) S.hoodMap.setFilter("hoods-sel", ["==", ["get", "id"], String(f.properties.id)]);
        }
      }));
      S.hoodMap = hoodMap($("#hood-map"), t, show);
    }
  }

  /* ---------- top streets & top neighbourhoods ---------- */
  let streetsIndexP = null;
  const streetsTownCache = new Map();
  const loadStreetsIndex = () => {
    if (!streetsIndexP) {
      streetsIndexP = fetch("data/streets/index.json").then((r) => {
        if (!r.ok) throw new Error(`streets index: ${r.status}`);
        return r.json();
      });
      streetsIndexP.catch(() => { streetsIndexP = null; });
    }
    return streetsIndexP;
  };
  const loadStreetsTown = (code) => {
    if (!streetsTownCache.has(code)) {
      const p = fetch(`data/streets/${code}.json`).then((r) => {
        if (!r.ok) throw new Error(`streets ${code}: ${r.status}`);
        return r.json();
      });
      streetsTownCache.set(code, p);
      // A failed load is evicted, never cached forever: the next
      // visit to this town retries instead of replaying the error.
      p.catch(() => { if (streetsTownCache.get(code) === p) streetsTownCache.delete(code); });
    }
    return streetsTownCache.get(code);
  };
  // Sequence guard for the streets page: every render bumps this,
  // and an async load may only paint while its render is still the
  // current one -- a slow town file must never land under the next
  // town's (or scope's) heading.
  let streetsSeq = 0;
  const streetKey = (s) => `${s.code}|${s.street}`;
  const coordsBounds = (pts) => {
    if (!pts.length) return null;
    let b = [[pts[0][0], pts[0][1]], [pts[0][0], pts[0][1]]];
    pts.forEach(([x, y]) => {
      b[0][0] = Math.min(b[0][0], x); b[0][1] = Math.min(b[0][1], y);
      b[1][0] = Math.max(b[1][0], x); b[1][1] = Math.max(b[1][1], y);
    });
    return b;
  };
  const geomBounds = (geom) => {
    const pts = [];
    const walk = (c) => { if (typeof c[0] === "number") pts.push(c); else c.forEach(walk); };
    walk(geom.coordinates);
    return coordsBounds(pts);
  };

  function streetsPage(params) {
    const seq = ++streetsSeq;
    const current = () => seq === streetsSeq && location.hash.startsWith("#/streets");
    setActive("streets");
    setTitle(tr("streets.title"));
    const telAviv = S.towns.find((t) => (t.en || "").startsWith("Tel Aviv")) || S.byCode.get("5000");
    const code = params.get("town") && S.byCode.has(params.get("town"))
      ? params.get("town") : String(telAviv ? telAviv.code : S.towns[0].code);
    const town = S.byCode.get(code);
    const scope = params.get("scope") === "nation" ? "nation" : "town";
    const pickerTowns = S.towns.filter((t) => t.ppm != null)
      .sort((a, b) => plainName(a).localeCompare(plainName(b)));
    const hoodFeats = S.hoods.features.filter((f) => f.properties.code === town.code);
    const sexyHoods = hoodFeats.filter((f) => hoodReliable(f.properties))
      .sort((a, b) => b.properties.ppm - a.properties.ppm);
    const hoodsBelow = hoodFeats.length - sexyHoods.length;

    render(`
      <section class="wrap hero" style="padding-bottom:6px">
        <h1>${tr("streets.h1")}</h1>
        <p class="lede">${tr("streets.lede")}</p>
        <div class="streets-controls card">
          <label class="field">${tr("streets.town")}
            <select id="streets-town">${pickerTowns.map((t) => `<option value="${t.code}"${String(t.code) === code ? " selected" : ""}>${esc(plainNameIso(t))} · ${esc(t.he)}</option>`).join("")}</select>
          </label>
          <div class="chips" role="group" aria-label="${tr("streets.which")}">
            <button class="chip" id="scope-town" type="button" aria-pressed="${scope === "town"}">${tr("streets.inTown", { name: nameEn(town) })}</button>
            <button class="chip" id="scope-nation" type="button" aria-pressed="${scope === "nation"}">${tr("streets.top50")}</button>
          </div>
          <label class="exp-check" style="padding:0"><input type="checkbox" id="hood-heat" ${scope === "town" ? "checked" : ""} ${scope === "nation" ? "disabled" : ""}> ${tr("streets.heat")}${scope === "nation" ? tr("streets.heatTownView") : ""}</label>
        </div>
      </section>
      <section class="wrap block" style="margin-top:14px">
        <div class="grid2 streets-grid">
          <div>
            <div class="map tall streets-map" id="streets-map" role="region" aria-label="${tr("streets.mapLabel")}"></div>
            <div class="legend" id="streets-legend"><span class="muted">${tr("streets.loadingFigures")}</span></div>
            <p class="muted" id="streets-caption" style="font-size:.88rem"></p>
          </div>
          <aside class="card hoodpanel" id="streets-panel" aria-live="polite">
            <p class="muted">${tr("streets.tapHint")}</p>
          </aside>
        </div>
      </section>
      <section class="wrap block">
        <div class="row-head"><h2 id="streets-list-h">${scope === "nation" ? tr("streets.top50H") : tr("streets.rankedIn", { name: nameEn(town) })}</h2>
        <span class="muted">${tr("streets.dearestFirst")}</span></div>
        <div id="streets-list"><p class="muted">${tr("common.loading")}</p></div>
      </section>
      <section class="wrap block card">
        <div class="row-head"><h2>${tr("streets.sexyH", { name: nameEn(town) })}</h2>
        <span class="muted">${tr("streets.sexySub")}</span></div>
        ${sexyHoods.length ? `<ol class="top-list hood-heat-list">${sexyHoods.map((f, i) => `<li><button class="street-row" data-hood-id="${esc(f.properties.id)}" type="button"><span class="rank">${i + 1}</span><bdi lang="he" dir="rtl">${esc(f.properties.hood)}</bdi></button><span class="num">${ppmFmt(f.properties.ppm)} <span class="muted">· ${salesWord(f.properties.deals)}</span></span></li>`).join("")}</ol>` : `<p class="muted">${tr("streets.sexyNone", { name: nameEn(town), min: HOOD_MIN_SALES })}</p>`}
        ${hoodsBelow ? `<p class="muted" style="margin-top:10px"><span class="grey-swatch" aria-hidden="true"></span> ${isHe() ? tr("streets.greyBelow", { n: num(hoodsBelow), min: HOOD_MIN_SALES }) : tr("streets.greyBelow", { n: num(hoodsBelow), s: hoodsBelow === 1 ? "" : "s", min: HOOD_MIN_SALES, isAre: hoodsBelow === 1 ? "is" : "are" })}</p>` : ""}
      </section>`);

    const go = (nextScope, nextCode) => { location.hash = `#/streets?town=${nextCode}&scope=${nextScope}`; };
    $("#streets-town").addEventListener("change", (e) => go(scope, e.target.value));
    $("#scope-town").addEventListener("click", () => go("town", code));
    $("#scope-nation").addEventListener("click", () => go("nation", code));

    const map = newMap($("#streets-map"), {
      style: BASEMAP, center: town.lon != null ? [town.lon, town.lat] : [35.0, 31.75],
      zoom: scope === "nation" ? 7.2 : 12, attributionControl: { compact: true }, navPos: "bottom-right",
    });
    let fellBack = false;
    if (map) map.on("error", (e) => {
      if (!fellBack && e && e.error && /style|fetch|Failed|NetworkError/i.test(String(e.error.message))) {
        fellBack = true;
        map.setStyle(BLANK_STYLE);
      }
    });

    // Hood heat underlay colours run within this town's reliable hoods.
    const hoodVals = sexyHoods.map((f) => f.properties.ppm).sort((a, b) => a - b);
    const hoodScale = hoodVals.length
      ? { lo: hoodVals[Math.floor(0.05 * (hoodVals.length - 1))], hi: hoodVals[Math.ceil(0.95 * (hoodVals.length - 1))] }
      : null;
    const hoodFC = {
      type: "FeatureCollection",
      features: hoodFeats.map((f) => ({
        ...f,
        properties: {
          ...f.properties,
          c: hoodReliable(f.properties) && hoodScale && hoodScale.hi > hoodScale.lo
            ? rampColor(f.properties.ppm, hoodScale) : (hoodReliable(f.properties) ? RAMP[2] : NO_DATA),
        },
      })),
    };

    let shown = [];
    let byKey = new Map();
    let selectedKey = null;
    let mapReady = false;
    let pendingApply = null;

    const emptyFC = () => ({ type: "FeatureCollection", features: [] });
    const ensureLayers = () => {
      if (!map) return;
      if (map.getSource("st-lines")) return;
      map.addSource("st-hoods", { type: "geojson", data: hoodFC });
      map.addSource("st-lines", { type: "geojson", data: emptyFC() });
      map.addSource("st-dots", { type: "geojson", data: emptyFC() });
      map.addSource("st-badges", { type: "geojson", data: emptyFC() });
      map.addSource("st-sel", { type: "geojson", data: emptyFC() });
      map.addSource("st-hood-sel", { type: "geojson", data: emptyFC() });
      map.addLayer({ id: "st-hood-fill", type: "fill", source: "st-hoods", paint: { "fill-color": ["get", "c"], "fill-opacity": SOLID_OPACITY } });
      map.addLayer({ id: "st-hood-line", type: "line", source: "st-hoods", paint: { "line-color": "#1b1d1a", "line-width": 0.7 } });
      map.addLayer({ id: "st-sel-line", type: "line", source: "st-sel", layout: { "line-cap": "round", "line-join": "round" }, paint: { "line-color": "#ffffff", "line-width": ["interpolate", ["linear"], ["zoom"], 10, 9, 15, 16], "line-opacity": SOLID_OPACITY } });
      map.addLayer({ id: "st-casing", type: "line", source: "st-lines", layout: { "line-cap": "round", "line-join": "round" }, paint: { "line-color": "#111310", "line-width": ["interpolate", ["linear"], ["zoom"], 10, 6, 15, 12], "line-opacity": SOLID_OPACITY } });
      map.addLayer({ id: "st-line", type: "line", source: "st-lines", layout: { "line-cap": "round", "line-join": "round" }, paint: { "line-color": ["get", "c"], "line-width": ["interpolate", ["linear"], ["zoom"], 10, 3.5, 15, 8], "line-opacity": SOLID_OPACITY } });
      map.addLayer({ id: "st-hit", type: "line", source: "st-lines", layout: { "line-cap": "round", "line-join": "round" }, paint: { "line-color": "#000000", "line-width": 22, "line-opacity": 0 } });
      map.addLayer({ id: "st-dot", type: "circle", source: "st-dots", paint: { "circle-radius": ["interpolate", ["linear"], ["zoom"], 10, 3, 15, 5.5], "circle-color": ["get", "c"], "circle-opacity": SOLID_OPACITY, "circle-stroke-width": 1.2, "circle-stroke-color": "#ffffff" } });
      map.addLayer({ id: "st-badge-bg", type: "circle", source: "st-badges", paint: { "circle-radius": 11, "circle-color": "#111310", "circle-opacity": SOLID_OPACITY, "circle-stroke-width": 1.6, "circle-stroke-color": "#ffffff" } });
      map.addLayer({ id: "st-badge", type: "symbol", source: "st-badges", layout: { "text-field": ["get", "rank"], "text-size": 12, "text-font": ["Noto Sans Bold"], "text-allow-overlap": true }, paint: { "text-color": "#ffffff" } });
      map.addLayer({ id: "st-hood-sel-line", type: "line", source: "st-hood-sel", paint: { "line-color": "#ffffff", "line-width": 2.6 } });
      const pick = (e) => { if (e.features && e.features[0]) selectStreet(e.features[0].properties.k, false); };
      ["st-hit", "st-dot", "st-badge-bg"].forEach((layer) => {
        map.on("click", layer, pick);
        map.on("mouseenter", layer, () => { map.getCanvas().style.cursor = "pointer"; });
        map.on("mouseleave", layer, () => { map.getCanvas().style.cursor = ""; });
      });
      map.on("click", "st-hood-fill", (e) => {
        if (!$("#hood-heat").checked) return;
        const hits = map.queryRenderedFeatures(e.point, { layers: ["st-hit", "st-dot", "st-badge-bg"] });
        if (hits.length) return; // the street on top wins
        showHood(e.features[0].properties, false);
      });
      applyHoodToggle();
    };
    const applyHoodToggle = () => {
      if (!map || !map.getLayer("st-hood-fill")) return;
      const on = scope === "town" && $("#hood-heat").checked;
      map.setLayoutProperty("st-hood-fill", "visibility", on ? "visible" : "none");
      map.setLayoutProperty("st-hood-line", "visibility", on ? "visible" : "none");
    };
    $("#hood-heat").addEventListener("change", applyHoodToggle);

    const streetPanel = (s) => {
      const st = S.byCode.get(String(s.code));
      const where = [s.hood ? `<bdi lang="he" dir="rtl">${esc(s.hood)}</bdi>` : "", st ? nameEn(st) : esc(s.settlement || "")]
        .filter(Boolean).join(" · ");
      const recent = (s.recent || []).length ? `
        <h4 style="margin-top:14px">${tr("streets.recentH")}</h4>
        <div class="table-wrap"><table class="ctr"><thead><tr><th scope="col">${tr("streets.date")}</th><th scope="col">${tr("streets.address")}</th><th scope="col" class="num">${tr("streets.rooms")}</th><th scope="col" class="num">m²</th><th scope="col" class="num">${tr("streets.price")}</th><th scope="col" class="num">${tr("bench.medianPpm")}</th></tr></thead>
        <tbody>${s.recent.map((r) => `<tr><td>${esc(r.date)}</td><td><bdi lang="he" dir="rtl">${esc(r.address || "—")}</bdi></td><td class="num">${r.rooms == null ? "—" : num(r.rooms)}</td><td class="num">${r.area_m2 == null ? "—" : num(r.area_m2)}</td><td class="num">${ils(r.amount)}</td><td class="num">${ils(r.ppm)}</td></tr>`).join("")}</tbody></table></div>` : "";
      return `<p class="muted" style="margin:0">${scope === "nation" ? tr("streets.rankNation", { rank: num(s.rank) }) : tr("streets.rankIn", { rank: num(s.rank), name: nameEn(town) })}</p>
        <h3><bdi lang="he" dir="rtl">${esc(s.street)}</bdi></h3>
        <p class="muted">${where}</p>
        <div class="exp-big num">${ppmFmt(s.median_ppm)}</div>
        <dl class="kv">
          <dt>${tr("streets.salesWindow")}</dt><dd class="num">${num(s.sales)}</dd>
          <dt>${tr("streets.middleHalf")}</dt><dd class="num">${ils(s.q25_ppm)} – ${ils(s.q75_ppm)}</dd>
          <dt>${tr("town.medianPrice")}</dt><dd class="num">${ils(s.median_amount)}</dd>
          <dt>${tr("streets.vsTown")}</dt><dd class="num ${pctClass(s.premium_town_pct)}">${pct(s.premium_town_pct)}</dd>
          <dt>${tr("streets.vsHood")}</dt><dd class="num ${pctClass(s.premium_hood_pct)}">${pct(s.premium_hood_pct)}</dd>
        </dl>
        ${s.placed ? "" : `<p class="note" style="margin-top:12px">${tr("streets.notPlaced")}</p>`}
        ${recent}`;
    };

    function selectStreet(key, zoom) {
      const s = byKey.get(key);
      if (!s) return;
      selectedKey = key;
      $("#streets-panel").innerHTML = streetPanel(s);
      document.querySelectorAll("[data-street-key]").forEach((b) => {
        const on = b.dataset.streetKey === key;
        b.setAttribute("aria-pressed", String(on));
        b.closest("li")?.classList.toggle("selected", on);
        if (on && !zoom) b.scrollIntoView({ block: "nearest" });
      });
      if (map && map.getSource("st-sel")) {
        map.getSource("st-sel").setData({
          type: "FeatureCollection",
          features: (s.segments || []).map((seg) => ({ type: "Feature", properties: {}, geometry: { type: "LineString", coordinates: seg } })),
        });
      }
      if (zoom) {
        const pts = [...(s.dots || []).map((d) => [d[0], d[1]]), ...(s.segments || []).flat()];
        const b = coordsBounds(pts);
        if (map && b && (b[0][0] !== b[1][0] || b[0][1] !== b[1][1])) map.fitBounds(b, { padding: 70, maxZoom: 16, duration: MOTION_MS ?? 700 });
        else if (map && b) map.flyTo({ center: b[0], zoom: 15.5, duration: MOTION_MS ?? 700 });
      }
    }

    function showHood(p, zoom) {
      const f = hoodFeats.find((h) => String(h.properties.id) === String(p.id));
      $("#streets-panel").innerHTML = hoodPanelHTML(f ? f.properties : p, town,
        `<p class="muted" style="margin-top:10px">${tr("streets.heatNote", { name: nameEn(town), min: HOOD_MIN_SALES })}</p>`);
      if (f && map && map.getSource("st-hood-sel")) {
        map.getSource("st-hood-sel").setData({ type: "FeatureCollection", features: [f] });
        if (zoom) {
          const b = geomBounds(f.geometry);
          if (map && b) map.fitBounds(b, { padding: 50, maxZoom: 15, duration: MOTION_MS ?? 700 });
        }
      }
    }
    document.querySelectorAll("[data-hood-id]").forEach((b) => b.addEventListener("click", () => {
      const f = hoodFeats.find((h) => String(h.properties.id) === b.dataset.hoodId);
      if (f) showHood(f.properties, true);
    }));

    const applyData = (streets, meta) => {
      shown = streets;
      byKey = new Map(shown.map((s) => [streetKey(s), s]));
      const vals = shown.map((s) => s.median_ppm).filter((v) => v > 0).sort((a, b) => a - b);
      const scale = vals.length
        ? { lo: vals[Math.floor(0.05 * (vals.length - 1))], hi: vals[Math.ceil(0.95 * (vals.length - 1))] }
        : null;
      const colour = (s) => (scale && scale.hi > scale.lo ? rampColor(s.median_ppm, scale) : RAMP[2]);
      $("#streets-legend").innerHTML = shown.length ? `
        <span>${ppmFmt(scale.lo)}</span><span class="ramp" aria-hidden="true"></span><span>${ppmFmt(scale.hi)}</span>
        <span>${tr("streets.legendDir")}</span>
        ${scope === "town" ? `<span><span class="grey-swatch" aria-hidden="true"></span> ${tr("streets.legendGrey")}</span>` : ""}`
        : `<span class="muted">${tr("streets.legendNone")}</span>`;
      $("#streets-caption").textContent = meta.captionText;
      $("#streets-list").innerHTML = shown.length ? `
        <ol class="top-list streets-list">${shown.map((s) => `<li>
          <button class="street-row" data-street-key="${esc(streetKey(s))}" type="button" aria-pressed="false">
            <span class="rank">${num(s.rank)}</span>
            <span class="street-name"><bdi lang="he" dir="rtl">${esc(s.street)}</bdi>
            <span class="muted">${scope === "nation" ? esc((S.byCode.get(String(s.code)) || {}).en || s.settlement || "") : (s.hood ? `<bdi lang="he" dir="rtl">${esc(s.hood)}</bdi>` : "")}${s.placed ? "" : tr("streets.notOnMap")}</span></span>
          </button>
          <span class="num">${ppmFmt(s.median_ppm)} <span class="muted">${tr("streets.salesSuffix", { n: num(s.sales) })}</span></span>
        </li>`).join("")}</ol>`
        : `<p class="note">${esc(meta.emptyText)}</p>`;
      document.querySelectorAll("[data-street-key]").forEach((b) =>
        b.addEventListener("click", () => selectStreet(b.dataset.streetKey, true)));

      const draw = () => {
        if (!map) return;
        ensureLayers();
        const lines = [], dots = [], badges = [];
        shown.forEach((s) => {
          const c = colour(s), k = streetKey(s);
          (s.segments || []).forEach((seg) => lines.push({ type: "Feature", properties: { k, c }, geometry: { type: "LineString", coordinates: seg } }));
          (s.dots || []).forEach((d) => dots.push({ type: "Feature", properties: { k, c }, geometry: { type: "Point", coordinates: [d[0], d[1]] } }));
          if (s.rank <= 10 && s.badge) badges.push({ type: "Feature", properties: { k, rank: String(s.rank) }, geometry: { type: "Point", coordinates: s.badge } });
        });
        map.getSource("st-lines").setData({ type: "FeatureCollection", features: lines });
        map.getSource("st-dots").setData({ type: "FeatureCollection", features: dots });
        map.getSource("st-badges").setData({ type: "FeatureCollection", features: badges });
        const pts = shown.flatMap((s) => (s.dots || []).map((d) => [d[0], d[1]]));
        const b = coordsBounds(pts);
        if (b) map.fitBounds(b, { padding: 45, maxZoom: scope === "nation" ? 11 : 14.5, duration: 0 });
        else if (scope === "town" && hoodFeats.length) {
          const hb = coordsBounds(hoodFeats.flatMap((f) => { const bb = geomBounds(f.geometry); return bb ? [bb[0], bb[1]] : []; }));
          if (hb) map.fitBounds(hb, { padding: 35, maxZoom: 14.5, duration: 0 });
        }
        if (selectedKey && byKey.has(selectedKey)) selectStreet(selectedKey, false);
      };
      if (mapReady) draw(); else pendingApply = draw;
    };

    if (map) map.on("load", () => { mapReady = true; ensureLayers(); if (pendingApply) { pendingApply(); pendingApply = null; } });
    if (map) map.on("style.load", () => { if (mapReady) { ensureLayers(); if (pendingApply) { pendingApply(); pendingApply = null; } } });

    const captionFor = (meta, placed, total) => tr("streets.caption", {
      months: meta.window_months || 24, date: meta.deals_through || S.meta.deals_through,
      min: meta.min_sales || 8, placed: num(placed), total: num(total),
    });

    (async () => {
      let index;
      try {
        index = await loadStreetsIndex();
      } catch (_) {
        if (!current()) return;
        applyData([], {
          captionText: tr("streets.buildingCaption", { min: HOOD_MIN_SALES, date: S.meta.deals_through }),
          emptyText: tr("streets.buildingEmpty"),
        });
        $("#streets-panel").innerHTML = `<h3>${tr("streets.buildingH")}</h3><p class="muted">${tr("streets.buildingPanel", { name: nameEn(town) })}</p>`;
        return;
      }
      if (!current()) return;
      if (scope === "nation") {
        const nat = index.nationwide || { streets: [], placed: 0, total: 0 };
        applyData(nat.streets || [], {
          captionText: captionFor(index, nat.placed, nat.total),
          emptyText: tr("streets.noneNation"),
        });
        return;
      }
      if (!index.towns || !index.towns[code]) {
        applyData([], {
          captionText: captionFor(index, 0, 0),
          emptyText: tr("streets.noneTown", { name: plainNameIso(town), min: index.min_sales || 8, months: index.window_months || 24 }),
        });
        return;
      }
      try {
        const body = await loadStreetsTown(code);
        if (!current()) return;
        applyData(body.streets || [], {
          captionText: captionFor(body, body.placed, body.total),
          emptyText: tr("streets.noneWindow", { name: plainNameIso(town) }),
        });
      } catch (_) {
        if (!current()) return;
        applyData([], {
          captionText: tr("streets.loadFailCaption"),
          emptyText: tr("streets.loadFailEmpty"),
        });
      }
    })();
  }

  function rankingsPage(params) {
    setActive("rankings");
    setTitle(tr("rank.title"));
    const districts = [...new Set(S.towns.filter(isCurrent).map((t) => t.district).filter(Boolean))].sort();
    const district = params.get("district") || "";
    const region = REGIONS[params.get("region")] ? params.get("region") : "";
    const sdDistrict = subdistrictDistrict();
    const inScope = (d) => (!district || d === district) && (!region || REGIONS[region].includes(d));
    const subdistricts = Object.keys(sdDistrict).filter((sd) => inScope(sdDistrict[sd]))
      .sort((a, b) => subdistrictName(a).localeCompare(subdistrictName(b)));
    const subdistrict = subdistricts.includes(params.get("subdistrict")) ? params.get("subdistrict") : "";
    const districtLabel = Object.fromEntries(S.towns.filter((t) => t.district).map((t) => [t.district, t.district_en || t.district]));
    const sort = params.get("sort") || "ppm_desc";
    const sorters = {
      ppm_desc: [tr("rank.sortPpmDesc"), (a, b) => b.ppm - a.ppm],
      ppm_asc: [tr("rank.sortPpmAsc"), (a, b) => a.ppm - b.ppm],
      rise: [tr("rank.sortRise"), (a, b) => ((b.chg_5y_comparable ? b.chg_5y : null) ?? -1e9) - ((a.chg_5y_comparable ? a.chg_5y : null) ?? -1e9)],
      fall: [tr("rank.sortFall"), (a, b) => ((a.chg_5y_comparable ? a.chg_5y : null) ?? 1e9) - ((b.chg_5y_comparable ? b.chg_5y : null) ?? 1e9)],
      sales: [tr("rank.sortSales"), (a, b) => (b.clean_sales ?? 0) - (a.clean_sales ?? 0)],
    };
    const current = S.towns.filter((t) => isCurrent(t) && (!district || t.district === district) && (!region || REGIONS[region].includes(t.district)) && (!subdistrict || t.subdistrict === subdistrict));
    const rows = current.filter((t) => !isThin(t)).sort(sorters[sort] ? sorters[sort][1] : sorters.ppm_desc[1]);
    const thinRows = current.filter(isThin).sort((a, b) => plainName(a).localeCompare(plainName(b)));
    render(`
      <section class="wrap">
        <h1>${tr("rank.h1")}</h1>
        <p class="lede muted" style="max-width:70ch">${tr("rank.lede", { year: S.meta.latest_full_year, date: esc(S.meta.deals_through) })}</p>
        <div class="form" style="margin:18px 0">
          <label class="field">${tr("rank.sortBy")}
            <select id="sort">${Object.entries(sorters).map(([k, v]) => `<option value="${k}" ${k === sort ? "selected" : ""}>${v[0]}</option>`).join("")}</select>
          </label>
          <label class="field">${tr("rank.region")}
            <select id="region"><option value="">${tr("rank.allRegions")}</option>${Object.keys(REGIONS).map((k) => `<option value="${k}" ${k === region ? "selected" : ""}>${esc(tr("region." + k))}</option>`).join("")}</select>
          </label>
          <label class="field">${tr("rank.district")}
            <select id="district"><option value="">${tr("rank.allDistricts")}</option>${districts.map((d) => `<option value="${esc(d)}" ${d === district ? "selected" : ""}>${esc(isHe() ? d : (districtLabel[d] || d))}</option>`).join("")}</select>
          </label>
          <label class="field">${tr("rank.subdistrict")}
            <select id="subdistrict"><option value="">${tr("rank.allSubdistricts")}</option>${subdistricts.map((sd) => `<option value="${esc(sd)}" ${sd === subdistrict ? "selected" : ""}>${esc(subdistrictName(sd))}</option>`).join("")}</select>
          </label>
          <p class="muted" style="margin:0">${thinRows.length ? `<a class="thin-link" href="#thin-towns" id="thin-jump">${tr("rank.thinCount", { ranked: num(rows.length), thin: num(thinRows.length) })}</a>` : tr("rank.townsCount", { n: num(rows.length) })}</p>
        </div>
        <div class="table-wrap">
          <table><caption class="sr">${tr("rank.caption")}</caption>
            <thead><tr><th scope="col">#</th><th scope="col">${tr("rank.town")}</th><th scope="col">${tr("rank.district")}</th><th scope="col" class="num">${tr("bench.medianPpm")}</th><th scope="col" class="num">${tr("town.medianPrice")}</th><th scope="col" class="num">${tr("rank.typicalSize")}</th><th scope="col" class="num">${tr("rank.y1")}</th><th scope="col" class="num">${tr("rank.y5")}</th><th scope="col" class="num">${tr("town.sales")}</th></tr></thead>
            <tbody>${rows.map((t, i) => { const small = (t.clean_sales || 0) < 20; const cls = (v) => (small ? "muted" : pctClass(v)); const tip = small ? ` title="${tr("rank.fewTitle")}"` : ""; return `<tr><td>${i + 1}</td><td><a href="#/town/${t.code}">${nameBoth(t)}</a>${t.large_homes ? ` <span class="muted" title="${tr("rank.largeHomesTitle")}">${tr("rank.largeHomes")}</span>` : ""}</td><td>${esc(districtName(t))}${t.subdistrict && t.subdistrict !== t.district ? ` · ${esc(subdistrictName(t.subdistrict))}` : ""}</td><td class="num">${ils(t.ppm)}</td><td class="num">${ils(t.price)}</td><td class="num">${num(t.area)} m²</td><td class="num ${cls(t.chg_1y)}"${tip}>${pct(t.chg_1y)}</td><td class="num ${t.chg_5y_comparable ? cls(t.chg_5y) : "muted"}" title="${t.chg_5y_comparable ? tr("rank.salesInYears", { n1: num(t.base_clean_sales), y1: S.meta.latest_full_year - 5, n2: num(t.clean_sales), y2: S.meta.latest_full_year }) : tr("rank.notComparable")}">${pct(t.chg_5y)}</td><td class="num">${num(t.clean_sales)}</td></tr>`; }).join("") || `<tr><td colspan="9">${tr("rank.noneRanked")}</td></tr>`}</tbody>
          </table>
        </div>
        ${thinRows.length ? `<div class="thin-section" id="thin-towns" tabindex="-1"><h2>${tr("rank.thinH")}</h2><p class="muted">${tr("rank.thinNote", { year: S.meta.latest_full_year, date: esc(S.meta.deals_through) })}</p><ul class="plain thin-list">${thinRows.map((t) => `<li class="thin-row"><a href="#/town/${t.code}">${nameBoth(t)}</a><span class="num">${townFigureHTML(t)}</span></li>`).join("")}</ul></div>` : ""}
      </section>`);
    $("#thin-jump")?.addEventListener("click", (e) => { e.preventDefault(); $("#thin-towns").scrollIntoView(); $("#thin-towns").focus(); });
    const go = () => {
      const q = new URLSearchParams();
      const d = $("#district").value, s = $("#sort").value, r = $("#region").value, sd = $("#subdistrict").value;
      if (r) q.set("region", r);
      if (d) q.set("district", d);
      // Drop a subdistrict the new region/district scope excludes.
      if (sd && (!d || sdDistrict[sd] === d) && (!r || REGIONS[r].includes(sdDistrict[sd]))) q.set("subdistrict", sd);
      if (s !== "ppm_desc") q.set("sort", s);
      location.hash = `#/rankings${q.toString() ? "?" + q.toString() : ""}`;
    };
    $("#sort").addEventListener("change", go);
    $("#district").addEventListener("change", go);
    $("#region").addEventListener("change", go);
    $("#subdistrict").addEventListener("change", go);
  }

  function comparePage(params) {
    setActive("compare");
    setTitle(tr("cmp.title"));
    const codes = (params.get("c") || "3000,5000").split(",").filter((c) => S.byCode.has(c)).slice(0, 4);
    const withPrice = S.towns.filter((t) => t.ppm != null).sort((a, b) => plainName(a).localeCompare(plainName(b)));
    const colors = SERIES_COLORS;
    const picks = [...codes, ...(codes.length < 4 ? [""] : [])];
    const opt = (sel) => `<option value="">${tr("cmp.none")}</option>${withPrice.map((t) => `<option value="${t.code}" ${String(t.code) === sel ? "selected" : ""}>${esc(plainNameIso(t))}</option>`).join("")}`;
    const chart = codes.length
      ? lineChart({
          series: codes.map((c, i) => {
            const t = S.byCode.get(c);
            return { name: plainNameIso(t), color: colors[i], pts: (S.series[c] || []).filter((r) => r[1] != null && r[0] >= 2000).map((r) => [r[0], r[1]]), dots: true };
          }),
          x0: 2000, x1: S.meta.ytd_year,
        })
      : `<p class="muted">${tr("cmp.pickOne")}</p>`;
    render(`
      <section class="wrap">
        <h1>${tr("cmp.h1")}</h1>
        <p class="lede muted" style="max-width:70ch">${tr("cmp.lede")}</p>
        <div class="form" style="margin:18px 0">
          ${[0, 1, 2, 3].map((i) => `<label class="field">${tr("cmp.townN", { n: i + 1 })}<select data-cmp="${i}">${opt(picks[i] || "")}</select></label>`).join("")}
        </div>
        <div class="card">
          ${chart}
          <div class="legend-line">${codes.map((c, i) => `<span style="--c:${colors[i]}">${nameEn(S.byCode.get(c))}</span>`).join("")}</div>
        </div>
        ${codes.length ? `<p class="muted" style="margin:16px 0 0">${tr("cmp.window", { year: S.meta.latest_full_year, date: esc(S.meta.deals_through) })}</p>
        <div class="table-wrap" style="margin-top:8px"><table><caption class="sr">${tr("cmp.caption")}</caption>
          <thead><tr><th scope="col">${tr("rank.town")}</th><th scope="col">${tr("rank.district")}</th><th scope="col" class="num">${tr("bench.medianPpm")} ${S.meta.latest_full_year}</th><th scope="col" class="num">${tr("town.medianPrice")}</th><th scope="col" class="num">${tr("cmp.size")}</th><th scope="col" class="num">${tr("rank.y1")}</th><th scope="col" class="num">${tr("rank.y5")}</th><th scope="col">${tr("cmp.sample")}</th></tr></thead>
          <tbody>${codes.map((c) => { const t = S.byCode.get(c); return `<tr${isThin(t) ? ' class="thin-row"' : ""}><td><a href="#/town/${t.code}">${nameBoth(t)}</a></td><td>${esc(districtName(t))}${t.subdistrict && t.subdistrict !== t.district ? ` · ${esc(subdistrictName(t.subdistrict))}` : ""}</td><td class="num">${townFigureHTML(t)}${t.ppm_year === S.meta.latest_full_year ? "" : `<span class="thin-sub">${t.ppm_year}</span>`}</td><td class="num">${ils(t.price)}</td><td class="num">${num(t.area)} m²</td><td class="num ${pctClass(t.chg_1y)}">${pct(t.chg_1y)}</td><td class="num ${t.chg_5y_comparable ? pctClass(t.chg_5y) : "muted"}"${t.chg_5y_comparable ? "" : ` title="${tr("rank.notComparable")}"`}>${pct(t.chg_5y)}</td><td>${isThin(t) ? thinBadge() : isCurrent(t) ? (t.clean_sales >= RELIABLE_MIN_SALES ?tr("cmp.reliable") : tr("cmp.onlyCare", { n: num(t.clean_sales) })) : tr("cmp.fewSales")}</td></tr>`; }).join("")}</tbody>
        </table></div>` : ""}
      </section>`);
    document.querySelectorAll("[data-cmp]").forEach((sel) => sel.addEventListener("change", () => {
      const vals = [...document.querySelectorAll("[data-cmp]")].map((s) => s.value).filter(Boolean);
      const uniq = [...new Set(vals)];
      location.hash = `#/compare${uniq.length ? "?c=" + uniq.join(",") : ""}`;
    }));
  }

  /* ---------- comparable sales ---------- */
  let compsIndex = null;
  const compsCache = new Map();
  const median = (xs) => {
    const s = xs.filter((v) => v != null).sort((a, b) => a - b);
    if (!s.length) return null;
    const m = Math.floor(s.length / 2);
    return s.length % 2 ? s[m] : (s[m - 1] + s[m]) / 2;
  };
  const compsFile = (code) => {
    if (!compsCache.has(code)) {
      compsCache.set(code, fetch(`data/comps/${code}.json`).then((r) => { if (!r.ok) throw new Error(`comps ${code}: ${r.status}`); return r.json(); }));
    }
    return compsCache.get(code);
  };
  const loadCompsIndex = () => {
    if (!compsIndex) compsIndex = fetch("data/comps/index.json").then((r) => { if (!r.ok) throw new Error(`comps index: ${r.status}`); return r.json(); });
    return compsIndex;
  };

  function estimatePage(params) {
    setActive("estimate");
    setTitle(tr("est.title"));
    const priced = S.towns.filter((t) => t.ppm != null && t.ppm_year === S.meta.latest_full_year).sort((a, b) => plainName(a).localeCompare(plainName(b)));
    const town = params.get("t") && S.byCode.has(params.get("t")) ? params.get("t") : "3000";
    const area = Number(params.get("a")) || 80;
    const built = params.get("b") || "";
    const rooms = params.get("rm") || "";
    const isNew = params.get("n") === "1";
    const co = S.meta.hedonic.coefficients;
    render(`
      <section class="wrap">
        <h1>${tr("est.title")}</h1>
        ${valuationCard(town)}
        <h2 style="margin-top:28px">${tr("val.otherH")}</h2>
        <p class="lede muted" style="max-width:72ch">${tr("est.lede", { year: S.meta.latest_full_year })}</p>
        <form class="form card" id="est" style="margin:18px 0">
          <label class="field">${tr("est.town")}<select name="t">${priced.map((t) => `<option value="${t.code}" ${String(t.code) === town ? "selected" : ""}>${esc(plainNameIso(t))}${isCurrent(t) && !isThin(t) ? "" : tr("est.fewSales")}</option>`).join("")}</select></label>
          <label class="field">${tr("est.size")}<input type="number" name="a" min="20" max="400" step="1" value="${area}"></label>
          <label class="field">${tr("est.yearBuilt")}<input type="number" name="b" min="1900" max="${S.meta.ytd_year}" step="1" value="${esc(built)}" placeholder="${tr("est.egYear")}"></label>
          <label class="field">${tr("est.roomsOpt")}<input type="number" name="rm" min="1" max="10" step="0.5" value="${esc(rooms)}" placeholder="${tr("est.egRooms")}"></label>
          <label class="field" style="grid-auto-flow:column;align-items:center;justify-content:start"><input type="checkbox" name="n" ${isNew ? "checked" : ""} style="width:auto"> ${tr("est.newBuild")}</label>
          <button class="btn" type="submit">${tr("est.button")}</button>
        </form>
        <div id="est-out" aria-live="polite"></div>
        <div class="card" style="margin-top:14px">
          <h2 class="card-title">${tr("pay.title")}</h2>
          <p class="muted" style="margin:0 0 10px">${tr("pay.lede")}</p>
          <form class="form" id="pay" style="margin-bottom:12px">
            <label class="field">${tr("pay.down")}<input type="number" name="d" min="0" max="100" step="1" value="25"></label>
            <label class="field">${tr("pay.rate")}<input type="number" name="r" min="0" max="20" step="0.05" value="4.5"></label>
            <label class="field">${tr("pay.term")}<input type="number" name="y" min="1" max="40" step="1" value="25"></label>
          </form>
          <div id="pay-out" aria-live="polite"></div>
        </div>
        <div id="est-comps"></div>
      </section>`);
    const out = $("#est-out");
    const calc = () => {
      const f = $("#est");
      const t = S.byCode.get(f.t.value);
      const A = clamp(Number(f.a.value) || 0, 20, 400);
      const by = Number(f.b.value) || null;
      const rmIn = Number(f.rm.value);
      const rm = rmIn > 0 ? rmIn : null;
      const newFlat = f.n.checked;
      const usingTown = isCurrent(t);
      const nat = latestNat();
      const base = usingTown ? t.ppm : nat.median_ppm;
      const M = t.area || nat.median_area;
      const pLo = usingTown && t.p25_ppm ? t.p25_ppm / t.ppm : 0.8;
      const pHi = usingTown && t.p75_ppm ? t.p75_ppm / t.ppm : 1.25;
      const areaEl = co.area_elasticity;
      const ageYears = by ? clamp(S.meta.ytd_year - by, 0, 60) : 0;
      const ageF = Math.pow(1 + co.per_decade_older_pct / 100, ageYears / 10);
      const newF = newFlat ? 1 + co.new_or_planned_pct / 100 : 1;
      const areaF = Math.pow(A / M, areaEl);
      const mid = base * M * areaF * ageF * newF;
      const lo = mid * pLo, hi = mid * pHi;
      const r = (v) => Math.round(v / 1000) * 1000;
      out.innerHTML = `
        <div class="grid2" style="margin-top:6px">
          <div class="card">
            <p class="muted" style="margin:0">${tr("est.resultFor", { area: A, town: nameEn(t) })}</p>
            <p class="result num" style="margin:8px 0 2px">${ils(r(mid))}</p>
            <p class="result-range num" style="margin:0">${tr("est.middleHalf", { lo: ils(r(lo)), hi: ils(r(hi)) })}</p>
            <p class="muted" id="est-conf" style="margin:10px 0 0"></p>
            ${usingTown ? "" : `<div class="note" style="margin-top:12px">${tr("est.tooFewTown", { year: S.meta.latest_full_year })}</div>`}
            ${usingTown && isThin(t) ? `<div class="note" style="margin-top:12px">${thinBadge()} ${tr("est.thinTown", { sales: salesWord(t.clean_sales), year: S.meta.latest_full_year })}</div>` : ""}
            <p class="muted" style="margin:10px 0 0">${tr("hood.recordsTo", { date: esc(S.meta.deals_through) })}</p>
          </div>
          <div class="card">
            <h2 class="card-title">${tr("est.howH")}</h2>
            <ol class="steps">
              <li>${tr("est.stepBase", { base: ils(base), year: S.meta.latest_full_year, size: num(M) })}</li>
              <li>${tr("est.stepSize", { el: isoNum(co.area_elasticity), area: A, size: num(M), factor: isoNum(areaF.toFixed(2)) })}</li>
              <li>${tr("est.stepAge", { detail: by ? tr("est.stepAgeDetail", { years: ageYears, pct: isoNum(co.per_decade_older_pct), factor: isoNum(ageF.toFixed(2)) }) : tr("est.stepAgeNone") })}</li>
              <li>${tr("est.stepNew", { detail: newFlat ? tr("est.stepNewDetail", { pct: isoNum(co.new_or_planned_pct), factor: isoNum(newF.toFixed(3)) }) : tr("est.stepNewNone") })}</li>
              <li>${tr("est.stepRange", { year: S.meta.latest_full_year })}</li>
            </ol>
            <p class="muted" style="margin-top:12px;font-size:.9rem">${tr("est.modelNote", { r2: isoNum(S.meta.hedonic.r2), n: num(S.meta.hedonic.n_deals), r2b: isoNum(S.meta.hedonic.r2_from_2022) })}</p>
          </div>
        </div>`;
      const q = new URLSearchParams({ t: f.t.value, a: A });
      if (by) q.set("b", by);
      if (rm) q.set("rm", rm);
      if (newFlat) q.set("n", "1");
      history.replaceState(null, "", `#/estimate?${q}`);
      lastMid = mid;
      payCalc();
      showComps(f.t.value, A, rm, by);
    };
    let lastMid = null;
    const payCalc = () => {
      const f = $("#pay");
      const d = clamp(Number(f.d.value) || 0, 0, 100);
      const r = clamp(Number(f.r.value) || 0, 0, 20) / 100 / 12;
      const n = clamp(Math.round(Number(f.y.value) || 25), 1, 40) * 12;
      const out = $("#pay-out");
      if (lastMid == null) { out.innerHTML = ""; return; }
      const loan = lastMid * (1 - d / 100);
      const pmt = r === 0 ? loan / n : (loan * r) / (1 - Math.pow(1 + r, -n));
      const total = pmt * n;
      out.innerHTML = `
        <div class="grid2">
          <div>
            <p class="muted" style="margin:0">${tr("pay.onLoan", { loan: ils(Math.round(loan / 1000) * 1000) })}</p>
            <p class="result num" style="margin:8px 0 2px">${ils(pmt)}</p>
          </div>
          <div>
            <p style="margin:0"><span class="muted">${tr("pay.downLabel")}</span> ${ils(lastMid - loan)}</p>
            <p style="margin:6px 0 0"><span class="muted">${tr("pay.total", { years: yearsWord(n / 12) })}</span> ${ils(total)}</p>
            <p style="margin:6px 0 0"><span class="muted">${tr("pay.interest")}</span> ${ils(total - loan)}</p>
          </div>
        </div>
        <p class="muted" style="font-size:.9rem;margin:12px 0 0">${tr("pay.excludes")}</p>`;
    };
    $("#pay").addEventListener("input", payCalc);
    $("#pay").addEventListener("submit", (e) => e.preventDefault());
    let compSeq = 0;
    let compState = null;
    const monthsBefore = (iso, m) => { const d = new Date(iso); d.setMonth(d.getMonth() - m); return d.toISOString().slice(0, 10); };
    // Confidence is a count rule of thumb: how many comparable sales the figure rests on.
    const confidenceOf = (n) => (n >= 10 ? [tr("est.confHigh"), tr("est.confHighNote")] : n >= 5 ? [tr("est.confMed"), tr("est.confMedNote")] : [tr("est.confLow"), tr("est.confLowNote")]);
    const paintComps = () => {
      const box = $("#est-comps");
      if (!box || !compState) return;
      const { code, A, idx, file, rm, by } = compState;
      const t = S.byCode.get(code);
      const sel = $("#cw");
      const w = sel ? Number(sel.value) || 12 : 12;
      const from = monthsBefore(idx.deals_through, w);
      const lo = A * 0.85;
      const hi = A * 1.15;
      const comps = file.rows.filter((r) => r[0] >= from && r[2] >= lo && r[2] <= hi
        && (rm == null || (r[3] != null && Math.abs(r[3] - rm) <= 0.5))
        && (by == null || (r[4] != null && Math.abs(r[4] - by) <= 10)));
      const [level, levelNote] = confidenceOf(comps.length);
      const conf = $("#est-conf");
      if (conf) conf.innerHTML = tr("est.conf", { level, note: levelNote, w });
      const filterBy = [tr("est.filterArea", { lo: num(lo), hi: num(hi) }), rm != null ? tr("est.filterRooms", { rm }) : null, by != null ? tr("est.filterBuilt", { by }) : null].filter(Boolean).join(", ");
      const picker = `<form class="form" id="cf" style="margin-bottom:12px" onsubmit="return false"><label class="field">${tr("est.salesFrom")}<select id="cw" name="w">${[3, 6, 12].map((m) => `<option value="${m}" ${m === w ? "selected" : ""}>${tr("est.monthsOption", { m })}</option>`).join("")}</select></label></form>`;
      if (!comps.length) {
        box.innerHTML = `<div class="card" style="margin-top:14px"><h2 class="card-title">${tr("est.compsH")}</h2>${picker}<div class="note calm">${tr("est.noComps", { town: nameEn(t), filter: filterBy, w })}</div></div>`;
        $("#cw")?.addEventListener("change", paintComps);
        return;
      }
      const shown = comps.slice(0, 8);
      const medPpm = median(comps.map((r) => r[5]));
      const rows = shown.map((r) => {
        const [gush, helka] = (r[6] || "").split("-");
        const parcel = gush && helka ? `<a href="#/parcel?t=${code}&g=${esc(gush)}&h=${esc(helka)}" aria-label="${esc(tr("est.parcelAria", { id: r[6], g: gush, h: helka }))}">${esc(r[6])}</a>` : "—";
        return `<tr><td>${esc(r[0])}</td><td class="num">${ils(r[1])}</td><td class="num">${r[2] == null ? "—" : sqm(r[2])}</td><td class="num">${r[3] == null ? "—" : r[3]}</td><td class="num">${r[4] == null ? "—" : r[4]}</td><td class="num">${ils(r[5])}</td><td>${parcel}</td></tr>`;
      }).join("");
      box.innerHTML = `
        <div class="card" style="margin-top:14px">
          <h2 class="card-title">${tr("est.compsH")}</h2>
          ${picker}
          ${API ? `<p style="margin:0 0 12px"><button class="btn ghost" type="button" id="save-search">${tr("est.saveSearch")}</button> <span id="save-out" class="muted" aria-live="polite"></span></p>` : ""}
          <p class="muted" style="margin:0 0 12px">${tr("est.compsSummary", { sales: salesWord(comps.length), town: nameEn(t), w, filter: filterBy, med: ils(median(comps.map((r) => r[1]))), medPpm: ils(medPpm) })}</p>
          <p style="margin:0 0 12px"><span class="muted">${tr("est.medTimes", { area: A })}</span> <span class="num"><strong>${ils(medPpm * A)}</strong></span></p>
          ${comps.length < 5 ? `<div class="note calm" style="margin-bottom:12px">${tr("est.weakGuide")}</div>` : ""}
          <div class="table-wrap"><table class="ctr"><thead><tr><th scope="col">${tr("sale.colDate")}</th><th scope="col" class="num">${tr("sale.colPrice")}</th><th scope="col" class="num">${tr("sale.colArea")}</th><th scope="col" class="num">${tr("sale.colRooms")}</th><th scope="col" class="num">${tr("sale.colBuilt")}</th><th scope="col" class="num">${tr("sale.colPpm")}</th><th scope="col">${tr("sale.colParcel")}</th></tr></thead><tbody>${rows}</tbody></table></div>
          <p class="muted" style="font-size:.9rem;margin:10px 0 0">${tr("est.compsFoot", { shown: shown.length, total: comps.length, date: esc(idx.deals_through) })}</p>
        </div>`;
      $("#cw").addEventListener("change", paintComps);
      $("#save-search")?.addEventListener("click", () => saveSearch(compState, Number($("#cw").value) || 12));
    };
    const showComps = async (code, A, rm, by) => {
      const seq = ++compSeq;
      const box = $("#est-comps");
      let idx, file;
      try {
        [idx, file] = await Promise.all([loadCompsIndex(), compsFile(code)]);
      } catch (err) {
        if (seq === compSeq) box.innerHTML = `<div class="note calm" style="margin-top:14px">${tr("est.compsUnavailable")}</div>`;
        return;
      }
      if (seq !== compSeq) return;
      compState = { code, A, idx, file, rm, by };
      paintComps();
    };
    $("#est").addEventListener("input", calc);
    $("#est").addEventListener("change", calc);
    $("#est").addEventListener("submit", (e) => e.preventDefault());
    calc();
    wireValuation();
  }

  /* Tax Authority model (assets/valuation-core.js, data/valuation.json). */
  function valuationCard(picked) {
    const m = S.valuation;
    if (!m) return "";
    const sel = m.towns.some((x) => String(x.code) === picked) ? picked : "5000";
    const options = [...m.towns]
      .sort((a, b) => (isHe() ? a.he.localeCompare(b.he, "he") : a.en.localeCompare(b.en)))
      .map((x) => `<option value="${x.code}" ${String(x.code) === sel ? "selected" : ""}>${esc(isHe() ? x.he : x.en)}</option>`).join("");
    return `
      <div class="card" style="margin-top:14px">
        <h2 class="card-title">${tr("val.h")}</h2>
        <p class="muted" style="margin:0 0 10px">${tr("val.label")}</p>
        <form class="form" id="val">
          <label class="field">${tr("est.town")}<select name="t">${options}</select></label>
          <label class="field">${tr("est.size")}<input type="number" name="a" inputmode="decimal" min="20" max="400" step="1" value="80"></label>
          <label class="field">${tr("val.rooms")}<input type="number" name="rm" inputmode="decimal" min="1" max="10" step="0.5" value="3"></label>
          <label class="field">${tr("val.built")}<input type="number" name="b" inputmode="numeric" min="1900" max="2030" step="1" value="2000"></label>
        </form>
        <div id="val-out" aria-live="polite" style="margin-top:12px"></div>
        <p class="muted" style="font-size:.9rem;margin:10px 0 0">${tr("val.fit", { n: num(m.fit.n), towns: m.fit.towns, from: isoNum(m.fit.from), to: isoNum(m.fit.to), r2: isoNum(m.fit.r2), err: isoNum(m.fit.holdout_median_abs_pct_error) })}</p>
      </div>`;
  }
  function wireValuation() {
    const f = $("#val");
    if (!f) return;
    const paint = () => {
      const got = window.NadlanValuation.estimate(S.valuation, { code: f.t.value, size: Number(f.a.value), rooms: Number(f.rm.value), built: Number(f.b.value) });
      const r = (v) => ils(Math.round(v / 1000) * 1000);
      $("#val-out").innerHTML = got
        ? `<p class="result num" style="margin:0 0 2px">${r(got.mid)}</p><p class="result-range num" style="margin:0">${tr("val.range", { lo: r(got.low), hi: r(got.high) })}</p>${got.basis === "district" ? `<p class="muted" style="margin:4px 0 0">${tr("val.basisDistrict")}</p>` : ""}`
        : `<p class="note calm">${tr("val.invalid")}</p>`;
    };
    f.addEventListener("input", paint);
    f.addEventListener("submit", (e) => e.preventDefault());
    paint();
  }

  /* ---------- optional live service (see config.js) ---------- */
  const API = String(window.NADLAN_API || "").replace(/\/$/, "");
  const apiGet = async (path) => {
    const r = await fetch(API + path);
    if (!r.ok) throw new Error(`${path} ${r.status}`);
    return r.json();
  };

  /* ---------- plot lookup ---------- */
  let parcelIndex = null;
  let parcelSeq = 0;
  const parcelCache = new Map();
  const parcelFile = (code) => {
    if (!parcelCache.has(code)) {
      parcelCache.set(code, fetch(`data/parcels/${code}.json`).then((r) => { if (!r.ok) throw new Error(`parcels ${code}: ${r.status}`); return r.json(); }));
    }
    return parcelCache.get(code);
  };
  const stripZeros = (s) => s.replace(/^0+(?=\d)/, "");

  async function parcelPage(params) {
    setActive("parcel");
    setTitle(tr("pcl.title"));
    if (!parcelIndex) {
      render(`<section class="wrap"><p class="muted">${tr("pcl.loading")}</p></section>`);
      try {
        parcelIndex = await fetch("data/parcels/index.json").then((r) => { if (!r.ok) throw new Error(`index: ${r.status}`); return r.json(); });
      } catch (err) {
        if (location.hash.startsWith("#/parcel")) render(`<section class="wrap"><h1>${tr("pcl.loadFailH")}</h1><p class="muted">${esc(err.message)}</p></section>`);
        return;
      }
      if (!location.hash.startsWith("#/parcel")) return;
    }
    const withData = S.towns.filter((t) => parcelIndex.settlements[String(t.code)]).sort((a, b) => plainName(a).localeCompare(plainName(b)));
    const town = params.get("t") && parcelIndex.settlements[params.get("t")] ? params.get("t") : "3000";
    const g = params.get("g") || "";
    const h = params.get("h") || "";
    render(`
      <section class="wrap">
        <h1>${tr("pcl.title")}</h1>
        <p class="lede muted" style="max-width:72ch">${tr("pcl.lede")}</p>
        <form class="form card" id="pcl" style="margin:18px 0">
          <label class="field">${tr("est.town")}<select name="t">${withData.map((t) => `<option value="${t.code}" ${String(t.code) === town ? "selected" : ""}>${esc(plainNameIso(t))}</option>`).join("")}</select></label>
          <label class="field">${tr("pcl.block")}<input name="g" inputmode="numeric" value="${esc(g)}" placeholder="${tr("pcl.blockPh")}"></label>
          <label class="field">${tr("pcl.parcel")}<input name="h" inputmode="numeric" value="${esc(h)}" placeholder="${tr("pcl.parcelPh")}"></label>
          <button class="btn" type="submit">${tr("pcl.lookup")}</button>
        </form>
        <div class="card" style="margin:0 0 18px">
          <label class="field">${tr("pcl.addrSearch")}<input id="pcl-addr" type="search" autocomplete="off" dir="auto" placeholder="${tr("pcl.addrPh")}"></label>
          <ul id="pcl-sugg" class="suggest" aria-label="${tr("pcl.suggLabel")}" hidden></ul>
          <div id="pcl-found" aria-live="polite" style="margin-top:12px"></div>
        </div>
        <div id="pcl-out" aria-live="polite"></div>
      </section>`);
    const out = $("#pcl-out");
    const run = async () => {
      const f = $("#pcl");
      const seq = ++parcelSeq;
      const t = S.byCode.get(f.t.value);
      const gv = f.g.value.trim();
      const hv = f.h.value.trim();
      const q = new URLSearchParams({ t: f.t.value });
      if (gv) q.set("g", gv);
      if (hv) q.set("h", hv);
      history.replaceState(null, "", `#/parcel?${q}`);
      if (!gv || !hv) { out.innerHTML = `<p class="muted">${tr("pcl.enterBoth")}</p>`; return; }
      out.innerHTML = `<p class="muted">${tr("pcl.lookingUp", { town: nameEn(t) })}</p>`;
      let file;
      try { file = await parcelFile(f.t.value); } catch (err) {
        if (seq === parcelSeq) out.innerHTML = `<div class="note">${tr("pcl.loadFailTown", { err: esc(err.message) })}</div>`;
        return;
      }
      if (seq !== parcelSeq) return;
      const keys = [`${gv}-${hv}`, `${stripZeros(gv)}-${stripZeros(hv)}`];
      const key = keys.find((k) => file.parcels[k]);
      if (!key) {
        out.innerHTML = `<div class="card"><p style="margin:0">${tr("pcl.none", { g: esc(gv), h: esc(hv), town: nameEn(t) })}</p></div>`;
        return;
      }
      const p = file.parcels[key];
      const hasUnit = p.s.some((s) => s[6]);
      const buildings = (p.a || "").split(";").map((x) => x.trim()).filter(Boolean);
      const rows = p.s.map((s) => `<tr><td>${esc(s[0])}</td><td class="num">${ils(s[1])}</td><td class="num">${s[2] == null ? "—" : sqm(s[2])}</td><td class="num">${s[3] == null ? "—" : s[3]}</td><td class="num">${s[4] == null ? "—" : s[4]}</td><td class="num">${ils(s[5])}</td>${hasUnit ? `<td class="num">${s[6] ? esc(s[6]) : "—"}</td>` : ""}</tr>`).join("");
      out.innerHTML = `
        <div class="stack">
          <div class="card">
            <p class="muted" style="margin:0">${tr("pcl.head", { g: esc(gv), h: esc(hv), town: nameEn(t) })}</p>
            <p class="result num" style="margin:8px 0 2px">${salesWord(p.n)}</p>
            <p class="result-range num" style="margin:0">${tr("pcl.medianPpm", { ppm: ils(p.m) })}</p>
            ${buildings.length > 1 ? `<p style="margin:12px 0 0"><span class="muted">${tr("pcl.buildingsShare", { buildings: buildingsPhrase(buildings.length) })}</span> ${buildings.map((b) => `<bdi lang="he" dir="rtl">${esc(b)}</bdi>`).join(" · ")}</p><p class="muted" style="margin:4px 0 0;font-size:.9rem">${tr("pcl.buildingsNote")}</p>` : p.a ? `<p style="margin:12px 0 0"><span class="muted">${tr("pcl.addrInRegister")}</span> <bdi lang="he" dir="rtl">${esc(p.a)}</bdi></p>` : `<p class="muted" style="margin:12px 0 0">${tr("pcl.noAddr")}</p>`}
          </div>
          <div class="card">
            <h2 class="card-title">${tr("pcl.recentH")}</h2>
            <div class="table-wrap"><table class="ctr"><thead><tr><th scope="col">${tr("sale.colDate")}</th><th scope="col" class="num">${tr("sale.colPrice")}</th><th scope="col" class="num">${tr("sale.colArea")}</th><th scope="col" class="num">${tr("sale.colRooms")}</th><th scope="col" class="num">${tr("sale.colBuilt")}</th><th scope="col" class="num">${tr("sale.colPpm")}</th>${hasUnit ? `<th scope="col" class="num" title="${tr("pcl.unitTitle")}">${tr("pcl.unitCol")}</th>` : ""}</tr></thead><tbody>${rows}</tbody></table></div>
          </div>
        </div>
        <p class="muted" style="font-size:.9rem;margin-top:14px">${tr("pcl.foot", { recent: parcelIndex.recent_per_parcel, date: esc(parcelIndex.deals_through) })}</p>`;
      if (API) liveParcel(f.t.value, key, seq);
    };
    // Address search: matches the register address of each parcel in the chosen town (client side).
    const found = $("#pcl-found");
    const sugg = $("#pcl-sugg");
    let addrSeq = 0;
    // Address search: a held index of the town's register addresses, built once per town and kept.
    // Street names come from the official register in Hebrew; the town name matches in Hebrew and English.
    const addrIndexCache = new Map();
    const addrIndex = (code) => {
      if (!addrIndexCache.has(code)) {
        const p = parcelFile(code).then((file) => {
          const rows = Object.entries(file.parcels).filter(([, x]) => x.a)
            .map(([key, x]) => ({ key, a: x.a, n: x.n, m: x.m, norm: normSearch(x.a) }));
          const byAddr = new Map();
          for (const r of rows) {
            if (!byAddr.has(r.norm)) byAddr.set(r.norm, { a: r.a, n: 0, norm: r.norm });
            byAddr.get(r.norm).n += r.n;
          }
          return { rows, streets: [...byAddr.values()] };
        });
        p.catch(() => { if (addrIndexCache.get(code) === p) addrIndexCache.delete(code); });
        addrIndexCache.set(code, p);
      }
      return addrIndexCache.get(code);
    };
    const hideSugg = () => { if (sugg) { sugg.hidden = true; sugg.innerHTML = ""; } };
    const searchAddr = async () => {
      const raw = $("#pcl-addr").value.trim();
      const q = normSearch(raw);
      const seq = ++addrSeq;
      hideSugg();
      if (!q) { found.innerHTML = `<p class="muted" style="margin:0">${tr("pcl.addrHint")}</p>`; return; }
      const code = $("#pcl").t.value;
      const town = S.byCode.get(Number(code));
      let idx;
      try { idx = await addrIndex(code); } catch (err) { found.innerHTML = `<p class="muted" style="margin:0">${tr("pcl.addrLoadFail", { err: esc(err.message) })}</p>`; return; }
      if (seq !== addrSeq) return;
      const latin = /[a-z]/i.test(raw);
      const townHit = latin && town && town.en && normSearch(town.en).startsWith(q);
      const streetHits = idx.streets.filter((x) => x.norm.includes(q)).sort((a, b) => b.n - a.n);
      const opts = (townHit ? idx.streets : streetHits).slice().sort((a, b) => b.n - a.n).slice(0, 8);
      if (sugg && opts.length) {
        sugg.innerHTML = opts.map((x, i) => `<li><button type="button" data-addr="${esc(x.a)}"><bdi lang="he" dir="rtl">${esc(x.a)}</bdi></button></li>`).join("");
        sugg.hidden = false;
        sugg.querySelectorAll("button").forEach((b) => b.addEventListener("click", () => { $("#pcl-addr").value = b.dataset.addr; searchAddr(); }));
      }
      const hits = (townHit ? idx.rows : idx.rows.filter((r) => r.norm.includes(q))).slice().sort((a, b) => b.n - a.n);
      if (!hits.length) { found.innerHTML = `<p class="muted" style="margin:0">${tr("pcl.noAddrMatch", { q: esc(raw), hint: latin ? tr("pcl.hintLatin") : tr("pcl.hintOnly") })}</p>`; return; }
      const rows = hits.slice(0, 25).map((h) => `<tr><td><bdi lang="he" dir="rtl">${esc(h.a)}</bdi></td><td class="num"><a href="#/parcel?t=${esc(code)}&g=${esc(h.key.split("-")[0])}&h=${esc(h.key.split("-")[1])}">${esc(h.key)}</a></td><td class="num">${num(h.n)}</td><td class="num">${ils(h.m)}</td></tr>`).join("");
      found.innerHTML = `<p class="muted" style="margin:0 0 8px">${tr("pcl.matchSummary", { parcels: parcelsWord(hits.length), more: hits.length > 25 ? tr("pcl.matchMore") : "" })}</p>
        <div class="table-wrap"><table class="ctr"><thead><tr><th scope="col">${tr("pcl.colAddr")}</th><th scope="col" class="num">${tr("pcl.colBlockParcel")}</th><th scope="col" class="num">${tr("pcl.colSales")}</th><th scope="col" class="num">${tr("pcl.colMedianPpm")}</th></tr></thead><tbody>${rows}</tbody></table></div>`;
    };
    $("#pcl-addr").addEventListener("input", searchAddr);
    $("#pcl").addEventListener("change", () => { if ($("#pcl-addr").value.trim()) searchAddr(); });
    searchAddr();
    $("#pcl").addEventListener("input", run);
    $("#pcl").addEventListener("change", run);
    $("#pcl").addEventListener("submit", (e) => e.preventDefault());
    run();
  }

  async function liveParcel(code, key, seq) {
    const out = $("#pcl-out");
    const [gush, helka] = key.split("-");
    const box = document.createElement("div");
    box.className = "card";
    box.style.marginTop = "14px";
    box.innerHTML = `<p class="muted" style="margin:0">${tr("pcl.liveChecking")}</p>`;
    out.appendChild(box);
    try {
      const d = await apiGet(`/v1/parcels/${code}/${encodeURIComponent(gush)}/${encodeURIComponent(helka)}`);
      if (seq !== parcelSeq || !box.isConnected) return;
      const rows = d.sales.map((s) => `<tr><td>${esc(s.date)}</td><td class="num">${ils(s.price)}</td><td class="num">${s.area == null ? "—" : sqm(s.area)}</td><td class="num">${s.rooms == null ? "—" : s.rooms}</td><td class="num">${s.built == null ? "—" : s.built}</td><td class="num">${ils(s.ppm)}</td></tr>`).join("");
      box.innerHTML = `<h2 class="card-title">${tr("pcl.liveH")}</h2>
        <p class="muted" style="margin:0 0 12px">${tr("pcl.liveSummary", { sales: salesWord(d.count), more: d.shown < d.count ? tr("pcl.liveMore", { shown: d.shown }) : "", date: esc(d.deals_through) })}</p>
        <div class="table-wrap"><table class="ctr"><thead><tr><th scope="col">${tr("sale.colDate")}</th><th scope="col" class="num">${tr("sale.colPrice")}</th><th scope="col" class="num">${tr("sale.colArea")}</th><th scope="col" class="num">${tr("sale.colRooms")}</th><th scope="col" class="num">${tr("sale.colBuilt")}</th><th scope="col" class="num">${tr("sale.colPpm")}</th></tr></thead><tbody>${rows}</tbody></table></div>`;
    } catch (err) {
      if (seq === parcelSeq && box.isConnected) box.innerHTML = `<p class="muted" style="margin:0">${tr("pcl.liveFail")}</p>`;
    }
  }

  /* ---------- saved searches (needs the live service) ---------- */
  async function saveSearch(state, months) {
    const out = $("#save-out");
    out.textContent = tr("save.saving");
    const body = { code: Number(state.code), area: Number(state.A), window: months, rooms: state.rm, built: state.by };
    try {
      const r = await fetch(`${API}/v1/saved`, { method: "POST", headers: { "content-type": "application/json" }, body: JSON.stringify(body) });
      if (!r.ok) {
        const e = await r.json().catch(() => ({}));
        throw new Error(e.detail || `status ${r.status}`);
      }
      const d = await r.json();
      out.innerHTML = tr("save.saved", { days: daysWord(d.expires_in_days), token: esc(d.token) });
    } catch (err) {
      out.textContent = tr("save.failed", { err: err.message });
    }
  }

  async function savedPage(params) {
    setActive("estimate");
    setTitle(tr("sv.title"));
    if (!API) {
      render(`<section class="wrap"><h1>${tr("sv.titlePlural")}</h1><p class="muted">${tr("sv.noService")}</p></section>`);
      return;
    }
    const k = params.get("k") || "";
    if (!/^[A-Za-z0-9_-]{16,64}$/.test(k)) return notFound();
    render(`<section class="wrap"><h1>${tr("sv.title")}</h1><p class="muted" id="saved-out" aria-live="polite">${tr("common.loading")}</p></section>`);
    let d;
    try {
      d = await apiGet(`/v1/saved/${encodeURIComponent(k)}`);
    } catch (err) {
      $("#saved-out").outerHTML = `<div class="note">${tr("sv.openFail")}</div>`;
      return;
    }
    const q = d.search;
    const t = S.byCode.get(String(q.code));
    const who = t ? nameEn(t) : tr("sv.townFallback", { code: esc(String(q.code)) });
    const est = new URLSearchParams({ t: String(q.code), a: String(q.area) });
    if (q.rooms) est.set("rm", String(q.rooms));
    if (q.built) est.set("b", String(q.built));
    const conditions = [tr("sv.condArea", { area: num(q.area) }), tr("sv.condWindow", { w: q.window }), q.rooms ? tr("sv.condRooms", { rooms: q.rooms }) : null, q.built ? tr("sv.condBuilt", { y: q.built }) : null].filter(Boolean).join(", ");
    render(`
      <section class="wrap">
        <p class="crumbs"><a href="#/estimate?${est}">${tr("nav.estimate")}</a> / ${tr("sv.title")}</p>
        <h1>${tr("sv.h1", { who })}</h1>
        <div class="card stack">
          <p class="muted" style="margin:0">${esc(conditions)}</p>
          <p class="result num" style="margin:0">${compsWord(d.total)}</p>
          <p style="margin:0"><span class="muted">${tr("sv.medianPpm")}</span> <span class="num">${ils(d.median_ppm)}</span> · ${tr("hood.recordsTo", { date: esc(d.deals_through) })}</p>
          <div><button class="btn" type="button" id="check-new">${tr("sv.checkBtn")}</button></div>
          <div id="check-out" aria-live="polite"></div>
        </div>
        <p class="muted" style="font-size:.9rem;margin-top:14px">${tr("sv.checkNote")}</p>
      </section>`);
    $("#check-new").addEventListener("click", async () => {
      const box = $("#check-out");
      box.innerHTML = `<p class="muted">${tr("sv.checking")}</p>`;
      try {
        const c = await apiGet(`/v1/saved/${encodeURIComponent(k)}/changes`);
        const rows = c.new.map((r) => `<tr><td>${esc(r.date)}</td><td class="num">${ils(r.price)}</td><td class="num">${r.area == null ? "—" : sqm(r.area)}</td><td class="num">${r.rooms == null ? "—" : r.rooms}</td><td class="num">${ils(r.ppm)}</td><td>${r.parcel ? esc(r.parcel) : "—"}</td></tr>`).join("");
        box.innerHTML = c.new_sales
          ? `<p style="margin:0 0 10px">${tr("sv.newSince", { sales: newSalesWord(c.new_sales), date: esc(c.since), more: c.new_sales > c.new.length ? tr("sv.newMore", { n: num(c.new.length) }) : "" })}</p>
             <div class="table-wrap"><table><thead><tr><th scope="col">${tr("sale.colDate")}</th><th scope="col" class="num">${tr("sale.colPrice")}</th><th scope="col" class="num">${tr("sale.colArea")}</th><th scope="col" class="num">${tr("sale.colRooms")}</th><th scope="col" class="num">${tr("sale.colPpm")}</th><th scope="col">${tr("sale.colParcel")}</th></tr></thead><tbody>${rows}</tbody></table></div>`
          : `<p class="muted" style="margin:0">${tr("sv.noNew", { date: esc(c.since) })}</p>`;
      } catch (err) {
        box.innerHTML = `<div class="note">${tr("sv.checkFail", { err: esc(err.message) })}</div>`;
      }
    });
  }

  /* ---------- investment analysis (Analyse / Compare / Watch) ---------- */
  const A = window.NadlanAnalyst;
  const WATCH_KEY = "nadlan-watchlist-v1";
  const pct2 = (v) => (v == null || !Number.isFinite(v) ? "—" : isoNum(`${v.toFixed(2)}%`));
  const signedIls = (v) => (v == null ? "—" : isHe() && v < 0 ? isoNum("−" + Math.round(Math.abs(v)).toLocaleString("en-US") + " ₪") : (v < 0 ? "−" : "") + ils(Math.abs(v)));
  /* Money inputs show thousands separators (\u20aa4,100,000 not 4100000);
     parsing strips them back out. Reformatted on blur, never mid-typing,
     so the caret does not jump on a phone. */
  const fmtMoney = (v) => (v === "" || v == null || !Number.isFinite(Number(v)) ? "" : Math.round(Number(v)).toLocaleString("en-US"));
  const parseMoney = (v) => Number(String(v).replace(/[,\s\u20aa]/g, ""));
  const defaultsNote = () => `<p class="muted an-defaults">${tr("an.defaultsNote")}</p>`;

  function downloadCsv(name, rows) {
    const blob = new Blob([A.toCsv(rows)], { type: "text/csv;charset=utf-8" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url; a.download = name; a.click();
    setTimeout(() => URL.revokeObjectURL(url), 4000);
  }

  function analystDefaults(params) {
    const code = params.get("t") && S.byCode.has(params.get("t")) ? params.get("t") : "5000";
    const t = S.byCode.get(code);
    const r = S.rent && S.rent.towns[code];
    const get = (k, dflt) => {
      const v = Number(params.get(k));
      return params.has(k) && Number.isFinite(v) ? v : dflt;
    };
    return {
      code, town: t, rentRow: r || null,
      inp: {
        price: get("p", t && t.price ? t.price : 2000000),
        equityPct: get("eq", 25), ratePct: get("rate", 4.5), termYears: get("term", 25),
        taxFeesPct: get("tax", 5), rentMonthly: get("rent", r && r.rent ? r.rent : 6000),
        vacancyPct: get("vac", 5), maintenanceMonthly: get("maint", 500),
        insuranceMonthly: get("ins", 150), managementPct: get("mgmt", 5),
        rentGrowthPct: get("rg", 2), exitYears: get("exit", 10),
        appreciationPct: get("appr", 2), sellingCostsPct: get("sell", 2),
        alternativeReturnPct: get("alt", 4),
      },
    };
  }

  const CALC_FIELDS = [
    ["p", "price", "an.f.price", "Price, ₪", 0, 100000000, 10000],
    ["eq", "equityPct", "an.f.equity", "Equity (down payment), %", 0, 100, 1],
    ["rate", "ratePct", "an.f.rate", "Mortgage rate, % a year", 0, 20, 0.05],
    ["term", "termYears", "an.f.term", "Mortgage term, years", 1, 40, 1],
    ["tax", "taxFeesPct", "an.f.tax", "Purchase tax + fees, % of price (your assumption)", 0, 30, 0.1],
    ["rent", "rentMonthly", "an.f.rent", "Rent, ₪ a month", 0, 1000000, 100],
    ["vac", "vacancyPct", "an.f.vacancy", "Vacancy, % of rent", 0, 100, 0.5],
    ["maint", "maintenanceMonthly", "an.f.maint", "Maintenance, ₪ a month", 0, 100000, 50],
    ["ins", "insuranceMonthly", "an.f.insurance", "Insurance, ₪ a month", 0, 100000, 10],
    ["mgmt", "managementPct", "an.f.mgmt", "Management, % of collected rent", 0, 100, 0.5],
    ["rg", "rentGrowthPct", "an.f.rentGrowth", "Rent growth, % a year (your assumption)", -10, 20, 0.1],
    ["exit", "exitYears", "an.f.exit", "Exit after, years", 1, 40, 1],
    ["appr", "appreciationPct", "an.f.appreciation", "Price appreciation, % a year (your assumption)", -10, 20, 0.1],
    ["sell", "sellingCostsPct", "an.f.selling", "Selling costs, % of sale price", 0, 30, 0.1],
  ];
  const MONEY_KEYS = new Set(["price", "rentMonthly", "maintenanceMonthly", "insuranceMonthly"]);

  function calcFormHTML(inp) {
    return `${defaultsNote()}<form class="form" id="an-calc">${CALC_FIELDS.map(([k, key, labelKey, , lo, hi, step]) =>
      MONEY_KEYS.has(key)
        ? `<label class="field">${tr(labelKey)}<input type="text" inputmode="numeric" autocomplete="off" data-money="1" name="${k}" value="${fmtMoney(inp[key])}"></label>`
        : `<label class="field">${tr(labelKey)}<input type="number" name="${k}" min="${lo}" max="${hi}" step="${step}" value="${inp[key]}"></label>`).join("")}</form>`;
  }
  /* Reformat money boxes with separators when the visitor leaves them. */
  function wireMoneyInputs(root) {
    root.querySelectorAll("input[data-money]").forEach((el) => {
      el.addEventListener("change", () => { el.value = fmtMoney(parseMoney(el.value)); });
    });
  }

  function readCalc(form, base) {
    const inp = { ...base };
    CALC_FIELDS.forEach(([k, key]) => {
      const v = MONEY_KEYS.has(key) ? parseMoney(form.elements[k].value) : Number(form.elements[k].value);
      if (Number.isFinite(v)) inp[key] = v;
    });
    return inp;
  }

  function syncAnalystUrl(tab, code, inp, extra) {
    const q = new URLSearchParams({ tab, t: code });
    CALC_FIELDS.forEach(([k, key]) => q.set(k, String(inp[key])));
    q.set("alt", String(inp.alternativeReturnPct));
    Object.entries(extra || {}).forEach(([k, v]) => { if (v != null) q.set(k, v); });
    history.replaceState(null, "", `#/analyst?${q.toString()}`);
    /* Tab links carry the same inputs, so switching Analyse/Compare/Watch
       never silently resets the visitor's numbers. */
    document.querySelectorAll("[data-an-tab]").forEach((a) => {
      const tq = new URLSearchParams(q);
      tq.set("tab", a.dataset.anTab);
      a.href = `#/analyst?${tq.toString()}`;
    });
  }

  function dealStatsHTML(d, inp) {
    const stat = (label, value, sub) => `<div class="stat"><div class="label">${label}</div><div class="value num">${value}</div><div class="sub">${sub}</div></div>`;
    const perMonth = (amt) => tr("an.perMonth", { amt });
    const verdict = d.monthlyCashFlow >= 0
      ? tr("an.verdictPos", { amt: perMonth(signedIls(d.monthlyCashFlow)), cap: pct2(d.capRatePct) })
      : tr("an.verdictNeg", { amt: perMonth(ils(Math.abs(d.monthlyCashFlow))), rent: d.breakEvenRent == null ? "—" : perMonth(ils(d.breakEvenRent)) });
    return `<div class="an-verdict" role="status"><strong>${verdict}</strong>${tr("an.verdictNote")}</div>
    <div class="stats">
      ${stat(tr("an.capRate"), pct2(d.capRatePct), tr("an.capRateSub", { noi: ils(d.noi) }))}
      ${stat(tr("an.grossYield"), pct2(d.grossYieldPct), tr("an.grossYieldSub"))}
      ${stat(tr("an.cashOnCash"), pct2(d.cashOnCashPct), tr("an.cashOnCashSub", { cash: ils(d.initialCash) }))}
      ${stat(tr("an.monthlyCF"), signedIls(d.monthlyCashFlow), tr("an.monthlyCFSub", { pay: ils(d.monthlyPayment) }))}
      ${stat(tr("an.irr"), d.irrPct == null ? tr("an.noIrr") : pct2(d.irrPct), tr("an.irrSub", { years: yearsWord(inp.exitYears), price: ils(d.salePrice) }))}
      ${stat(tr("an.breakEvenRent"), d.breakEvenRent == null ? "—" : perMonth(ils(d.breakEvenRent)), tr("an.breakEvenRentSub"))}
      ${stat(tr("an.breakEvenPrice"), d.breakEvenPrice == null ? "—" : ils(d.breakEvenPrice), tr("an.breakEvenPriceSub"))}
      ${stat(tr("an.loan"), ils(d.loan), tr("an.loanSub", { bal: ils(d.balanceAtExit) }))}
    </div>
    <p class="muted">${tr("an.dealNote")}</p>`;
  }

  function sensitivityHTML(inp) {
    const rentShifts = [-20, -10, 0, 10, 20];
    const rateShifts = [-2, -1, 0, 1, 2];
    const grid = A.sensitivity(inp, rentShifts, rateShifts);
    const cell = (v) => `<td class="num ${v == null ? "" : v >= 0 ? "up" : "down"}">${pct2(v)}</td>`;
    return `<h3>${tr("an.sensH")}</h3>
      <div class="table-wrap an-sens-wrap"><table class="an-sens"><caption class="sr">${tr("an.sensCaption")}</caption>
      <thead><tr><th scope="col">${tr("an.sensRent")}</th>${rateShifts.map((s) => `<th scope="col" class="num">${isoNum(`${s > 0 ? "+" : ""}${s}pp`)}</th>`).join("")}</tr></thead>
      <tbody>${grid.map((row) => `<tr><th scope="row">${isoNum(`${row.rentShiftPct > 0 ? "+" : ""}${row.rentShiftPct}%`)}</th>${row.cells.map((c) => cell(c.cashOnCashPct)).join("")}</tr>`).join("")}</tbody></table></div>
      <p class="muted">${tr("an.sensNote")}</p>`;
  }

  /* Town yield shown and ranked here is the reproducible definition:
     average rent x 12 / median sale price, from the two figures printed
     in each row. The pipeline also publishes its own yield index on a
     different denominator/period (it does not reconcile with rent and
     median -- e.g. it can differ by a full point); that figure is
     labelled separately in each row and is never the ranking key. */
  const townYield = (t, r) => (t && r ? grossYieldPct(r.rent, t.price) : null);

  function yieldViewHTML() {
    if (!S.rent) return `<div class="note calm">${tr("an.yieldNoData")}</div>`;
    const rows = Object.entries(S.rent.towns)
      .map(([code, r]) => ({ t: S.byCode.get(code), r }))
      .filter((x) => x.t)
      .map((x) => ({ ...x, y: townYield(x.t, x.r) }))
      .filter((x) => x.y != null);
    const ranked = rows.filter((x) => isCurrent(x.t) && x.t.clean_sales >= 30)
      .sort((a, b) => b.y - a.y);
    const below = rows.length - ranked.length;
    if (!ranked.length) return `<div class="note calm">${tr("an.yieldNoneGate")}</div>`;
    const lo = Math.min(...ranked.map((x) => x.y));
    const hi = Math.max(...ranked.map((x) => x.y));
    const bar = (x, i) => `<li class="yield-row">
        <a class="yield-name" href="#/analyst?tab=analyse&t=${x.t.code}">${i + 1}. ${nameBoth(x.t)}</a>
        <span class="yield-bar" style="background:${A.yieldColor(x.y, lo, hi)};width:${Math.max(6, x.y / hi * 100).toFixed(0)}%"></span>
        <span class="num">${tr("an.yieldRow", { y: `<strong>${isoNum(x.y.toFixed(2) + "%")}</strong>`, rent: ils(x.r.rent), price: ils(x.t.price), year: x.t.ppm_year, n: num(x.t.clean_sales) })}${x.r.yield != null ? ` · <span class="muted">${tr("an.yieldPipeline", { y: isoNum(x.r.yield.toFixed(2) + "%") })}</span>` : ""}</span>
      </li>`;
    const top = ranked.slice(0, 10);
    const rest = ranked.slice(10);
    return `<p class="muted">${tr("an.yieldNote", { year: S.meta.latest_full_year, below: townsWord(below) })} ${tr("hood.recordsTo", { date: esc(S.meta.deals_through) })}</p>
      <div class="legend"><span>${tr("an.yieldLow", { y: isoNum(lo.toFixed(2) + "%") })}</span><span class="yield-ramp" aria-hidden="true"></span><span>${tr("an.yieldHigh", { y: isoNum(hi.toFixed(2) + "%") })}</span></div>
      <ol class="yield-list">${top.map(bar).join("")}</ol>
      ${rest.length ? `<details class="an-expand"><summary>${tr("an.yieldShowAll", { n: num(ranked.length) })}</summary><ol class="yield-list" start="11">${rest.map((x, i) => bar(x, i + 10)).join("")}</ol></details>` : ""}`;
  }

  function momentumHTML(code) {
    const t = S.byCode.get(code);
    const mom = A.momentum(S.series[code], S.meta.latest_full_year);
    const q = S.quarters && S.quarters.towns[code];
    const qLabel = (lab) => {
      const m = /^(\d{4})Q([1-4])$/.exec(lab || "");
      return isHe() && m ? `רבעון ${m[2]} ${m[1]}` : isoNum(esc(lab));
    };
    const qRows = q ? q.map(([i, n, ppm]) => `<tr><td>${qLabel(S.quarters.quarters[i])}${i === S.quarters.quarters.length - 1 ? ` <span class="muted">${tr("an.momPartial", { date: esc(S.quarters.deals_through) })}</span>` : ""}</td><td class="num">${num(n)}</td><td class="num">${ils(ppm)}</td></tr>`).join("") : "";
    return `<p class="muted">${tr("an.momNote", { town: nameBoth(t), year: S.meta.latest_full_year })}</p>
      <div class="table-wrap"><table class="an-compact"><thead><tr><th scope="col">${tr("an.momChange")}</th><th scope="col" class="num">${tr("bench.medianPpm")}</th><th scope="col" class="num">${tr("an.momSalesThenNow")}</th><th scope="col">${tr("an.momReliability")}</th></tr></thead>
      <tbody>${mom.map((m) => `<tr><td>${yearsWord(m.span)}</td><td class="num ${pctClass(m.changePct)}">${pctIso(m.changePct)}</td><td class="num">${isoNum(`${m.nThen == null ? "—" : num(m.nThen)} → ${m.nNow == null ? "—" : num(m.nNow)}`)}</td><td>${m.changePct == null ? tr("an.momNoFigure") : m.belowGate ? tr("an.momBelowGate") : tr("an.momGateOk")}</td></tr>`).join("")}</tbody></table></div>
      ${qRows ? `<details style="margin-top:12px"><summary>${tr("an.momQuartersSummary")}</summary>
        <div class="table-wrap" style="margin-top:10px"><table><thead><tr><th scope="col">${tr("town.quarter")}</th><th scope="col" class="num">${tr("town.sales")}</th><th scope="col" class="num">${tr("bench.medianPpm")}</th></tr></thead><tbody>${qRows}</tbody></table></div>
        <p class="muted">${tr("an.momQuarterNote", { min: S.quarters.min_sales })}</p></details>`
        : `<p class="muted">${tr("an.momNoQuarters")}</p>`}`;
  }
  function riskCardHTML(code) {
    const t = S.byCode.get(code);
    const cluster = S.socio ? S.socio.towns[code] : null;
    const row = (k, v, note) => `<dt>${k}</dt><dd>${v}<div class="muted" style="font-size:.88rem">${note}</div></dd>`;
    const clusterNote = S.socio
      ? tr("an.riskClusterNote", { year: S.socio.year, note: S.socio.note === STR.en["an.riskClusterDataNote"] ? tr("an.riskClusterDataNote") : esc(S.socio.note) })
      : tr("an.riskClusterNoFile");
    return `<dl class="kv risk-kv">
      ${row(tr("an.riskSample"), t ? tr("an.riskSampleVal", { n: num(t.clean_sales), year: t.ppm_year, extra: isCurrent(t) ? "" : tr("an.riskNotLatest") }) : tr("common.unknown"),
        tr("an.riskSampleNote"))}
      ${row(tr("an.riskCluster"), cluster == null ? tr("an.riskClusterUnknown") : tr("an.riskClusterVal", { n: cluster }),
        clusterNote)}
      ${row(tr("an.riskAge"), tr("an.unknownNotShown"),
        tr("an.riskAgeNote"))}
      ${row(tr("an.riskArnona"), tr("common.unknown"),
        tr("an.riskArnonaNote"))}
      ${row(tr("an.riskFlood"), tr("an.notShownYet"),
        tr("an.riskFloodNote"))}
      ${row(tr("an.riskSupply"), tr("an.notShownYet"),
        tr("an.riskSupplyNote"))}
      ${row(tr("an.riskAsking"), tr("an.notShown"),
        tr("an.riskAskingNote"))}
    </dl>
    <p class="muted">${tr("an.riskNote")}</p>`;
  }
  const ADJ_FIELDS = [
    ["adjFloor", "an.adj.floor"], ["adjAge", "an.adj.age"], ["adjReno", "an.adj.reno"],
    ["adjParking", "an.adj.parking"], ["adjMamad", "an.adj.mamad"],
  ];

  async function compsBlock(code, townName) {
    const box = $("#an-comps");
    if (!box) return;
    let idx, file;
    try {
      [idx, file] = await Promise.all([loadCompsIndex(), compsFile(code)]);
    } catch (err) {
      box.innerHTML = `<div class="note calm">${tr("an.compsNoData", { code })}</div>`;
      return;
    }
    const paint = () => {
      const months = Number($("#an-comp-months").value) || 12;
      const roomsRaw = $("#an-comp-rooms").value;
      const rooms = roomsRaw === "" ? null : Number(roomsRaw);
      const adjs = ADJ_FIELDS.map(([id]) => Number(document.getElementById(id).value) || 0);
      const adjSum = adjs.reduce((s, v) => s + v, 0);
      const from = (() => { const d = new Date(idx.deals_through); d.setMonth(d.getMonth() - months); return d.toISOString().slice(0, 10); })();
      const comps = file.rows.filter((r) => r[0] >= from && (rooms == null || (r[3] != null && Math.abs(r[3] - rooms) <= 0.5)));
      const stats = A.compsStats(comps.map((r) => r[5]));
      const adjStats = A.compsStats(comps.map((r) => A.adjustedPpm(r[5], adjs)));
      const shown = comps.slice(0, 10);
      $("#an-comp-out").innerHTML = !comps.length
        ? `<div class="note calm">${tr("an.compsNone", { town: townName, months })}</div>`
        : `<p class="muted">${tr("an.compsSummary", { sales: closedWord(stats.n), date: esc(idx.deals_through), months, rooms: rooms != null ? tr("an.compsRooms", { rooms }) : "", gate: stats.n < 30 ? tr("an.compsBelowGate") : "" })}</p>
          <div class="stats">
            <div class="stat"><div class="label">${tr("bench.medianPpm")}</div><div class="value num">${ils(stats.median)}</div><div class="sub">${tr("an.compsIqr", { q1: ils(stats.q1), q3: ils(stats.q3), n: num(stats.n) })}</div></div>
            <div class="stat"><div class="label">${tr("an.compsAdjMedian")}</div><div class="value num">${ils(adjStats.median)}</div><div class="sub">${tr("an.compsAdjTotal", { total: isoNum(`${adjSum > 0 ? "+" : ""}${adjSum}%`) })}</div></div>
          </div>
          <div class="table-wrap"><table class="ctr"><thead><tr><th scope="col">${tr("sale.colDate")}</th><th scope="col" class="num">${tr("sale.colPrice")}</th><th scope="col" class="num">${tr("sale.colArea")}</th><th scope="col" class="num">${tr("sale.colRooms")}</th><th scope="col" class="num">${tr("sale.colBuilt")}</th><th scope="col" class="num">${tr("sale.colPpm")}</th><th scope="col" class="num">${tr("an.compsAdjCol")}</th></tr></thead>
          <tbody>${shown.map((r) => `<tr><td>${esc(r[0])}</td><td class="num">${ils(r[1])}</td><td class="num">${r[2] == null ? "—" : sqm(r[2])}</td><td class="num">${r[3] == null ? "—" : r[3]}</td><td class="num">${r[4] == null ? "—" : r[4]}</td><td class="num">${ils(r[5])}</td><td class="num">${ils(A.adjustedPpm(r[5], adjs))}</td></tr>`).join("")}</tbody></table></div>
          <p class="muted">${tr("an.compsShown", { shown: shown.length, total: num(comps.length) })} <button class="btn ghost" type="button" id="an-comp-csv">${tr("an.compsCsv")}</button></p>`;
      const csvBtn = $("#an-comp-csv");
      if (csvBtn) csvBtn.addEventListener("click", () => downloadCsv(`nadlan-comps-${code}.csv`,
        [["date", "price_ils", "area_m2", "rooms", "built", "ils_per_m2", "adjusted_ils_per_m2", "adjustment_total_pct", "source", "records_through"],
         ...comps.map((r) => [r[0], r[1], r[2], r[3], r[4], r[5], Math.round(A.adjustedPpm(r[5], adjs)), adjSum, "Israel Tax Authority closed deals", idx.deals_through])]));
    };
    box.innerHTML = `${defaultsNote()}<form class="form" id="an-comp-form">
        <label class="field">${tr("an.compsFrom")}<select id="an-comp-months">${[6, 12, 24].map((m) => `<option value="${m}" ${m === 12 ? "selected" : ""}>${tr("est.monthsOption", { m })}</option>`).join("")}</select></label>
        <label class="field">${tr("an.compsRoomsLabel")}<input type="number" id="an-comp-rooms" min="1" max="10" step="0.5" placeholder="${tr("an.compsAny")}"></label>
        ${ADJ_FIELDS.map(([id, labelKey]) => `<label class="field">${tr(labelKey)}<input type="number" id="${id}" step="0.5" value="0"></label>`).join("")}
      </form><div id="an-comp-out" aria-live="polite" style="margin-top:12px"></div>`;
    $("#an-comp-form").addEventListener("input", paint);
    paint();
  }

  function watchItems() {
    try {
      const v = JSON.parse(localStorage.getItem(WATCH_KEY) || "[]");
      return Array.isArray(v) ? v.filter((x) => x && S.byCode.has(String(x.code))) : [];
    } catch (_) { return []; }
  }
  function saveWatch(items) {
    try { localStorage.setItem(WATCH_KEY, JSON.stringify(items.slice(0, 100))); } catch (_) { /* private mode: list simply does not persist */ }
  }

  function analystPage(params) {
    setActive("analyst");
    setTitle(tr("nav.analyst"));
    const tab = ["analyse", "compare", "watch"].includes(params.get("tab")) ? params.get("tab") : "analyse";
    const { code, town, rentRow, inp } = analystDefaults(params);
    const priced = S.towns.filter((t) => t.ppm != null).sort((a, b) => plainName(a).localeCompare(plainName(b)));
    const tabs = [["analyse", "an.tabAnalyse"], ["compare", "an.tabCompare"], ["watch", "an.tabWatch"]];
    const prefill = town
      ? tr("an.prefill", { town: nameBoth(town), price: ils(town.price), year: town.ppm_year, n: isoNum(`n=${num(town.clean_sales)}`) + (isThin(town) ? ` ${thinBadge()}` : ""), rent: rentRow && rentRow.rent ? tr("an.prefillRent", { rent: ils(rentRow.rent) }) : tr("an.prefillNoRent") })
      : "";
    render(`<section class="wrap">
      <h1>${tr("nav.analyst")}</h1>
      <p class="lede muted" style="max-width:72ch">${tr("an.lede")}</p>
      <nav class="chips" aria-label="${tr("an.sections")}" style="margin:14px 0">
        ${tabs.map(([id, labelKey]) => { const tq = new URLSearchParams(params); tq.set("tab", id); tq.set("t", code); return `<a class="chip" data-an-tab="${id}" href="#/analyst?${tq.toString()}" ${id === tab ? 'aria-current="page"' : ""}>${tr(labelKey)}</a>`; }).join("")}
      </nav>
      <form class="form card" id="an-town-form" style="margin-bottom:14px">
        <label class="field">${tr("an.townLabel")}<select id="an-town">${priced.map((t) => `<option value="${t.code}" ${String(t.code) === code ? "selected" : ""}>${esc(plainNameIso(t))}${isCurrent(t) && !isThin(t) ? "" : tr("est.fewSales")}</option>`).join("")}</select></label>
        <p class="muted" style="margin:0">${prefill}</p>
      </form>
      <details class="card an-glossary"><summary>${tr("an.glossarySummary")}</summary>
        ${tr("an.glossaryBody")}
      </details>
      <div id="an-body"></div>
    </section>`);
    $("#an-town").addEventListener("change", (e) => { location.hash = `#/analyst?tab=${tab}&t=${e.target.value}`; });
    const body = $("#an-body");

    if (tab === "analyse") {
      body.innerHTML = `<div class="stack">
        <section class="card"><h2 class="card-title">${tr("an.calcH")}</h2>${calcFormHTML(inp)}
          <div id="an-deal-out" aria-live="polite"></div><div id="an-sens"></div>
          <p><button class="btn ghost" type="button" id="an-csv">${tr("an.csvCalc")}</button>
          <button class="btn ghost" type="button" id="an-copy">${tr("an.copyLink")}</button> <span class="muted" id="an-copy-out" aria-live="polite"></span></p>
        </section>
        <section class="card"><h2 class="card-title">${tr("an.compsH")} — ${nameBoth(town)}</h2><div id="an-comps"><p class="muted">${tr("an.loadingComps")}</p></div></section>
        <section class="card"><h2 class="card-title">${tr("an.yieldH")}</h2>${yieldViewHTML()}</section>
        <section class="card"><h2 class="card-title">${tr("an.momentumH")} — ${nameBoth(town)}</h2>${momentumHTML(code)}</section>
        <section class="card"><h2 class="card-title">${tr("an.riskH")} — ${nameBoth(town)}</h2>${riskCardHTML(code)}</section>
      </div>`;
      const paint = () => {
        const cur = readCalc($("#an-calc"), inp);
        const d = A.deal(cur);
        $("#an-deal-out").innerHTML = dealStatsHTML(d, cur);
        $("#an-sens").innerHTML = sensitivityHTML(cur);
        syncAnalystUrl(tab, code, cur);
        return { cur, d };
      };
      wireMoneyInputs(body);
      let last = paint();
      $("#an-calc").addEventListener("input", () => { last = paint(); });
      $("#an-calc").addEventListener("submit", (e) => e.preventDefault());
      $("#an-csv").addEventListener("click", () => {
        const { cur, d } = last;
        downloadCsv("nadlan-deal-calculator.csv", [
          ["field", "value", "note"],
          ...CALC_FIELDS.map(([, key, , label]) => [label, cur[key], "your assumption"]),
          ["Cap rate %", d.capRatePct && d.capRatePct.toFixed(2), "NOI / price"],
          ["Gross yield %", d.grossYieldPct && d.grossYieldPct.toFixed(2), "rent x 12 / price"],
          ["Cash-on-cash year 1 %", d.cashOnCashPct && d.cashOnCashPct.toFixed(2), "on equity + tax/fees"],
          ["Monthly cash flow year 1 ILS", Math.round(d.monthlyCashFlow), "after mortgage"],
          ["IRR to exit %", d.irrPct == null ? "no IRR" : d.irrPct.toFixed(2), `${cur.exitYears} years, assumed appreciation`],
          ["Break-even rent ILS/month", d.breakEvenRent && Math.round(d.breakEvenRent), "year-1 cash flow zero"],
          ["Break-even price ILS", d.breakEvenPrice && Math.round(d.breakEvenPrice), "same equity %"],
          ["Town prefill", plainName(town), `median ${town.ppm_year}, n=${town.clean_sales} clean sales, Tax Authority closed deals`],
        ]);
      });
      $("#an-copy").addEventListener("click", async () => {
        try { await navigator.clipboard.writeText(location.href); $("#an-copy-out").textContent = tr("an.copied"); }
        catch (_) { $("#an-copy-out").textContent = tr("an.copyManual"); }
      });
      compsBlock(code, nameEn(town));
    }

    if (tab === "compare") {
      let props = null;
      try { props = JSON.parse(params.get("props") || "null"); } catch (_) { props = null; }
      if (!Array.isArray(props) || !props.length) {
        props = [
          { name: tr("an.propMedianName", { town: isHe() ? town.he : plainName(town) }), price: inp.price, rent: inp.rentMonthly, eq: 25, rate: 4.5 },
          { name: tr("an.exampleProp"), price: 1500000, rent: 5000, eq: 25, rate: 4.5 },
          { name: "", price: "", rent: "", eq: 25, rate: 4.5 },
          { name: "", price: "", rent: "", eq: 25, rate: 4.5 },
        ];
      }
      body.innerHTML = `<div class="stack">
        <section class="card"><h2 class="card-title">${tr("an.bvrH")}</h2>
          <p class="muted">${tr("an.bvrFraming")}</p>
          ${calcFormHTML(inp)}
          <form class="form" id="an-alt-form" style="margin-top:10px"><label class="field">${tr("an.altLabel")}<input type="number" id="an-alt" step="0.1" value="${inp.alternativeReturnPct}"></label></form>
          <div id="an-bvr-out" aria-live="polite"></div>
        </section>
        <section class="card"><h2 class="card-title">${tr("an.propsH")}</h2>
          ${defaultsNote()}
          <p class="muted">${tr("an.propsNote")}</p>
          <div id="an-props"></div><div id="an-props-out" aria-live="polite" style="margin-top:12px"></div>
        </section>
      </div>`;
      const paintProps = (shared) => {
        const rows = props.map((p, i) => {
          if (!(parseMoney(p.price) > 0)) return null;
          const d = A.deal({ ...shared, price: parseMoney(p.price), rentMonthly: parseMoney(p.rent) || 0, equityPct: Number(p.eq), ratePct: Number(p.rate) });
          return { p, d, i };
        }).filter(Boolean);
        $("#an-props-out").innerHTML = rows.length < 2
          ? `<div class="note calm">${tr("an.propsFillTwo")}</div>`
          : `<div class="table-wrap"><table><thead><tr><th scope="col">${tr("an.propCol")}</th><th scope="col" class="num">${tr("an.capRateCol")}</th><th scope="col" class="num">${tr("an.grossYieldCol")}</th><th scope="col" class="num">${tr("an.cashOnCashCol")}</th><th scope="col" class="num">${tr("an.monthlyCFCol")}</th><th scope="col" class="num">${tr("an.irrCol")}</th><th scope="col" class="num">${tr("an.cashInCol")}</th></tr></thead>
             <tbody>${rows.map(({ p, d }) => `<tr><td>${esc(p.name || tr("an.propCol"))}</td><td class="num">${pct2(d.capRatePct)}</td><td class="num">${pct2(d.grossYieldPct)}</td><td class="num">${pct2(d.cashOnCashPct)}</td><td class="num">${signedIls(d.monthlyCashFlow)}</td><td class="num">${d.irrPct == null ? tr("an.noIrr") : pct2(d.irrPct)}</td><td class="num">${ils(d.initialCash)}</td></tr>`).join("")}</tbody></table></div>`;
      };
      const paint = () => {
        const cur = readCalc($("#an-calc"), inp);
        cur.alternativeReturnPct = Number($("#an-alt").value) || 0;
        const d = A.deal(cur);
        const bvr = A.buyVsRent(cur);
        $("#an-bvr-out").innerHTML = `<div class="an-verdict" role="status"><strong>${tr(bvr.difference >= 0 ? "an.bvrVerdictBuy" : "an.bvrVerdictRent", { amt: ils(Math.abs(bvr.difference)), years: yearsWord(bvr.holdYears) })}</strong>${tr("an.verdictNote")}</div>
        <div class="stats">
          <div class="stat"><div class="label">${tr("an.bvrBuyLabel")}</div><div class="value num">${signedIls(bvr.buyWealth)}</div><div class="sub">${tr("an.bvrBuySub", { alt: isoNum(`${cur.alternativeReturnPct}%`) })}</div></div>
          <div class="stat"><div class="label">${tr("an.bvrRentLabel")}</div><div class="value num">${signedIls(bvr.rentWealth)}</div><div class="sub">${tr("an.bvrRentSub", { cash: ils(d.initialCash), alt: isoNum(`${cur.alternativeReturnPct}%`) })}</div></div>
          <div class="stat"><div class="label">${tr("an.bvrDiffLabel")}</div><div class="value num ${bvr.difference >= 0 ? "up" : "down"}">${signedIls(bvr.difference)}</div><div class="sub">${tr("an.bvrDiffSub", { years: yearsWord(bvr.holdYears) })}</div></div>
        </div>${sensitivityHTML(cur)}`;
        paintProps(cur);
        syncAnalystUrl(tab, code, cur, { props: JSON.stringify(props) });
        return cur;
      };
      $("#an-props").innerHTML = props.map((p, i) => `<form class="form an-prop" data-i="${i}" style="margin-bottom:10px">
          <label class="field">${tr("an.propName")}<input type="text" name="name" value="${esc(p.name)}" placeholder="${tr("an.propPlaceholder", { n: i + 1 })}"></label>
          <label class="field">${tr("an.f.price")}<input type="text" inputmode="numeric" autocomplete="off" data-money="1" name="price" value="${fmtMoney(p.price)}" placeholder="${tr("an.propPricePh")}"></label>
          <label class="field">${tr("an.propRent")}<input type="text" inputmode="numeric" autocomplete="off" data-money="1" name="rent" value="${fmtMoney(p.rent)}" placeholder="${tr("an.propRentPh")}"></label>
          <label class="field">${tr("an.propEquity")}<input type="number" name="eq" min="0" max="100" step="1" value="${p.eq}"></label>
          <label class="field">${tr("an.propRate")}<input type="number" name="rate" min="0" max="20" step="0.05" value="${p.rate}"></label>
        </form>`).join("");
      document.querySelectorAll(".an-prop").forEach((f) => f.addEventListener("input", () => {
        const i = Number(f.dataset.i);
        props[i] = { name: f.elements.name.value, price: parseMoney(f.elements.price.value) || "", rent: parseMoney(f.elements.rent.value) || "", eq: f.elements.eq.value, rate: f.elements.rate.value };
        paint();
      }));
      wireMoneyInputs(body);
      $("#an-calc").addEventListener("input", paint);
      $("#an-alt-form").addEventListener("input", paint);
      paint();
    }

    if (tab === "watch") {
      const paintWatch = () => {
        const items = watchItems();
        const rows = items.map((w) => {
          const t = S.byCode.get(String(w.code));
          const r = S.rent && S.rent.towns[String(w.code)];
          const since = w.ppm && t.ppm ? (t.ppm / w.ppm - 1) * 100 : null;
          return { w, t, r, since };
        });
        $("#an-watch-out").innerHTML = !rows.length
          ? `<div class="note calm">${tr("an.watchEmpty")}</div>`
          : `<div class="table-wrap"><table class="an-compact"><thead><tr><th scope="col">${tr("rank.town")}</th><th scope="col" class="num">${tr("bench.medianPpm")}</th><th scope="col" class="num">${tr("an.watchYieldCol")}</th><th scope="col" class="num">${tr("bench.change1y")}</th><th scope="col" class="num">${tr("an.watchSinceCol")}</th><th scope="col">${tr("an.watchSavedCol")}</th><th scope="col"></th></tr></thead>
             <tbody>${rows.map(({ w, t, r, since }) => `<tr>
               <td><a href="#/town/${t.code}">${nameBoth(t)}</a><div class="muted" style="font-size:.85rem">${tr("an.watchRowSub", { year: t.ppm_year, n: num(t.clean_sales) })}</div></td>
               <td class="num">${townFigureHTML(t)}</td>
               <td class="num">${(() => { const gy = grossYieldPct(r && r.rent, t.price); return gy == null ? "—" : isoNum(gy.toFixed(2) + "%"); })()}${r && r.yield != null ? `<div class="muted" style="font-size:.82rem">${tr("an.watchPipeline", { y: isoNum(r.yield.toFixed(2) + "%") })}</div>` : ""}</td>
               <td class="num ${pctClass(t.chg_1y)}">${pctIso(t.chg_1y)}</td>
               <td class="num ${pctClass(since)}">${pctIso(since)}</td>
               <td>${isoNum(esc(String(w.savedAt || "").slice(0, 10)))}</td>
               <td><button class="btn ghost" type="button" data-unwatch="${t.code}">${tr("an.watchRemove")}</button></td></tr>`).join("")}</tbody></table></div>
             <p class="muted">${tr("an.watchFoot", { year: S.meta.latest_full_year })} ${tr("hood.recordsTo", { date: esc(S.meta.deals_through) })}</p>`;
        document.querySelectorAll("[data-unwatch]").forEach((b) => b.addEventListener("click", () => {
          saveWatch(watchItems().filter((x) => String(x.code) !== b.dataset.unwatch));
          paintWatch();
        }));
      };
      body.innerHTML = `<section class="card"><h2 class="card-title">${tr("an.watchH")}</h2>
        <p class="muted">${tr("an.watchNote")}</p>
        <p><button class="btn" type="button" id="an-watch-add">${tr("an.watchAdd", { town: nameEn(town) })}</button>
        <button class="btn ghost" type="button" id="an-watch-csv">${tr("an.watchCsv")}</button></p>
        <div id="an-watch-out" aria-live="polite"></div></section>`;
      $("#an-watch-add").addEventListener("click", () => {
        const items = watchItems().filter((x) => String(x.code) !== code);
        items.unshift({ code: Number(code), savedAt: new Date().toISOString(), ppm: town.ppm, ppmYear: town.ppm_year });
        saveWatch(items);
        paintWatch();
      });
      $("#an-watch-csv").addEventListener("click", () => {
        const items = watchItems();
        downloadCsv("nadlan-watchlist.csv", [
          ["town", "town_he", "code", "median_ils_per_m2", "median_price_ils", "ppm_year", "clean_sales_n", "avg_rent_ils_month", "gross_yield_pct_rent12_over_median", "pipeline_yield_index_pct_different_basis", "change_1y_pct", "saved_at", "source"],
          ...items.map((w) => {
            const t = S.byCode.get(String(w.code));
            const r = S.rent && S.rent.towns[String(w.code)];
            const gy = grossYieldPct(r && r.rent, t.price);
            return [plainName(t), t.he, t.code, t.ppm, t.price, t.ppm_year, t.clean_sales, r && r.rent != null ? r.rent : "", gy == null ? "" : gy.toFixed(2), r && r.yield != null ? r.yield : "", t.chg_1y, w.savedAt, "Israel Tax Authority closed deals; gross yield = avg rent last 12 months x12 / median price; pipeline index separate basis"];
          }),
        ]);
      });
      paintWatch();
    }
  }

  function aboutPage() {
    setActive("about");
    setTitle(tr("about.h1"));
    const m = S.meta;
    // Hebrew UI: plain-Hebrew summary first (what/source/closed-only/
    // reliability), then the full English About, labelled as English.
    // Licence/legal paragraphs are not translated. English UI unchanged.
    const summary = isHe() ? `
        <h1>${tr("about.h1")}</h1>
        <h2>${tr("aboutSum.h")}</h2>
        <p>${tr("aboutSum.what")}</p>
        <p>${tr("aboutSum.source", { date: esc(m.deals_through || tr("common.unknown")) })}</p>
        <p>${tr("aboutSum.closed")}</p>
        <p>${tr("aboutSum.counted")}</p>
        <p>${tr("aboutSum.reliable", { min: RELIABLE_MIN_SALES })}</p>
        <h2>${tr("aboutSum.englishH")}</h2>
        <p class="muted">${tr("aboutSum.englishNote")}</p>
        <div lang="en" dir="ltr">` : "";
    render(`
      <section class="wrap prose">${summary}
        <h1>About the data</h1>
        <p class="lede muted">Where the numbers come from, what is left out, and what they can and cannot tell you.</p>

        <h2>Source</h2>
        <p>Every sale is a deal record published by the Israel Tax Authority (gov.il), copied for public use by over.org.il. Deals run from 1998 to ${esc(m.deals_through || "the latest date available")}. The archive was retrieved ${esc((m.archive_retrieved || "").slice(0, 10))}, and this site was built ${esc((m.built_at || "").slice(0, 10))}.</p>
        <p>Town names and codes follow the Central Bureau of Statistics list of localities.</p>

        <h2>What is counted</h2>
        <ul>
          <li>Homes only: apartments, cottages and houses. Parking, storage, business premises and land are left out.</li>
          <li>Whole properties only. A share of a flat (a part-ownership sale) is left out, since its price does not describe the whole home.</li>
          <li>Prices and sizes that are clearly wrong are removed, such as nominal transfers under ₪10,000 and implausible areas.</li>
        </ul>

        <h2>How much a figure rests on</h2>
        <p>A town figure is published from 5 clean sales in the year, but it is only called reliable at ${RELIABLE_MIN_SALES} or more sales — the same gate the analyst views use. Below that the figure stays visible, flagged as based on only a few sales, because a handful of unusual sales can move a median a long way. Each town page also shows the middle half of its sales (25th to 75th percentile) so the spread is visible, not just the middle. Places under 5 sales show a figure only for reference. Under 10 sales: marked “few sales”, headlined as the middle half with the count, not ranked. The ${esc(String(m.latest_full_year))} figure is the latest full year. The ${m.ytd_year} figure covers the months so far and can move as more deals are recorded.</p>

        <h2>Hot streets</h2>
        <p>The <a href="#/streets">Hot streets</a> page ranks streets by median ₪/m² over the last 24 months, keeping only streets with at least 8 sales. Each street line is fitted through the centres of its sale parcels — it is not a surveyed street centreline, and it breaks across long gaps with no sales. The dots are the sale parcels themselves. Green is cheaper per m² and red is dearer, within the streets shown; the figures are always in the list and panel too. Sexy Neighbourhoods ranks neighbourhoods the same way over the last 12 months, with at least 5 sales; grey neighbourhoods have too few sales and show no figure.</p>

        <h2>Neighbourhoods</h2>
        <p>Deal records give a parcel number, not a street address. Each parcel is placed inside a neighbourhood outline by its centre point, and neighbourhood figures use the last 12 months of sales. Neighbourhoods with too few sales have no figure.</p>

        <h2>Estimate a home price</h2>
        <p>The estimator uses a price model fitted to ${num(m.hedonic.n_deals)} sales (R² ${m.hedonic.r2}). The model finds associations: a bigger flat, a newer building or a town premium move the price in predictable ways, but it cannot see the street, floor, condition, parking or view. Use it as a starting point and check comparable sales before deciding anything.</p>
        <ul>${(m.hedonic.plain_language || []).map((p) => `<li>${esc(p)}</li>`).join("")}</ul>

        <h2>Rent and yield</h2>
        <p>Rent averages are the monthly rent of rented homes over the last 12 months, from the Tax Authority figures the pipeline holds, with the change on the year before. Gross rental yield on this site is computed as average rent × 12 ÷ median sale price for the same town, from the figures shown next to it. The data pipeline also publishes its own yield index on a different basis; where it appears it is labelled separately, because it does not reconcile with rent × 12 ÷ median, and only the computed gross yield is ever ranked. Neither rent nor yield is adjusted for size, age or location, rented homes are not the same homes that sold, and both come from fewer records in small places.</p>

        <h2>Comparable sales and confidence</h2>
        <p>Comparable sales are whole-unit sales within 15% of the size you enter, in the window you choose (3, 6 or 12 months). If you give rooms, sales within half a room are kept. If you give the build year, sales built within 10 years are kept. Confidence is a count rule: High with 10 or more comparable sales, Medium with 5 to 9, Low with fewer. It says how much the figures rest on, not how accurate the estimate is.</p>

        <h2>Nearby, mapped points</h2>
        <p>Parks, schools, kindergartens and viewpoints are counted from OpenStreetMap points within 1 km and 3 km, straight-line, from the centre of the town or neighbourhood. Mapping is uneven between places, so a low count may mean poor mapping rather than few amenities.</p>

        <h2>By floor</h2>
        <p>Where GovMap deal records are available for a town, the site shows apartments by floor band. The raw median mixes floor with size, age and place, and covers only the latest three years in the data. The within-building figure compares each sale with the other sales in the same building and year, which removes what the building shares. Combined floors, basements and roofs are left out, and so are records without a floor.</p>

        <h2>Socio-economic cluster</h2>
        <p>The Central Bureau of Statistics places each locality and local council in one of ten clusters, from 1 (lowest) to 10 (highest), using an index of socio-economic measures. This site shows the ${esc(String((S.socio && S.socio.year) || 2019))} list from data.gov.il. It covers localities and local councils, not cities, so large cities have no cluster here. The cluster describes the place as a whole, not the homes in it.</p>

        <h2>Limits</h2>
        <ul>
          <li>Median prices move a lot in small places. A single large development can shift a year.</li>
          <li>Declared prices may not match the final price paid.</li>
          <li>This is not an appraisal, a valuation, legal advice or investment advice.</li>
        </ul>

        <h2>Maps</h2>
        <p>The base map is OpenFreeMap's vector map, built from OpenStreetMap data (© OpenStreetMap contributors). It loads from OpenFreeMap when you open the site. Town outlines come from the Central Bureau of Statistics municipality boundaries, and neighbourhood outlines are drawn from parcel positions, as described above.</p>

        <h2>Licence and attribution</h2>
        <ul>
          <li><strong>Sale and rent figures:</strong> Israel Tax Authority deal records, published on gov.il (official source: <a href="https://www.nadlan.gov.il/" target="_blank" rel="noopener noreferrer">nadlan.gov.il</a>) and copied for public use by over.org.il, which places no terms on reuse. No reuse licence for the underlying deal records is published by the Tax Authority; figures here are aggregates computed by this site — credit the Tax Authority and link back if you reuse them, and check with the official source for bulk or commercial reuse of the records themselves.</li>
          <li><strong>Town names, outlines and clusters:</strong> Central Bureau of Statistics, via data.gov.il, used under the data.gov.il licence (commercial use and derivatives allowed; source credited here): <a href="https://data.gov.il/he/terms-of-use" target="_blank" rel="noopener noreferrer">data.gov.il/he/terms-of-use</a></li>
          <li><strong>Base map and nearby places:</strong> OpenFreeMap © OpenMapTiles, data © OpenStreetMap contributors, available under the Open Database License: <a href="https://www.openstreetmap.org/copyright" target="_blank" rel="noopener noreferrer">openstreetmap.org/copyright</a>. Parks, schools, kindergartens and viewpoints are counted from OpenStreetMap points.</li>
        </ul>
        <p>Floor bands come from the GovMap deal layer as served on over.org.il; no reuse terms for that layer are stated here, so check with the official source before reusing it.</p>${isHe() ? "</div>" : ""}
      </section>`);
  }

  function notFound() {
    setActive("");
    setTitle(tr("notFound.title"));
    render(`<section class="wrap"><h1>${tr("notFound.h1")}</h1><p class="muted">${tr("notFound.body")}</p></section>`);
  }

  /* ---------- routing and search ---------- */
  function addHoodOptions() {
    const dl = $("#town-list");
    if (!dl || !S.hoods || dl.dataset.hoodsAdded) return;
    dl.dataset.hoodsAdded = "1";
    dl.insertAdjacentHTML("beforeend", placeIndex().filter((e) => e.kind === "hood").sort((a, b) => a.he.localeCompare(b.he, "he"))
      .map((e) => `<option value="${esc(e.label)}">${esc(e.he)}</option>`).join(""));
  }

  function fillTownOptions() {
    const dl = $("#town-list"); if (!dl) return;
    const f = (t) => (isThin(t) ? ` · ${tr("thin.badge")}` : "");
    dl.innerHTML = S.towns.filter((t) => t.ppm != null).sort((a, b) => plainName(a).localeCompare(plainName(b)))
      .map((t) => `<option value="${esc(plainName(t))}">${esc(t.he)}${f(t)}</option><option value="${esc(t.he)}">${esc(plainName(t))}${f(t)}</option>`).join("");
    delete dl.dataset.hoodsAdded; addHoodOptions();
  }

  function goToTown(value, statusEl) {
    const v = String(value || "").trim().toLowerCase();
    if (!v) return;
    const t = S.towns.find((x) => (x.en || "").toLowerCase() === v || x.he.trim().toLowerCase() === v)
      || S.towns.find((x) => (x.en || "").toLowerCase().startsWith(v) || x.he.trim().startsWith(value.trim()));
    if (t) { location.hash = `#/town/${t.code}`; return; }
    const parts = String(value || "").split(" · ").map((x) => x.trim()).filter(Boolean);
    const hood = ((S.hoods && S.hoods.features) || []).find((f) => {
      if (normSearch(f.properties.hood) !== normSearch(parts[0])) return false;
      if (parts.length < 2) return true;
      const town = S.byCode.get(Number(f.properties.code));
      return town && (normSearch(town.he) === normSearch(parts[1]) || normSearch(town.en) === normSearch(parts[1]));
    });
    if (hood) { location.hash = `#/town/${hood.properties.code}`; return; }
    if (!S.hoods) {
      if (statusEl) statusEl.textContent = tr("search.searchingHoods");
      ensureLazy(["hoods"]).then(() => goToTown(value, statusEl))
        .catch(() => { if (statusEl) statusEl.textContent = tr("search.hoodFail"); });
      return;
    }
    if (statusEl) statusEl.textContent = tr("search.noMatch");
  }

  let routeSeq = 0;
  // Routes that need lazy files show an honest loading state (never
  // empty figures dressed as real), then render once the files land.
  // A newer navigation cancels the pending render; failure offers a
  // retry that refetches (failed loads are evicted, not cached).
  function gatedRoute(seq, names, title, renderFn) {
    if (names.every(lazyReady)) return renderFn();
    const hash = location.hash;
    setTitle(title);
    render(`<section class="wrap" aria-busy="true"><h1>${esc(title)}</h1><p class="muted" role="status">${tr("gate.loading")}</p></section>`);
    ensureLazy(names).then(() => {
      if (seq === routeSeq && location.hash === hash) renderFn();
    }, () => {
      if (seq !== routeSeq || location.hash !== hash) return;
      render(`<section class="wrap"><h1>${esc(title)}</h1><div class="note" role="alert"><p>${tr("gate.failed")}</p><p><button class="btn" type="button" id="lazy-retry">${tr("common.tryAgain")}</button></p></div></section>`);
      $("#lazy-retry").addEventListener("click", () => route());
    });
  }

  function route() {
    const seq = ++routeSeq;
    const raw = location.hash.replace(/^#/, "") || "/";
    const [path, qs] = raw.split("?");
    const params = new URLSearchParams(qs || "");
    const parts = path.split("/").filter(Boolean);
    const head = parts[0] || "";
    S.routeHead = head;
    if (head === "town" && parts[1]) {
      const t = S.byCode.get(parts[1]);
      return gatedRoute(seq, ["series", "hoods", "amenities", "hoodExtra"], t ? plainNameIso(t) : tr("gate.town"), () => townPage(parts[1]));
    }
    if (head === "streets") return gatedRoute(seq, ["hoods"], tr("streets.title"), () => streetsPage(params));
    if (head === "rankings") return rankingsPage(params);
    if (head === "compare") return gatedRoute(seq, ["series"], tr("cmp.title"), () => comparePage(params));
    if (head === "estimate") return gatedRoute(seq, ["valuation"], tr("est.title"), () => estimatePage(params));
    if (head === "analyst") return gatedRoute(seq, ["series"], tr("nav.analyst"), () => analystPage(params));
    if (head === "parcel") return parcelPage(params);
    if (head === "saved") return savedPage(params);
    if (head === "about") return aboutPage();
    if (head === "") return homePage(params);
    return notFound();
  }

  async function init() {
    try {
      await load();
    } catch (err) {
      // Keep the static shell summary (national figure, source, date) on
      // screen and put the failure above it, instead of blanking it.
      const main = $("#main");
      const alertBox = document.createElement("section");
      alertBox.className = "wrap";
      alertBox.setAttribute("role", "alert");
      alertBox.innerHTML = `<div class="note"><h1>${tr("init.failedH")}</h1><p>${tr("init.failedBody")}</p><p class="muted">${esc(err.message)}</p><p><button class="btn" type="button" id="load-retry">${tr("common.tryAgain")}</button></p></div>`;
      main.prepend(alertBox);
      const retry = $("#load-retry");
      if (retry) retry.addEventListener("click", () => location.reload());
      return;
    }
    fillTownOptions();
    $("#find-form").addEventListener("submit", (e) => { e.preventDefault(); goToTown($("#find-input").value, $("#find-status")); });
    $("#find-input").addEventListener("focus", () => { ensureLazy(["hoods"]).catch(() => {}); }, { once: true });
    const trustEl = $("#trust");
    if (trustEl) {
      trustEl.innerHTML = trustStripHTML(); trustEl.hidden = false;
      const shapesRetry = $("#shapes-retry");
      if (shapesRetry) shapesRetry.addEventListener("click", () => location.reload());
    }
    window.addEventListener("hashchange", route);
    route();
  }

  /* ---------- language switching ---------- */
  function storedLang() {
    try { return localStorage.getItem("nadlan-lang"); } catch (_) { return null; }
  }
  function initialLang() {
    const q = new URLSearchParams(location.search).get("lang")
      || new URLSearchParams((location.hash.split("?")[1] || "")).get("lang");
    if (q === "he" || q === "en") return q;
    const stored = storedLang();
    return stored === "he" || stored === "en" ? stored : "en";
  }
  function applyShellLang() {
    document.documentElement.lang = LANG;
    document.documentElement.dir = isHe() ? "rtl" : "ltr";
    document.querySelectorAll("[data-i18n]").forEach((el) => { el.textContent = tr(el.dataset.i18n); });
    document.querySelectorAll("[data-i18n-aria]").forEach((el) => { el.setAttribute("aria-label", tr(el.dataset.i18nAria)); });
    document.querySelectorAll("[data-i18n-ph]").forEach((el) => { el.setAttribute("placeholder", tr(el.dataset.i18nPh)); });
    const toggle = document.getElementById("lang-toggle");
    if (toggle) {
      toggle.textContent = tr("nav.langToggle");
      toggle.setAttribute("aria-label", tr("nav.langToggleLabel"));
      toggle.setAttribute("lang", isHe() ? "en" : "he");
    }
    const banner = document.getElementById("lang-banner");
    if (banner) {
      let dismissed = false;
      try { dismissed = localStorage.getItem("nadlan-lang-banner") === "dismissed"; } catch (_) {}
      const hebrewBrowser = /^he\b/i.test(navigator.language || "");
      banner.hidden = !(hebrewBrowser && !isHe() && !dismissed && !storedLang());
      const txt = document.getElementById("lang-banner-text");
      if (txt) txt.textContent = STR.he["banner.text"]; // banner speaks Hebrew even in English UI
      const sw = document.getElementById("lang-banner-switch");
      if (sw) sw.textContent = STR.he["banner.switch"];
      const dis = document.getElementById("lang-banner-dismiss");
      if (dis) dis.setAttribute("aria-label", tr("banner.dismiss"));
    }
    const trustEl = document.getElementById("trust");
    if (trustEl && S.meta && !trustEl.hidden) {
      trustEl.innerHTML = trustStripHTML();
      const shapesRetry = document.getElementById("shapes-retry");
      if (shapesRetry) shapesRetry.addEventListener("click", () => location.reload());
    }
  }
  function setLang(next, rerender = true) {
    LANG = next === "he" ? "he" : "en";
    try { localStorage.setItem("nadlan-lang", LANG); } catch (_) {}
    const url = new URL(location.href);
    if (LANG === "he") url.searchParams.set("lang", "he"); else url.searchParams.delete("lang");
    history.replaceState(null, "", url.pathname + url.search + url.hash);
    applyShellLang();
    if (S.meta) fillTownOptions();
    if (rerender && S.meta) route();
  }
  function wireLang() {
    LANG = initialLang();
    applyShellLang();
    const toggle = document.getElementById("lang-toggle");
    if (toggle) toggle.addEventListener("click", () => setLang(isHe() ? "en" : "he"));
    const sw = document.getElementById("lang-banner-switch");
    if (sw) sw.addEventListener("click", () => setLang("he"));
    const dis = document.getElementById("lang-banner-dismiss");
    if (dis) dis.addEventListener("click", () => {
      try { localStorage.setItem("nadlan-lang-banner", "dismissed"); } catch (_) {}
      const banner = document.getElementById("lang-banner");
      if (banner) banner.hidden = true;
    });
  }

  wireLang();
  wireMenu();
  new MutationObserver((records) => {
    if (records.some((r) => [...r.addedNodes].some((n) => n.nodeType === 1 && (n.classList.contains("table-wrap") || n.querySelector(".table-wrap"))))) labelScrollableTables(document);
  }).observe(document.body, { childList: true, subtree: true });
  init();
})();
