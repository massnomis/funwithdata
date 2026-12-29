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
  const ils = (n) => (n == null ? "—" : "₪" + Math.round(n).toLocaleString("en-US"));
  const num = (n) => (n == null ? "—" : Math.round(n).toLocaleString("en-US"));
  const pct = (p) => (p == null ? "—" : `${p > 0 ? "+" : ""}${p.toLocaleString("en-US", { maximumFractionDigits: 1 })}%`);
  const pctClass = (p) => (p == null ? "" : p > 0 ? "up" : p < 0 ? "down" : "");
  const isCurrent = (t) => t.reliable && t.ppm_year === S.meta.latest_full_year;
  // "Reliable" is a sample-size claim, not just "a figure exists": a
  // median from 5-29 sales can be moved a lot by a few unusual sales,
  // so those figures stay visible but are worded with care. 30+ is the
  // same gate the analyst views already use.
  const RELIABLE_MIN_SALES = 30;
  const sampleWording = (n) => (n >= RELIABLE_MIN_SALES
    ? `reliable figure (${num(n)} clean sales)`
    : `based on only ${num(n)} sales — treat with care, a few unusual sales can move this median a lot`);

  // Shared trust language: Source / Data as of / Coverage / Caveat. Plain text, never colour alone.
  const TRUST_SOURCE = "Israel Tax Authority deal records (gov.il), via over.org.il";
  const TRUST_CAVEAT = "declared closed sale prices, not asking prices; a median is not an appraisal";
  function freshnessText() {
    const m = S.meta || {};
    const built = m.built_at ? new Date(m.built_at) : null;
    const valid = built && Number.isFinite(built.getTime());
    const days = valid ? Math.max(0, Math.floor((Date.now() - built.getTime()) / 86400000)) : null;
    const parts = [`Deals recorded through ${m.deals_through || "unknown"}`];
    if (valid) parts.push(`site rebuilt ${m.built_at.slice(0, 10)} (${days} day${days === 1 ? "" : "s"} ago)`);
    return parts.join(" · ");
  }
  function trustStripHTML() {
    const m = S.meta || {};
    const rel = num(m.towns_reliable_full_year), tot = num(m.towns_with_prices);
    return `<p class="trust-line"><strong>Source:</strong> ${TRUST_SOURCE} <span aria-hidden="true">·</span> <strong>Data as of:</strong> ${esc(m.deals_through)} (latest full year ${esc(String(m.latest_full_year))}) <span aria-hidden="true">·</span> <strong>Coverage:</strong> ${rel} of ${tot} towns have a figure (5+ clean sales; called reliable only at ${RELIABLE_MIN_SALES}+ sales); neighbourhoods only where ${HOOD_MIN_SALES}+ sales <span aria-hidden="true">·</span> <strong>Caveat:</strong> ${TRUST_CAVEAT}. <a href="https://www.nadlan.gov.il/" target="_blank" rel="noopener noreferrer">Official source: nadlan.gov.il</a></p>
      <p class="fresh-chip"><span class="chip-dot" aria-hidden="true"></span>${esc(freshnessText())} <span class="honesty-badge">Closed deals only — asking prices are not closing prices</span></p>
      <p class="he-under" lang="he" dir="rtl" style="margin:0">מקור: רשות המסים — עסקאות שנסגרו · מחירים מוצהרים, לא מחירי ביקוש · לא הערכת שווי</p>
      ${S.shapesUnavailable ? `<p class="muted" role="status">Town and neighbourhood outlines are unavailable right now, so maps show no shaded areas. The figures below are unaffected. <button type="button" id="shapes-retry">Try again</button></p>` : ""}`;
  }
  const nameEn = (t) => (t.en ? esc(t.en) : `<bdi lang="he" dir="rtl">${esc(t.he)}</bdi>`);
  const nameBoth = (t) => (t.en ? `${esc(t.en)} <span class="muted"><bdi lang="he" dir="rtl">${esc(t.he)}</bdi></span>` : `<bdi lang="he" dir="rtl">${esc(t.he)}</bdi>`);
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
  const plainNameIso = (t) => t.en || `\u2067${t.he}\u2069`;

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
        <p class="muted">${nameEn(t)} · last 12 months · records to ${esc(S.meta.deals_through)}</p>`;
    if (!hoodReliable(p)) {
      return `${head}
        <p class="note">Too few sales (${num(p.deals)}) for a figure — at least ${HOOD_MIN_SALES} are needed, so none is shown.</p>${extra}`;
    }
    const yrH = S.meta.latest_full_year;
    const vs = t.ppm && isCurrent(t) && !t.large_homes ? (p.ppm / t.ppm - 1) * 100 : null;
    const natH = natRow(yrH), prevNatH = natRow(yrH - 1);
    const vsNat = natH && natH.median_ppm ? (p.ppm / natH.median_ppm - 1) * 100 : null;
    const townChg = isCurrent(t) && t.chg_1y != null ? t.chg_1y : null;
    const isrChg = natH && prevNatH && natH.reliable && prevNatH.reliable && prevNatH.median_ppm ? (natH.median_ppm / prevNatH.median_ppm - 1) * 100 : null;
    const chgCell = (v) => (v == null ? `<span class="muted">not shown: too few sales</span>` : `<span class="${pctClass(v)}">${pct(v)}</span>`);
    return `${head}
        <p class="place-answer"><strong>Median ${ils(p.ppm)}/m²</strong> · ${num(p.deals)} sales · last 12 months</p>
        <p class="he-under" lang="he" dir="rtl">חציון מחיר למ״ר בשכונה · 12 החודשים האחרונים</p>
        <div class="table-wrap"><table><thead><tr><th scope="col">Benchmark</th><th scope="col" class="num">Median ₪/m²</th><th scope="col" class="num">1-year change</th><th scope="col" class="num">This place vs it</th></tr></thead><tbody>
          <tr><td>This place (last 12 months) · ${num(p.deals)} sales</td><td class="num">${ils(p.ppm)}</td><td class="num">${chgCell(p.chg)}</td><td class="num">—</td></tr>
          <tr><td>City · ${nameEn(t)} (whole town, ${esc(String(t.ppm_year))})</td><td class="num">${ils(t.ppm)}</td><td class="num">${chgCell(townChg)}</td><td class="num ${pctClass(vs)}">${pct(vs)}</td></tr>
          <tr><td>Israel (latest full year ${yrH})</td><td class="num">${ils(natH ? natH.median_ppm : null)}</td><td class="num">${chgCell(isrChg)}</td><td class="num ${pctClass(vsNat)}">${pct(vsNat)}</td></tr>
        </tbody></table></div>${extra}`;
  }

  function setTitle(text) { document.title = text ? `${text} · Nadlan` : "Nadlan · What homes in Israel sold for"; }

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
     amenities / hood_extra: town Nearby blocks only. */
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
      if (el) el.innerHTML = `<p class="note" role="status" style="margin:12px">The map could not start on this device, so no shaded areas are drawn. The figures and lists on this page still work.</p>`;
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
    ppm: { label: "Median price per m²", fmt: ils, seq: true, direction: "Green = cheaper ₪/m² · Red = dearer ₪/m²" },
    chg1: { label: "Change, one year", fmt: pct, lim: 20, direction: "Green = falling prices · Red = rising prices" },
    chg5: { label: "Change, five years", fmt: pct, lim: 100, direction: "Green = falling prices · Red = rising prices" },
    vsnat: { label: "Against the national median", fmt: pct, lim: 60, direction: "Green = below the national median · Red = above it" },
    // Sales run the other way: few sales red, many sales green (more sales = greener).
    sales: { label: "How many sales", fmt: num, seq: true, log: true, invert: true, direction: "Red = fewer sales · Green = more sales (more sales = greener, more reliable)" },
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
    return `
      <div class="exp" id="exp">
        <div class="exp-map" id="country-map" role="region" aria-label="Interactive map of towns"></div>
        <aside class="exp-card exp-controls" aria-label="Map options">
          <div class="exp-row"><strong>Map options</strong><span class="muted" id="exp-count"></span></div>
          <p class="exp-head2" id="exp-layers-h">Map layers</p>
          <div class="exp-chips" role="group" aria-labelledby="exp-layers-h">
            ${Object.entries(METRICS).map(([k, m]) => `<button class="chip" type="button" aria-pressed="false" data-layer="${k}"${dis}>${esc(m.label)}</button>`).join("")}
          </div>
          <p class="exp-head2">Filters</p>
          <label class="exp-label">Year <span id="exp-year-label"></span>
            <input type="range" id="exp-year"${dis} min="2000" max="${S.meta.latest_full_year}" step="1">
          </label>
          <div class="exp-grid2">
            <label class="exp-label">Minimum sales
              <select id="exp-min"${dis}>${MIN_CHOICES.map((n) => `<option value="${n}">${n}+</option>`).join("")}</select>
            </label>
            <label class="exp-check"><input type="checkbox" id="exp-rel"${dis}> Towns with a figure only (5+ sales)</label>
          </div>
          <details class="exp-districts"><summary>Districts</summary>
            <div class="exp-chips" id="exp-districts">
              ${uniq.map(([d, en]) => `<button class="chip" type="button" aria-pressed="false" data-d="${esc(d)}"${dis}>${esc(en)}</button>`).join("")}
            </div>
          </details>
          <p class="exp-head2">Find &amp; tools</p>
          <label class="exp-label">Find a town
            <input id="exp-search"${dis} list="town-list" dir="auto" placeholder="Type a name" autocomplete="off">
          </label>
          <div class="exp-row exp-tools">
            <button class="btn ghost" id="exp-reset" type="button"${dis}>Reset</button>
            <button class="btn ghost" id="exp-csv" type="button"${dis}>Export CSV</button>
            <button class="btn ghost" id="exp-full" type="button"${dis}>Full screen</button>
          </div>
        </aside>
        <div class="exp-card exp-legend-card"><div id="exp-legend">${pending ? `<p class="muted" role="status">Loading map figures…</p>` : ""}</div></div>
        <aside class="exp-card exp-panel" id="exp-panel" aria-live="polite">${pending ? `<p class="muted" role="status">Loading map figures… The national answer above is ready; town shading follows.</p>` : ""}</aside>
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
        const pass = r && r[1] != null && r[3] >= ex.minSales && (!ex.reliableOnly || r[4]) && (!ex.districts.size || ex.districts.has(t.district))
          && v != null;
        const c = v == null ? NO_DATA : (r[4] ? colourOf(v, scaleFor(ex.layer, year)) : NO_DATA);
        return { t, v, show: !!pass, c };
      });
    };

    const featureData = () => {
      const rows = rowsNow();
      const byCode = new Map(rows.map((x) => [x.t.code, x]));
      const polys = { type: "FeatureCollection", features: [] };
      const dots = { type: "FeatureCollection", features: [] };
      const labels = { type: "FeatureCollection", features: [] };
      rows.forEach((x) => {
        const common = { code: String(x.t.code), show: x.show, c: x.c, en: x.t.en || "", he: x.t.he };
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
      map.addLayer({ id: "town-pt", type: "circle", source: "towns-pt", paint: { "circle-radius": ["interpolate", ["linear"], ["zoom"], 6, 3, 9, 6], "circle-color": ["get", "c"], "circle-stroke-width": 0.8, "circle-stroke-color": "#1b1d1a", "circle-opacity": ["case", ["get", "show"], SOLID_OPACITY, 0] } });
      map.addLayer({ id: "hood-fill", type: "fill", source: "hoods", paint: { "fill-color": ["get", "c"], "fill-opacity": SOLID_OPACITY } });
      map.addLayer({ id: "hood-line", type: "line", source: "hoods", paint: { "line-color": "#1b1d1a", "line-width": 0.6 } });
      map.addLayer({ id: "sel-line", type: "line", source: "sel", paint: { "line-color": "#ece8df", "line-width": 2.8 } });
      map.addLayer({ id: "town-label", type: "symbol", source: "labels", minzoom: 8.5,
        layout: { "text-field": ["case", ["==", ["get", "en"], ""], ["get", "he"], ["get", "en"]], "text-size": 12, "text-font": ["Noto Sans Regular"], "text-allow-overlap": false },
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
          const val = v == null ? "no figure" : METRICS[ex.layer].fmt(v);
          pop.setLngLat(e.lngLat).setHTML(`<strong>${nameEn(t)}</strong><br><span class="he" lang="he" dir="rtl">${esc(t.he)}</span><br>${esc(METRICS[ex.layer].label)}: ${esc(val)}<br><span class="muted">${num(r ? r[3] : 0)} sales${r && r[4] ? "" : " · few sales"}</span>`).addTo(map);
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
      $m("#exp-count").textContent = `${d.shown} towns`;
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
        `<p style="margin-top:12px"><button class="btn ghost" id="exp-back" type="button">← Back to ${nameEn(t)}</button></p>`);
      $m("#exp-back").addEventListener("click", renderPanel);
    };

    const renderLegend = () => {
      const m = METRICS[ex.layer];
      const sc = scaleFor(ex.layer, ex.year);
      const stops = sc.kind === "div" ? [DIV_NEG, DIV_MID, DIV_POS].map((c) => "#" + c.map((x) => x.toString(16).padStart(2, "0")).join("")) : (sc.invert ? [...RAMP].reverse() : RAMP);
      const edge = sc.kind === "div"
        ? [`−${sc.lim}%`, "0", `+${sc.lim}%`]
        : [m.fmt(sc.lo), m.fmt(sc.hi)];
      $m("#exp-legend").innerHTML = `<div class="exp-legend-title">${esc(m.label)}, ${ex.year}</div>
        <div class="exp-ramp" style="background:linear-gradient(90deg,${stops.join(",")})"></div>
        <div class="exp-ramp-labels"><span>${esc(edge[0])}</span><span>${esc(edge[edge.length - 1])}</span></div>
        <div style="font-size:.8rem">${esc(m.direction)}</div>
        <div class="muted" style="font-size:.8rem"><span class="grey-swatch" aria-hidden="true"></span> Grey = no figure / too few sales to rank. Values are in the panel and list, not colour alone.</div>`;
    };

    const renderPanel = () => {
      const panel = $m("#exp-panel");
      const m = METRICS[ex.layer];
      const basket = ex.basket.map((c) => S.byCode.get(String(c))).filter(Boolean);
      const basketHTML = `<div class="exp-basket"><strong>Compare</strong> ${basket.length ? basket.map((t) => `<span class="exp-tag">${nameEn(t)}</span>`).join(" ") : `<span class="muted">pick up to four towns</span>`}
        ${basket.length >= 2 ? `<p style="margin:8px 0 0"><a class="btn" href="#/compare?c=${basket.map((t) => t.code).join(",")}">Compare ${basket.length} →</a></p>` : ""}</div>`;
      if (!ex.sel) {
        const list = rowsNow().filter((x) => x.show).sort((a, b) => (m.lim ? Math.abs(b.v) - Math.abs(a.v) : b.v - a.v)).slice(0, 10);
        panel.innerHTML = `<h3>Top in this view</h3><p class="muted">${esc(m.label)}, ${ex.year}. Click a town on the map for its figures.</p>
          <ol class="top-list">${list.map((x, i) => `<li><button class="exp-pick" type="button" data-code="${x.t.code}"><span class="rank">${i + 1}</span>${nameBoth(x.t)}</button><span class="num ${m.lim ? pctClass(x.v) : ""}">${esc(m.fmt(x.v))}</span></li>`).join("") || `<li><span class="muted">No towns match these filters.</span></li>`}</ol>
          ${basketHTML}`;
      } else {
        const t = S.byCode.get(String(ex.sel));
        const v = valueOf(t.code, ex.year, ex.layer);
        const r = S.idx[t.code] && S.idx[t.code][ex.year];
        const rows = (S.series[t.code] || []).filter((x) => x[1] != null && x[0] >= 2005).map((x) => [x[0], x[1]]);
        const inBasket = ex.basket.includes(t.code);
        panel.innerHTML = `<div class="exp-head"><div><h3>${nameBoth(t)}</h3><p class="muted">${esc(t.district_en || t.district || "")}</p></div>
            <button class="chip" id="exp-close" type="button" aria-label="Close town">×</button></div>
          <div class="exp-big num">${v == null ? "—" : esc(m.fmt(v))}</div>
          <div class="muted">${esc(m.label)}, ${ex.year}${r && !r[4] ? " · few sales, not ranked" : ""}</div>
          <div class="exp-actions">
            <a class="btn" href="#/town/${t.code}">Town page →</a>
            <button class="btn ghost" id="exp-basket" type="button">${inBasket ? "Remove from compare" : "Add to compare"}</button>
          </div>
          <dl class="kv"><dt>Median ₪/m²</dt><dd class="num">${ils(r ? r[1] : null)}</dd><dt>Median price</dt><dd class="num">${ils(r ? r[2] : null)}</dd><dt>Clean sales</dt><dd class="num">${num(r ? r[3] : null)}</dd><dt>Change, 1 year</dt><dd class="num ${pctClass(valueOf(t.code, ex.year, "chg1"))}">${pct(valueOf(t.code, ex.year, "chg1"))}</dd><dt>Change, 5 years</dt><dd class="num ${pctClass(valueOf(t.code, ex.year, "chg5"))}">${pct(valueOf(t.code, ex.year, "chg5"))}</dd><dt>Against Israel</dt><dd class="num ${pctClass(valueOf(t.code, ex.year, "vsnat"))}">${pct(valueOf(t.code, ex.year, "vsnat"))}</dd></dl>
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
      if (!S.hoods) return `<p class="muted" style="margin:10px 0 0" role="status">Neighbourhood shading is loading…</p>`;
      const n = S.hoods.features.filter((f) => f.properties.code === t.code).length;
      return n ? `<p class="muted" style="margin:10px 0 0">${n} neighbourhoods shaded on the map. Click one to see it.</p>` : "";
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
    root.querySelectorAll("[data-d]").forEach((b) => {
      b.setAttribute("aria-pressed", String(ex.districts.has(b.dataset.d)));
      b.addEventListener("click", () => {
        const d = b.dataset.d;
        ex.districts.has(d) ? ex.districts.delete(d) : ex.districts.add(d);
        b.setAttribute("aria-pressed", String(ex.districts.has(d)));
        refresh();
      });
    });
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
      yr.value = ex.year; $m("#exp-min").value = "5"; $m("#exp-rel").checked = true;
      root.querySelectorAll("[data-d]").forEach((b) => b.setAttribute("aria-pressed", "false"));
      map.flyTo({ center: [35.0, 31.75], zoom: window.innerWidth > 880 ? 7.7 : 6.9, duration: MOTION_MS ?? 600 });
      select(null);
      setLayer("ppm");
      yrLabel();
    });
    $m("#exp-csv").addEventListener("click", () => {
      const rows = rowsNow().filter((x) => x.show);
      const head = ["code", "english", "hebrew", "district", "year", "median_ppm", "median_price", "clean_sales", "reliable", "change_1y_pct", "change_5y_pct", "vs_national_pct"];
      const body = rows.map((x) => {
        const r = S.idx[x.t.code][ex.year];
        return [x.t.code, x.t.en || "", x.t.he, x.t.district_en || x.t.district || "", ex.year, r[1], r[2], r[3], r[4],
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
    if (!all.length) return `<p class="muted">Not enough sales to draw this line.</p>`;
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
      pts.forEach((p) => parts.push(`<circle cx="${X(p[0]).toFixed(1)}" cy="${Y(p[1]).toFixed(1)}" r="${s.dots ? 3.2 : 4.5}" fill="transparent"><title>${esc(s.name)} ${p[0]}: ${ils(p[1])}/m²</title></circle>`));
    });
    parts.push(`<line class="axis" x1="${l}" x2="${W - r}" y1="${H - b}" y2="${H - b}"/>`);
    return `<svg class="chart" viewBox="0 0 ${W} ${H}" role="img" aria-label="Line chart of price per square metre over time">${parts.join("")}</svg>`;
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
      if (!el.getAttribute("aria-label")) el.setAttribute("aria-label", "Scrollable table");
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
    return { layer, year, minSales: min, reliableOnly: params.get("rel") !== "0", districts, sel, basket: (params.get("basket") || "").split(",").map(Number).filter((c) => S.byCode.has(String(c))).slice(0, 4) };
  }

  function homePage(params = new URLSearchParams()) {
    setTitle("");
    setActive("home");
    S.ex = parseExplorer(params);
    const L = latestNat(), P = natRow(S.meta.latest_full_year - 1);
    const chg = L && P ? (L.median_ppm / P.median_ppm - 1) * 100 : null;
    const hist = S.national.filter((r) => r.median_ppm != null).map((r) => [r.year, r.median_ppm, r.p25_ppm, r.p75_ppm]);
    const cur = S.towns.filter(isCurrent);
    const top = cur.filter((t) => !t.large_homes).sort((a, b) => b.ppm - a.ppm).slice(0, 8);
    const risers = cur.filter((t) => t.chg_5y != null && t.chg_5y_comparable).sort((a, b) => b.chg_5y - a.chg_5y).slice(0, 8);
    render(`
      <section class="wrap hero" aria-labelledby="h1">
        <h1 id="h1">What homes in Israel sold for</h1>
        <p class="he-under" lang="he" dir="rtl">מה נמכר בישראל — מחירי עסקאות סגורות</p>
        <p class="lede">Median price per square metre for every town and neighbourhood with enough sales, built from the Tax Authority's public deal records. Pick a layer, a year and filters, then click any town.</p>
        <p class="hero-answer"><strong>${ils(L.median_ppm)}/m²</strong> national median, ${S.meta.latest_full_year} · ${num(S.meta.towns_reliable_full_year)} towns with a figure (5+ sales, reliable at ${RELIABLE_MIN_SALES}+) · records to ${esc(S.meta.deals_through)}</p>
        <p class="honesty-badge">Closed deals only: asking prices are not closing prices.</p>
        <form class="search-big" id="hero-form" role="search">
          <label class="sr" for="hero-input">Search a town</label>
          <input id="hero-input" type="search" enterkeyhint="search" list="town-list" dir="auto" placeholder="Search a town, e.g. Haifa or חיפה" autocomplete="off" aria-describedby="hero-status">
          <button class="btn" type="submit">Go</button>
          <p class="muted" id="hero-status" role="status" style="flex-basis:100%;margin:0"></p>
        </form>
        <a class="hot-card" href="#/streets">
          <span class="hot-card-text"><strong>Hot streets &amp; Sexy Neighbourhoods</strong>
          <span>The dearest streets in Tel Aviv — or the top 50 nationwide — drawn on the map, green for cheaper, red for dearer, with the sales behind each figure.</span></span>
          <span class="hot-card-ramp" aria-hidden="true"></span>
          <span class="btn">See top streets →</span>
        </a>
      </section>
      <section class="wrap block" style="max-width:1320px" aria-labelledby="map-h">
        <h2 id="map-h" class="sr">Town and neighbourhood map</h2>
        ${explorerHTML(!lazyReady("series"))}
        <p class="muted" style="font-size:.85rem;margin:8px 0 0">Map: OpenFreeMap, © OpenMapTiles, © OpenStreetMap contributors. Town outlines: Central Bureau of Statistics municipalities.</p>
      </section>
      <section class="wrap">
        <div class="stats">
          <div class="stat"><div class="label">Median price per m², ${S.meta.latest_full_year}</div><div class="value num">${ils(L.median_ppm)}</div><div class="sub ${pctClass(chg)}">${pct(chg)} on ${S.meta.latest_full_year - 1} · all of Israel</div></div>
          <div class="stat"><div class="label">Median sale price, ${S.meta.latest_full_year}</div><div class="value num">${ils(L.median_price)}</div><div class="sub">median typical size ${num(L.median_area)} m²</div></div>
          <div class="stat"><div class="label">Clean sales, ${S.meta.latest_full_year}</div><div class="value num">${num(L.clean_sales)}</div><div class="sub">after removing partial shares and non-homes</div></div>
          <div class="stat"><div class="label">Towns with a figure</div><div class="value num">${num(S.meta.towns_reliable_full_year)}</div><div class="sub">5+ clean sales in ${S.meta.latest_full_year}; ${num(cur.filter((t) => t.clean_sales >= RELIABLE_MIN_SALES).length)} of them reliable (${RELIABLE_MIN_SALES}+ sales)</div></div>
        </div>
      </section>
      <section class="wrap block grid2">
        <div class="card">
          <h2>National price per m²</h2>
          <p class="muted">Median with the middle half of sales shaded, ${hist[0][0]} to ${S.meta.latest_full_year}.</p>
          ${lineChart({ series: [{ name: "Median", color: "#5fb3ad", pts: hist.map((h) => [h[0], h[1]]), dots: true }], band: hist.map((h) => [h[0], h[2], h[3]]), x0: hist[0][0], x1: S.meta.latest_full_year })}
        </div>
        <div class="card">
          <h2>Highest price per m²</h2>
          <p class="muted">Towns with a ${S.meta.latest_full_year} figure (5+ sales; small samples are flagged on each town page) and typical homes (median size up to 250 m²). Towns where the typical sale is a large or plot-like home are labelled in the rankings instead of ranked here.</p>
          <ol class="top-list">${top.map((t, i) => `<li><span><span class="rank">${i + 1}</span><a href="#/town/${t.code}">${nameBoth(t)}</a></span><span class="num">${ils(t.ppm)}</span></li>`).join("")}</ol>
          <p style="margin-top:14px"><a href="#/rankings?sort=ppm_desc">All town rankings →</a></p>
        </div>
      </section>
      <section class="wrap block card" style="margin-bottom:0">
        <h2>Biggest rises over five years</h2>
        <p class="muted">Median ₪/m² in ${S.meta.latest_full_year} compared with ${S.meta.latest_full_year - 5}. Only towns with at least 20 sales in both years and a similar typical home size in both years are ranked, so a change in what sold is not shown as a price rise.</p>
        <ol class="top-list" style="display:grid;grid-template-columns:repeat(auto-fit,minmax(260px,1fr));gap:0 28px">${risers.map((t, i) => `<li style="flex-wrap:wrap"><span><span class="rank">${i + 1}</span><a href="#/town/${t.code}">${nameBoth(t)}</a></span><span class="num up">${pct(t.chg_5y)}</span><span class="muted" style="font-size:.82rem">${num(t.base_clean_sales)} sales at ${num(t.base_area)} m² → ${num(t.clean_sales)} at ${num(t.area)} m²</span></li>`).join("")}</ol>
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
        panel.innerHTML = `<p role="alert">Map figures did not load. The national answer above still stands.</p><p><button class="btn" type="button" id="exp-retry">Try again</button></p>`;
        $("#exp-retry").addEventListener("click", () => route());
      });
    }
  }

  function quartersBlock(code) {
    const q = S.quarters && S.quarters.towns[String(code)];
    if (!q || q.length < 3) return "";
    const labels = S.quarters.quarters;
    const chart = lineChart({
      series: [{ name: "Median", color: "#5fb3ad", pts: q.map(([i, , ppm]) => [i, ppm]), dots: true }],
      x0: 0, x1: labels.length - 1, xLabels: labels, width: 760, height: 260,
    });
    const rows = q.map(([i, n, ppm]) => `<tr><td>${esc(labels[i])}${i === labels.length - 1 ? ` <span class="muted">(to ${esc(S.quarters.deals_through)})</span>` : ""}</td><td class="num">${num(n)}</td><td class="num">${ils(ppm)}</td></tr>`).join("");
    return `<section class="wrap block">
        <div class="row-head"><h2>Last ${labels.length} quarters</h2><span class="muted">Median ₪/m² per quarter, whole-unit sales. Quarters with fewer than ${S.quarters.min_sales} sales are left out, so the line joins what remains.</span></div>
        <div class="card">${chart}</div>
        <details style="margin-top:12px"><summary>Quarter by quarter</summary>
          <div class="table-wrap" style="margin-top:10px"><table><thead><tr><th scope="col">Quarter</th><th scope="col" class="num">Sales</th><th scope="col" class="num">Median ₪/m²</th></tr></thead><tbody>${rows}</tbody></table></div>
        </details>
        <p class="muted" style="margin-top:12px">The newest quarter is partial. Plain medians, not adjusted for size, age or location. <a href="#/about">Method</a></p>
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
        <div class="row-head"><h2>Rent and yield</h2><span class="muted">Last 12 months, from the Tax Authority figures. Averages of rented homes.</span></div>
        <div class="stats">
          <div class="stat"><div class="label">Average rent a month</div><div class="value num">${ils(r.rent)}</div><div class="sub">all apartment sizes</div></div>
          <div class="stat"><div class="label">Rent, change on the year before</div><div class="value ${pctClass(r.rent_chg)}">${pct(r.rent_chg)}</div><div class="sub">average monthly rent</div></div>
          <div class="stat"><div class="label">Gross rental yield</div><div class="value num">${yieldTxt}</div><div class="sub">rent ${ils(r.rent)}/mo × 12 ÷ median price ${t ? ils(t.price) : "—"}${t ? ` (${t.ppm_year}, n=${num(t.clean_sales)} sales)` : ""}, before costs</div></div>
          ${r.yield != null ? `<div class="stat"><div class="label">Pipeline yield index</div><div class="value num">${r.yield.toFixed(2)}%</div><div class="sub">published by the data pipeline on a different basis — it does not reconcile with rent × 12 ÷ median above, so the two are shown separately and only the gross yield is ranked</div></div>` : ""}
        </div>
        ${sizes.length ? `<div class="table-wrap" style="margin-top:12px"><table><thead><tr><th scope="col">Apartment</th><th scope="col" class="num">Average rent a month</th></tr></thead><tbody>${sizes.map((k) => `<tr><td>${k} rooms</td><td class="num">${ils(r.rooms[k])}</td></tr>`).join("")}</tbody></table></div>` : ""}
        <p class="muted" style="margin-top:12px">Not adjusted for size, age or location; rented homes are not the same homes that sold, and the rent sample size is not published in the bundled file. <a href="#/about">Method</a></p>
      </section>`;
  }

  function floorBlock(code) {
    const f = S.floors && S.floors.towns[String(code)];
    if (!f) return "";
    const fmtPrem = (v) => (v == null ? "—" : `${v > 0 ? "+" : ""}${v.toLocaleString("en-US", { maximumFractionDigits: 1 })}%`);
    const rows = f.bands.map((b) => `<tr><td>${esc(b.band)}</td><td class="num">${b.n ? num(b.n) : "—"}</td><td class="num">${b.median_ppm == null ? "—" : ils(b.median_ppm)}</td><td class="num ${pctClass(b.premium_pct)}">${fmtPrem(b.premium_pct)}</td><td class="num">${b.buildings == null ? "—" : num(b.buildings)}</td></tr>`).join("");
    return `<section class="wrap block">
        <div class="row-head"><h2>By floor</h2><span class="muted">Apartments with one recorded floor, GovMap deal records (${num(f.rows)} used). Medians cover ${f.raw_years ? f.raw_years[0] + "–" + f.raw_years[1] : "the records"}.</span></div>
        <div class="table-wrap"><table><thead><tr><th scope="col">Floor</th><th scope="col" class="num">Sales</th><th scope="col" class="num">Median ₪/m²</th><th scope="col" class="num">Within the same building</th><th scope="col" class="num">Buildings</th></tr></thead><tbody>${rows}</tbody></table></div>
        <p class="muted" style="margin-top:12px">"Within the same building" compares each sale with the other sales in its building in the same year, so what the building shares is set aside. Blank where there are too few sales. Associations, not causes. <a href="#/about">Method</a></p>
      </section>`;
  }

  function clusterBlock(code) {
    if (!S.socio) return "";
    const c = S.socio.towns[String(code)];
    const cells = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10].map((i) => `<span style="display:inline-block;width:22px;height:10px;margin-right:3px;background:${c != null && i <= c ? "#5fb3ad" : "#23423f"}"></span>`).join("");
    return `<section class="wrap block">
        <div class="row-head"><h2>Socio-economic cluster</h2><span class="muted">CBS, ${S.socio.year} list. 1 is the lowest, 10 the highest.</span></div>
        <div class="card">
          ${c == null
            ? `<p style="margin:0">Not in the CBS ${S.socio.year} list. That list covers localities and local councils, not cities.</p>`
            : `<p style="margin:0"><span class="result num">${c}</span> <span class="muted">of 10</span></p>
               <div aria-hidden="true" style="margin-top:10px">${cells}</div>`}
          <p class="muted" style="margin:12px 0 0">A cluster describes the place, not the homes in it. <a href="#/about">Method</a></p>
        </div>
      </section>`;
  }

  function roomsBlock(code) {
    const r = S.rooms && S.rooms.towns[String(code)];
    if (!r || !r.length) return "";
    const bands = S.rooms.bands;
    return `<section class="wrap block">
        <div class="row-head"><h2>By number of rooms</h2><span class="muted">${S.rooms.year}, whole-unit sales. Bands with fewer than ${S.rooms.min_sales} sales are left out.</span></div>
        <div class="table-wrap"><table><thead><tr><th scope="col">Rooms</th><th scope="col" class="num">Sales</th><th scope="col" class="num">Median price</th><th scope="col" class="num">Median ₪/m²</th><th scope="col" class="num">Median size</th></tr></thead><tbody>
          ${r.map(([b, n, price, ppm, area]) => `<tr><td>${esc(bands[b])}</td><td class="num">${num(n)}</td><td class="num">${ils(price)}</td><td class="num">${ils(ppm)}</td><td class="num">${num(area)} m²</td></tr>`).join("")}
        </tbody></table></div>
        <p class="muted" style="margin-top:12px">Plain medians, not adjusted for size, age or location. For an adjusted figure, use the <a href="#/estimate">estimate</a>. <a href="#/about">Method</a></p>
      </section>`;
  }

  function nearbyBlock(code) {
    const a = S.amenities && S.amenities.towns[String(code)];
    if (!a) return "";
    const cats = Object.keys(S.amenities.categories);
    return `<section class="wrap block">
        <div class="row-head"><h2>Nearby</h2><span class="muted">Mapped points counted from OpenStreetMap, straight-line from the town centre.</span></div>
        <div class="table-wrap"><table><thead><tr><th scope="col">What</th><th scope="col" class="num">Within 1 km</th><th scope="col" class="num">Within 3 km</th></tr></thead><tbody>
          ${cats.map((c) => `<tr><td>${esc(S.amenities.categories[c])}</td><td class="num">${num(a[c][0])}</td><td class="num">${num(a[c][1])}</td></tr>`).join("")}
        </tbody></table></div>
        <p class="muted" style="margin-top:12px">Counts of mapped points, not of quality. Coverage differs between towns, so compare with care. <a href="#/about">Method</a></p>
      </section>`;
  }

  function answerHTML(t, yr, vsNat, chg1) {
    const name = nameEn(t);
    const cutoff = S.meta && S.meta.deals_through ? esc(S.meta.deals_through) : "unknown";
    if (t.ppm == null) {
      return `<p class="place-answer"><strong>${name}: no median price is published for ${yr}.</strong> Fewer than 5 clean sales, so nothing is shown.</p>
        <p class="muted town-trust">Period: ${yr} · ${num(t.clean_sales)} clean sales · records to ${cutoff} · reliability: no figure — fewer than 5 clean sales. Source: ${TRUST_SOURCE}.</p>`;
    }
    const reliability = isCurrent(t)
      ? `${sampleWording(t.clean_sales)} in ${yr}, the latest full year`
      : (t.reliable
        ? `reference only — ${sampleWording(t.clean_sales)} in ${yr}, but not the latest full year, so this town is not ranked on it`
        : `reference only — too few sales in ${yr} to rank this town`);
    const spread = t.p25_ppm != null && t.p75_ppm != null
      ? ` The middle half of sales fell between ${ils(t.p25_ppm)} and ${ils(t.p75_ppm)} per m².`
      : "";
    return `<p class="place-answer"><strong>${name}: homes sold for a median of ${ils(t.ppm)} per m² in ${yr}</strong>${chg1 == null ? "" : ` — ${pct(chg1)} on ${yr - 1}`}${vsNat == null ? "" : `, ${pct(vsNat)} vs the Israel median`} · ${num(t.clean_sales)} clean sales${!isCurrent(t) ? " · too few sales to rank, shown for reference only" : ""}</p>
        <p class="muted town-trust">Based on ${num(t.clean_sales)} clean sales in ${yr} · records to ${cutoff} · reliability: ${reliability}.${spread} Source: ${TRUST_SOURCE}; closed deals only, not asking prices.</p>
        <p class="he-under" lang="he" dir="rtl">חציון מחיר למ״ר · ${esc(String(yr))}</p>`;
  }

  function districtBenchmark(t) {
    const d = t.district_en || t.district;
    if (!d) return null;
    const peers = S.towns.filter((x) => (x.district_en || x.district) === d && isCurrent(x) && x.ppm != null && !x.large_homes);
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
    const cell = (v) => (v == null ? `<span class="muted">not shown: needs 5+ clean sales in both years</span>` : `<span class="${pctClass(v)}">${pct(v)}</span>`);
    const vsCell = (b) => { const v = place != null && b ? (place / b - 1) * 100 : null; return `<td class="num ${pctClass(v)}">${pct(v)}</td>`; };
    return `<section class="wrap block">
        <div class="row-head"><h2>Benchmarks</h2><span class="muted">This place against its district and the country. This place and Israel: ${yr}; district towns: each at its latest full year.</span></div>
        <div class="table-wrap"><table><thead><tr><th scope="col">Where</th><th scope="col" class="num">Median ₪/m²</th><th scope="col" class="num">1-year change</th><th scope="col" class="num">This place vs it</th></tr></thead><tbody>
          <tr><td>This place · ${nameEn(t)}${isCurrent(t) ? ` (${num(t.clean_sales)} clean sales${t.clean_sales < RELIABLE_MIN_SALES ? " — only a few, treat with care" : ""})` : " (too few sales to rank)"}</td><td class="num">${ils(t.ppm)}</td><td class="num">${cell(chg1)}</td><td class="num">—</td></tr>
          ${d ? `<tr><td>District · ${esc(d.name)} (median of ${num(d.n)} towns with a figure (5+ sales each))</td><td class="num">${ils(d.ppm)}</td><td class="num">${cell(d.chg)}</td>${vsCell(d.ppm)}</tr>` : `<tr><td>District</td><td colspan="3" class="muted">Not shown: fewer than 5 towns in this district have a figure.</td></tr>`}
          <tr><td>Israel (${num(nat ? nat.clean_sales : null)} clean sales)</td><td class="num">${ils(nat ? nat.median_ppm : null)}</td><td class="num">${cell(isrChg)}</td>${vsCell(nat ? nat.median_ppm : null)}</tr>
        </tbody></table></div>
        <p class="muted" style="margin-top:12px">The district row is the middle of town medians in that district (each town at its latest full year), not a district-wide deal median. Each town counts once, including small-sample towns (5-29 sales), so treat the district row with the same care; towns with fewer than 5 clean sales are left out. <a href="#/about">Method</a></p>
      </section>`;
  }

  function sizeBandBlock(code) {
    const sb = S.rooms && S.rooms.size_bands;
    if (!sb) return "";
    const r = sb.towns[String(code)];
    return `<section class="wrap block">
        <div class="row-head"><h2>By home size</h2><span class="muted">${S.rooms.year}, whole-unit sales by floor area. Bands with fewer than ${sb.min_sales} sales in this town are left out.</span></div>
        ${r && r.length ? `<div class="table-wrap"><table><thead><tr><th scope="col">Size band</th><th scope="col" class="num">Sales</th><th scope="col" class="num">Median price</th><th scope="col" class="num">Median ₪/m²</th><th scope="col" class="num">Median size</th></tr></thead><tbody>
          ${r.map(([b, n, price, ppm, area]) => `<tr><td>${esc(sb.bands[b])}</td><td class="num">${num(n)}</td><td class="num">${ils(price)}</td><td class="num">${ils(ppm)}</td><td class="num">${num(area)} m²</td></tr>`).join("")}
        </tbody></table></div>` : `<p class="muted">No size band here has ${sb.min_sales} or more sales in ${S.rooms.year}, so none is shown.</p>`}
        <p class="muted" style="margin-top:12px">Plain medians, not adjusted for size, age or location. <a href="#/about">Method</a></p>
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
    render(`
      <section class="wrap">
        <p class="crumbs"><a href="#/">Map</a> / ${t.district ? `${esc(t.district_en || t.district)} / ` : ""}${nameEn(t)}</p>
        <div class="title">
          <div>
            <h1>${nameBoth(t)}</h1>
            <p class="he-under" lang="he" dir="rtl">מחירי עסקאות סגורות</p>
            <p class="sub">${t.district ? esc(t.district_en || t.district) : ""}${t.subdistrict && t.subdistrict !== t.district ? ` · <bdi lang="he" dir="rtl">${esc(t.subdistrict)}</bdi>` : ""}</p>
          </div>
          <div class="no-print" style="display:flex;gap:8px;flex-wrap:wrap"><a class="btn ghost" href="#/compare?c=${t.code}">Compare with another town</a><button class="btn ghost" type="button" id="print-town">Print report</button></div>
        </div>
        ${answerHTML(t, yr, vsNat, chg1)}
        ${flagged ? `<p class="note" style="margin-top:14px">${t.ppm == null ? "No median price is published for this town." : `Too few sales in ${yr} to rank this town (fewer than 5 clean sales). The figure below is shown for reference only.`}</p>` : ""}
        <div class="stats">
          <div class="stat"><div class="label">Median price per m², ${yr} <span class="he-inline" lang="he" dir="rtl">חציון מחיר למ״ר</span></div><div class="value num">${ils(t.ppm)}</div><div class="sub">middle half ${ils(t.p25_ppm)} to ${ils(t.p75_ppm)}</div></div>
          <div class="stat"><div class="label">Median sale price, ${yr} <span class="he-inline" lang="he" dir="rtl">חציון מחיר</span></div><div class="value num">${ils(t.price)}</div><div class="sub">typical size ${num(t.area)} m²${t.large_homes ? " — large or plot-like homes, so ₪/m² is not comparable with apartment towns" : ""}</div></div>
          <div class="stat"><div class="label">Change, ${yr - 1} to ${yr} <span class="he-inline" lang="he" dir="rtl">שינוי</span></div><div class="value ${pctClass(chg1)}">${pct(chg1)}</div><div class="sub">${chg1 == null ? "not shown: both years need at least 5 clean sales" : "median ₪/m², year on year"}</div></div>
          <div class="stat"><div class="label">Change over five years</div><div class="value ${chg5 == null ? "muted" : pctClass(chg5)}">${pct(chg5)}</div><div class="sub">${yr - 5} to ${yr}, median ₪/m²${t.chg_5y != null && !t.chg_5y_comparable ? ` — not ranked: ${num(t.base_clean_sales)} sales at ${num(t.base_area)} m² then, ${num(t.clean_sales)} at ${num(t.area)} m² now, so the mix changed too much to read as a price change` : ""}</div></div>
          <div class="stat"><div class="label">Against the national median</div><div class="value ${pctClass(vsNat)}">${pct(vsNat)}</div><div class="sub">${yr} · all of Israel ${ils(nat ? nat.median_ppm : null)}/m²</div></div>
          <div class="stat"><div class="label">Clean sales, ${yr} <span class="he-inline" lang="he" dir="rtl">עסקאות</span></div><div class="value num">${num(t.clean_sales)}</div><div class="sub">${t.ytd_ppm != null ? `${S.meta.ytd_year} so far: ${ils(t.ytd_ppm)}/m²` : "homes only, full sales"}</div></div>
        </div>
      </section>
      ${benchmarkSection(t, yr, chg1)}
      <section class="wrap block card">
        <div class="row-head"><h2>Price per m² over time</h2><div class="legend-line"><span style="--c:#5fb3ad">${nameEn(t)}</span><span style="--c:#e8895c">Israel</span></div></div>
        ${lineChart({
          series: [
            { name: plainNameIso(t), color: "#5fb3ad", pts: tcs.map((r) => [r[0], r[1]]).filter((p) => p[0] >= 2000), dots: true },
            { name: "Israel", color: "#e8895c", width: 1.8, pts: natPts },
          ],
          x0: 2000, x1: S.meta.ytd_year,
        })}
        <p class="muted">The last point, ${S.meta.ytd_year}, is a partial year (records to ${esc(S.meta.deals_through)}) and can move as more deals are recorded; earlier points are full years.</p>${tcs.length < 4 ? `<p class="muted">Few years have enough sales here to draw a long line.</p>` : ""}
      </section>
      <section class="wrap block">
        <div class="row-head"><h2>Neighbourhoods</h2><span class="muted">Shaded solid green to red by median ₪/m², last 12 months: green = cheaper, red = dearer. Grey = fewer than ${HOOD_MIN_SALES} sales, no figure. Coverage: ${reliableHoods.length} of ${hoods.length} neighbourhoods here have a figure; the rest are shown without one, never guessed. Click one to see it.</span></div>
        ${hoods.length ? `
        <div class="grid2">
          <div><div class="map" id="hood-map" role="region" aria-label="Map of neighbourhoods in ${esc(plainNameIso(t))}"></div>
            <div class="legend">${reliableHoods.length ? `<span>${ils(reliableHoods[reliableHoods.length - 1].properties.ppm)}</span><span class="ramp" aria-hidden="true"></span><span>${ils(reliableHoods[0].properties.ppm)}</span><span>· green = cheaper, red = dearer, within ${nameEn(t)}, neighbourhoods with a figure only · <span class="grey-swatch" aria-hidden="true"></span> grey = too few sales, no figure</span>` : `<span>No neighbourhood here has ${HOOD_MIN_SALES}+ sales, so none is coloured.</span>`}</div>
          </div>
          <div class="card hoodpanel" id="hood-panel" aria-live="polite">
            <p class="muted">Select a neighbourhood on the map, or pick one below.</p>
            <ol class="top-list" style="margin-top:8px">${hoods.slice(0, 12).map((f) => `<li><button class="chip" type="button" data-hood="${esc(f.properties.id)}"><bdi lang="he" dir="rtl">${esc(f.properties.hood)}</bdi></button><span class="num">${hoodReliable(f.properties) ? ils(f.properties.ppm) : `<span class="muted">too few sales</span>`} <span class="muted">· ${num(f.properties.deals)} sale${f.properties.deals === 1 ? "" : "s"}</span></span></li>`).join("")}</ol>
          </div>
        </div>` : `<p class="muted">No neighbourhood map is published for this town. ${t.ppm != null ? "Its town-wide figure is shown above." : ""}</p>`}
      </section>
      ${quartersBlock(code)}
      ${rentBlock(code)}
      ${clusterBlock(code)}
      ${floorBlock(code)}
      ${roomsBlock(code)}
      ${sizeBandBlock(code)}
      ${nearbyBlock(code)}
      <section class="wrap block">
        <details><summary>All years for ${nameEn(t)}</summary>
          <div class="table-wrap"><table><thead><tr><th scope="col">Year</th><th scope="col" class="num">Median ₪/m²</th><th scope="col" class="num">Median price</th><th scope="col" class="num">Clean sales</th><th scope="col">Sample</th></tr></thead><tbody>
            ${rows.slice().reverse().map((r) => `<tr><td>${r[0]}${r[0] === S.meta.ytd_year ? " (partial)" : ""}</td><td class="num">${ils(r[1])}</td><td class="num">${ils(r[2])}</td><td class="num">${num(r[3])}</td><td>${r[0] === S.meta.ytd_year ? "partial year" : r[3] >= RELIABLE_MIN_SALES ? "reliable" : r[4] ? "few — care" : "too few"}</td></tr>`).join("") || `<tr><td colspan="5">No published years.</td></tr>`}
          </tbody></table></div>
        </details>
        <p class="muted" style="margin-top:12px">Based on declared sale prices for homes. Closed deals only — asking prices are not closing prices. Partial shares, parking, storage and business premises are left out. <a href="#/about">Method &amp; limitations</a> · <a href="https://www.nadlan.gov.il/" target="_blank" rel="noopener noreferrer">Official source: nadlan.gov.il</a></p>
        <p class="print-only">${nameEn(t)}. Median declared sale prices from the Israel Tax Authority's public deal records, processed by this site. Records to ${esc(S.meta.deals_through)}. Not an appraisal.</p>
      </section>`);
    $("#print-town")?.addEventListener("click", () => window.print());
    if (hoods.length) {
      const panel = $("#hood-panel");
      const show = (p) => {
        const f = hoods.find((h) => String(h.properties.id) === String(p.id));
        const pr = f ? f.properties : p;
        const x = S.hoodExtra && S.hoodExtra.hoods[String(pr.id)];
        const rentRow = x && x.rent != null ? `<dt>Average rent a month</dt><dd class="num">${ils(x.rent)}</dd>` : "";
        const amen = x && x.amen ? `<h4 style="margin-top:14px">Nearby, mapped points</h4>
          <div class="table-wrap"><table><thead><tr><th scope="col">What</th><th scope="col" class="num">1 km</th><th scope="col" class="num">3 km</th></tr></thead><tbody>${Object.keys(S.hoodExtra.categories).map((c) => `<tr><td>${esc(S.hoodExtra.categories[c])}</td><td class="num">${num(x.amen[c][0])}</td><td class="num">${num(x.amen[c][1])}</td></tr>`).join("")}</tbody></table></div>` : "";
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
    setTitle("Hot streets");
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
        <h1>Hot streets</h1>
        <p class="lede">The dearest streets by median ₪/m², drawn on the map. <strong>Green = cheaper, red = dearer</strong>, within the streets shown — and every figure is in the list and panel, not colour alone.</p>
        <div class="streets-controls card">
          <label class="field">Town
            <select id="streets-town">${pickerTowns.map((t) => `<option value="${t.code}"${String(t.code) === code ? " selected" : ""}>${esc(plainNameIso(t))} · ${esc(t.he)}</option>`).join("")}</select>
          </label>
          <div class="chips" role="group" aria-label="Which streets">
            <button class="chip" id="scope-town" type="button" aria-pressed="${scope === "town"}">Streets in ${nameEn(town)}</button>
            <button class="chip" id="scope-nation" type="button" aria-pressed="${scope === "nation"}">Top 50 nationwide</button>
          </div>
          <label class="exp-check" style="padding:0"><input type="checkbox" id="hood-heat" ${scope === "town" ? "checked" : ""} ${scope === "nation" ? "disabled" : ""}> Sexy Neighbourhoods heat underlay${scope === "nation" ? " (town view)" : ""}</label>
        </div>
      </section>
      <section class="wrap block" style="margin-top:14px">
        <div class="grid2 streets-grid">
          <div>
            <div class="map tall streets-map" id="streets-map" role="region" aria-label="Map of ranked streets"></div>
            <div class="legend" id="streets-legend"><span class="muted">Loading street figures…</span></div>
            <p class="muted" id="streets-caption" style="font-size:.88rem"></p>
          </div>
          <aside class="card hoodpanel" id="streets-panel" aria-live="polite">
            <p class="muted">Tap a street line, a dot, a rank badge or a row below for its figures and recent sales.</p>
          </aside>
        </div>
      </section>
      <section class="wrap block">
        <div class="row-head"><h2 id="streets-list-h">${scope === "nation" ? "Top 50 streets nationwide" : `Ranked streets in ${nameEn(town)}`}</h2>
        <span class="muted">Dearest first. Tap a row to zoom to that street.</span></div>
        <div id="streets-list"><p class="muted">Loading…</p></div>
      </section>
      <section class="wrap block card">
        <div class="row-head"><h2>Sexy Neighbourhoods · ${nameEn(town)}</h2>
        <span class="muted">Median ₪/m², last 12 months, dearest first. Green = cheaper, red = dearer on the heat underlay.</span></div>
        ${sexyHoods.length ? `<ol class="top-list hood-heat-list">${sexyHoods.map((f, i) => `<li><button class="street-row" data-hood-id="${esc(f.properties.id)}" type="button"><span class="rank">${i + 1}</span><bdi lang="he" dir="rtl">${esc(f.properties.hood)}</bdi></button><span class="num">${ils(f.properties.ppm)}/m² <span class="muted">· ${num(f.properties.deals)} sales</span></span></li>`).join("")}</ol>` : `<p class="muted">No neighbourhood in ${nameEn(town)} has ${HOOD_MIN_SALES}+ sales in the last 12 months, so none gets a figure.</p>`}
        ${hoodsBelow ? `<p class="muted" style="margin-top:10px"><span class="grey-swatch" aria-hidden="true"></span> Grey = too few sales, no figure: ${num(hoodsBelow)} neighbourhood${hoodsBelow === 1 ? "" : "s"} under ${HOOD_MIN_SALES} sales ${hoodsBelow === 1 ? "is" : "are"} shaded grey on the underlay and left out of this ranking.</p>` : ""}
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
        <h4 style="margin-top:14px">Recent sales on this street</h4>
        <div class="table-wrap"><table class="ctr"><thead><tr><th scope="col">Date</th><th scope="col">Address</th><th scope="col" class="num">Rooms</th><th scope="col" class="num">m²</th><th scope="col" class="num">Price</th><th scope="col" class="num">₪/m²</th></tr></thead>
        <tbody>${s.recent.map((r) => `<tr><td>${esc(r.date)}</td><td><bdi lang="he" dir="rtl">${esc(r.address || "—")}</bdi></td><td class="num">${r.rooms == null ? "—" : num(r.rooms)}</td><td class="num">${r.area_m2 == null ? "—" : num(r.area_m2)}</td><td class="num">${ils(r.amount)}</td><td class="num">${ils(r.ppm)}</td></tr>`).join("")}</tbody></table></div>` : "";
      return `<p class="muted" style="margin:0">#${num(s.rank)} ${scope === "nation" ? "nationwide" : `in ${nameEn(town)}`}</p>
        <h3><bdi lang="he" dir="rtl">${esc(s.street)}</bdi></h3>
        <p class="muted">${where}</p>
        <div class="exp-big num">${ils(s.median_ppm)}/m²</div>
        <dl class="kv">
          <dt>Sales in window</dt><dd class="num">${num(s.sales)}</dd>
          <dt>Middle half ₪/m²</dt><dd class="num">${ils(s.q25_ppm)} – ${ils(s.q75_ppm)}</dd>
          <dt>Median sale price</dt><dd class="num">${ils(s.median_amount)}</dd>
          <dt>vs town median</dt><dd class="num ${pctClass(s.premium_town_pct)}">${pct(s.premium_town_pct)}</dd>
          <dt>vs neighbourhood</dt><dd class="num ${pctClass(s.premium_hood_pct)}">${pct(s.premium_hood_pct)}</dd>
        </dl>
        ${s.placed ? "" : `<p class="note" style="margin-top:12px">This street's sale parcels have no outline on file, so it is ranked in the list but not drawn on the map.</p>`}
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
        `<p class="muted" style="margin-top:10px">Sexy Neighbourhoods heat: green = cheaper, red = dearer within ${nameEn(town)}; grey = fewer than ${HOOD_MIN_SALES} sales, no figure.</p>`);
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
        <span>${ils(scale.lo)}/m²</span><span class="ramp" aria-hidden="true"></span><span>${ils(scale.hi)}/m²</span>
        <span>Green = cheaper ₪/m² · Red = dearer ₪/m², within the streets shown. Scale runs from the 5th to the 95th percentile of the streets shown; streets beyond either end clamp to the end colour. Numbers mark the top 10.</span>
        ${scope === "town" ? `<span><span class="grey-swatch" aria-hidden="true"></span> Grey neighbourhoods = too few sales, no figure.</span>` : ""}`
        : `<span class="muted">No ranked streets to colour.</span>`;
      $("#streets-caption").textContent = meta.captionText;
      $("#streets-list").innerHTML = shown.length ? `
        <ol class="top-list streets-list">${shown.map((s) => `<li>
          <button class="street-row" data-street-key="${esc(streetKey(s))}" type="button" aria-pressed="false">
            <span class="rank">${num(s.rank)}</span>
            <span class="street-name"><bdi lang="he" dir="rtl">${esc(s.street)}</bdi>
            <span class="muted">${scope === "nation" ? esc((S.byCode.get(String(s.code)) || {}).en || s.settlement || "") : (s.hood ? `<bdi lang="he" dir="rtl">${esc(s.hood)}</bdi>` : "")}${s.placed ? "" : " · not on map"}</span></span>
          </button>
          <span class="num">${ils(s.median_ppm)}/m² <span class="muted">· ${num(s.sales)} sales</span></span>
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

    const captionFor = (meta, placed, total) => [
      `Last ${meta.window_months || 24} months of sales to ${meta.deals_through || S.meta.deals_through}`,
      `only streets with at least ${meta.min_sales || 8} sales are ranked`,
      "each line is fitted through the centres of the sale parcels (the dots), not a surveyed street centreline, and breaks across long gaps with no sales",
      `${num(placed)} of ${num(total)} ranked streets are placed on the map`,
    ].join(" · ") + ".";

    (async () => {
      let index;
      try {
        index = await loadStreetsIndex();
      } catch (_) {
        if (!current()) return;
        applyData([], {
          captionText: `Street figures are being built from the deal records and are not published yet. Sexy Neighbourhoods below already works: median ₪/m², last 12 months, at least ${HOOD_MIN_SALES} sales, records to ${S.meta.deals_through}.`,
          emptyText: "Hot streets data is being built — no street ranking is published yet, so none is shown. The Sexy Neighbourhoods ranking below is live.",
        });
        $("#streets-panel").innerHTML = `<h3>Being built</h3><p class="muted">The street ranking is being built from the Tax Authority deal records. Until it is published, this page shows the Sexy Neighbourhoods heat for ${nameEn(town)} — turn the underlay on above, or tap a neighbourhood below.</p>`;
        return;
      }
      if (!current()) return;
      if (scope === "nation") {
        const nat = index.nationwide || { streets: [], placed: 0, total: 0 };
        applyData(nat.streets || [], {
          captionText: captionFor(index, nat.placed, nat.total),
          emptyText: "No street nationwide meets the minimum yet.",
        });
        return;
      }
      if (!index.towns || !index.towns[code]) {
        applyData([], {
          captionText: captionFor(index, 0, 0),
          emptyText: `No street in ${plainNameIso(town)} has at least ${index.min_sales || 8} sales with an address in the last ${index.window_months || 24} months, so no street is ranked here. Sexy Neighbourhoods below still applies.`,
        });
        return;
      }
      try {
        const body = await loadStreetsTown(code);
        if (!current()) return;
        applyData(body.streets || [], {
          captionText: captionFor(body, body.placed, body.total),
          emptyText: `No ranked streets in ${plainNameIso(town)} in this window.`,
        });
      } catch (_) {
        if (!current()) return;
        applyData([], {
          captionText: "Street figures for this town could not be loaded. Sexy Neighbourhoods below still works.",
          emptyText: "This town's street file did not load, so no ranking is shown rather than a guessed one.",
        });
      }
    })();
  }

  function rankingsPage(params) {
    setActive("rankings");
    setTitle("Town rankings");
    const districts = [...new Set(S.towns.filter(isCurrent).map((t) => t.district).filter(Boolean))].sort();
    const district = params.get("district") || "";
    const districtLabel = Object.fromEntries(S.towns.filter((t) => t.district).map((t) => [t.district, t.district_en || t.district]));
    const sort = params.get("sort") || "ppm_desc";
    const sorters = {
      ppm_desc: ["Highest ₪/m²", (a, b) => b.ppm - a.ppm],
      ppm_asc: ["Lowest ₪/m²", (a, b) => a.ppm - b.ppm],
      rise: ["Biggest five-year rise (comparable towns)", (a, b) => ((b.chg_5y_comparable ? b.chg_5y : null) ?? -1e9) - ((a.chg_5y_comparable ? a.chg_5y : null) ?? -1e9)],
      fall: ["Biggest five-year fall (comparable towns)", (a, b) => ((a.chg_5y_comparable ? a.chg_5y : null) ?? 1e9) - ((b.chg_5y_comparable ? b.chg_5y : null) ?? 1e9)],
      sales: ["Most sales", (a, b) => (b.clean_sales ?? 0) - (a.clean_sales ?? 0)],
    };
    const rows = S.towns.filter((t) => isCurrent(t) && (!district || t.district === district)).sort(sorters[sort] ? sorters[sort][1] : sorters.ppm_desc[1]);
    render(`
      <section class="wrap">
        <h1>Town rankings</h1>
        <p class="lede muted" style="max-width:70ch">Towns with at least 5 clean sales in ${S.meta.latest_full_year}. Five-year rises and falls rank only comparable towns (20+ sales in both years, similar typical home size); other towns sit below them, greyed. Towns marked “large homes” have a typical sale over 250 m², so their ₪/m² is not comparable with apartment towns.</p>
        <div class="form" style="margin:18px 0">
          <label class="field">Sort by
            <select id="sort">${Object.entries(sorters).map(([k, v]) => `<option value="${k}" ${k === sort ? "selected" : ""}>${v[0]}</option>`).join("")}</select>
          </label>
          <label class="field">District
            <select id="district"><option value="">All districts</option>${districts.map((d) => `<option value="${esc(d)}" ${d === district ? "selected" : ""}>${esc(districtLabel[d] || d)}</option>`).join("")}</select>
          </label>
          <p class="muted" style="margin:0">${rows.length} towns</p>
        </div>
        <div class="table-wrap">
          <table><caption class="sr">Towns, ranked by price</caption>
            <thead><tr><th scope="col">#</th><th scope="col">Town</th><th scope="col">District</th><th scope="col" class="num">Median ₪/m²</th><th scope="col" class="num">Median price</th><th scope="col" class="num">Typical size</th><th scope="col" class="num">1 year</th><th scope="col" class="num">5 years</th><th scope="col" class="num">Sales</th></tr></thead>
            <tbody>${rows.map((t, i) => { const small = (t.clean_sales || 0) < 20; const cls = (v) => (small ? "muted" : pctClass(v)); const tip = small ? ` title="Fewer than 20 sales: changes can swing a lot"` : ""; return `<tr><td>${i + 1}</td><td><a href="#/town/${t.code}">${nameBoth(t)}</a>${t.large_homes ? ` <span class="muted" title="Typical sale over 250 m²: ₪/m² not comparable with apartment towns">(large homes)</span>` : ""}</td><td>${esc(t.district_en || t.district || "")}</td><td class="num">${ils(t.ppm)}</td><td class="num">${ils(t.price)}</td><td class="num">${num(t.area)} m²</td><td class="num ${cls(t.chg_1y)}"${tip}>${pct(t.chg_1y)}</td><td class="num ${t.chg_5y_comparable ? cls(t.chg_5y) : "muted"}" title="${t.chg_5y_comparable ? `${num(t.base_clean_sales)} sales in ${S.meta.latest_full_year - 5}, ${num(t.clean_sales)} in ${S.meta.latest_full_year}` : "Not comparable: too few sales in one year, or typical home size changed too much"}">${pct(t.chg_5y)}</td><td class="num">${num(t.clean_sales)}</td></tr>`; }).join("")}</tbody>
          </table>
        </div>
      </section>`);
    const go = () => {
      const q = new URLSearchParams();
      const d = $("#district").value, s = $("#sort").value;
      if (d) q.set("district", d);
      if (s !== "ppm_desc") q.set("sort", s);
      location.hash = `#/rankings${q.toString() ? "?" + q.toString() : ""}`;
    };
    $("#sort").addEventListener("change", go);
    $("#district").addEventListener("change", go);
  }

  function comparePage(params) {
    setActive("compare");
    setTitle("Compare towns");
    const codes = (params.get("c") || "3000,5000").split(",").filter((c) => S.byCode.has(c)).slice(0, 4);
    const withPrice = S.towns.filter((t) => t.ppm != null).sort((a, b) => plainName(a).localeCompare(plainName(b)));
    const colors = SERIES_COLORS;
    const picks = [...codes, ...(codes.length < 4 ? [""] : [])];
    const opt = (sel) => `<option value="">— none —</option>${withPrice.map((t) => `<option value="${t.code}" ${String(t.code) === sel ? "selected" : ""}>${esc(plainNameIso(t))}</option>`).join("")}`;
    const chart = codes.length
      ? lineChart({
          series: codes.map((c, i) => {
            const t = S.byCode.get(c);
            return { name: plainNameIso(t), color: colors[i], pts: (S.series[c] || []).filter((r) => r[1] != null && r[0] >= 2000).map((r) => [r[0], r[1]]), dots: true };
          }),
          x0: 2000, x1: S.meta.ytd_year,
        })
      : `<p class="muted">Pick at least one town.</p>`;
    render(`
      <section class="wrap">
        <h1>Compare towns</h1>
        <p class="lede muted" style="max-width:70ch">Up to four towns on one chart, median price per m², from 2000.</p>
        <div class="form" style="margin:18px 0">
          ${[0, 1, 2, 3].map((i) => `<label class="field">Town ${i + 1}<select data-cmp="${i}">${opt(picks[i] || "")}</select></label>`).join("")}
        </div>
        <div class="card">
          ${chart}
          <div class="legend-line">${codes.map((c, i) => `<span style="--c:${colors[i]}">${nameEn(S.byCode.get(c))}</span>`).join("")}</div>
        </div>
        ${codes.length ? `<div class="table-wrap" style="margin-top:16px"><table><caption class="sr">Towns compared</caption>
          <thead><tr><th scope="col">Town</th><th scope="col">District</th><th scope="col" class="num">₪/m² ${S.meta.latest_full_year}</th><th scope="col" class="num">Median price</th><th scope="col" class="num">Size</th><th scope="col" class="num">1 year</th><th scope="col" class="num">5 years</th><th scope="col">Sample</th></tr></thead>
          <tbody>${codes.map((c) => { const t = S.byCode.get(c); return `<tr><td><a href="#/town/${t.code}">${nameBoth(t)}</a></td><td>${esc(t.district_en || t.district || "")}</td><td class="num">${ils(t.ppm)}</td><td class="num">${ils(t.price)}</td><td class="num">${num(t.area)} m²</td><td class="num ${pctClass(t.chg_1y)}">${pct(t.chg_1y)}</td><td class="num ${t.chg_5y_comparable ? pctClass(t.chg_5y) : "muted"}"${t.chg_5y_comparable ? "" : ` title="Not comparable: too few sales in one year, or typical home size changed too much"`}>${pct(t.chg_5y)}</td><td>${isCurrent(t) ? (t.clean_sales >= RELIABLE_MIN_SALES ? "reliable" : `only ${num(t.clean_sales)} sales — care`) : "few sales"}</td></tr>`; }).join("")}</tbody>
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
    setTitle("Estimate a home price");
    const priced = S.towns.filter((t) => t.ppm != null && t.ppm_year === S.meta.latest_full_year).sort((a, b) => plainName(a).localeCompare(plainName(b)));
    const town = params.get("t") && S.byCode.has(params.get("t")) ? params.get("t") : "3000";
    const area = Number(params.get("a")) || 80;
    const built = params.get("b") || "";
    const rooms = params.get("rm") || "";
    const isNew = params.get("n") === "1";
    const co = S.meta.hedonic.coefficients;
    render(`
      <section class="wrap">
        <h1>Estimate a home price</h1>
        <p class="lede muted" style="max-width:72ch">A rough figure from the town's median price per m² for ${S.meta.latest_full_year}, scaled for size, age and new builds using the coefficients from our price model. It does not know the street, floor, condition, parking or balcony, so treat it as a starting point, not a valuation.</p>
        <form class="form card" id="est" style="margin:18px 0">
          <label class="field">Town<select name="t">${priced.map((t) => `<option value="${t.code}" ${String(t.code) === town ? "selected" : ""}>${esc(plainNameIso(t))}${isCurrent(t) ? "" : " (few sales)"}</option>`).join("")}</select></label>
          <label class="field">Size, m²<input type="number" name="a" min="20" max="400" step="1" value="${area}"></label>
          <label class="field">Year built (optional)<input type="number" name="b" min="1900" max="${S.meta.ytd_year}" step="1" value="${esc(built)}" placeholder="e.g. 1995"></label>
          <label class="field">Rooms (optional)<input type="number" name="rm" min="1" max="10" step="0.5" value="${esc(rooms)}" placeholder="e.g. 3.5"></label>
          <label class="field" style="grid-auto-flow:column;align-items:center;justify-content:start"><input type="checkbox" name="n" ${isNew ? "checked" : ""} style="width:auto"> New or still under construction</label>
          <button class="btn" type="submit">Estimate</button>
        </form>
        <div id="est-out" aria-live="polite"></div>
        <div class="card" style="margin-top:14px">
          <h2 class="card-title">Monthly payment</h2>
          <p class="muted" style="margin:0 0 10px">Uses the estimate above. Rate, down payment and term are your assumptions: set them to your bank's offer.</p>
          <form class="form" id="pay" style="margin-bottom:12px">
            <label class="field">Down payment, %<input type="number" name="d" min="0" max="100" step="1" value="25"></label>
            <label class="field">Interest rate, % a year<input type="number" name="r" min="0" max="20" step="0.05" value="4.5"></label>
            <label class="field">Term, years<input type="number" name="y" min="1" max="40" step="1" value="25"></label>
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
            <p class="muted" style="margin:0">Estimated sale price for ${A} m² in ${nameEn(t)}</p>
            <p class="result num" style="margin:8px 0 2px">${ils(r(mid))}</p>
            <p class="result-range num" style="margin:0">Middle half of sales for this town: ${ils(r(lo))} to ${ils(r(hi))}</p>
            <p class="muted" id="est-conf" style="margin:10px 0 0"></p>
            ${usingTown ? "" : `<div class="note" style="margin-top:12px">This town has too few sales in ${S.meta.latest_full_year} to give its own price, so the national median is used instead. Treat this as very rough.</div>`}
          </div>
          <div class="card">
            <h2 class="card-title">How the figure is made</h2>
            <ol class="steps">
              <li>Start from the town median of ${ils(base)} per m² (${S.meta.latest_full_year}), at a typical size of ${num(M)} m².</li>
              <li>Size: price rises with area, roughly with elasticity ${co.area_elasticity}. ${A} m² vs ${num(M)} m² gives ×${areaF.toFixed(2)}.</li>
              <li>Age: ${by ? `${ageYears} years old, ${co.per_decade_older_pct}% per decade gives ×${ageF.toFixed(2)}` : "no build year given, so no age adjustment"}.</li>
              <li>New or under construction: ${newFlat ? `${co.new_or_planned_pct}% gives ×${newF.toFixed(3)}` : "not applied"}.</li>
              <li>Range: the town's 25th to 75th percentile of ₪/m² for ${S.meta.latest_full_year}.</li>
            </ol>
            <p class="muted" style="margin-top:12px;font-size:.9rem">Price model R² ${S.meta.hedonic.r2} on ${num(S.meta.hedonic.n_deals)} sales (R² ${S.meta.hedonic.r2_from_2022} using 2022 on). Associations from declared prices, not causes.</p>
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
            <p class="muted" style="margin:0">Monthly payment on a loan of ${ils(Math.round(loan / 1000) * 1000)}</p>
            <p class="result num" style="margin:8px 0 2px">${ils(pmt)}</p>
          </div>
          <div>
            <p style="margin:0"><span class="muted">Down payment:</span> ${ils(lastMid - loan)}</p>
            <p style="margin:6px 0 0"><span class="muted">Total repaid over ${n / 12} years:</span> ${ils(total)}</p>
            <p style="margin:6px 0 0"><span class="muted">Of which interest:</span> ${ils(total - loan)}</p>
          </div>
        </div>
        <p class="muted" style="font-size:.9rem;margin:12px 0 0">Excludes purchase tax, fees, insurance and lender limits on loan size and income. The rate is not a quote.</p>`;
    };
    $("#pay").addEventListener("input", payCalc);
    $("#pay").addEventListener("submit", (e) => e.preventDefault());
    let compSeq = 0;
    let compState = null;
    const monthsBefore = (iso, m) => { const d = new Date(iso); d.setMonth(d.getMonth() - m); return d.toISOString().slice(0, 10); };
    // Confidence is a count rule of thumb: how many comparable sales the figure rests on.
    const confidenceOf = (n) => (n >= 10 ? ["High", "10 or more comparable sales"] : n >= 5 ? ["Medium", "5 to 9 comparable sales"] : ["Low", "fewer than 5 comparable sales"]);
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
      if (conf) conf.innerHTML = `Confidence: <strong>${level}</strong>, ${levelNote} in the last ${w} months.`;
      const filterBy = [`${num(lo)} to ${num(hi)} m²`, rm != null ? `about ${rm} rooms (±0.5)` : null, by != null ? `built ${by} ±10 years` : null].filter(Boolean).join(", ");
      const picker = `<form class="form" id="cf" style="margin-bottom:12px" onsubmit="return false"><label class="field">Sales from the last<select id="cw" name="w">${[3, 6, 12].map((m) => `<option value="${m}" ${m === w ? "selected" : ""}>${m} months</option>`).join("")}</select></label></form>`;
      if (!comps.length) {
        box.innerHTML = `<div class="card" style="margin-top:14px"><h2 class="card-title">Comparable sales</h2>${picker}<div class="note calm">No recorded sale in ${nameEn(t)} matches ${filterBy}, in the last ${w} months.</div></div>`;
        $("#cw")?.addEventListener("change", paintComps);
        return;
      }
      const shown = comps.slice(0, 8);
      const medPpm = median(comps.map((r) => r[5]));
      const rows = shown.map((r) => {
        const [gush, helka] = (r[6] || "").split("-");
        const parcel = gush && helka ? `<a href="#/parcel?t=${code}&g=${esc(gush)}&h=${esc(helka)}" aria-label="Parcel ${esc(r[6])}: block ${esc(gush)}, parcel ${esc(helka)}">${esc(r[6])}</a>` : "—";
        return `<tr><td>${esc(r[0])}</td><td class="num">${ils(r[1])}</td><td class="num">${r[2] == null ? "—" : num(r[2]) + " m²"}</td><td class="num">${r[3] == null ? "—" : r[3]}</td><td class="num">${r[4] == null ? "—" : r[4]}</td><td class="num">${ils(r[5])}</td><td>${parcel}</td></tr>`;
      }).join("");
      box.innerHTML = `
        <div class="card" style="margin-top:14px">
          <h2 class="card-title">Comparable sales</h2>
          ${picker}
          ${API ? `<p style="margin:0 0 12px"><button class="btn ghost" type="button" id="save-search">Save this search</button> <span id="save-out" class="muted" aria-live="polite"></span></p>` : ""}
          <p class="muted" style="margin:0 0 12px">${comps.length} sale${comps.length === 1 ? "" : "s"} in ${nameEn(t)} in the last ${w} months, ${filterBy}. Median price ${ils(median(comps.map((r) => r[1])))}, median ₪/m² ${ils(medPpm)}.</p>
          <p style="margin:0 0 12px"><span class="muted">Median ₪/m² × ${A} m²:</span> <span class="num"><strong>${ils(medPpm * A)}</strong></span></p>
          ${comps.length < 5 ? `<div class="note calm" style="margin-bottom:12px">Fewer than five comparable sales, so the figures above are a weak guide. Try a longer window.</div>` : ""}
          <div class="table-wrap"><table class="ctr"><thead><tr><th scope="col">Date</th><th scope="col" class="num">Price</th><th scope="col" class="num">Area</th><th scope="col" class="num">Rooms</th><th scope="col" class="num">Built</th><th scope="col" class="num">₪/m²</th><th scope="col">Parcel</th></tr></thead><tbody>${rows}</tbody></table></div>
          <p class="muted" style="font-size:.9rem;margin:10px 0 0">Newest ${shown.length} of ${comps.length} shown. Records run to ${esc(idx.deals_through)}. Medians are not adjusted for floor, condition or street.</p>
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
        if (seq === compSeq) box.innerHTML = `<div class="note calm" style="margin-top:14px">Comparable sales are not available right now.</div>`;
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
    setTitle("Sales on one plot");
    if (!parcelIndex) {
      render(`<section class="wrap"><p class="muted">Loading the parcel index…</p></section>`);
      try {
        parcelIndex = await fetch("data/parcels/index.json").then((r) => { if (!r.ok) throw new Error(`index: ${r.status}`); return r.json(); });
      } catch (err) {
        if (location.hash.startsWith("#/parcel")) render(`<section class="wrap"><h1>Parcel data did not load</h1><p class="muted">${esc(err.message)}</p></section>`);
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
        <h1>Sales on one plot</h1>
        <p class="lede muted" style="max-width:72ch">See the homes sold on one parcel. A parcel is named by its block (gush) and parcel number (helka), which appear on the land registry extract and on purchase contracts. Only whole-unit sales of residential property are listed.</p>
        <form class="form card" id="pcl" style="margin:18px 0">
          <label class="field">Town<select name="t">${withData.map((t) => `<option value="${t.code}" ${String(t.code) === town ? "selected" : ""}>${esc(plainNameIso(t))}</option>`).join("")}</select></label>
          <label class="field">Block (gush)<input name="g" inputmode="numeric" value="${esc(g)}" placeholder="block number"></label>
          <label class="field">Parcel (helka)<input name="h" inputmode="numeric" value="${esc(h)}" placeholder="parcel number"></label>
          <button class="btn" type="submit">Look up</button>
        </form>
        <div class="card" style="margin:0 0 18px">
          <label class="field">Search by address<input id="pcl-addr" type="search" autocomplete="off" dir="auto" placeholder="street, or street and number, in the town chosen above"></label>
          <ul id="pcl-sugg" class="suggest" aria-label="Street suggestions" hidden></ul>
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
      if (!gv || !hv) { out.innerHTML = `<p class="muted">Enter both the block and the parcel number.</p>`; return; }
      out.innerHTML = `<p class="muted">Looking up ${nameEn(t)}…</p>`;
      let file;
      try { file = await parcelFile(f.t.value); } catch (err) {
        if (seq === parcelSeq) out.innerHTML = `<div class="note">Could not load the parcel data for this town. ${esc(err.message)}</div>`;
        return;
      }
      if (seq !== parcelSeq) return;
      const keys = [`${gv}-${hv}`, `${stripZeros(gv)}-${stripZeros(hv)}`];
      const key = keys.find((k) => file.parcels[k]);
      if (!key) {
        out.innerHTML = `<div class="card"><p style="margin:0">No residential sale is recorded for block ${esc(gv)}, parcel ${esc(hv)} in ${nameEn(t)}. Check the numbers on your land registry extract. A parcel with only commercial sales, or only part-share sales, shows as empty here.</p></div>`;
        return;
      }
      const p = file.parcels[key];
      const hasUnit = p.s.some((s) => s[6]);
      const buildings = (p.a || "").split(";").map((x) => x.trim()).filter(Boolean);
      const rows = p.s.map((s) => `<tr><td>${esc(s[0])}</td><td class="num">${ils(s[1])}</td><td class="num">${s[2] == null ? "—" : num(s[2]) + " m²"}</td><td class="num">${s[3] == null ? "—" : s[3]}</td><td class="num">${s[4] == null ? "—" : s[4]}</td><td class="num">${ils(s[5])}</td>${hasUnit ? `<td class="num">${s[6] ? esc(s[6]) : "—"}</td>` : ""}</tr>`).join("");
      out.innerHTML = `
        <div class="stack">
          <div class="card">
            <p class="muted" style="margin:0">Block ${esc(gv)}, parcel ${esc(hv)} · ${nameEn(t)}</p>
            <p class="result num" style="margin:8px 0 2px">${num(p.n)} sale${p.n === 1 ? "" : "s"}</p>
            <p class="result-range num" style="margin:0">Median price per m²: ${ils(p.m)}</p>
            ${buildings.length > 1 ? `<p style="margin:12px 0 0"><span class="muted">${buildings.length} buildings share this block and parcel:</span> ${buildings.map(esc).join(" · ")}</p><p class="muted" style="margin:4px 0 0;font-size:.9rem">The register lists addresses for the whole parcel, not for each sale, so a sale below cannot be tied to one of these buildings.</p>` : p.a ? `<p style="margin:12px 0 0"><span class="muted">Address in the register:</span> ${esc(p.a)}</p>` : `<p class="muted" style="margin:12px 0 0">The register gives no street address for this parcel.</p>`}
          </div>
          <div class="card">
            <h2 class="card-title">Most recent sales</h2>
            <div class="table-wrap"><table class="ctr"><thead><tr><th scope="col">Date</th><th scope="col" class="num">Price</th><th scope="col" class="num">Area</th><th scope="col" class="num">Rooms</th><th scope="col" class="num">Built</th><th scope="col" class="num">₪/m²</th>${hasUnit ? `<th scope="col" class="num" title="Sub-parcel: the unit's number in the land registry">Unit (sub-parcel)</th>` : ""}</tr></thead><tbody>${rows}</tbody></table></div>
          </div>
        </div>
        <p class="muted" style="font-size:.9rem;margin-top:14px">The deal records give each sale's unit by its sub-parcel number, not an apartment number, and do not give the floor. The count covers every sale on this parcel. The table shows the ${parcelIndex.recent_per_parcel} most recent. Records run to ${esc(parcelIndex.deals_through)}, from the Tax Authority's public deal records.</p>`;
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
      if (!q) { found.innerHTML = `<p class="muted" style="margin:0">Type part of an address or street to list the parcels that match.</p>`; return; }
      const code = $("#pcl").t.value;
      const town = S.byCode.get(Number(code));
      let idx;
      try { idx = await addrIndex(code); } catch (err) { found.innerHTML = `<p class="muted" style="margin:0">Address data did not load. ${esc(err.message)}</p>`; return; }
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
      if (!hits.length) { found.innerHTML = `<p class="muted" style="margin:0">No parcel in this town has a register address containing “${esc(raw)}”. ${latin ? "Street names in the register are in Hebrew — type the street in Hebrew, or the town name in English to list its streets." : "Only parcels whose register entry has an address can be found this way."}</p>`; return; }
      const rows = hits.slice(0, 25).map((h) => `<tr><td><bdi lang="he" dir="rtl">${esc(h.a)}</bdi></td><td class="num"><a href="#/parcel?t=${esc(code)}&g=${esc(h.key.split("-")[0])}&h=${esc(h.key.split("-")[1])}">${esc(h.key)}</a></td><td class="num">${num(h.n)}</td><td class="num">${ils(h.m)}</td></tr>`).join("");
      found.innerHTML = `<p class="muted" style="margin:0 0 8px">${num(hits.length)} parcel${hits.length === 1 ? "" : "s"} match${hits.length > 25 ? ", the 25 with most sales shown" : ""}. Choose one to see its sales.</p>
        <div class="table-wrap"><table class="ctr"><thead><tr><th scope="col">Address in the register</th><th scope="col" class="num">Block-parcel</th><th scope="col" class="num">Sales</th><th scope="col" class="num">Median ₪/m²</th></tr></thead><tbody>${rows}</tbody></table></div>`;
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
    box.innerHTML = `<p class="muted" style="margin:0">Checking the live service for every sale on this parcel…</p>`;
    out.appendChild(box);
    try {
      const d = await apiGet(`/v1/parcels/${code}/${encodeURIComponent(gush)}/${encodeURIComponent(helka)}`);
      if (seq !== parcelSeq || !box.isConnected) return;
      const rows = d.sales.map((s) => `<tr><td>${esc(s.date)}</td><td class="num">${ils(s.price)}</td><td class="num">${s.area == null ? "—" : num(s.area) + " m²"}</td><td class="num">${s.rooms == null ? "—" : s.rooms}</td><td class="num">${s.built == null ? "—" : s.built}</td><td class="num">${ils(s.ppm)}</td></tr>`).join("");
      box.innerHTML = `<h2 class="card-title">Every sale on this parcel</h2>
        <p class="muted" style="margin:0 0 12px">${num(d.count)} sale${d.count === 1 ? "" : "s"}${d.shown < d.count ? `, the newest ${d.shown} shown` : ""}. Records to ${esc(d.deals_through)}. From the live service.</p>
        <div class="table-wrap"><table class="ctr"><thead><tr><th scope="col">Date</th><th scope="col" class="num">Price</th><th scope="col" class="num">Area</th><th scope="col" class="num">Rooms</th><th scope="col" class="num">Built</th><th scope="col" class="num">₪/m²</th></tr></thead><tbody>${rows}</tbody></table></div>`;
    } catch (err) {
      if (seq === parcelSeq && box.isConnected) box.innerHTML = `<p class="muted" style="margin:0">The live service did not answer, so only the figures above are shown.</p>`;
    }
  }

  /* ---------- saved searches (needs the live service) ---------- */
  async function saveSearch(state, months) {
    const out = $("#save-out");
    out.textContent = "Saving…";
    const body = { code: Number(state.code), area: Number(state.A), window: months, rooms: state.rm, built: state.by };
    try {
      const r = await fetch(`${API}/v1/saved`, { method: "POST", headers: { "content-type": "application/json" }, body: JSON.stringify(body) });
      if (!r.ok) {
        const e = await r.json().catch(() => ({}));
        throw new Error(e.detail || `status ${r.status}`);
      }
      const d = await r.json();
      out.innerHTML = `Saved for ${d.expires_in_days} days. <a href="#/saved?k=${esc(d.token)}">Open the saved search</a>. Anyone with that link can see it.`;
    } catch (err) {
      out.textContent = `Could not save: ${err.message}`;
    }
  }

  async function savedPage(params) {
    setActive("estimate");
    setTitle("Saved search");
    if (!API) {
      render(`<section class="wrap"><h1>Saved searches</h1><p class="muted">Saved searches need the nadlan2 service, which is not set up for this site.</p></section>`);
      return;
    }
    const k = params.get("k") || "";
    if (!/^[A-Za-z0-9_-]{16,64}$/.test(k)) return notFound();
    render(`<section class="wrap"><h1>Saved search</h1><p class="muted" id="saved-out" aria-live="polite">Loading…</p></section>`);
    let d;
    try {
      d = await apiGet(`/v1/saved/${encodeURIComponent(k)}`);
    } catch (err) {
      $("#saved-out").outerHTML = `<div class="note">This saved search could not be opened. It may have expired, or the service did not answer.</div>`;
      return;
    }
    const q = d.search;
    const t = S.byCode.get(String(q.code));
    const who = t ? nameEn(t) : `town ${q.code}`;
    const est = new URLSearchParams({ t: String(q.code), a: String(q.area) });
    if (q.rooms) est.set("rm", String(q.rooms));
    if (q.built) est.set("b", String(q.built));
    const conditions = [`${num(q.area)} m² ±15%`, `last ${q.window} months`, q.rooms ? `about ${q.rooms} rooms` : null, q.built ? `built ${q.built} ±10 years` : null].filter(Boolean).join(", ");
    render(`
      <section class="wrap">
        <p class="crumbs"><a href="#/estimate?${est}">Estimate a home price</a> / Saved search</p>
        <h1>Saved search: ${who}</h1>
        <div class="card stack">
          <p class="muted" style="margin:0">${esc(conditions)}</p>
          <p class="result num" style="margin:0">${num(d.total)} comparable sale${d.total === 1 ? "" : "s"}</p>
          <p style="margin:0"><span class="muted">Median ₪/m²:</span> <span class="num">${ils(d.median_ppm)}</span> · records to ${esc(d.deals_through)}</p>
          <div><button class="btn" type="button" id="check-new">Check for new sales</button></div>
          <div id="check-out" aria-live="polite"></div>
        </div>
        <p class="muted" style="font-size:.9rem;margin-top:14px">Checking for new sales moves the check date forward, so the next check starts from today's records. Anyone with this link can see the search.</p>
      </section>`);
    $("#check-new").addEventListener("click", async () => {
      const box = $("#check-out");
      box.innerHTML = `<p class="muted">Checking…</p>`;
      try {
        const c = await apiGet(`/v1/saved/${encodeURIComponent(k)}/changes`);
        const rows = c.new.map((r) => `<tr><td>${esc(r.date)}</td><td class="num">${ils(r.price)}</td><td class="num">${r.area == null ? "—" : num(r.area) + " m²"}</td><td class="num">${r.rooms == null ? "—" : r.rooms}</td><td class="num">${ils(r.ppm)}</td><td>${r.parcel ? esc(r.parcel) : "—"}</td></tr>`).join("");
        box.innerHTML = c.new_sales
          ? `<p style="margin:0 0 10px"><strong>${num(c.new_sales)} new sale${c.new_sales === 1 ? "" : "s"}</strong> since ${esc(c.since)}${c.new_sales > c.new.length ? `, the newest ${c.new.length} shown` : ""}.</p>
             <div class="table-wrap"><table><thead><tr><th scope="col">Date</th><th scope="col" class="num">Price</th><th scope="col" class="num">Area</th><th scope="col" class="num">Rooms</th><th scope="col" class="num">₪/m²</th><th scope="col">Parcel</th></tr></thead><tbody>${rows}</tbody></table></div>`
          : `<p class="muted" style="margin:0">No new sales since ${esc(c.since)}.</p>`;
      } catch (err) {
        box.innerHTML = `<div class="note">The check did not complete. ${esc(err.message)}</div>`;
      }
    });
  }

  /* ---------- investment analysis (Analyse / Compare / Watch) ---------- */
  const A = window.NadlanAnalyst;
  const WATCH_KEY = "nadlan-watchlist-v1";
  const pct2 = (v) => (v == null || !Number.isFinite(v) ? "—" : `${v.toFixed(2)}%`);
  const signedIls = (v) => (v == null ? "—" : (v < 0 ? "−" : "") + ils(Math.abs(v)));
  /* Money inputs show thousands separators (\u20aa4,100,000 not 4100000);
     parsing strips them back out. Reformatted on blur, never mid-typing,
     so the caret does not jump on a phone. */
  const fmtMoney = (v) => (v === "" || v == null || !Number.isFinite(Number(v)) ? "" : Math.round(Number(v)).toLocaleString("en-US"));
  const parseMoney = (v) => Number(String(v).replace(/[,\s\u20aa]/g, ""));
  const DEFAULTS_NOTE = `<p class="muted an-defaults">Defaults are illustrative examples (Dec 2026), not advice and not current tax or mortgage terms — edit every box to your own figures. <span lang="he" dir="rtl">ברירות המחדל הן דוגמאות להמחשה בלבד (דצמבר 2026), לא ייעוץ ולא תנאי מס או משכנתה עדכניים — ערכו כל שדה לנתונים שלכם.</span></p>`;
  const he = (t) => ` <span class="an-he" lang="he" dir="rtl">${t}</span>`;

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
    ["p", "price", "Price, ₪", 0, 100000000, 10000, "מחיר"],
    ["eq", "equityPct", "Equity (down payment), %", 0, 100, 1, "הון עצמי"],
    ["rate", "ratePct", "Mortgage rate, % a year", 0, 20, 0.05, "ריבית משכנתה"],
    ["term", "termYears", "Mortgage term, years", 1, 40, 1, "תקופת משכנתה"],
    ["tax", "taxFeesPct", "Purchase tax + fees, % of price (your assumption)", 0, 30, 0.1, "מס רכישה והוצאות"],
    ["rent", "rentMonthly", "Rent, ₪ a month", 0, 1000000, 100, "שכר דירה חודשי"],
    ["vac", "vacancyPct", "Vacancy, % of rent", 0, 100, 0.5, "תקופות ללא שוכר"],
    ["maint", "maintenanceMonthly", "Maintenance, ₪ a month", 0, 100000, 50, "תחזוקה"],
    ["ins", "insuranceMonthly", "Insurance, ₪ a month", 0, 100000, 10, "ביטוח"],
    ["mgmt", "managementPct", "Management, % of collected rent", 0, 100, 0.5, "דמי ניהול"],
    ["rg", "rentGrowthPct", "Rent growth, % a year (your assumption)", -10, 20, 0.1, "עליית שכר דירה"],
    ["exit", "exitYears", "Exit after, years", 1, 40, 1, "מכירה בעוד"],
    ["appr", "appreciationPct", "Price appreciation, % a year (your assumption)", -10, 20, 0.1, "עליית מחיר"],
    ["sell", "sellingCostsPct", "Selling costs, % of sale price", 0, 30, 0.1, "הוצאות מכירה"],
  ];
  const MONEY_KEYS = new Set(["price", "rentMonthly", "maintenanceMonthly", "insuranceMonthly"]);

  function calcFormHTML(inp) {
    return `${DEFAULTS_NOTE}<form class="form" id="an-calc">${CALC_FIELDS.map(([k, key, label, lo, hi, step, heLabel]) =>
      MONEY_KEYS.has(key)
        ? `<label class="field">${label}${he(heLabel)}<input type="text" inputmode="numeric" autocomplete="off" data-money="1" name="${k}" value="${fmtMoney(inp[key])}"></label>`
        : `<label class="field">${label}${he(heLabel)}<input type="number" name="${k}" min="${lo}" max="${hi}" step="${step}" value="${inp[key]}"></label>`).join("")}</form>`;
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
    const verdict = d.monthlyCashFlow >= 0
      ? `Verdict on your inputs: cash-flow positive by ${signedIls(d.monthlyCashFlow)}/mo in year 1, cap rate ${pct2(d.capRatePct)}.`
      : `Verdict on your inputs: you top up ${ils(Math.abs(d.monthlyCashFlow))}/mo in year 1; break-even rent is ${d.breakEvenRent == null ? "—" : ils(d.breakEvenRent) + "/mo"}.`;
    return `<div class="an-verdict" role="status"><strong>${verdict}</strong> <span lang="he" dir="rtl">המסקנה לפי הנתונים שהזנתם בלבד.</span></div>
    <div class="stats">
      ${stat("Cap rate (net yield)" + he("תשואה נטו"), pct2(d.capRatePct), `NOI ${ils(d.noi)} a year ÷ price — net operating income after vacancy, management and fixed costs, before the mortgage`)}
      ${stat("Gross yield" + he("תשואה ברוטו"), pct2(d.grossYieldPct), "rent × 12 ÷ price, before any costs")}
      ${stat("Cash-on-cash, year 1" + he("תשואה על ההון"), pct2(d.cashOnCashPct), `year-1 cash flow ÷ ${ils(d.initialCash)} cash in (equity + tax/fees)`)}
      ${stat("Monthly cash flow, year 1" + he("תזרים חודשי"), signedIls(d.monthlyCashFlow), `after ${ils(d.monthlyPayment)} mortgage payment`)}
      ${stat("IRR to exit" + he("שיעור תשואה פנימי"), d.irrPct == null ? "no IRR" : pct2(d.irrPct), `${inp.exitYears} years, sale ${ils(d.salePrice)} assumed — only as good as that assumption`)}
      ${stat("Break-even rent" + he("שכר דירה לאיזון"), d.breakEvenRent == null ? "—" : ils(d.breakEvenRent) + "/mo", "rent where year-1 cash flow is exactly zero")}
      ${stat("Break-even price" + he("מחיר לאיזון"), d.breakEvenPrice == null ? "—" : ils(d.breakEvenPrice), "price where year-1 cash flow is zero, same equity %")}
      ${stat("Loan" + he("משכנתה"), ils(d.loan), `balance at exit ${ils(d.balanceAtExit)}`)}
    </div>
    <p class="muted">Your assumptions, not a forecast and not advice. Purchase tax + fees default (5%) is an illustrative placeholder dated Dec 2026 — check the current brackets and your own status before relying on it. Maintenance and insurance are held flat; management is charged on collected rent. <span lang="he" dir="rtl">אלה ההנחות שלכם, לא תחזית ולא ייעוץ. בדקו את מדרגות מס הרכישה העדכניות ואת המעמד שלכם לפני שמסתמכים על המספרים.</span></p>`;
  }

  function sensitivityHTML(inp) {
    const rentShifts = [-20, -10, 0, 10, 20];
    const rateShifts = [-2, -1, 0, 1, 2];
    const grid = A.sensitivity(inp, rentShifts, rateShifts);
    const cell = (v) => `<td class="num ${v == null ? "" : v >= 0 ? "up" : "down"}">${pct2(v)}</td>`;
    return `<h3>Sensitivity: cash-on-cash, year 1${he("רגישות: שכר דירה מול ריבית")}</h3>
      <div class="table-wrap an-sens-wrap"><table class="an-sens"><caption class="sr">Cash-on-cash by rent and mortgage rate</caption>
      <thead><tr><th scope="col">Rent</th>${rateShifts.map((s) => `<th scope="col" class="num">${s > 0 ? "+" : ""}${s}pp</th>`).join("")}</tr></thead>
      <tbody>${grid.map((row) => `<tr><th scope="row">${row.rentShiftPct > 0 ? "+" : ""}${row.rentShiftPct}%</th>${row.cells.map((c) => cell(c.cashOnCashPct)).join("")}</tr>`).join("")}</tbody></table></div>
      <p class="muted">Same deal, only rent (rows) and mortgage rate (columns) moved. Everything else stays at your inputs above.</p>`;
  }

  /* Town yield shown and ranked here is the reproducible definition:
     average rent x 12 / median sale price, from the two figures printed
     in each row. The pipeline also publishes its own yield index on a
     different denominator/period (it does not reconcile with rent and
     median -- e.g. it can differ by a full point); that figure is
     labelled separately in each row and is never the ranking key. */
  const townYield = (t, r) => (t && r ? grossYieldPct(r.rent, t.price) : null);

  function yieldViewHTML() {
    if (!S.rent) return `<div class="note calm">Rent and yield data are not available on this deployment, so no yield view is shown rather than an invented one.</div>`;
    const rows = Object.entries(S.rent.towns)
      .map(([code, r]) => ({ t: S.byCode.get(code), r }))
      .filter((x) => x.t)
      .map((x) => ({ ...x, y: townYield(x.t, x.r) }))
      .filter((x) => x.y != null);
    const ranked = rows.filter((x) => isCurrent(x.t) && x.t.clean_sales >= 30)
      .sort((a, b) => b.y - a.y);
    const below = rows.length - ranked.length;
    if (!ranked.length) return `<div class="note calm">No town passes the reliability gate (current year, at least 30 sales) with both a rent and a median price.</div>`;
    const lo = Math.min(...ranked.map((x) => x.y));
    const hi = Math.max(...ranked.map((x) => x.y));
    const bar = (x, i) => `<li class="yield-row">
        <a class="yield-name" href="#/analyst?tab=analyse&t=${x.t.code}">${i + 1}. ${nameBoth(x.t)}</a>
        <span class="yield-bar" style="background:${A.yieldColor(x.y, lo, hi)};width:${Math.max(6, x.y / hi * 100).toFixed(0)}%"></span>
        <span class="num"><strong>${x.y.toFixed(2)}%</strong> = rent ${ils(x.r.rent)}/mo × 12 ÷ median ${ils(x.t.price)} (${x.t.ppm_year}, n=${num(x.t.clean_sales)} sales)${x.r.yield != null ? ` · <span class="muted">pipeline yield index ${x.r.yield.toFixed(2)}% (different basis, not ranked)</span>` : ""}</span>
      </li>`;
    const top = ranked.slice(0, 10);
    const rest = ranked.slice(10);
    return `<p class="muted">Gross rental yield by town${he("תשואת שכירות ברוטו")}, highest first, computed here as <strong>average rent × 12 ÷ median sale price</strong> so you can check every row from the figures in it. Source: Tax Authority figures as processed by this site · rent: last 12 months (average of rented homes, sample size not published in the bundled file; not adjusted for size, age or location, and rented homes are not the same homes that sold) · median price: ${S.meta.latest_full_year} · n shown is clean sales that year. Ranked only where n ≥ 30 and the figure is current; ${below} town${below === 1 ? "" : "s"} below that gate are not ranked. The pipeline's own yield index uses a different basis and often disagrees with rent × 12 ÷ median, so it is shown separately in each row and never ranked. Asking rents are never used here — these are reported contracts. <span lang="he" dir="rtl">התשואה מחושבת כאן משכר הדירה הממוצע כפול 12 חלקי המחיר החציוני, כדי שתוכלו לבדוק כל שורה. מדד התשואה של צינור הנתונים מבוסס אחרת, מוצג בנפרד ואינו מדורג.</span></p>
      <div class="legend"><span>low yield ${lo.toFixed(2)}%</span><span class="yield-ramp" aria-hidden="true"></span><span>high yield ${hi.toFixed(2)}%</span></div>
      <ol class="yield-list">${top.map(bar).join("")}</ol>
      ${rest.length ? `<details class="an-expand"><summary>Show all ${ranked.length} ranked towns (top 10 above)</summary><ol class="yield-list" start="11">${rest.map((x, i) => bar(x, i + 10)).join("")}</ol></details>` : ""}`;
  }

  function momentumHTML(code) {
    const t = S.byCode.get(code);
    const mom = A.momentum(S.series[code], S.meta.latest_full_year);
    const q = S.quarters && S.quarters.towns[code];
    const qRows = q ? q.map(([i, n, ppm]) => `<tr><td>${esc(S.quarters.quarters[i])}${i === S.quarters.quarters.length - 1 ? ` <span class="muted">(partial, to ${esc(S.quarters.deals_through)})</span>` : ""}</td><td class="num">${num(n)}</td><td class="num">${ils(ppm)}</td></tr>`).join("") : "";
    return `<p class="muted">Median ₪/m² change for ${nameBoth(t)} to ${S.meta.latest_full_year}. Source: Tax Authority closed deals · plain medians, not adjusted for size, age or mix · a change is labelled, not ranked, when either period has fewer than 30 sales. Past movement is not a forecast. <span lang="he" dir="rtl">מומנטום: שינוי במחיר החציוני למ״ר בעבר — לא תחזית. מדגם קטן מ־30 עסקאות מסומן ואינו מדורג.</span></p>
      <div class="table-wrap"><table class="an-compact"><thead><tr><th scope="col">Change</th><th scope="col" class="num">Median ₪/m²</th><th scope="col" class="num">Sales, then → now</th><th scope="col">Reliability</th></tr></thead>
      <tbody>${mom.map((m) => `<tr><td>${m.span} year${m.span > 1 ? "s" : ""}</td><td class="num ${pctClass(m.changePct)}">${pct(m.changePct)}</td><td class="num">${m.nThen == null ? "—" : num(m.nThen)} → ${m.nNow == null ? "—" : num(m.nNow)}</td><td>${m.changePct == null ? "no figure for one period" : m.belowGate ? "below gate (n &lt; 30) — treat with care" : "n ≥ 30 both periods"}</td></tr>`).join("")}</tbody></table></div>
      ${qRows ? `<details style="margin-top:12px"><summary>Quarter by quarter (median ₪/m² and deal volume)</summary>
        <div class="table-wrap" style="margin-top:10px"><table><thead><tr><th scope="col">Quarter</th><th scope="col" class="num">Sales</th><th scope="col" class="num">Median ₪/m²</th></tr></thead><tbody>${qRows}</tbody></table></div>
        <p class="muted">Quarters with fewer than ${S.quarters.min_sales} sales are left out of the bundled file. The newest quarter is partial.</p></details>`
        : `<p class="muted">No quarterly series is bundled for this town.</p>`}`;
  }

  function riskCardHTML(code) {
    const t = S.byCode.get(code);
    const cluster = S.socio ? S.socio.towns[code] : null;
    const row = (k, v, note) => `<dt>${k}</dt><dd>${v}<div class="muted" style="font-size:.88rem">${note}</div></dd>`;
    return `<dl class="kv risk-kv">
      ${row("Sales sample", t ? `${num(t.clean_sales)} clean sales, ${t.ppm_year}${isCurrent(t) ? "" : " (not the latest full year — few sales)"}` : "unknown",
        "Tax Authority closed deals. Rankings on this site need n ≥ 30; below that, figures are labelled, not ranked.")}
      ${row("Socio-economic cluster", cluster == null ? "unknown — not in the CBS list" : `${cluster} of 10`,
        S.socio ? `CBS ${S.socio.year} list (1 lowest, 10 highest). ${esc(S.socio.note)}` : "CBS file not available on this deployment.")}
      ${row("Building age", "unknown — not shown yet",
        "Parcel and building-age layers wait on a GovMap token and its terms. Until then we show nothing rather than guess an age.")}
      ${row("Arnona (municipal tax)", "unknown",
        "Not in the bundled lawful data for this town. Check the municipality's current arnona order for the exact property.")}
      ${row("Flood risk", "not shown yet",
        "No lawful flood layer is bundled yet, so no flood claim is made either way.")}
      ${row("Supply pipeline (permits / Tama / metro)", "not shown yet",
        "Only lawful open sources already in the catalogue may be layered here, each dated and sourced. None is bundled for this town yet, so the layer is absent with this reason instead of filled with guesses.")}
      ${row("Asking prices / days on market", "not shown",
        "Listing sites need written permission before any collection. No invented listings, asking rents or days-on-market appear here; closed deals only.")}
    </dl>
    <p class="muted"><span lang="he" dir="rtl">כרטיס סיכון: מה שלא ידוע מסומן כלא ידוע — גיל בניין, ארנונה, סיכון הצפה והיצע עתידי אינם מוצגים עד שיהיה מקור חוקי ומתוארך. לא מנחשים.</span></p>`;
  }

  const ADJ_FIELDS = [
    ["adjFloor", "Floor", "קומה"], ["adjAge", "Age / condition", "גיל ומצב"], ["adjReno", "Renovation", "שיפוץ"],
    ["adjParking", "Parking", "חניה"], ["adjMamad", "Mamad (safe room)", "ממ״ד"],
  ];

  async function compsBlock(code, townName) {
    const box = $("#an-comps");
    if (!box) return;
    let idx, file;
    try {
      [idx, file] = await Promise.all([loadCompsIndex(), compsFile(code)]);
    } catch (err) {
      box.innerHTML = `<div class="note calm">Comparable closed deals are not available on this deployment (that file is built from the deal database and is not in git), so no comps are shown rather than invented ones. The <a href="#/estimate?t=${code}">estimate page</a> uses the same source when it is present.</div>`;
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
        ? `<div class="note calm">No recorded closed sale in ${townName} matches in the last ${months} months.</div>`
        : `<p class="muted">${num(stats.n)} closed sales · Tax Authority records to ${esc(idx.deals_through)} · last ${months} months${rooms != null ? ` · about ${rooms} rooms (±0.5)` : ""}. ${stats.n < 30 ? "Below the n ≥ 30 ranking gate — labelled, not ranked." : ""} Floor is not in the deal records, so every adjustment below is your own explicit percentage, applied the same way to each comp. There is no hidden model.</p>
          <div class="stats">
            <div class="stat"><div class="label">Median ₪/m²</div><div class="value num">${ils(stats.median)}</div><div class="sub">IQR ${ils(stats.q1)}–${ils(stats.q3)} · n=${num(stats.n)}</div></div>
            <div class="stat"><div class="label">Adjusted median ₪/m²</div><div class="value num">${ils(adjStats.median)}</div><div class="sub">your adjustments total ${adjSum > 0 ? "+" : ""}${adjSum}%</div></div>
          </div>
          <div class="table-wrap"><table class="ctr"><thead><tr><th scope="col">Date</th><th scope="col" class="num">Price</th><th scope="col" class="num">Area</th><th scope="col" class="num">Rooms</th><th scope="col" class="num">Built</th><th scope="col" class="num">₪/m²</th><th scope="col" class="num">Adjusted ₪/m²</th></tr></thead>
          <tbody>${shown.map((r) => `<tr><td>${esc(r[0])}</td><td class="num">${ils(r[1])}</td><td class="num">${r[2] == null ? "—" : num(r[2]) + " m²"}</td><td class="num">${r[3] == null ? "—" : r[3]}</td><td class="num">${r[4] == null ? "—" : r[4]}</td><td class="num">${ils(r[5])}</td><td class="num">${ils(A.adjustedPpm(r[5], adjs))}</td></tr>`).join("")}</tbody></table></div>
          <p class="muted">Newest ${shown.length} of ${num(comps.length)} shown. <button class="btn ghost" type="button" id="an-comp-csv">Download comps CSV</button></p>`;
      const csvBtn = $("#an-comp-csv");
      if (csvBtn) csvBtn.addEventListener("click", () => downloadCsv(`nadlan-comps-${code}.csv`,
        [["date", "price_ils", "area_m2", "rooms", "built", "ils_per_m2", "adjusted_ils_per_m2", "adjustment_total_pct", "source", "records_through"],
         ...comps.map((r) => [r[0], r[1], r[2], r[3], r[4], r[5], Math.round(A.adjustedPpm(r[5], adjs)), adjSum, "Israel Tax Authority closed deals", idx.deals_through])]));
    };
    box.innerHTML = `${DEFAULTS_NOTE}<form class="form" id="an-comp-form">
        <label class="field">Closed sales from the last<select id="an-comp-months">${[6, 12, 24].map((m) => `<option value="${m}" ${m === 12 ? "selected" : ""}>${m} months</option>`).join("")}</select></label>
        <label class="field">Rooms (optional, ±0.5)<input type="number" id="an-comp-rooms" min="1" max="10" step="0.5" placeholder="any"></label>
        ${ADJ_FIELDS.map(([id, label, heLabel]) => `<label class="field">${label} adjustment, %${he(heLabel)}<input type="number" id="${id}" step="0.5" value="0"></label>`).join("")}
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
    setTitle("Investment analysis");
    const tab = ["analyse", "compare", "watch"].includes(params.get("tab")) ? params.get("tab") : "analyse";
    const { code, town, rentRow, inp } = analystDefaults(params);
    const priced = S.towns.filter((t) => t.ppm != null).sort((a, b) => plainName(a).localeCompare(plainName(b)));
    const tabs = [["analyse", "Analyse", "ניתוח"], ["compare", "Compare", "השוואה"], ["watch", "Watchlist", "מעקב"]];
    const prefill = town
      ? `Prefilled from ${nameBoth(town)}: median sale price ${ils(town.price)} (${town.ppm_year}, n=${num(town.clean_sales)} clean sales, Tax Authority closed deals)${rentRow && rentRow.rent ? ` and average rent ${ils(rentRow.rent)}/month (last 12 months, reported contracts, sample size not published in the bundled file)` : " — no bundled rent figure for this town, so the rent box is a round placeholder"}. Edit anything; the outputs follow your numbers.`
      : "";
    render(`<section class="wrap">
      <h1>Investment analysis</h1>
      <p class="lede muted" style="max-width:72ch">Deal maths, comparable closed sales, yield, momentum and honest unknowns — from Tax Authority closed deals and CBS figures only. Every number carries its source, period and sample; where we do not know, it says unknown. Not an appraisal and not investment advice.</p>
      <nav class="chips" aria-label="Analyst sections" style="margin:14px 0">
        ${tabs.map(([id, label, heLabel]) => { const tq = new URLSearchParams(params); tq.set("tab", id); tq.set("t", code); return `<a class="chip" data-an-tab="${id}" href="#/analyst?${tq.toString()}" ${id === tab ? 'aria-current="page"' : ""}>${label} · <bdi lang="he" dir="rtl">${heLabel}</bdi></a>`; }).join("")}
      </nav>
      <form class="form card" id="an-town-form" style="margin-bottom:14px">
        <label class="field">Town (prefill + town sections)<select id="an-town">${priced.map((t) => `<option value="${t.code}" ${String(t.code) === code ? "selected" : ""}>${esc(plainNameIso(t))}${isCurrent(t) ? "" : " (few sales)"}</option>`).join("")}</select></label>
        <p class="muted" style="margin:0">${prefill}</p>
      </form>
      <details class="card an-glossary"><summary>Key terms and caveats · <span lang="he" dir="rtl">מונחים מרכזיים והסתייגויות</span></summary>
        <div lang="he" dir="rtl">
          <p><strong>תשואה ברוטו</strong> — שכר דירה שנתי חלקי המחיר, לפני כל הוצאה. <strong>תשואה נטו (Cap rate)</strong> — ההכנסה התפעולית נטו אחרי תקופות ללא שוכר, ניהול ותחזוקה, חלקי המחיר, לפני המשכנתה. <strong>תשואה על ההון</strong> — התזרים בשנה הראשונה חלקי המזומן שהשקעתם. <strong>שיעור תשואה פנימי (IRR)</strong> — התשואה השנתית המשתמעת מהתזרימים ומהמכירה בהנחות שלכם; היא טובה רק כמו ההנחות. <strong>נקודת איזון</strong> — שכר הדירה או המחיר שבו התזרים בשנה הראשונה הוא בדיוק אפס.</p>
          <p>כל ברירות המחדל הן דוגמאות להמחשה, לא ייעוץ השקעות, לא שמאות ולא תחזית. מספרים מהעירייה/רשות המסים מוצגים עם מקור, תקופה וגודל מדגם; מה שלא ידוע מסומן כלא ידוע. תשואת העיר מחושבת כשכר דירה ממוצע כפול 12 חלקי המחיר החציוני; מדד התשואה של צינור הנתונים מבוסס אחרת ומוצג בנפרד.</p>
        </div>
        <p class="muted">Cap rate is net operating income ÷ price (before the mortgage); gross yield is rent × 12 ÷ price before costs; cash-on-cash is year-1 cash flow ÷ cash in; IRR is only as good as your exit assumptions; break-even is where year-1 cash flow is zero. Defaults are illustrative, not advice, an appraisal or a forecast.</p>
      </details>
      <div id="an-body"></div>
    </section>`);
    $("#an-town").addEventListener("change", (e) => { location.hash = `#/analyst?tab=${tab}&t=${e.target.value}`; });
    const body = $("#an-body");

    if (tab === "analyse") {
      body.innerHTML = `<div class="stack">
        <section class="card"><h2 class="card-title">Deal calculator · <span lang="he" dir="rtl">מחשבון עסקה</span></h2>${calcFormHTML(inp)}
          <div id="an-deal-out" aria-live="polite"></div><div id="an-sens"></div>
          <p><button class="btn ghost" type="button" id="an-csv">Download calculator CSV</button>
          <button class="btn ghost" type="button" id="an-copy">Copy shareable link</button> <span class="muted" id="an-copy-out" aria-live="polite"></span></p>
        </section>
        <section class="card"><h2 class="card-title">Comparable closed sales · <span lang="he" dir="rtl">עסקאות סגורות דומות</span> — ${nameBoth(town)}</h2><div id="an-comps"><p class="muted">Loading closed deals…</p></div></section>
        <section class="card"><h2 class="card-title">Yield view · <span lang="he" dir="rtl">תשואה לפי עיר</span></h2>${yieldViewHTML()}</section>
        <section class="card"><h2 class="card-title">Momentum · <span lang="he" dir="rtl">מומנטום</span> — ${nameBoth(town)}</h2>${momentumHTML(code)}</section>
        <section class="card"><h2 class="card-title">Risk card · <span lang="he" dir="rtl">כרטיס סיכון</span> — ${nameBoth(town)}</h2>${riskCardHTML(code)}</section>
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
          ...CALC_FIELDS.map(([, key, label]) => [label, cur[key], "your assumption"]),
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
        try { await navigator.clipboard.writeText(location.href); $("#an-copy-out").textContent = "Link copied — it carries these inputs."; }
        catch (_) { $("#an-copy-out").textContent = "Copy the address bar link — it carries these inputs."; }
      });
      compsBlock(code, nameEn(town));
    }

    if (tab === "compare") {
      let props = null;
      try { props = JSON.parse(params.get("props") || "null"); } catch (_) { props = null; }
      if (!Array.isArray(props) || !props.length) {
        props = [
          { name: plainName(town) + " median", price: inp.price, rent: inp.rentMonthly, eq: 25, rate: 4.5 },
          { name: "Example property B (illustrative — edit or clear)", price: 1500000, rent: 5000, eq: 25, rate: 4.5 },
          { name: "", price: "", rent: "", eq: 25, rate: 4.5 },
          { name: "", price: "", rent: "", eq: 25, rate: 4.5 },
        ];
      }
      body.innerHTML = `<div class="stack">
        <section class="card"><h2 class="card-title">Buy vs rent + invest · <span lang="he" dir="rtl">לקנות מול לשכור ולהשקיע</span></h2>
          <p class="muted"><strong>Framing:</strong> you live in this same home either way, at this same rent. Buying: your initial cash is spent on the home, each year you pay the mortgage and running costs instead of rent (if you let it instead, the tenant's rent comes in and your own rent for an equivalent home goes out — vacancy and management only apply in that reading, so set them to zero if you would live in it), and at exit you hold the net sale proceeds. Renting: the initial cash stays invested at your alternative return and you pay the rent each year. The rent is counted exactly once on each side — never added to buying and also subtracted from renting. Both sides' yearly flows are compounded at your alternative return to the exit year. Ignores tax on investment gains and on rent. <span lang="he" dir="rtl">המסגרת: גרים באותו בית ובאותו שכר דירה בשני המקרים. שכר הדירה נספר פעם אחת בלבד בכל צד. אם תגורו בבית בעצמכם, אפסו תקופות ללא שוכר ודמי ניהול.</span></p>
          ${calcFormHTML(inp)}
          <form class="form" id="an-alt-form" style="margin-top:10px"><label class="field">Alternative investment return, % a year (your assumption)${he("תשואה חלופית")}<input type="number" id="an-alt" step="0.1" value="${inp.alternativeReturnPct}"></label></form>
          <div id="an-bvr-out" aria-live="polite"></div>
        </section>
        <section class="card"><h2 class="card-title">Compare 2–4 properties · <span lang="he" dir="rtl">השוואת נכסים</span></h2>
          ${DEFAULTS_NOTE}
          <p class="muted">Your figures only — nothing here is a listing. The second row starts as a clearly labelled <strong>example</strong> (illustrative figures, not a real property); edit it or clear its price to drop it. Shared assumptions from the form above (vacancy, costs, growth, exit) apply to each row; price, rent, equity and rate are per property. The link carries the rows. <span lang="he" dir="rtl">השורה השנייה היא דוגמה להמחשה בלבד, לא נכס אמיתי — ערכו או מחקו אותה.</span></p>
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
          ? `<div class="note calm">Fill in at least two properties (price above zero) to compare them side by side.</div>`
          : `<div class="table-wrap"><table><thead><tr><th scope="col">Property</th><th scope="col" class="num">Cap rate</th><th scope="col" class="num">Gross yield</th><th scope="col" class="num">Cash-on-cash yr 1</th><th scope="col" class="num">Monthly cash flow</th><th scope="col" class="num">IRR to exit</th><th scope="col" class="num">Cash in</th></tr></thead>
             <tbody>${rows.map(({ p, d }) => `<tr><td>${esc(p.name || "Property")}</td><td class="num">${pct2(d.capRatePct)}</td><td class="num">${pct2(d.grossYieldPct)}</td><td class="num">${pct2(d.cashOnCashPct)}</td><td class="num">${signedIls(d.monthlyCashFlow)}</td><td class="num">${d.irrPct == null ? "no IRR" : pct2(d.irrPct)}</td><td class="num">${ils(d.initialCash)}</td></tr>`).join("")}</tbody></table></div>`;
      };
      const paint = () => {
        const cur = readCalc($("#an-calc"), inp);
        cur.alternativeReturnPct = Number($("#an-alt").value) || 0;
        const d = A.deal(cur);
        const bvr = A.buyVsRent(cur);
        $("#an-bvr-out").innerHTML = `<div class="an-verdict" role="status"><strong>Verdict on your inputs: ${bvr.difference >= 0 ? "buying ends ahead by" : "renting + investing ends ahead by"} ${ils(Math.abs(bvr.difference))} over ${bvr.holdYears} years.</strong> <span lang="he" dir="rtl">המסקנה לפי הנתונים שהזנתם בלבד.</span></div>
        <div class="stats">
          <div class="stat"><div class="label">Buy: net position at exit${he("קנייה")}</div><div class="value num">${signedIls(bvr.buyWealth)}</div><div class="sub">net sale plus yearly flows after mortgage, costs and the rent you no longer pay, compounded at ${cur.alternativeReturnPct}%</div></div>
          <div class="stat"><div class="label">Rent + invest: net position at exit${he("שכירות והשקעה")}</div><div class="value num">${signedIls(bvr.rentWealth)}</div><div class="sub">initial cash ${ils(d.initialCash)} invested at ${cur.alternativeReturnPct}%, less the rent paid each year</div></div>
          <div class="stat"><div class="label">Buy minus rent${he("ההפרש")}</div><div class="value num ${bvr.difference >= 0 ? "up" : "down"}">${signedIls(bvr.difference)}</div><div class="sub">over ${bvr.holdYears} years, on your assumptions — rent counted once on each side</div></div>
        </div>${sensitivityHTML(cur)}`;
        paintProps(cur);
        syncAnalystUrl(tab, code, cur, { props: JSON.stringify(props) });
        return cur;
      };
      $("#an-props").innerHTML = props.map((p, i) => `<form class="form an-prop" data-i="${i}" style="margin-bottom:10px">
          <label class="field">Name${he("שם")}<input type="text" name="name" value="${esc(p.name)}" placeholder="Property ${i + 1}"></label>
          <label class="field">Price, ₪${he("מחיר")}<input type="text" inputmode="numeric" autocomplete="off" data-money="1" name="price" value="${fmtMoney(p.price)}" placeholder="e.g. 1,500,000"></label>
          <label class="field">Rent, ₪/month${he("שכר דירה")}<input type="text" inputmode="numeric" autocomplete="off" data-money="1" name="rent" value="${fmtMoney(p.rent)}" placeholder="e.g. 5,000"></label>
          <label class="field">Equity, %${he("הון עצמי")}<input type="number" name="eq" min="0" max="100" step="1" value="${p.eq}"></label>
          <label class="field">Rate, %${he("ריבית")}<input type="number" name="rate" min="0" max="20" step="0.05" value="${p.rate}"></label>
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
          ? `<div class="note calm">Nothing saved yet. Add the town above, or pick another town and add it.</div>`
          : `<div class="table-wrap"><table class="an-compact"><thead><tr><th scope="col">Town</th><th scope="col" class="num">Median ₪/m²</th><th scope="col" class="num">Gross yield (rent×12÷median)</th><th scope="col" class="num">1-year change</th><th scope="col" class="num">Since saved</th><th scope="col">Saved</th><th scope="col"></th></tr></thead>
             <tbody>${rows.map(({ w, t, r, since }) => `<tr>
               <td><a href="#/town/${t.code}">${nameBoth(t)}</a><div class="muted" style="font-size:.85rem">${t.ppm_year} · n=${num(t.clean_sales)} sales</div></td>
               <td class="num">${ils(t.ppm)}</td>
               <td class="num">${(() => { const gy = grossYieldPct(r && r.rent, t.price); return gy == null ? "—" : gy.toFixed(2) + "%"; })()}${r && r.yield != null ? `<div class="muted" style="font-size:.82rem">pipeline index ${r.yield.toFixed(2)}%</div>` : ""}</td>
               <td class="num ${pctClass(t.chg_1y)}">${pct(t.chg_1y)}</td>
               <td class="num ${pctClass(since)}">${pct(since)}</td>
               <td>${esc(String(w.savedAt || "").slice(0, 10))}</td>
               <td><button class="btn ghost" type="button" data-unwatch="${t.code}">Remove</button></td></tr>`).join("")}</tbody></table></div>
             <p class="muted">Median ₪/m² and 1-year change: Tax Authority closed deals, ${S.meta.latest_full_year}. Gross yield: average rent (last 12 months, reported contracts, sample size not published in the bundled file) × 12 ÷ median price — the same definition as the yield view; the pipeline yield index under it is a different basis and is not ranked. "Since saved" compares today's bundled median with the median stored when you saved it — checked only when you open this page. There are no alerts and no account; push alerts wait on accounts being approved.</p>`;
        document.querySelectorAll("[data-unwatch]").forEach((b) => b.addEventListener("click", () => {
          saveWatch(watchItems().filter((x) => String(x.code) !== b.dataset.unwatch));
          paintWatch();
        }));
      };
      body.innerHTML = `<section class="card"><h2 class="card-title">Watchlist (this device only) · <span lang="he" dir="rtl">רשימת מעקב</span></h2>
        <p class="muted">Saved in this browser's local storage. No account, nothing sent anywhere, no alerts — the list is checked against the bundled figures each time you open this page. <span lang="he" dir="rtl">נשמר במכשיר הזה בלבד, בלי חשבון ובלי התראות.</span></p>
        <p><button class="btn" type="button" id="an-watch-add">Add ${nameEn(town)}</button>
        <button class="btn ghost" type="button" id="an-watch-csv">Download watchlist CSV</button></p>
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
    setTitle("About the data");
    const m = S.meta;
    render(`
      <section class="wrap prose">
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
        <p>A town figure is published from 5 clean sales in the year, but it is only called reliable at ${RELIABLE_MIN_SALES} or more sales — the same gate the analyst views use. Below that the figure stays visible, flagged as based on only a few sales, because a handful of unusual sales can move a median a long way. Each town page also shows the middle half of its sales (25th to 75th percentile) so the spread is visible, not just the middle. Places under 5 sales show a figure only for reference, and they are not ranked. The ${esc(String(m.latest_full_year))} figure is the latest full year. The ${m.ytd_year} figure covers the months so far and can move as more deals are recorded.</p>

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
        <p>Floor bands come from the GovMap deal layer as served on over.org.il; no reuse terms for that layer are stated here, so check with the official source before reusing it.</p>
      </section>`);
  }

  function notFound() {
    setActive("");
    setTitle("Not found");
    render(`<section class="wrap"><h1>We could not find that place</h1><p class="muted">Try the search box at the top, or <a href="#/">go to the map</a>.</p></section>`);
  }

  /* ---------- routing and search ---------- */
  function addHoodOptions() {
    const dl = $("#town-list");
    if (!dl || !S.hoods || dl.dataset.hoodsAdded) return;
    dl.dataset.hoodsAdded = "1";
    dl.insertAdjacentHTML("beforeend", placeIndex().filter((e) => e.kind === "hood").sort((a, b) => a.he.localeCompare(b.he, "he"))
      .map((e) => `<option value="${esc(e.label)}">${esc(e.he)}</option>`).join(""));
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
      if (statusEl) statusEl.textContent = "Searching neighbourhoods…";
      ensureLazy(["hoods"]).then(() => goToTown(value, statusEl))
        .catch(() => { if (statusEl) statusEl.textContent = "Neighbourhood search did not load. Try a town name, or search again."; });
      return;
    }
    if (statusEl) statusEl.textContent = "No town or neighbourhood matches that name. Pick one from the list.";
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
    render(`<section class="wrap" aria-busy="true"><h1>${esc(title)}</h1><p class="muted" role="status">Loading figures…</p></section>`);
    ensureLazy(names).then(() => {
      if (seq === routeSeq && location.hash === hash) renderFn();
    }, () => {
      if (seq !== routeSeq || location.hash !== hash) return;
      render(`<section class="wrap"><h1>${esc(title)}</h1><div class="note" role="alert"><p>These figures did not load. Check your connection, then try again.</p><p><button class="btn" type="button" id="lazy-retry">Try again</button></p></div></section>`);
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
    if (head === "town" && parts[1]) {
      const t = S.byCode.get(parts[1]);
      return gatedRoute(seq, ["series", "hoods", "amenities", "hoodExtra"], t ? plainNameIso(t) : "Town", () => townPage(parts[1]));
    }
    if (head === "streets") return gatedRoute(seq, ["hoods"], "Hot streets", () => streetsPage(params));
    if (head === "rankings") return rankingsPage(params);
    if (head === "compare") return gatedRoute(seq, ["series"], "Compare towns", () => comparePage(params));
    if (head === "estimate") return estimatePage(params);
    if (head === "analyst") return gatedRoute(seq, ["series"], "Investment analysis", () => analystPage(params));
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
      alertBox.innerHTML = `<div class="note"><h1>Sale prices did not load</h1><p>Check your connection, then try again. The summary below is the last published figure. The figures come from Israel Tax Authority deal records; the official source is <a href="https://www.nadlan.gov.il/" target="_blank" rel="noopener noreferrer">nadlan.gov.il</a>.</p><p class="muted">${esc(err.message)}</p><p><button class="btn" type="button" id="load-retry">Try again</button></p></div>`;
      main.prepend(alertBox);
      const retry = $("#load-retry");
      if (retry) retry.addEventListener("click", () => location.reload());
      return;
    }
    const dl = $("#town-list");
    dl.innerHTML = S.towns.filter((t) => t.ppm != null).sort((a, b) => plainName(a).localeCompare(plainName(b)))
      .map((t) => `<option value="${esc(plainName(t))}">${esc(t.he)}</option><option value="${esc(t.he)}">${esc(plainName(t))}</option>`).join("");
    addHoodOptions();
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

  wireMenu();
  new MutationObserver((records) => {
    if (records.some((r) => [...r.addedNodes].some((n) => n.nodeType === 1 && (n.classList.contains("table-wrap") || n.querySelector(".table-wrap"))))) labelScrollableTables(document);
  }).observe(document.body, { childList: true, subtree: true });
  init();
})();
