/* Nadlan: static site. Data comes from ../data/*.json, built by tools/build_data.py.
   No server, no tracking, no map tiles from a third party (maps draw on a plain background). */
(() => {
  "use strict";

  const RAMP = ["#e7f0ec", "#9fc7bd", "#3f8d85", "#0b4a4f"];
  const SERIES_COLORS = ["#0b4a4f", "#b3562b", "#6b4fa0", "#8a7a1c"];
  const BLANK_STYLE = {
    version: 8,
    sources: {},
    layers: [{ id: "bg", type: "background", paint: { "background-color": "#efe9dd" } }],
  };
  const ISRAEL_BOUNDS = [[34.2, 29.45], [35.95, 33.35]];

  const S = { meta: null, towns: [], byCode: new Map(), series: {}, national: [], nationalByYear: new Map(), hoods: null, maps: [], scale: null };

  /* ---------- helpers ---------- */
  const $ = (sel, root = document) => root.querySelector(sel);
  const esc = (s) => String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
  const ils = (n) => (n == null ? "—" : "₪" + Math.round(n).toLocaleString("en-US"));
  const num = (n) => (n == null ? "—" : Math.round(n).toLocaleString("en-US"));
  const pct = (p) => (p == null ? "—" : `${p > 0 ? "+" : ""}${p.toLocaleString("en-US", { maximumFractionDigits: 1 })}%`);
  const pctClass = (p) => (p == null ? "" : p > 0 ? "up" : p < 0 ? "down" : "");
  const isCurrent = (t) => t.reliable && t.ppm_year === S.meta.latest_full_year;
  const nameEn = (t) => (t.en ? esc(t.en) : `<bdi dir="rtl">${esc(t.he)}</bdi>`);
  const nameBoth = (t) => (t.en ? `${esc(t.en)} <span class="muted"><bdi dir="rtl">${esc(t.he)}</bdi></span>` : `<bdi dir="rtl">${esc(t.he)}</bdi>`);
  const plainName = (t) => t.en || t.he;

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
  const NO_DATA = "#cfc8b8";

  function setTitle(text) { document.title = text ? `${text} · Nadlan` : "Nadlan · What homes in Israel sold for"; }

  /* ---------- data ---------- */
  async function load() {
    const get = (p) => fetch(p).then((r) => { if (!r.ok) throw new Error(p + " " + r.status); return r.json(); });
    const [meta, towns, series, national, hoods] = await Promise.all([
      get("data/meta.json"), get("data/towns.json"), get("data/series.json"), get("data/national.json"), get("data/hoods.geojson"),
    ]);
    S.meta = meta;
    S.towns = towns;
    towns.forEach((t) => S.byCode.set(String(t.code), t));
    S.series = series;
    S.national = national.series;
    national.series.forEach((r) => S.nationalByYear.set(r.year, r));
    S.hoods = hoods;

    const vals = towns.filter(isCurrent).map((t) => t.ppm).sort((a, b) => a - b);
    const q = (p) => vals[Math.floor(p * (vals.length - 1))];
    S.scale = { lo: q(0.03), hi: q(0.97) };
  }

  const natRow = (y) => S.nationalByYear.get(y);
  const latestNat = () => natRow(S.meta.latest_full_year);

  /* ---------- maps ---------- */
  function newMap(el, opts) {
    const map = new maplibregl.Map({
      container: el, style: BLANK_STYLE, attributionControl: false, dragRotate: false, pitchWithRotate: false,
      ...opts,
    });
    map.addControl(new maplibregl.NavigationControl({ showCompass: false }), "top-right");
    S.maps.push(map);
    return map;
  }

  function townMap(el) {
    const pts = S.towns.filter((t) => t.lat != null && t.lon != null && t.ppm != null).map((t) => ({
      type: "Feature",
      properties: { code: String(t.code), name: plainName(t), ppm: t.ppm, color: isCurrent(t) ? rampColor(t.ppm) : NO_DATA, r: isCurrent(t) ? 1 : 0 },
      geometry: { type: "Point", coordinates: [t.lon, t.lat] },
    }));
    const map = newMap(el, { bounds: ISRAEL_BOUNDS, fitBoundsOptions: { padding: 18 } });
    const pop = new maplibregl.Popup({ closeButton: false, closeOnClick: false, offset: 10 });
    map.on("load", () => {
      map.addSource("towns", { type: "geojson", data: { type: "FeatureCollection", features: pts } });
      map.addLayer({
        id: "towns", type: "circle", source: "towns",
        paint: {
          "circle-radius": ["interpolate", ["linear"], ["zoom"], 6, 3.5, 8, 5, 10, 8],
          "circle-color": ["get", "color"],
          "circle-stroke-width": 0.8, "circle-stroke-color": "#fffdf8", "circle-opacity": 0.95,
        },
      });
      map.on("mouseenter", "towns", (e) => {
        map.getCanvas().style.cursor = "pointer";
        const p = e.features[0].properties;
        const t = S.byCode.get(p.code);
        const txt = `<strong>${esc(p.name)}</strong><br>${ils(t.ppm)}/m² · ${t.ppm_year}${isCurrent(t) ? "" : " · few sales"}`;
        pop.setLngLat(e.lngLat).setHTML(txt).addTo(map);
      });
      map.on("mouseleave", "towns", () => { map.getCanvas().style.cursor = ""; pop.remove(); });
      map.on("click", "towns", (e) => { location.hash = `#/town/${e.features[0].properties.code}`; });
    });
    return map;
  }

  function hoodMap(el, t, onSelect) {
    const feats = S.hoods.features.filter((f) => f.properties.code === t.code);
    const vals = feats.map((f) => f.properties.ppm).sort((a, b) => a - b);
    const local = { lo: vals[Math.floor(0.05 * (vals.length - 1))], hi: vals[Math.ceil(0.95 * (vals.length - 1))] };
    const fc = {
      type: "FeatureCollection",
      features: feats.map((f) => ({ ...f, properties: { ...f.properties, color: rampColor(f.properties.ppm, local.hi > local.lo ? local : S.scale) } })),
    };
    let bounds = null;
    feats.forEach((f) => {
      const walk = (c) => { if (typeof c[0] === "number") { const [x, y] = c; if (!bounds) bounds = [[x, y], [x, y]]; else { bounds[0][0] = Math.min(bounds[0][0], x); bounds[0][1] = Math.min(bounds[0][1], y); bounds[1][0] = Math.max(bounds[1][0], x); bounds[1][1] = Math.max(bounds[1][1], y); } } else c.forEach(walk); };
      walk(f.geometry.coordinates);
    });
    const map = newMap(el, { bounds: bounds || undefined, fitBoundsOptions: { padding: 24, maxZoom: 15 } });
    map.on("load", () => {
      map.addSource("hoods", { type: "geojson", data: fc });
      map.addLayer({ id: "hoods-fill", type: "fill", source: "hoods", paint: { "fill-color": ["get", "color"], "fill-opacity": 0.86 } });
      map.addLayer({ id: "hoods-line", type: "line", source: "hoods", paint: { "line-color": "#fffdf8", "line-width": 0.8 } });
      map.addLayer({ id: "hoods-sel", type: "line", source: "hoods", filter: ["==", ["get", "id"], "__none__"], paint: { "line-color": "#1f1d1a", "line-width": 2.6 } });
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

  function lineChart({ series, band, x0, x1, width = 760, height = 300, yFmt = kfmt }) {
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
    const yrStep = (x1 - x0) > 20 ? 5 : 2;
    for (let y = Math.ceil(x0 / yrStep) * yrStep; y <= x1; y += yrStep) {
      parts.push(`<text x="${X(y)}" y="${H - 6}" text-anchor="middle">${y}</text>`);
    }
    if (band) {
      const top = band.filter((p) => p[2] != null).map((p) => `${X(p[0]).toFixed(1)},${Y(p[2]).toFixed(1)}`);
      const bot = band.filter((p) => p[1] != null).reverse().map((p) => `${X(p[0]).toFixed(1)},${Y(p[1]).toFixed(1)}`);
      if (top.length && bot.length) parts.push(`<path d="M${top.join("L")}L${bot.join("L")}Z" fill="#0b4a4f" fill-opacity=".09"/>`);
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
    document.querySelectorAll("nav a").forEach((a) => {
      if (a.dataset.nav === name) a.setAttribute("aria-current", "page"); else a.removeAttribute("aria-current");
    });
  }

  function render(html) {
    S.maps.forEach((m) => { try { m.remove(); } catch (_) {} });
    S.maps = [];
    S.hoodMap = null;
    S.homeMap = null;
    const main = $("#main");
    main.innerHTML = html;
    main.focus({ preventScroll: true });
    window.scrollTo(0, 0);
  }

  function homePage() {
    setTitle("");
    setActive("");
    const L = latestNat(), P = natRow(S.meta.latest_full_year - 1);
    const chg = L && P ? (L.median_ppm / P.median_ppm - 1) * 100 : null;
    const hist = S.national.filter((r) => r.median_ppm != null).map((r) => [r.year, r.median_ppm, r.p25_ppm, r.p75_ppm]);
    const cur = S.towns.filter(isCurrent);
    const top = [...cur].sort((a, b) => b.ppm - a.ppm).slice(0, 8);
    const risers = cur.filter((t) => t.chg_5y != null).sort((a, b) => b.chg_5y - a.chg_5y).slice(0, 8);
    const listRow = (t, val) => `<li><a href="#/town/${t.code}">${nameBoth(t)}</a><span class="num">${val}</span></li>`;
    render(`
      <section class="wrap hero" aria-labelledby="h1">
        <h1 id="h1">What homes in Israel sold for</h1>
        <p class="lede">Median price per square metre for every town and neighbourhood with enough sales, built from the Tax Authority's public deal records. Click the map, or search for a place.</p>
        <form class="search-big" id="hero-form" role="search">
          <label class="sr" for="hero-input">Search a town</label>
          <input id="hero-input" list="town-list" placeholder="Search a town, e.g. Haifa or חיפה" autocomplete="off">
          <button class="btn" type="submit">Go</button>
        </form>
      </section>
      <section class="wrap">
        <div class="stats">
          <div class="stat"><div class="label">Median price per m², ${S.meta.latest_full_year}</div><div class="value num">${ils(L.median_ppm)}</div><div class="sub ${pctClass(chg)}">${pct(chg)} on ${S.meta.latest_full_year - 1} · all of Israel</div></div>
          <div class="stat"><div class="label">Median sale price, ${S.meta.latest_full_year}</div><div class="value num">${ils(L.median_price)}</div><div class="sub">median typical size ${num(L.median_area)} m²</div></div>
          <div class="stat"><div class="label">Clean sales, ${S.meta.latest_full_year}</div><div class="value num">${num(L.clean_sales)}</div><div class="sub">after removing partial shares and non-homes</div></div>
          <div class="stat"><div class="label">Towns with a reliable figure</div><div class="value num">${num(S.meta.towns_reliable_full_year)}</div><div class="sub">at least 5 clean sales in ${S.meta.latest_full_year}</div></div>
        </div>
      </section>
      <section class="wrap block" aria-labelledby="map-h">
        <div class="row-head"><h2 id="map-h">Towns across Israel</h2><span class="muted">Dots coloured by median ₪/m², ${S.meta.latest_full_year}. Grey = too few sales.</span></div>
        <div class="map tall" id="country-map" role="region" aria-label="Map of towns, coloured by price per square metre"></div>
        <div class="legend"><span>Lower</span><span class="ramp" aria-hidden="true"></span><span>Higher</span><span class="dot" style="background:${NO_DATA};margin-inline-start:14px"></span><span>too few sales to rank</span></div>
      </section>
      <section class="wrap block grid2">
        <div class="card">
          <h2>National price per m²</h2>
          <p class="muted">Median with the middle half of sales shaded, ${hist[0][0]} to ${S.meta.latest_full_year}.</p>
          ${lineChart({ series: [{ name: "Median", color: "#0b4a4f", pts: hist.map((h) => [h[0], h[1]]), dots: true }], band: hist.map((h) => [h[0], h[2], h[3]]), x0: hist[0][0], x1: S.meta.latest_full_year })}
        </div>
        <div class="card">
          <h2>Highest price per m²</h2>
          <p class="muted">Towns with a reliable ${S.meta.latest_full_year} figure.</p>
          <ol class="top-list">${top.map((t, i) => `<li><span><span class="rank">${i + 1}</span><a href="#/town/${t.code}">${nameBoth(t)}</a></span><span class="num">${ils(t.ppm)}</span></li>`).join("")}</ol>
          <p style="margin-top:14px"><a href="#/rankings?sort=ppm_desc">All rankings →</a></p>
        </div>
      </section>
      <section class="wrap block card" style="margin-bottom:0">
        <h2>Biggest rises over five years</h2>
        <p class="muted">Median ₪/m² in ${S.meta.latest_full_year} compared with ${S.meta.latest_full_year - 5}, reliable towns only.</p>
        <ol class="top-list grid3" style="display:grid;grid-template-columns:repeat(auto-fit,minmax(260px,1fr));gap:0 28px">${risers.map((t, i) => `<li><span><span class="rank">${i + 1}</span><a href="#/town/${t.code}">${nameBoth(t)}</a></span><span class="num up">${pct(t.chg_5y)}</span></li>`).join("")}</ol>
      </section>
    `);
    $("#hero-form").addEventListener("submit", (e) => { e.preventDefault(); goToTown($("#hero-input").value); });
    S.homeMap = townMap($("#country-map"));
  }

  function townPage(code) {
    const t = S.byCode.get(code);
    if (!t) return notFound();
    setActive("");
    setTitle(plainName(t));
    const yr = t.ppm_year;
    const nat = natRow(yr);
    const vsNat = t.ppm != null && nat ? (t.ppm / nat.median_ppm - 1) * 100 : null;
    const rows = S.series[code] || [];
    const tcs = rows.filter((r) => r[1] != null);
    const natPts = S.national.filter((r) => r.median_ppm != null && r.year >= 2000).map((r) => [r.year, r.median_ppm]);
    const hoods = S.hoods.features.filter((f) => f.properties.code === t.code).sort((a, b) => b.properties.ppm - a.properties.ppm);
    const flagged = !isCurrent(t);
    render(`
      <section class="wrap">
        <p class="crumbs"><a href="#/">Map</a> / ${t.district ? `${esc(t.district_en || t.district)} / ` : ""}${nameEn(t)}</p>
        <div class="title">
          <div>
            <h1>${nameBoth(t)}</h1>
            <p class="sub">${t.district ? esc(t.district_en || t.district) : ""}${t.subdistrict && t.subdistrict !== t.district ? " · " + esc(t.subdistrict) : ""}</p>
          </div>
          <a class="btn ghost" href="#/compare?c=${t.code}">Compare with another town</a>
        </div>
        ${flagged ? `<p class="note" style="margin-top:14px">${t.ppm == null ? "No median price is published for this town." : `Too few sales in ${yr} to rank this town (fewer than 5 clean sales). The figure below is shown for reference only.`}</p>` : ""}
        <div class="stats">
          <div class="stat"><div class="label">Median price per m², ${yr}</div><div class="value num">${ils(t.ppm)}</div><div class="sub">middle half ${ils(t.p25_ppm)} to ${ils(t.p75_ppm)}</div></div>
          <div class="stat"><div class="label">Median sale price, ${yr}</div><div class="value num">${ils(t.price)}</div><div class="sub">typical size ${num(t.area)} m²</div></div>
          <div class="stat"><div class="label">Change, ${yr - 1} to ${yr}</div><div class="value ${pctClass(t.chg_1y)}">${pct(t.chg_1y)}</div><div class="sub">median ₪/m², year on year</div></div>
          <div class="stat"><div class="label">Change over five years</div><div class="value ${pctClass(t.chg_5y)}">${pct(t.chg_5y)}</div><div class="sub">${yr - 5} to ${yr}, median ₪/m²</div></div>
          <div class="stat"><div class="label">Against the national median</div><div class="value ${pctClass(vsNat)}">${pct(vsNat)}</div><div class="sub">${yr} · all of Israel ${ils(nat ? nat.median_ppm : null)}/m²</div></div>
          <div class="stat"><div class="label">Clean sales, ${yr}</div><div class="value num">${num(t.clean_sales)}</div><div class="sub">${t.ytd_ppm != null ? `${S.meta.ytd_year} so far: ${ils(t.ytd_ppm)}/m²` : "homes only, full sales"}</div></div>
        </div>
      </section>
      <section class="wrap block card">
        <div class="row-head"><h2>Price per m² over time</h2><div class="legend-line"><span style="--c:#0b4a4f">${esc(t.en || t.he)}</span><span style="--c:#b3562b">Israel</span></div></div>
        ${lineChart({
          series: [
            { name: plainName(t), color: "#0b4a4f", pts: tcs.map((r) => [r[0], r[1]]).filter((p) => p[0] >= 2000), dots: true },
            { name: "Israel", color: "#b3562b", width: 1.8, pts: natPts },
          ],
          x0: 2000, x1: S.meta.ytd_year,
        })}
        ${tcs.length < 4 ? `<p class="muted">Few years have enough sales here to draw a long line.</p>` : ""}
      </section>
      <section class="wrap block">
        <div class="row-head"><h2>Neighbourhoods</h2><span class="muted">Shaded by median ₪/m², last 12 months. Click one to see it.</span></div>
        ${hoods.length ? `
        <div class="grid2">
          <div><div class="map" id="hood-map" role="region" aria-label="Map of neighbourhoods in ${esc(plainName(t))}"></div>
            <div class="legend"><span>${ils(hoods[hoods.length - 1].properties.ppm)}</span><span class="ramp" aria-hidden="true"></span><span>${ils(hoods[0].properties.ppm)}</span><span>· colours run within ${esc(plainName(t))}</span></div>
          </div>
          <div class="card hoodpanel" id="hood-panel" aria-live="polite">
            <p class="muted">Select a neighbourhood on the map, or pick one below.</p>
            <ol class="top-list" style="margin-top:8px">${hoods.slice(0, 12).map((f) => `<li><button class="chip" data-hood="${esc(f.properties.id)}" style="border:0;background:none;padding:4px 0;text-align:start;font:inherit;cursor:pointer;color:var(--ink)"><bdi dir="rtl">${esc(f.properties.hood)}</bdi></button><span class="num">${ils(f.properties.ppm)}</span></li>`).join("")}</ol>
          </div>
        </div>` : `<p class="muted">No neighbourhood map is published for this town. ${t.ppm != null ? "Its town-wide figure is shown above." : ""}</p>`}
      </section>
      <section class="wrap block">
        <details><summary>All years for ${esc(plainName(t))}</summary>
          <div class="table-wrap"><table><thead><tr><th>Year</th><th class="num">Median ₪/m²</th><th class="num">Median price</th><th class="num">Clean sales</th><th>Reliable</th></tr></thead><tbody>
            ${rows.slice().reverse().map((r) => `<tr><td>${r[0]}</td><td class="num">${ils(r[1])}</td><td class="num">${ils(r[2])}</td><td class="num">${num(r[3])}</td><td>${r[4] ? "yes" : "few sales"}</td></tr>`).join("") || `<tr><td colspan="5">No published years.</td></tr>`}
          </tbody></table></div>
        </details>
        <p class="muted" style="margin-top:12px">Based on declared sale prices for homes. Partial shares, parking, storage and business premises are left out. <a href="#/about">Method</a></p>
      </section>`);
    if (hoods.length) {
      const panel = $("#hood-panel");
      const show = (p) => {
        const f = hoods.find((h) => String(h.properties.id) === String(p.id));
        const pr = f ? f.properties : p;
        panel.innerHTML = `<h3><bdi dir="rtl">${esc(pr.hood)}</bdi></h3>
          <p class="muted">${esc(plainName(t))} · last 12 months</p>
          <dl class="kv"><dt>Median ₪/m²</dt><dd class="num">${ils(pr.ppm)}</dd><dt>Sales</dt><dd class="num">${num(pr.deals)}</dd><dt>vs town median</dt><dd class="num ${pctClass(t.ppm ? (pr.ppm / t.ppm - 1) * 100 : null)}">${t.ppm ? pct((pr.ppm / t.ppm - 1) * 100) : "—"}</dd></dl>`;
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

  function rankingsPage(params) {
    setActive("rankings");
    setTitle("Rankings");
    const districts = [...new Set(S.towns.filter(isCurrent).map((t) => t.district).filter(Boolean))].sort();
    const district = params.get("district") || "";
    const districtLabel = Object.fromEntries(S.towns.filter((t) => t.district).map((t) => [t.district, t.district_en || t.district]));
    const sort = params.get("sort") || "ppm_desc";
    const sorters = {
      ppm_desc: ["Highest ₪/m²", (a, b) => b.ppm - a.ppm],
      ppm_asc: ["Lowest ₪/m²", (a, b) => a.ppm - b.ppm],
      rise: ["Biggest five-year rise", (a, b) => (b.chg_5y ?? -1e9) - (a.chg_5y ?? -1e9)],
      fall: ["Biggest five-year fall", (a, b) => (a.chg_5y ?? 1e9) - (b.chg_5y ?? 1e9)],
      sales: ["Most sales", (a, b) => (b.clean_sales ?? 0) - (a.clean_sales ?? 0)],
    };
    const rows = S.towns.filter((t) => isCurrent(t) && (!district || t.district === district)).sort(sorters[sort] ? sorters[sort][1] : sorters.ppm_desc[1]);
    render(`
      <section class="wrap">
        <h1>Rankings</h1>
        <p class="lede muted" style="max-width:70ch">Towns with at least 5 clean sales in ${S.meta.latest_full_year}. Smaller places can swing a lot from one year to the next, so read the five-year change with care.</p>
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
          <table>
            <thead><tr><th>#</th><th>Town</th><th>District</th><th class="num">Median ₪/m²</th><th class="num">Median price</th><th class="num">Typical size</th><th class="num">1 year</th><th class="num">5 years</th><th class="num">Sales</th></tr></thead>
            <tbody>${rows.map((t, i) => { const small = (t.clean_sales || 0) < 20; const cls = (v) => (small ? "muted" : pctClass(v)); const tip = small ? ` title="Fewer than 20 sales: changes can swing a lot"` : ""; return `<tr><td>${i + 1}</td><td><a href="#/town/${t.code}">${nameBoth(t)}</a></td><td>${esc(t.district_en || t.district || "")}</td><td class="num">${ils(t.ppm)}</td><td class="num">${ils(t.price)}</td><td class="num">${num(t.area)} m²</td><td class="num ${cls(t.chg_1y)}"${tip}>${pct(t.chg_1y)}</td><td class="num ${cls(t.chg_5y)}"${tip}>${pct(t.chg_5y)}</td><td class="num">${num(t.clean_sales)}</td></tr>`; }).join("")}</tbody>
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
    const opt = (sel) => `<option value="">— none —</option>${withPrice.map((t) => `<option value="${t.code}" ${String(t.code) === sel ? "selected" : ""}>${esc(plainName(t))}</option>`).join("")}`;
    const chart = codes.length
      ? lineChart({
          series: codes.map((c, i) => {
            const t = S.byCode.get(c);
            return { name: plainName(t), color: colors[i], pts: (S.series[c] || []).filter((r) => r[1] != null && r[0] >= 2000).map((r) => [r[0], r[1]]), dots: true };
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
          <div class="legend-line">${codes.map((c, i) => `<span style="--c:${colors[i]}">${esc(plainName(S.byCode.get(c)))}</span>`).join("")}</div>
        </div>
        ${codes.length ? `<div class="table-wrap" style="margin-top:16px"><table>
          <thead><tr><th>Town</th><th>District</th><th class="num">₪/m² ${S.meta.latest_full_year}</th><th class="num">Median price</th><th class="num">Size</th><th class="num">1 year</th><th class="num">5 years</th><th>Reliable</th></tr></thead>
          <tbody>${codes.map((c) => { const t = S.byCode.get(c); return `<tr><td><a href="#/town/${t.code}">${nameBoth(t)}</a></td><td>${esc(t.district_en || t.district || "")}</td><td class="num">${ils(t.ppm)}</td><td class="num">${ils(t.price)}</td><td class="num">${num(t.area)} m²</td><td class="num ${pctClass(t.chg_1y)}">${pct(t.chg_1y)}</td><td class="num ${pctClass(t.chg_5y)}">${pct(t.chg_5y)}</td><td>${isCurrent(t) ? "yes" : "few sales"}</td></tr>`; }).join("")}</tbody>
        </table></div>` : ""}
      </section>`);
    document.querySelectorAll("[data-cmp]").forEach((sel) => sel.addEventListener("change", () => {
      const vals = [...document.querySelectorAll("[data-cmp]")].map((s) => s.value).filter(Boolean);
      const uniq = [...new Set(vals)];
      location.hash = `#/compare${uniq.length ? "?c=" + uniq.join(",") : ""}`;
    }));
  }

  function estimatePage(params) {
    setActive("estimate");
    setTitle("Estimate a flat");
    const priced = S.towns.filter((t) => t.ppm != null && t.ppm_year === S.meta.latest_full_year).sort((a, b) => plainName(a).localeCompare(plainName(b)));
    const town = params.get("t") && S.byCode.has(params.get("t")) ? params.get("t") : "3000";
    const area = Number(params.get("a")) || 80;
    const built = params.get("b") || "";
    const isNew = params.get("n") === "1";
    const co = S.meta.hedonic.coefficients;
    render(`
      <section class="wrap">
        <h1>Estimate a flat</h1>
        <p class="lede muted" style="max-width:72ch">A rough figure from the town's median price per m² for ${S.meta.latest_full_year}, scaled for size, age and new builds using the coefficients from our price model. It does not know the street, floor, condition, parking or balcony, so treat it as a starting point, not a valuation.</p>
        <form class="form card" id="est" style="margin:18px 0">
          <label class="field">Town<select name="t">${priced.map((t) => `<option value="${t.code}" ${String(t.code) === town ? "selected" : ""}>${esc(plainName(t))}${isCurrent(t) ? "" : " (few sales)"}</option>`).join("")}</select></label>
          <label class="field">Size, m²<input type="number" name="a" min="20" max="400" step="1" value="${area}"></label>
          <label class="field">Year built (optional)<input type="number" name="b" min="1900" max="${S.meta.ytd_year}" step="1" value="${esc(built)}" placeholder="e.g. 1995"></label>
          <label class="field" style="grid-auto-flow:column;align-items:center;justify-content:start"><input type="checkbox" name="n" ${isNew ? "checked" : ""} style="width:auto"> New or still under construction</label>
          <button class="btn" type="submit">Estimate</button>
        </form>
        <div id="est-out"></div>
      </section>`);
    const out = $("#est-out");
    const calc = () => {
      const f = $("#est");
      const t = S.byCode.get(f.t.value);
      const A = clamp(Number(f.a.value) || 0, 20, 400);
      const by = Number(f.b.value);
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
            <p class="muted" style="margin:0">Estimated sale price for ${A} m² in ${esc(plainName(t))}</p>
            <p class="result num" style="margin:8px 0 2px">${ils(r(mid))}</p>
            <p class="result-range num" style="margin:0">Middle half of sales for this town: ${ils(r(lo))} to ${ils(r(hi))}</p>
            ${usingTown ? "" : `<div class="note" style="margin-top:12px">This town has too few sales in ${S.meta.latest_full_year} to give its own price, so the national median is used instead. Treat this as very rough.</div>`}
          </div>
          <div class="card">
            <h3>How the figure is made</h3>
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
      if (newFlat) q.set("n", "1");
      history.replaceState(null, "", `#/estimate?${q}`);
    };
    $("#est").addEventListener("input", calc);
    $("#est").addEventListener("change", calc);
    $("#est").addEventListener("submit", (e) => e.preventDefault());
    calc();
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

        <h2>Reliable figures</h2>
        <p>A town or neighbourhood is marked reliable when it has at least 5 clean sales in the year. Other places show a figure only for reference, and they are not ranked. The ${esc(String(m.latest_full_year))} figure is the latest full year. The ${m.ytd_year} figure covers the months so far and can move as more deals are recorded.</p>

        <h2>Neighbourhoods</h2>
        <p>Deal records give a parcel number, not a street address. Each parcel is placed inside a neighbourhood outline by its centre point, and neighbourhood figures use the last 12 months of sales. Neighbourhoods with too few sales have no figure.</p>

        <h2>Estimate a flat</h2>
        <p>The estimator uses a price model fitted to ${num(m.hedonic.n_deals)} sales (R² ${m.hedonic.r2}). The model finds associations: a bigger flat, a newer building or a town premium move the price in predictable ways, but it cannot see the street, floor, condition, parking or view. Use it as a starting point and check comparable sales before deciding anything.</p>
        <ul>${(m.hedonic.plain_language || []).map((p) => `<li>${esc(p)}</li>`).join("")}</ul>

        <h2>Limits</h2>
        <ul>
          <li>Median prices move a lot in small places. A single large development can shift a year.</li>
          <li>Declared prices may not match the final price paid.</li>
          <li>This is not an appraisal, a valuation, legal advice or investment advice.</li>
        </ul>

        <h2>Licence and attribution</h2>
        <p>Underlying data: Israel Tax Authority deal records, published on gov.il. Please credit the Tax Authority and link back when you reuse these figures.</p>
      </section>`);
  }

  function notFound() {
    setActive("");
    setTitle("Not found");
    render(`<section class="wrap"><h1>We could not find that place</h1><p class="muted">Try the search box at the top, or <a href="#/">go to the map</a>.</p></section>`);
  }

  /* ---------- routing and search ---------- */
  function goToTown(value) {
    const v = String(value || "").trim().toLowerCase();
    if (!v) return;
    const t = S.towns.find((x) => (x.en || "").toLowerCase() === v || x.he.trim().toLowerCase() === v)
      || S.towns.find((x) => (x.en || "").toLowerCase().startsWith(v) || x.he.trim().startsWith(value.trim()));
    if (t) location.hash = `#/town/${t.code}`;
    else alert("No town matches that name. Pick one from the list.");
  }

  function route() {
    const raw = location.hash.replace(/^#/, "") || "/";
    const [path, qs] = raw.split("?");
    const params = new URLSearchParams(qs || "");
    const parts = path.split("/").filter(Boolean);
    const head = parts[0] || "";
    if (head === "town" && parts[1]) return townPage(parts[1]);
    if (head === "rankings") return rankingsPage(params);
    if (head === "compare") return comparePage(params);
    if (head === "estimate") return estimatePage(params);
    if (head === "about") return aboutPage();
    if (head === "" ) return homePage();
    return notFound();
  }

  async function init() {
    try {
      await load();
    } catch (err) {
      $("#main").innerHTML = `<section class="wrap"><h1>Data did not load</h1><p class="muted">${esc(err.message)}</p></section>`;
      return;
    }
    const dl = $("#town-list");
    dl.innerHTML = S.towns.filter((t) => t.ppm != null).sort((a, b) => plainName(a).localeCompare(plainName(b)))
      .map((t) => `<option value="${esc(plainName(t))}">${esc(t.he)}</option>`).join("");
    $("#find-form").addEventListener("submit", (e) => { e.preventDefault(); goToTown($("#find-input").value); });
    window.addEventListener("hashchange", route);
    route();
  }

  init();
})();
