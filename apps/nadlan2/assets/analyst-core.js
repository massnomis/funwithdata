/* Nadlan Pro Analyst: pure calculations, no data of its own.
   Every input is either typed by the visitor or prefilled from the bundled
   Tax Authority / CBS files with its source, period and sample shown next
   to it on the page. Nothing here invents a listing, a rent or a forecast:
   growth, appreciation and tax/fees are the visitor's own assumptions.
   Loaded as a plain script in the browser (window.NadlanAnalyst) and
   required by the node-based tests. */
(function (root, factory) {
  "use strict";
  const api = factory();
  if (typeof module === "object" && module.exports) module.exports = api;
  root.NadlanAnalyst = api;
})(typeof self !== "undefined" ? self : this, function () {
  "use strict";

  const num = (v, dflt) => {
    const n = Number(v);
    return Number.isFinite(n) ? n : dflt;
  };
  const clamp = (x, a, b) => Math.min(b, Math.max(a, x));

  /* Monthly payment per shekel borrowed, amortising, fixed rate. */
  function paymentFactor(ratePct, termYears) {
    const n = Math.max(1, Math.round(num(termYears, 25) * 12));
    const r = num(ratePct, 0) / 100 / 12;
    if (r <= 0) return 1 / n;
    return r / (1 - Math.pow(1 + r, -n));
  }

  function loanBalance(loan, ratePct, termYears, monthsPaid) {
    const n = Math.max(1, Math.round(num(termYears, 25) * 12));
    const m = clamp(Math.round(monthsPaid), 0, n);
    if (m >= n || loan <= 0) return 0;
    const r = num(ratePct, 0) / 100 / 12;
    const pay = loan * paymentFactor(ratePct, termYears);
    if (r <= 0) return Math.max(0, loan - pay * m);
    return Math.max(0, loan * Math.pow(1 + r, m) - pay * ((Math.pow(1 + r, m) - 1) / r));
  }

  /* IRR of annual cash flows (cf[0] today). Bisection; null when the
     flows never change sign, so the page can say "no IRR" honestly. */
  function irr(cf) {
    if (!Array.isArray(cf) || cf.length < 2) return null;
    const npv = (r) => cf.reduce((s, c, i) => s + c / Math.pow(1 + r, i), 0);
    let lo = -0.99, hi = 10;
    if (npv(lo) * npv(hi) > 0) return null;
    for (let i = 0; i < 200; i++) {
      const mid = (lo + hi) / 2;
      if (npv(lo) * npv(mid) <= 0) hi = mid; else lo = mid;
    }
    return (lo + hi) / 2;
  }

  /* One rental deal. Percentages are plain numbers (4.5 means 4.5%).
     taxFeesPct is the visitor's own purchase-tax-plus-fees assumption as
     a share of price; the page labels the default an illustrative
     placeholder, never a statement of current tax law.
     Management is charged on collected rent; maintenance and insurance
     are fixed monthly amounts and are not grown. */
  function deal(inp) {
    const price = Math.max(0, num(inp.price, 0));
    const equityPct = clamp(num(inp.equityPct, 25), 0, 100);
    const ratePct = num(inp.ratePct, 4.5);
    const termYears = Math.max(1, num(inp.termYears, 25));
    const taxFeesPct = Math.max(0, num(inp.taxFeesPct, 0));
    const rent = Math.max(0, num(inp.rentMonthly, 0));
    const vacancyPct = clamp(num(inp.vacancyPct, 0), 0, 100);
    const fixedMonthly = Math.max(0, num(inp.maintenanceMonthly, 0)) + Math.max(0, num(inp.insuranceMonthly, 0));
    const mgmtPct = clamp(num(inp.managementPct, 0), 0, 100);
    const rentGrowthPct = num(inp.rentGrowthPct, 0);
    const exitYears = Math.max(1, Math.round(num(inp.exitYears, 10)));
    const appreciationPct = num(inp.appreciationPct, 0);
    const sellingCostsPct = clamp(num(inp.sellingCostsPct, 0), 0, 100);

    const equity = price * equityPct / 100;
    const loan = price - equity;
    const taxFees = price * taxFeesPct / 100;
    const initialCash = equity + taxFees;
    const monthlyPayment = loan * paymentFactor(ratePct, termYears);
    const debtService = monthlyPayment * 12;

    const noiForYear = (year) => {
      const gross = rent * 12 * Math.pow(1 + rentGrowthPct / 100, year - 1);
      const collected = gross * (1 - vacancyPct / 100);
      return collected * (1 - mgmtPct / 100) - fixedMonthly * 12;
    };
    const noi = noiForYear(1);
    const annualCashFlow = noi - debtService;

    const cf = [-initialCash];
    const years = [];
    for (let y = 1; y <= exitYears; y++) {
      const ds = y <= termYears ? debtService : 0;
      const flow = noiForYear(y) - ds;
      cf.push(flow);
      years.push({ year: y, noi: noiForYear(y), debtService: ds, cashFlow: flow });
    }
    const salePrice = price * Math.pow(1 + appreciationPct / 100, exitYears);
    const balanceAtExit = loanBalance(loan, ratePct, termYears, exitYears * 12);
    const netSale = salePrice * (1 - sellingCostsPct / 100) - balanceAtExit;
    cf[cf.length - 1] += netSale;
    years[years.length - 1].cashFlow += netSale;

    /* Break-even monthly rent: year-1 cash flow exactly zero. */
    const keep = (1 - vacancyPct / 100) * (1 - mgmtPct / 100);
    const breakEvenRent = keep > 0 ? (debtService + fixedMonthly * 12) / (12 * keep) : null;
    /* Break-even price at the same equity share: debt service scales
       with price, so solve NOI = price * (1-equity) * factor * 12. */
    const perShekel = (1 - equityPct / 100) * paymentFactor(ratePct, termYears) * 12;
    const breakEvenPrice = perShekel > 0 && noi > 0 ? noi / perShekel : null;

    return {
      price, equity, loan, taxFees, initialCash, monthlyPayment, debtService,
      noi, grossYieldPct: price > 0 ? rent * 12 / price * 100 : null,
      capRatePct: price > 0 ? noi / price * 100 : null,
      monthlyCashFlow: annualCashFlow / 12,
      annualCashFlow,
      cashOnCashPct: initialCash > 0 ? annualCashFlow / initialCash * 100 : null,
      irrPct: (() => { const r = irr(cf); return r == null ? null : r * 100; })(),
      breakEvenRent, breakEvenPrice,
      salePrice, balanceAtExit, netSale,
      totalProfit: cf.reduce((s, c) => s + c, 0),
      years, cashflows: cf,
    };
  }

  /* Cash-on-cash (%) for rent shifts (rows) against rate shifts (cols). */
  function sensitivity(inp, rentShiftsPct, rateShiftsPp) {
    return rentShiftsPct.map((rs) => ({
      rentShiftPct: rs,
      cells: rateShiftsPp.map((ds) => ({
        rateShiftPp: ds,
        cashOnCashPct: deal({
          ...inp,
          rentMonthly: num(inp.rentMonthly, 0) * (1 + rs / 100),
          ratePct: Math.max(0, num(inp.ratePct, 0) + ds),
        }).cashOnCashPct,
      })),
    }));
  }

  /* Buy versus rent + invest, over the exit horizon.
     Framing (stated on the page): you are housed in this same home
     either way, at this same rent. If you buy and let it, the tenant's
     rent comes in and your own rent for an equivalent home goes out;
     if you live in it, the rent is the rent you no longer pay. Either
     way the rent is counted exactly once on each side:
       buy wealth  = FV(deal cash flows - rent each year)
                     (initial cash is spent, so it is not still invested;
                      the last year's flow includes the net sale)
       rent wealth = FV(initial cash invested - rent each year)
     Yearly flows are compounded at the visitor's alternative return to
     the horizon, so neither side is flattered. The difference therefore
     equals FV(all deal cash flows including -initialCash) and the rent
     cancels in the difference -- it must never be added to the buy side
     AND subtracted from the rent side (that double-counts it).
     Vacancy/management only bite in the let-it reading; an owner-
     occupier should set them to zero (the page says so). */
  function buyVsRent(inp) {
    const d = deal(inp);
    const alt = num(inp.alternativeReturnPct, 4) / 100;
    const hold = d.years.length;
    const grow = (amount, year) => amount * Math.pow(1 + alt, hold - year);
    const rent = Math.max(0, num(inp.rentMonthly, 0));
    let buyWealth = 0;
    let rentWealth = d.initialCash * Math.pow(1 + alt, hold);
    d.years.forEach((y) => {
      const gross = rent * 12 * Math.pow(1 + num(inp.rentGrowthPct, 0) / 100, y.year - 1);
      buyWealth += grow(y.cashFlow - gross, y.year);
      rentWealth -= grow(gross, y.year);
    });
    return { buyWealth, rentWealth, difference: buyWealth - rentWealth, holdYears: hold };
  }

  /* Town gross yield, the spec definition, reproducible from the two
     figures shown next to it: average rent annualised over the median
     sale price. This is NOT the pipeline's published yield (an opaque
     index figure on a different denominator/period); the page labels
     that figure separately and never ranks by it. */
  function townGrossYield(rentMonthly, medianPrice) {
    const r = num(rentMonthly, NaN), m = num(medianPrice, NaN);
    return r > 0 && m > 0 ? r * 12 / m * 100 : null;
  }

  function quantile(sorted, q) {
    if (!sorted.length) return null;
    const pos = (sorted.length - 1) * q;
    const lo = Math.floor(pos), hi = Math.ceil(pos);
    return sorted[lo] + (sorted[hi] - sorted[lo]) * (pos - lo);
  }

  /* Median / quartiles of comparable ₪/m² values. n is always returned
     so the page can gate rankings at n >= 30 and label smaller samples. */
  function compsStats(ppmValues) {
    const vals = (ppmValues || []).filter((v) => Number.isFinite(v) && v > 0).sort((a, b) => a - b);
    if (!vals.length) return { n: 0, median: null, q1: null, q3: null, iqr: null };
    const q1 = quantile(vals, 0.25), q3 = quantile(vals, 0.75);
    return { n: vals.length, median: quantile(vals, 0.5), q1, q3, iqr: q3 - q1 };
  }

  /* Explicit, visitor-set adjustment: adjusted = ppm * (1 + sum/100).
     No hidden model; each component is shown on the page. */
  function adjustedPpm(ppm, adjustmentsPct) {
    const sum = (adjustmentsPct || []).reduce((s, v) => s + num(v, 0), 0);
    return ppm == null ? null : ppm * (1 + sum / 100);
  }

  /* Solid green (high yield) to red (low yield) through amber.
     The Hot Streets palette owner may replace these stops once that
     branch lands; keep this the single place yield colour is defined. */
  const YIELD_STOPS = [[192, 57, 43], [230, 159, 34], [39, 174, 96]]; // red, amber, green
  function yieldColor(yieldPct, lo, hi) {
    if (yieldPct == null || !(hi > lo)) return "#3a3d37";
    const t = clamp((yieldPct - lo) / (hi - lo), 0, 1) * (YIELD_STOPS.length - 1);
    const i = Math.min(YIELD_STOPS.length - 2, Math.floor(t));
    const f = t - i;
    const c = YIELD_STOPS[i].map((a, k) => Math.round(a + (YIELD_STOPS[i + 1][k] - a) * f));
    return `rgb(${c[0]},${c[1]},${c[2]})`;
  }

  /* 1/3/5-year change in median ₪/m² from yearly rows
     [year, ppm, medianPrice, sales, reliable, area]. Both periods'
     sample sizes travel with the change; belowGate flags n < 30. */
  function momentum(rows, latestYear) {
    const byYear = new Map((rows || []).map((r) => [r[0], r]));
    const cur = byYear.get(latestYear);
    return [1, 3, 5].map((span) => {
      const prev = byYear.get(latestYear - span);
      if (!cur || !prev || !cur[1] || !prev[1]) {
        return { span, changePct: null, nNow: cur ? cur[3] : null, nThen: prev ? prev[3] : null, belowGate: true };
      }
      return {
        span,
        changePct: (cur[1] / prev[1] - 1) * 100,
        nNow: cur[3], nThen: prev[3],
        belowGate: cur[3] < 30 || prev[3] < 30,
      };
    });
  }

  function toCsv(rows) {
    const cell = (v) => {
      const s = v == null ? "" : String(v);
      return /[",\n]/.test(s) ? `"${s.replace(/"/g, '""')}"` : s;
    };
    return rows.map((r) => r.map(cell).join(",")).join("\r\n") + "\r\n";
  }

  return { paymentFactor, loanBalance, irr, deal, sensitivity, buyVsRent, townGrossYield, compsStats, adjustedPpm, yieldColor, momentum, toCsv };
});
