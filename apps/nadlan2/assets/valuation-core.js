/* Tax Authority valuation model: pure maths, no DOM. Coefficients come from
   data/valuation.json (a copy of shared/valuation.json). Loaded by the page
   and by the node test. Towns with their own effect (78) use it directly;
   smaller towns fall back to their district effect, labelled basis=district. */
(function (root) {
  "use strict";
  const within = (v, lo, hi) => Number.isFinite(v) && v >= lo && v <= hi;

  // Returns {mid, low, high, basis, district} in ILS, or null rather than
  // a figure from bad input.
  function estimate(model, { code, size, rooms, built }) {
    const town = model.towns.find((t) => t.code === Number(code));
    if (!town || !within(size, 20, 400) || !within(rooms, 1, 10) || !within(built, 1900, 2030)) return null;
    let effect = town.effect;
    let basis = "town";
    if (effect === null || effect === undefined) {
      const district = (model.districts || []).find((d) => d.en === town.district);
      if (!district) return null;
      effect = district.effect;
      basis = "district";
    }
    const c = model.coefficients;
    const age = (model.reference_year - Math.min(built, model.reference_year)) / 10;
    const mid = Math.exp(c.intercept + c.ln_size * Math.log(size) + c.rooms * rooms
      + c.age_decade * age + (c.year_trend || 0) * (model.reference_year - 2025) + effect);
    const spread = Math.exp(model.range_log_half_width);
    return { mid, low: mid / spread, high: mid * spread, basis, district: town.district };
  }

  const api = { estimate };
  if (typeof module !== "undefined" && module.exports) module.exports = api;
  else root.NadlanValuation = api;
})(typeof window !== "undefined" ? window : globalThis);
